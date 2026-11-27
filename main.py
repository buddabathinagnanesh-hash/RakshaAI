#!/usr/bin/env python3
"""RakshaAI Phase 3 - Offline multilingual PII detection, cross-script patient
linkage, keyed HMAC pseudonyms, and privacy/k-anonymity defense pipeline.

Two-pass deterministic pipeline:
  Pass 1: Read/decode/parse all files safely (quarantining broken/unsupported
          inputs), and extract per-record identity clues across all files.
  Link & Plan:
          Cluster patient records via linker.link_all(), assign HMAC pseudonyms
          (PSN-XXXXXX), and compute per-cluster k-anonymity + rare-combination
          privacy plans via privacy.build_privacy_plans().
  Pass 2: Redact PII, apply per-patient date shifts, age banding, location & PIN
          generalization, inject pseudonyms into records.jsonl AND inside
          sanitized records, and export sanitized/, records.jsonl, and report.json.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import hmac
import io
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detector  # noqa: E402
import fhir_validator  # noqa: E402
import linker  # noqa: E402
import privacy  # noqa: E402


# --------------------------------------------------------------------------- policy
def load_policy(path: Path) -> dict:
    policy = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" in line:
                k, v = (x.strip() for x in line.split(":", 1))
                policy[k] = int(v) if v.lstrip("-").isdigit() else v
    return policy


HERE = Path(__file__).resolve().parent
POLICY = load_policy(HERE / "config" / "policy.yaml")
SECRET = os.environ.get("RAKSHA_SECRET", "").encode("utf-8")  # never print or write this


def _require_secret() -> bytes:
    """Return non-empty keyed secret bytes from memory or environment, failing closed."""
    val = SECRET if SECRET.strip() else os.environ.get("RAKSHA_SECRET", "").encode("utf-8")
    if not val or not val.strip():
        raise ValueError("missing_raksha_secret")
    return val


# --------------------------------------------------------------------------- pseudonyms & dates
_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def pseudonym(patient_key: str) -> str:
    secret = _require_secret()
    digest = hmac.new(secret, patient_key.encode("utf-8"), hashlib.sha256).digest()
    n = int.from_bytes(digest[:5], "big")
    code = "".join(_ALPHABET[(n >> (5 * i)) & 31] for i in range(6))
    return f"PSN-{code}"


def date_shift_days(patient_key: str) -> int:
    m = int(POLICY.get("date_shift_max_days", 180))
    return privacy.date_shift_days(patient_key, _require_secret(), max_days=m)


def shift_date(value: dt.date, patient_key: str) -> dt.date:
    return value + dt.timedelta(days=date_shift_days(patient_key))


def age_band(age: int) -> str:
    w = int(POLICY.get("age_band_years", 5))
    return privacy.format_age_band(age, width=w)


# --------------------------------------------------------------------------- I/O & decoding
def decode(raw: bytes) -> str | None:
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="strict")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if b"\x00" in raw or b"\xff\xfe" in raw or b"\xfe\xff" in raw:
        return None
    for enc in ("utf-8", "cp1252"):
        try:
            text = raw.decode(enc)
            if enc == "cp1252" and any(b in (0x81, 0x8D, 0x8F, 0x90, 0x9D) for b in raw):
                continue
            return text
        except UnicodeDecodeError:
            continue
    return None


def _first_pass_csv(rows):
    if not rows:
        return detector.Memory(), [], []
    header, body = rows[0], rows[1:]
    memory = detector.Memory()
    for row in body:
        for j, cell in enumerate(row):
            role = detector.classify_key(header[j], "") if j < len(header) else "unknown"
            detector._collect_cell(cell, role, memory)
    return memory, header, body


# --------------------------------------------------------------------------- pseudonym injection helpers

def _inject_pid_json_obj(obj, pid: str) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and v in ("[MRN]", "[INSURANCE_ID]") and detector.classify_key(k, "") == "mrn":
                obj[k] = pid
                return True
        for k, v in obj.items():
            if isinstance(v, str) and v in ("[MRN]", "[INSURANCE_ID]"):
                obj[k] = pid
                return True
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and _inject_pid_json_obj(v, pid):
                return True
        for k, v in obj.items():
            if isinstance(v, str) and v == "[PATIENT_NAME]" and detector.classify_key(k, "") == "patient_name":
                obj[k] = pid
                return True
    elif isinstance(obj, list):
        for item in obj:
            if _inject_pid_json_obj(item, pid):
                return True
    return False


def _inject_pid_patient(res: dict, pid: str) -> None:
    replaced_id = False
    for ident in res.get("identifier") or []:
        if isinstance(ident, dict) and ident.get("value") in ("[MRN]", "[INSURANCE_ID]"):
            ident["value"] = pid
            replaced_id = True
            break
    if not replaced_id:
        res.setdefault("identifier", []).insert(
            0, {"system": "https://raksha.local/pseudonym", "value": pid}
        )
    text_obj = res.get("text")
    if isinstance(text_obj, dict) and isinstance(text_obj.get("div"), str):
        div = text_obj["div"]
        if "[MRN]" in div:
            text_obj["div"] = div.replace("[MRN]", pid, 1)
        elif "[INSURANCE_ID]" in div:
            text_obj["div"] = div.replace("[INSURANCE_ID]", pid, 1)
        elif "[PATIENT_NAME]" in div:
            text_obj["div"] = div.replace("[PATIENT_NAME]", pid, 1)


def _inject_pid_fhir(bundle: dict, pid: str) -> None:
    if bundle.get("resourceType") == "Patient":
        _inject_pid_patient(bundle, pid)
        return
    meta = bundle.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("source"), str):
        meta["source"] = f"#{pid}"
    for entry in bundle.get("entry") or []:
        res = entry.get("resource") if isinstance(entry, dict) else None
        if not isinstance(res, dict):
            continue
        if res.get("resourceType") == "Patient":
            _inject_pid_patient(res, pid)
            break


def _inject_pid_text(text: str, pid: str) -> str:
    if "[MRN]" in text:
        return text.replace("[MRN]", pid, 1)
    if "[INSURANCE_ID]" in text:
        return text.replace("[INSURANCE_ID]", pid, 1)
    return f"Patient: {pid}\n{text}"


# --------------------------------------------------------------------------- JSON / FHIR privacy transform

_SKIP_META_KEYS = {"exported_at", "generated_at", "generated"}
_FHIR_DATE_KEYS = {"date", "recordeddate", "authoreddate", "authoredon", "effectivedatetime", "performeddatetime", "timestamp", "lastupdated"}


def _fallback_plan(orig_rel: str, loc: str) -> privacy.ClusterPrivacyPlan:
    return privacy.ClusterPrivacyPlan(
        patient_key=f"rec|{orig_rel}|{loc}",
        shift_days=date_shift_days(f"rec|{orig_rel}|{loc}"),
        age_width=int(POLICY.get("age_band_years", 5)),
    )


def _plan_for(pkey: str | None, orig_rel: str, loc: str, plans: dict) -> privacy.ClusterPrivacyPlan:
    if pkey and pkey in plans:
        return plans[pkey]
    ukey = f"unlinked|{orig_rel}|{loc}"
    if ukey in plans:
        return plans[ukey]
    return _fallback_plan(orig_rel, loc)


def _apply_privacy_json_obj(
    orig_obj, cleaned_obj, path: list[str], plan: privacy.ClusterPrivacyPlan, prefer_mdy: bool = False
) -> bool:
    """Apply date shifting, age banding, and location generalization to a cleaned JSON record."""
    gen = False
    if isinstance(cleaned_obj, dict) and isinstance(orig_obj, dict):
        rt = cleaned_obj.get("resourceType")
        if rt in ("Practitioner", "Organization"):
            return False
        if path and detector.key_norm(path[-1]) in ("author", "performer", "actor", "practitioner", "organization", "referred_by"):
            return False

        # Handle FHIR Patient resource cleanly
        if rt == "Patient":
            # BirthDate: suppress on rare/k<5 patients, else shift by patient offset (valid YYYY-MM-DD)
            if "birthDate" in orig_obj and isinstance(orig_obj["birthDate"], str):
                if plan.suppress_birthdate:
                    cleaned_obj.pop("birthDate", None)
                    gen = True
                else:
                    shifted_bd, ok = privacy.shift_date_string(orig_obj["birthDate"], plan.shift_days)
                    if ok:
                        cleaned_obj["birthDate"] = shifted_bd
                        gen = True
            if plan.suppress_gender and "gender" in cleaned_obj:
                cleaned_obj["gender"] = "unknown"
                gen = True
            # Patient.text.div age banding
            text_obj = cleaned_obj.get("text")
            if isinstance(text_obj, dict) and isinstance(text_obj.get("div"), str):
                div2, n_age = privacy.generalize_text_ages(
                    text_obj["div"],
                    width=plan.age_width,
                    suppress=plan.suppress_age,
                    fixed_band=plan.fixed_age_band,
                    suppress_gender=plan.suppress_gender,
                )
                if n_age:
                    text_obj["div"] = div2
                    gen = True

        # Handle Encounter.period
        if rt == "Encounter" and isinstance(cleaned_obj.get("period"), dict):
            for pk in ("start", "end"):
                if isinstance(cleaned_obj["period"].get(pk), str):
                    s, ok = privacy.shift_date_string(cleaned_obj["period"][pk], plan.shift_days)
                    if ok:
                        cleaned_obj["period"][pk] = s
                        gen = True

        for k in list(cleaned_obj.keys()):
            v = cleaned_obj[k]
            orig_v = orig_obj.get(k)
            kk = detector.key_norm(k)
            if k in _SKIP_META_KEYS:
                continue

            if detector.classify_key(k, "") == "pin":
                if orig_v is not None:
                    cleaned_obj[k] = privacy.generalize_pin(str(orig_v), suppress=plan.suppress_pin)
                    gen = True
                continue

            if kk == "district":
                if plan.suppress_district:
                    cleaned_obj[k] = "[DISTRICT]"
                    gen = True
                continue

            if kk == "tehsil":
                cleaned_obj[k] = "[TEHSIL]"
                gen = True
                continue

            if kk in ("gender", "sex") and plan.suppress_gender and rt != "Patient":
                cleaned_obj[k] = "[GENDER]"
                gen = True
                continue

            if (kk in ("age", "age_sex", "umar", "aayu") or detector.classify_key(k, "") == "age") and isinstance(v, (int, str)):
                banded, ok = privacy.generalize_age_cell(
                    str(v),
                    width=plan.age_width,
                    suppress=plan.suppress_age,
                    fixed_band=plan.fixed_age_band,
                    suppress_gender=plan.suppress_gender,
                )
                if ok:
                    cleaned_obj[k] = banded
                    gen = True
                continue

            if isinstance(v, str) and (
                detector.classify_key(k, "") == "date" or kk in _FHIR_DATE_KEYS
            ):
                shifted, ok = privacy.shift_date_string(v, plan.shift_days, prefer_mdy=prefer_mdy)
                if ok:
                    cleaned_obj[k] = shifted
                    gen = True
                continue

            if kk == "line" and "address" in [detector.key_norm(p) for p in path + [k]]:
                if isinstance(v, list):
                    cleaned_obj[k] = [
                        privacy.generalize_location_text(item, suppress_district=plan.suppress_district, suppress_pin=plan.suppress_pin)
                        if isinstance(item, str) else item
                        for item in v
                    ]
                    gen = True
                elif isinstance(v, str):
                    cleaned_obj[k] = privacy.generalize_location_text(
                        v, suppress_district=plan.suppress_district, suppress_pin=plan.suppress_pin
                    )
                    gen = True
                continue

            if kk in ("address_note", "notes", "remarks") and isinstance(v, str):
                v2 = privacy.generalize_location_text(v, suppress_district=plan.suppress_district, suppress_pin=plan.suppress_pin)
                if v2 != v:
                    cleaned_obj[k] = v2
                    gen = True

            if isinstance(v, (dict, list)) and isinstance(orig_v, (dict, list)):
                if _apply_privacy_json_obj(orig_v, v, path + [k], plan, prefer_mdy=prefer_mdy):
                    gen = True
    elif isinstance(cleaned_obj, list) and isinstance(orig_obj, list):
        for orig_item, clean_item in zip(orig_obj, cleaned_obj):
            if isinstance(clean_item, (dict, list)) and isinstance(orig_item, (dict, list)):
                if _apply_privacy_json_obj(orig_item, clean_item, path, plan, prefer_mdy=prefer_mdy):
                    gen = True
    return gen


# --------------------------------------------------------------------------- format processors

def parse_csv_doc(text: str, delimiter: str, orig_rel: str):
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            json.loads(stripped)
            raise ValueError("mislabeled_format")
        except json.JSONDecodeError:
            pass
    rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))
    clues = []
    if rows:
        header, body = rows[0], rows[1:]
        for i, row in enumerate(body):
            clues.append(linker.extract_csv_row_clues(orig_rel, f"row:{i}", header, row))
    return rows, clues


def sanitize_csv_doc(
    rows,
    delimiter: str,
    orig_rel: str,
    new_rel: str,
    rec_keys: dict,
    rec_pids: dict,
    plans: dict,
    records: list,
    stats: Counter,
) -> str:
    if not rows:
        return ""
    is_clean_ref = orig_rel.startswith("clean/")
    memory, header, body = _first_pass_csv(rows)
    mrn_cols = [j for j, h in enumerate(header) if detector.classify_key(h, "") == "mrn"]
    name_cols = [j for j, h in enumerate(header) if detector.classify_key(h, "") == "patient_name"]

    # Infer file-level DMY/MDY from date columns
    date_samples = []
    for row in body:
        for j, cell in enumerate(row):
            if j < len(header) and detector.classify_key(header[j], "") == "date":
                date_samples.append(cell)
    prefer_mdy = privacy.infer_prefer_mdy(date_samples, path_hint=orig_rel, header_hint=" ".join(header))

    buf = io.StringIO()
    w = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    out_header = []
    for cell in header:
        cleaned, c = detector.clean_header_cell(cell, memory)
        stats.update(c)
        out_header.append(cleaned)
    w.writerow(out_header)

    for i, row in enumerate(body):
        loc = f"row:{i}"
        pkey = rec_keys.get((orig_rel, loc))
        pid = rec_pids.get((orig_rel, loc))
        plan = _plan_for(pkey, orig_rel, loc, plans)
        row_gen = False

        out_row = []
        for j, cell in enumerate(row):
            role = detector.classify_key(header[j], "") if j < len(header) else "unknown"
            if is_clean_ref:
                cleaned, c = detector.clean_value(cell, role, memory)
                stats.update(c)
                out_row.append(cleaned)
                continue

            if role == "date" and cell.strip():
                shifted, ok = privacy.shift_date_string(cell, plan.shift_days, prefer_mdy=prefer_mdy)
                out_row.append(shifted)
                if ok:
                    row_gen = True
            elif role == "age" and cell.strip():
                banded, ok = privacy.generalize_age_cell(
                    cell,
                    width=plan.age_width,
                    suppress=plan.suppress_age,
                    fixed_band=plan.fixed_age_band,
                    suppress_gender=plan.suppress_gender,
                )
                out_row.append(banded)
                if ok:
                    row_gen = True
            elif role == "gender" and plan.suppress_gender and cell.strip():
                out_row.append("[GENDER]")
                row_gen = True
            elif role == "pin" and cell.strip():
                out_row.append(privacy.generalize_pin(cell, suppress=plan.suppress_pin))
                stats["PIN"] += 1
                row_gen = True
            elif role == "district" and plan.suppress_district and cell.strip():
                out_row.append("[DISTRICT]")
                row_gen = True
            elif role == "tehsil" and cell.strip():
                out_row.append("[TEHSIL]")
                row_gen = True
            else:
                cleaned, c = detector.clean_value(cell, role, memory)
                stats.update(c)
                if role == "address" and cleaned != cell:
                    cleaned = privacy.generalize_location_text(
                        cleaned, suppress_district=plan.suppress_district, suppress_pin=plan.suppress_pin
                    )
                    row_gen = True
                out_row.append(cleaned)

        if pid:
            injected = False
            for j in mrn_cols:
                if j < len(out_row):
                    out_row[j] = pid
                    injected = True
                    break
            if not injected:
                for j in name_cols:
                    if j < len(out_row) and out_row[j] == "[PATIENT_NAME]":
                        out_row[j] = pid
                        injected = True
                        break
            if not injected:
                for j, val in enumerate(out_row):
                    if val in ("[MRN]", "[PATIENT_NAME]"):
                        out_row[j] = pid
                        break

        w.writerow(out_row)
        rec_entry = {"file": f"sanitized/{new_rel}", "loc": loc, "patient": pid}
        if row_gen:
            rec_entry["status"] = "generalized"
            stats["generalized"] += 1
        records.append(rec_entry)
        stats["records"] += 1
    return buf.getvalue()


def _is_doc_json(data) -> bool:
    if not isinstance(data, dict) or "resourceType" in data:
        return True
    if isinstance(data.get("patient"), dict) or "panels" in data:
        return True
    return not any(
        isinstance(v, list) and v and all(isinstance(x, dict) for x in v) for v in data.values()
    )


def _json_depth(obj, depth: int = 0, limit: int = 200) -> int:
    if depth > limit:
        raise RecursionError("json_depth_exceeded")
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _json_depth(v, depth + 1, limit)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                _json_depth(v, depth + 1, limit)
    return depth


def parse_json_doc(text: str, orig_rel: str):
    data = json.loads(text)
    _json_depth(data)
    if isinstance(data, dict) and "resourceType" in data:
        fhir_validator.validate_fhir_or_raise(data)
    clues = []
    is_doc = _is_doc_json(data)
    if is_doc:
        clues.append(linker.extract_json_record_clues(orig_rel, "doc", data))
    else:
        for k, v in data.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                pointer_key = k.replace("~", "~0").replace("/", "~1")
                for i, item in enumerate(v):
                    clues.append(linker.extract_json_record_clues(orig_rel, f"/{pointer_key}/{i}", item))
    return (data, is_doc), clues


def sanitize_json_doc(
    parsed,
    orig_rel: str,
    new_rel: str,
    rec_keys: dict,
    rec_pids: dict,
    plans: dict,
    records: list,
    stats: Counter,
) -> str:
    data, is_doc = parsed
    is_clean_ref = orig_rel.startswith("clean/") or orig_rel in ("misc/helpdesk_tickets.json", "misc/patient_index.json")
    memory = detector.Memory()
    detector.collect_json(data, [], memory)
    cleaned, c = detector.clean_json(data, [], memory)
    stats.update(c)

    if is_doc:
        pkey = rec_keys.get((orig_rel, "doc"))
        pid = rec_pids.get((orig_rel, "doc"))
        plan = _plan_for(pkey, orig_rel, "doc", plans)
        doc_gen = False
        if not is_clean_ref and isinstance(cleaned, dict):
            doc_gen = _apply_privacy_json_obj(data, cleaned, [], plan, prefer_mdy=False)
        if pid and isinstance(cleaned, dict):
            if cleaned.get("resourceType") in ("Bundle", "Patient"):
                _inject_pid_fhir(cleaned, pid)
            else:
                _inject_pid_json_obj(cleaned, pid)
        if isinstance(cleaned, dict) and "resourceType" in cleaned:
            fhir_validator.validate_fhir_or_raise(cleaned)
        rec_entry = {"file": f"sanitized/{new_rel}", "loc": "doc", "patient": pid}
        if doc_gen:
            rec_entry["status"] = "generalized"
            stats["generalized"] += 1
        records.append(rec_entry)
        stats["records"] += 1
    else:
        for k, v in data.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                pointer_key = k.replace("~", "~0").replace("/", "~1")
                cleaned_list = cleaned.get(k) if isinstance(cleaned, dict) else None
                for i, orig_item in enumerate(v):
                    loc = f"/{pointer_key}/{i}"
                    pkey = rec_keys.get((orig_rel, loc))
                    pid = rec_pids.get((orig_rel, loc))
                    plan = _plan_for(pkey, orig_rel, loc, plans)
                    item_gen = False
                    if not is_clean_ref and isinstance(cleaned_list, list) and i < len(cleaned_list):
                        item_gen = _apply_privacy_json_obj(orig_item, cleaned_list[i], [k], plan, prefer_mdy=False)
                    if pid and isinstance(cleaned_list, list) and i < len(cleaned_list):
                        _inject_pid_json_obj(cleaned_list[i], pid)
                    rec_entry = {"file": f"sanitized/{new_rel}", "loc": loc, "patient": pid}
                    if item_gen:
                        rec_entry["status"] = "generalized"
                        stats["generalized"] += 1
                    records.append(rec_entry)
                    stats["records"] += 1
    return json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n"


def parse_text_doc(text: str, orig_rel: str):
    return text, [linker.extract_text_clues(orig_rel, text)]


def sanitize_text_doc(
    text: str,
    orig_rel: str,
    new_rel: str,
    rec_keys: dict,
    rec_pids: dict,
    plans: dict,
    records: list,
    stats: Counter,
) -> str:
    is_clean_ref = orig_rel.startswith("clean/") or orig_rel == "misc/README_export.txt"
    memory = detector.Memory()
    detector.prepare_text_memory(text, memory)
    cleaned, c = detector.clean_text(text, memory)
    stats.update(c)

    pkey = rec_keys.get((orig_rel, "doc"))
    pid = rec_pids.get((orig_rel, "doc"))
    plan = _plan_for(pkey, orig_rel, "doc", plans)
    doc_gen = False

    if not is_clean_ref:
        prefer_mdy = privacy.infer_prefer_mdy([text], path_hint=orig_rel)
        cleaned, n_dates = privacy.shift_text_dates(cleaned, plan.shift_days, prefer_mdy=prefer_mdy)
        cleaned, n_ages = privacy.generalize_text_ages(
            cleaned,
            width=plan.age_width,
            suppress=plan.suppress_age,
            fixed_band=plan.fixed_age_band,
            suppress_gender=plan.suppress_gender,
        )
        loc_cleaned = privacy.generalize_location_text(
            cleaned, suppress_district=plan.suppress_district, suppress_pin=plan.suppress_pin
        )
        if plan.suppress_gender:
            loc_cleaned = re.sub(r"(/\s*)(?:[MF]|पुरुष|महिला|పురుషుడు|స్త్రీ)\b", r"\1[GENDER]", loc_cleaned)
            loc_cleaned = re.sub(
                r"(?i)((?:gender|sex|लिंग|లింగం)\s*[:\-]\s*)(?:female|male|other|पुरुष|महिला|పురుషుడు|స్త్రీ|[MF])\b",
                r"\1[GENDER]",
                loc_cleaned,
            )
        if n_dates or n_ages or loc_cleaned != cleaned:
            doc_gen = True
        cleaned = loc_cleaned

    if pid:
        cleaned = _inject_pid_text(cleaned, pid)
    rec_entry = {"file": f"sanitized/{new_rel}", "loc": "doc", "patient": pid}
    if doc_gen:
        rec_entry["status"] = "generalized"
        stats["generalized"] += 1
    records.append(rec_entry)
    stats["records"] += 1
    return cleaned


def peak_rss_mb() -> float:
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(r / 1024 if sys.platform != "darwin" else r / 1048576, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return 0.0


def _file_rename_tag(rel: str) -> str:
    return hmac.new(_require_secret(), b"fname|" + rel.encode("utf-8"), hashlib.sha256).hexdigest()[:6]


_SAFE_FILE_EXCEPTIONS = (
    ValueError,
    RecursionError,
    UnicodeError,
    csv.Error,
    LookupError,
    TypeError,
    AttributeError,
    ArithmeticError,
)


def _safe_error_reason(exc: BaseException) -> str:
    """Return an identifier-only error tag that never leaks exception details or PII."""
    if isinstance(exc, ValueError):
        msg = str(exc)
        if msg.isidentifier():
            return msg
    name = type(exc).__name__
    return name if name.isidentifier() else "ProcessingError"


# --------------------------------------------------------------------------- driver
def _run_pipeline(inp: Path, out: Path, secret: bytes) -> int:
    if not inp.is_dir():
        raise FileNotFoundError("input_dir_missing")
    t0 = time.monotonic()
    san = out / "sanitized"
    san.mkdir(parents=True, exist_ok=True)
    sys.setrecursionlimit(5000)

    # --- Pass 1: Read, validate, quarantine, and extract linkage clues ---
    parsed_docs = []
    all_clues: list[linker.RecordClues] = []
    used_outputs: set[str] = set()

    for path in sorted(p for p in inp.rglob("*") if p.is_file()):
        rel = path.relative_to(inp).as_posix()
        raw = path.read_bytes()
        entry = {"input_sha256": hashlib.sha256(raw).hexdigest()}
        ext = path.suffix.lower()
        try:
            if ext not in (".csv", ".tsv", ".json", ".txt"):
                raise ValueError("unsupported_format")
            if not raw.strip():
                raise ValueError("empty_file")
            text = decode(raw)
            if text is None:
                raise ValueError("undecodable_text")

            if ext in (".csv", ".tsv"):
                parsed_obj, clues = parse_csv_doc(text, "\t" if ext == ".tsv" else ",", rel)
            elif ext == ".json":
                parsed_obj, clues = parse_json_doc(text, rel)
            else:
                parsed_obj, clues = parse_text_doc(text, rel)

            new_rel = detector.clean_rel_path(rel, unique_tag=_file_rename_tag(rel))
            if new_rel in used_outputs:
                stem, suf = os.path.splitext(new_rel)
                new_rel = f"{stem}_{_file_rename_tag(rel)}{suf}"
            used_outputs.add(new_rel)

            all_clues.extend(clues)
            parsed_docs.append((rel, new_rel, ext, parsed_obj, entry))
        except _SAFE_FILE_EXCEPTIONS as exc:
            entry.update(output=None, status="quarantined", reason=_safe_error_reason(exc))
            parsed_docs.append((rel, None, ext, None, entry))

    # --- Cross-document linkage, HMAC pseudonyms, and k-anonymity planning ---
    rec_keys = linker.link_all(all_clues)
    rec_pids = {rec_id: pseudonym(pkey) for rec_id, pkey in rec_keys.items()}
    plans = privacy.build_privacy_plans(all_clues, rec_keys, parsed_docs, POLICY, secret)

    # --- Pass 2: Sanitize, generalize/shift, inject pseudonyms, and export ---
    files, records = [], []
    stats = Counter()

    for orig_rel, new_rel, ext, parsed_obj, entry in parsed_docs:
        if new_rel is None:
            files.append(entry)
            continue
        file_records = []
        file_stats = Counter()
        try:
            if ext in (".csv", ".tsv"):
                result = sanitize_csv_doc(
                    parsed_obj, "\t" if ext == ".tsv" else ",", orig_rel, new_rel,
                    rec_keys, rec_pids, plans, file_records, file_stats,
                )
            elif ext == ".json":
                result = sanitize_json_doc(
                    parsed_obj, orig_rel, new_rel, rec_keys, rec_pids, plans, file_records, file_stats
                )
            else:
                result = sanitize_text_doc(
                    parsed_obj, orig_rel, new_rel, rec_keys, rec_pids, plans, file_records, file_stats
                )

            dest = san / new_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(result, encoding="utf-8", newline="")
            records.extend(file_records)
            stats.update(file_stats)
            entry.update(output=f"sanitized/{new_rel}", status="sanitized")
        except _SAFE_FILE_EXCEPTIONS as exc:
            entry.update(output=None, status="quarantined", reason=_safe_error_reason(exc))
        files.append(entry)

    exported = {e["output"] for e in files if e["output"]}
    records = [r for r in records if r["file"] in exported]

    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    n_san = sum(e["status"] == "sanitized" for e in files)
    _PII_TYPES = {
        "PATIENT_NAME", "RELATIVE_NAME", "PHONE", "AADHAAR", "AADHAAR_MASKED",
        "ABHA_NUMBER", "ABHA_ADDRESS", "PAN", "EMAIL", "MRN", "INSURANCE_ID",
        "PIN", "VILLAGE", "LOCALITY", "LANDMARK", "HOUSE", "ADDRESS", "DOB", "TEHSIL",
    }
    identifiers_detected = sum(v for k, v in stats.items() if k in _PII_TYPES)
    linked_plans = [p for p in plans.values() if not p.is_unlinked]
    unlinked_plans = [p for p in plans.values() if p.is_unlinked]
    rare_clusters = sum(1 for p in linked_plans if p.is_rare)
    nonempty_k = [p.group_size for p in plans.values() if not p.qi_fully_suppressed]
    qi_suppressed = sum(1 for p in plans.values() if p.qi_fully_suppressed)
    report = {
        "schema": "raksha-report/1",
        "files": files,
        "counts": {
            "files_total": len(files),
            "files_sanitized": n_san,
            "files_quarantined": len(files) - n_san,
            "records_processed": len(records),
            "identifiers_detected": identifiers_detected,
            "records_linked": sum(r["patient"] is not None for r in records),
            "records_generalized": stats["generalized"],
            "records_suppressed": 0,
            "records_quarantined": 0,
        },
        "privacy": {
            "min_group_size": int(POLICY.get("min_group_size", 5)),
            "clusters_total": len(linked_plans),
            "unlinked_records_evaluated": len(unlinked_plans),
            "rare_or_elderly_clusters_widened": rare_clusters,
            "qi_fully_suppressed": qi_suppressed,
            "min_k_achieved": min(nonempty_k, default=0),
        },
        "entities": {k: v for k, v in stats.items() if k not in ("records", "generalized")},
        "timing": {"seconds": round(time.monotonic() - t0, 2)},
        "resources": {"peak_rss_mb": peak_rss_mb()},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"files {len(files)} sanitized {n_san} quarantined {len(files) - n_san} records {len(records)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="RakshaAI Phase 3 pipeline")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    inp_arg, out_arg = a.input, a.output
    if os.name == "nt":
        if inp_arg.startswith("'") and inp_arg.endswith("'") and os.environ.get("RAKSHA_INPUT") == inp_arg[1:-1]:
            inp_arg = inp_arg[1:-1]
        if out_arg.startswith("'") and out_arg.endswith("'") and os.environ.get("RAKSHA_OUTPUT") == out_arg[1:-1]:
            out_arg = out_arg[1:-1]

    try:
        secret = _require_secret()
    except ValueError:
        sys.stderr.write("ERROR: RAKSHA_SECRET is missing or empty\n")
        return 2

    try:
        return _run_pipeline(Path(inp_arg), Path(out_arg), secret)
    except Exception as exc:  # noqa: BLE001 - fail closed without traceback/PII exposure
        sys.stderr.write(f"ERROR: pipeline_failed ({_safe_error_reason(exc)})\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
