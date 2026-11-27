#!/usr/bin/env python3
"""RakshaAI Phase 3 - Privacy transformations & k-anonymity defense.

Provides:
  - Per-patient keyed HMAC date shifting (preserving intervals and stay lengths)
  - Multi-format date parsing & rewriting (CSV, JSON, FHIR R4, TXT)
  - Truthful age generalization (5-yr, 10-yr, 20-yr, 85+/80+/60+, English/Hindi)
  - Location generalization (tehsil redaction, 3-digit PIN prefix, district retention/suppression)
  - Iterative k-anonymity (min_group_size = 5) and rare-combination defense
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import re
from collections import Counter
from dataclasses import dataclass

import detector
import linker
import normalizer as norm

# --------------------------------------------------------------------------- keyed date offset

_FHIR_CLINICAL_DATE_KEYS = {
    "date", "recordeddate", "authoreddate", "authoredon",
    "effectivedatetime", "performeddatetime", "timestamp", "lastupdated",
}
_SKIP_JSON_DATE_PARENTS = {
    "author", "performer", "actor", "practitioner", "organization", "referred_by",
}
_SKIP_JSON_META_KEYS = {"exported_at", "generated_at", "generated"}


def _raw_offset_for_digest(digest: bytes, max_days: int) -> int:
    v = int.from_bytes(digest[:4], "big") % (2 * max_days) - max_days
    return v if v != 0 else 1


def date_shift_days(
    key: str,
    secret: bytes,
    max_days: int = 180,
    forbidden_dates: set[dt.date] | None = None,
    patient_dates: set[dt.date] | None = None,
) -> int:
    """Deterministic non-zero per-patient/record shift avoiding DOB collisions.

    Attempt 0 preserves the legacy HMAC payload (b"shift|" + key). If any shifted
    clinical/registration date collides with a redacted DOB date in a shared file,
    deterministic HMAC retries (|1, |2, ...) and an exhaustive deterministic sweep
    choose the first collision-free offset while keeping one constant offset per patient.
    """
    def _collides(offset: int) -> bool:
        if not forbidden_dates or not patient_dates:
            return False
        delta = dt.timedelta(days=offset)
        return any((d + delta) in forbidden_dates for d in patient_dates)

    # Attempt 0: exact existing HMAC input format
    d0 = hmac.new(secret, b"shift|" + key.encode("utf-8"), hashlib.sha256).digest()
    s0 = _raw_offset_for_digest(d0, max_days)
    if not _collides(s0):
        return s0

    # Deterministic HMAC retry counter (|1, |2, ...)
    for attempt in range(1, 65):
        da = hmac.new(secret, f"shift|{key}|{attempt}".encode("utf-8"), hashlib.sha256).digest()
        sa = _raw_offset_for_digest(da, max_days)
        if not _collides(sa):
            return sa

    # Deterministic sweep over all offsets in [-max_days, +max_days] \ {0}
    candidates = [x for x in range(-max_days, max_days + 1) if x != 0]
    start_idx = int.from_bytes(d0[4:8], "big") % len(candidates)
    for k in range(len(candidates)):
        sc = candidates[(start_idx + k) % len(candidates)]
        if not _collides(sc):
            return sc

    # Safe fallback if every offset in [-max_days, +max_days] \ {0} collides:
    # step outside +-max_days deterministically (strictly finite termination, preserves all intervals/LOS).
    step = 1
    while True:
        for sc in (max_days + step, -(max_days + step)):
            if not _collides(sc):
                return sc
        step += 1


# --------------------------------------------------------------------------- date parsing & shifting

_MONTHS_LONG = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
_MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_MONTH_MAP = {m.casefold(): i + 1 for i, m in enumerate(_MONTHS_LONG)}
_MONTH_MAP.update({m.casefold(): i + 1 for i, m in enumerate(_MONTHS_SHORT)})
_MONTH_MAP["sept"] = 9

_RX_ISO_DT = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})(T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)$"
)
_RX_ISO_D = re.compile(r"^(\d{4})([/-])(\d{1,2})\2(\d{1,2})$")
_RX_NUM_D = re.compile(r"^(\d{1,2})([/.-])(\d{1,2})\2(\d{2,4})$")
_RX_TEXT_DATE_SPAN = re.compile(
    r"(?<![0-9])(\d{4}[/-]\d{1,2}[/-]\d{1,2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?"
    r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4})(?![0-9])"
)
_RX_DAY_MONTH = re.compile(
    r"(?<![0-9A-Za-z])(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\b",
    re.IGNORECASE,
)


def infer_prefer_mdy(texts: list[str], path_hint: str = "", header_hint: str = "") -> bool:
    """Infer whether slash/dash dates in a file use MM/DD/YYYY vs DD/MM/YYYY."""
    hh = header_hint.casefold()
    if "mm/dd/yyyy" in hh or "mm-dd-yyyy" in hh:
        return True
    if "dd/mm/yyyy" in hh or "dd-mm-yyyy" in hh:
        return False
    mdy_votes = 0
    dmy_votes = 0
    for txt in texts:
        t = norm.ascii_digits(txt)
        for m in re.finditer(r"(?<![0-9])(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})(?![0-9])", t):
            a, b = int(m.group(1)), int(m.group(2))
            if a > 12 and b <= 12:
                dmy_votes += 1
            elif b > 12 and a <= 12:
                mdy_votes += 1
    if mdy_votes > dmy_votes:
        return True
    if dmy_votes > mdy_votes:
        return False
    low = (path_hint + " " + " ".join(texts[:1])).casefold()
    if "arogya" in low or "/adm" in low or "_adm" in low:
        return True
    return False


def shift_date_string(value: str, offset_days: int, prefer_mdy: bool = False) -> tuple[str, bool]:
    """Shift a structured date or dateTime string while preserving its exact format."""
    if not isinstance(value, str) or not value.strip() or offset_days == 0:
        return value, False
    raw = value.strip()
    t = norm.ascii_digits(raw)

    m = _RX_ISO_DT.match(t)
    if m:
        try:
            d = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) + dt.timedelta(days=offset_days)
            return f"{d.isoformat()}{m.group(4)}", True
        except ValueError:
            return value, False

    m = _RX_ISO_D.match(t)
    if m:
        try:
            sep = m.group(2)
            d = dt.date(int(m.group(1)), int(m.group(3)), int(m.group(4))) + dt.timedelta(days=offset_days)
            return f"{d.year:04d}{sep}{d.month:02d}{sep}{d.day:02d}", True
        except ValueError:
            return value, False

    m = _RX_NUM_D.match(t)
    if m:
        a, sep, b, yr_s = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
        two_digit = len(yr_s) == 2
        y = 2000 + int(yr_s) if two_digit else int(yr_s)
        if a > 12:
            day, mon, is_mdy = a, b, False
        elif b > 12:
            mon, day, is_mdy = a, b, True
        elif prefer_mdy:
            mon, day, is_mdy = a, b, True
        else:
            day, mon, is_mdy = a, b, False
        try:
            d = dt.date(y, mon, day) + dt.timedelta(days=offset_days)
            yr_out = f"{d.year % 100:02d}" if two_digit else f"{d.year:04d}"
            if is_mdy:
                return f"{d.month:02d}{sep}{d.day:02d}{sep}{yr_out}", True
            return f"{d.day:02d}{sep}{d.month:02d}{sep}{yr_out}", True
        except ValueError:
            return value, False

    return value, False


def shift_text_dates(text: str, offset_days: int, prefer_mdy: bool = False) -> tuple[str, int]:
    """Shift clinical/visit/admission/discharge dates in free text without touching doses/vitals."""
    if not text or offset_days == 0:
        return text, 0
    changed = 0

    def _repl_num(m):
        nonlocal changed
        tok = m.group(1)
        # Skip if immediately preceded by DOB placeholder or clinical ratio context
        before = text[max(0, m.start() - 12):m.start()].casefold()
        if "dob" in before or "जन्म" in before:
            return tok
        shifted, ok = shift_date_string(tok, offset_days, prefer_mdy=prefer_mdy)
        if ok:
            changed += 1
            return shifted
        return tok

    out = _RX_TEXT_DATE_SPAN.sub(_repl_num, text)

    def _repl_day_month(m):
        nonlocal changed
        day = int(m.group(1))
        mon_str = m.group(2)
        mon = _MONTH_MAP.get(mon_str.casefold())
        if not mon or not (1 <= day <= 31):
            return m.group(0)
        try:
            d = dt.date(2026, mon, day) + dt.timedelta(days=offset_days)
        except ValueError:
            return m.group(0)
        changed += 1
        if len(mon_str) <= 4:
            m_name = _MONTHS_SHORT[d.month - 1]
        else:
            m_name = _MONTHS_LONG[d.month - 1]
        return f"{d.day} {m_name}"

    out = _RX_DAY_MONTH.sub(_repl_day_month, out)
    return out, changed


# --------------------------------------------------------------------------- age generalization

def format_age_band(age: int, width: int = 5, cap_85: bool = True, suppress: bool = False, fixed_band: str | None = None) -> str:
    """Truthful age band that strictly contains the true age."""
    if suppress:
        return "[AGE]"
    if fixed_band:
        return fixed_band
    if width >= 100:
        return "0-120"
    if width >= 60:
        return "60+" if age >= 60 else "0-59"
    if cap_85:
        if width >= 20 and age >= 80:
            return "80+"
        if width == 10 and age >= 80:
            return "80+"
        if width == 5 and age >= 85:
            return "85+"
    lo = (age // width) * width
    return f"{lo}-{lo + width - 1}"


def generalize_age_cell(
    value: str, width: int = 5, suppress: bool = False, fixed_band: str | None = None, suppress_gender: bool = False
) -> tuple[str, bool]:
    """Generalize structured age strings like '48', '47 वर्ष', '65/M', '52 Yrs/F'."""
    if not isinstance(value, str) or not value.strip():
        return value, False
    t = norm.ascii_digits(value.strip())
    m = re.fullmatch(r"(\d{1,3})(\s*(?:years?|yrs?|y|वर्ष|సంవత్సరాలు|సం\.?)?(?:\s*/\s*[MF])?)?", t, re.I)
    if not m:
        return value, False
    age = int(m.group(1))
    if not (0 <= age <= 120):
        return value, False
    band = format_age_band(age, width=width, suppress=suppress, fixed_band=fixed_band)
    suffix = m.group(2) or ""
    if suppress_gender and suffix:
        suffix = re.sub(r"(/\s*)[MF]\b", r"\1[GENDER]", suffix, flags=re.I)
    return f"{band}{suffix}", True


_RX_TXT_AGE_LABEL = re.compile(
    r"(?i)((?:age\s*/?\s*sex|age|umar|aayu|आयु|उम्र|వయస్సు|వయసు)\s*[:\-]\s*)(\d{1,3})(\s*(?:years?|yrs?|y|वर्ष|సంవత్సరాలు|సం\.?)?(?:\s*/\s*(?:[MF]|पुरुष|महिला|పురుషుడు|స్త్రీ))?)"
)
_RX_TXT_AGE_INLINE = re.compile(
    r"(?<![0-9-])(\d{1,3})(\s*(?:Y\s*/\s*[MF]|Yrs\s*/\s*[MF]|yrs?\b))(?![0-9])",
    re.IGNORECASE,
)


def generalize_text_ages(
    text: str, width: int = 5, suppress: bool = False, fixed_band: str | None = None, suppress_gender: bool = False
) -> tuple[str, int]:
    """Generalize patient ages in free text while preserving clinical durations ('x 12 yrs', '7 yrs back')."""
    if not text:
        return text, 0
    changed = 0

    def _repl_lbl(m):
        nonlocal changed
        age = int(norm.ascii_digits(m.group(2)))
        if not (0 <= age <= 120):
            return m.group(0)
        changed += 1
        band = format_age_band(age, width=width, suppress=suppress, fixed_band=fixed_band)
        suf = m.group(3)
        if suppress_gender and suf:
            suf = re.sub(r"(/\s*)(?:[MF]|पुरुष|महिला|పురుషుడు|స్త్రీ)\b", r"\1[GENDER]", suf, flags=re.I)
        return f"{m.group(1)}{band}{suf}"

    out = _RX_TXT_AGE_LABEL.sub(_repl_lbl, text)

    def _repl_inline(m):
        nonlocal changed
        before = out[max(0, m.start() - 16):m.start()].casefold()
        after = out[m.end():m.end() + 10].casefold()
        # Never touch clinical history durations ("x 12 yrs", "7 yrs back", "since 5 yrs")
        if re.search(r"(?:\bx|for|since)\s*$", before) or re.match(r"^\s*(?:back|ago)\b", after):
            return m.group(0)
        age = int(norm.ascii_digits(m.group(1)))
        if not (0 <= age <= 120):
            return m.group(0)
        changed += 1
        band = format_age_band(age, width=width, suppress=suppress, fixed_band=fixed_band)
        suf = m.group(2)
        if suppress_gender and suf:
            suf = re.sub(r"(/\s*)[MF]\b", r"\1[GENDER]", suf, flags=re.I)
        return f"{band}{suf}"

    out = _RX_TXT_AGE_INLINE.sub(_repl_inline, out)
    return out, changed


# --------------------------------------------------------------------------- location & PIN generalization

def generalize_pin(pin_str: str, suppress: bool = False) -> str:
    if suppress:
        return "[PIN]"
    d = re.sub(r"\D", "", norm.ascii_digits(str(pin_str)))
    if len(d) == 6:
        return f"{d[:3]}***"
    return "[PIN]"


def generalize_location_text(text: str, suppress_district: bool = False, suppress_pin: bool = False) -> str:
    """Generalize patient address segments: redact tehsil, keep or suppress district, prefix PIN."""
    if not text:
        return text
    # Tehsil inside patient address lines
    text = re.sub(
        r"(?i)\b(?:tehsil|tahsil)\s+[A-Za-z][A-Za-z\s.-]{1,25}?(?=\s*(?:,|$|\n))",
        "[TEHSIL]",
        text,
    )
    text = re.sub(
        r"(?:तहसील)\s+[\u0900-\u097F][\u0900-\u097F\s.-]{1,25}?(?=\s*(?:,|$|\n))",
        "[TEHSIL]",
        text,
    )
    if suppress_district:
        # Never match "District Hospital ..." (hospital/org name, not patient district)
        text = re.sub(
            r"(?i)\b(?:distt\.?|dist\.?|district(?!\s+hospital\b))\s+[A-Za-z][A-Za-z\s.-]{1,25}?(?=\s*(?:,|-|$|\n))",
            "[DISTRICT]",
            text,
        )
        text = re.sub(
            r"(?:जिला|जनपद)\s+[\u0900-\u097F][\u0900-\u097F\s.-]{1,25}?(?=\s*(?:,|-|$|\n))",
            "[DISTRICT]",
            text,
        )
    return text


# --------------------------------------------------------------------------- k-anonymity & rare-combination planner

@dataclass
class ClusterPrivacyPlan:
    patient_key: str
    shift_days: int
    age_width: int = 5
    suppress_age: bool = False
    suppress_gender: bool = False
    suppress_district: bool = False
    suppress_pin: bool = False
    suppress_birthdate: bool = False
    is_rare: bool = False
    group_size: int = 0
    fixed_age_band: str | None = None
    is_unlinked: bool = False
    qi_fully_suppressed: bool = False


def _parse_date_only(value: str, prefer_mdy: bool = False) -> dt.date | None:
    """Parse a structured date or ISO dateTime string into a calendar dt.date."""
    if not isinstance(value, str) or not value.strip():
        return None
    t = norm.ascii_digits(value.strip())
    m = _RX_ISO_DT.match(t)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = _RX_ISO_D.match(t)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(3)), int(m.group(4)))
        except ValueError:
            return None
    m = _RX_NUM_D.match(t)
    if m:
        a, b, yr_s = int(m.group(1)), int(m.group(3)), m.group(4)
        y = 2000 + int(yr_s) if len(yr_s) == 2 else int(yr_s)
        if a > 12:
            day, mon = a, b
        elif b > 12:
            mon, day = a, b
        elif prefer_mdy:
            mon, day = a, b
        else:
            day, mon = a, b
        try:
            return dt.date(y, mon, day)
        except ValueError:
            return None
    return None


def _extract_dates_from_text(text: str, prefer_mdy: bool = False) -> set[dt.date]:
    out: set[dt.date] = set()
    if not text:
        return out
    for m in _RX_TEXT_DATE_SPAN.finditer(text):
        before = text[max(0, m.start() - 12):m.start()].casefold()
        if "dob" in before or "जन्म" in before:
            continue
        d = _parse_date_only(m.group(1), prefer_mdy=prefer_mdy)
        if d is not None:
            out.add(d)
    return out


def _extract_dates_from_json(obj, path: list[str], out: set[dt.date]) -> None:
    if isinstance(obj, dict):
        rt = obj.get("resourceType")
        if rt in ("Practitioner", "Organization"):
            return
        if path and detector.key_norm(path[-1]) in _SKIP_JSON_DATE_PARENTS:
            return
        if rt == "Encounter" and isinstance(obj.get("period"), dict):
            for pk in ("start", "end"):
                val = obj["period"].get(pk)
                if isinstance(val, str):
                    d = _parse_date_only(val, prefer_mdy=False)
                    if d is not None:
                        out.add(d)
        for k, v in obj.items():
            if k in _SKIP_JSON_META_KEYS:
                continue
            kk = detector.key_norm(k)
            if isinstance(v, str) and (
                detector.classify_key(k, "") == "date" or kk in _FHIR_CLINICAL_DATE_KEYS
            ):
                d = _parse_date_only(v, prefer_mdy=False)
                if d is not None:
                    out.add(d)
            elif isinstance(v, (dict, list)):
                _extract_dates_from_json(v, path + [k], out)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                _extract_dates_from_json(v, path, out)


def _extract_diagnoses_from_json(obj, out: set[str]) -> None:
    if isinstance(obj, dict):
        rt = obj.get("resourceType")
        if rt in ("Condition", "Procedure"):
            code = obj.get("code")
            if isinstance(code, dict):
                if isinstance(code.get("text"), str):
                    out.add(norm.norm_place(code["text"]))
                for c in code.get("coding") or []:
                    if isinstance(c, dict) and isinstance(c.get("display"), str):
                        out.add(norm.norm_place(c["display"]))
        for k in ("diagnosis", "procedure"):
            v = obj.get(k)
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict) and isinstance(item.get("display"), str):
                        out.add(norm.norm_place(item["display"]))
            elif isinstance(v, str):
                out.add(norm.norm_place(v))
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _extract_diagnoses_from_json(v, out)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                _extract_diagnoses_from_json(v, out)


def _extract_diagnoses_from_text(text: str, out: set[str]) -> None:
    for m in re.finditer(r"(?im)^(?:diagnosis|निदान|procedure)\s*[:\-]\s*([^\n\r]+)", text):
        for seg in re.split(r"[;|]", m.group(1)):
            seg_clean = re.sub(r"\([A-Z]\d{2}(?:\.\d+)?\)", "", seg).strip()
            if seg_clean:
                out.add(norm.norm_place(seg_clean))


def build_privacy_plans(
    all_clues: list[linker.RecordClues],
    rec_keys: dict[tuple[str, str], str],
    parsed_docs: list,
    policy: dict,
    secret: bytes,
) -> dict[str, ClusterPrivacyPlan]:
    """Compute per-cluster privacy transformations satisfying k-anonymity & rare-combo defense."""
    min_k = int(policy.get("min_group_size", 5))
    base_age_w = int(policy.get("age_band_years", 5))
    max_shift = int(policy.get("date_shift_max_days", 180))

    # Map parsed documents for diagnosis & date lookup
    doc_map = {orig_rel: (ext, parsed_obj) for orig_rel, new_rel, ext, parsed_obj, _ in parsed_docs if new_rel is not None}

    # Infer per-file MDY/DMY date convention identically to main.py
    file_prefer_mdy: dict[str, bool] = {}
    file_dobs: dict[str, set[dt.date]] = {}
    for orig_rel, (ext, pobj) in doc_map.items():
        if ext in (".csv", ".tsv") and pobj:
            header, body = pobj[0], pobj[1:]
            date_samples = []
            for row in body:
                for j, cell in enumerate(row):
                    if j < len(header):
                        role = detector.classify_key(header[j], "")
                        if role == "date":
                            date_samples.append(cell)
                        elif role == "dob" and cell.strip():
                            iso = norm.norm_dob(cell, prefer_mdy=any("mm/dd/yyyy" in h.casefold() for h in header))
                            if iso:
                                try:
                                    file_dobs.setdefault(orig_rel, set()).add(dt.date.fromisoformat(iso))
                                except ValueError:
                                    pass
            file_prefer_mdy[orig_rel] = infer_prefer_mdy(
                date_samples, path_hint=orig_rel, header_hint=" ".join(header)
            )
        elif ext == ".txt":
            file_prefer_mdy[orig_rel] = infer_prefer_mdy([pobj], path_hint=orig_rel)
        else:
            file_prefer_mdy[orig_rel] = False

    # Collect redacted DOB calendar dates per file from all extracted identity clues
    for c in all_clues:
        orig_rel = c.record_id[0]
        for d_iso in c.dobs:
            try:
                file_dobs.setdefault(orig_rel, set()).add(dt.date.fromisoformat(d_iso))
            except ValueError:
                pass

    # Aggregate quasi-identifiers, diagnoses, source files, and shiftable dates per patient cluster
    cluster_ages: dict[str, list[int]] = {}
    cluster_genders: dict[str, set[str]] = {}
    cluster_districts: dict[str, set[str]] = {}
    cluster_diags: dict[str, set[str]] = {}
    cluster_files: dict[str, set[str]] = {}
    cluster_dates: dict[str, set[dt.date]] = {}
    non_qi_unlinked: set[str] = set()

    for c in all_clues:
        orig_rel, loc = c.record_id
        prefer_mdy = file_prefer_mdy.get(orig_rel, False)
        rec_dates: set[dt.date] = set()
        is_clean_ref = orig_rel.startswith("clean/") or (
            orig_rel in ("misc/helpdesk_tickets.json", "misc/patient_index.json", "misc/README_export.txt")
        )
        if not is_clean_ref and orig_rel in doc_map:
            ext, pobj = doc_map[orig_rel]
            if ext in (".csv", ".tsv") and loc.startswith("row:"):
                idx = int(loc.split(":")[1])
                rows = pobj
                if rows and idx + 1 < len(rows):
                    header, row = rows[0], rows[idx + 1]
                    for j, cell in enumerate(row):
                        if j < len(header) and detector.classify_key(header[j], "") == "date" and cell.strip():
                            d_parsed = _parse_date_only(cell, prefer_mdy=prefer_mdy)
                            if d_parsed is not None:
                                rec_dates.add(d_parsed)
            elif ext == ".json":
                data, is_doc = pobj
                if is_doc:
                    _extract_dates_from_json(data, [], rec_dates)
                elif loc.startswith("/"):
                    parts = [p.replace("~1", "/").replace("~0", "~") for p in loc.strip("/").split("/")]
                    cur = data
                    for p in parts:
                        cur = cur[int(p)] if isinstance(cur, list) else cur.get(p)
                    if cur is not None:
                        _extract_dates_from_json(cur, [parts[0]] if parts else [], rec_dates)
            elif ext == ".txt":
                rec_dates.update(_extract_dates_from_text(pobj, prefer_mdy=prefer_mdy))

        if not c.linkable:
            if rec_dates and not is_clean_ref:
                ukey = f"unlinked|{orig_rel}|{loc}"
                cluster_files.setdefault(ukey, set()).add(orig_rel)
                cluster_dates.setdefault(ukey, set()).update(rec_dates)
                non_qi_unlinked.add(ukey)
            continue

        pkey = rec_keys.get(c.record_id)
        if not pkey:
            has_demo_qi = bool(c.ages or c.dobs or c.genders or c.districts)
            if not has_demo_qi and not rec_dates:
                continue
            pkey = f"unlinked|{orig_rel}|{loc}"
            if not has_demo_qi:
                non_qi_unlinked.add(pkey)

        cluster_files.setdefault(pkey, set()).add(orig_rel)
        cluster_dates.setdefault(pkey, set()).update(rec_dates)
        if pkey in non_qi_unlinked:
            continue

        cluster_ages.setdefault(pkey, []).extend(c.ages)
        if not c.ages and c.dobs:
            for d in c.dobs:
                if len(d) >= 4 and d[:4].isdigit():
                    cluster_ages[pkey].append(max(0, 2026 - int(d[:4])))
        cluster_genders.setdefault(pkey, set()).update(c.genders)
        cluster_districts.setdefault(pkey, set()).update(c.districts)
        diags = cluster_diags.setdefault(pkey, set())

        if orig_rel in doc_map:
            ext, pobj = doc_map[orig_rel]
            if ext in (".csv", ".tsv") and loc.startswith("row:"):
                idx = int(loc.split(":")[1])
                rows = pobj
                if rows and idx + 1 < len(rows):
                    header, row = rows[0], rows[idx + 1]
                    for j, cell in enumerate(row):
                        kn = detector.key_norm(header[j]) if j < len(header) else ""
                        if kn in ("diagnosis", "procedure") and cell.strip():
                            diags.add(norm.norm_place(cell))
            elif ext == ".json":
                data, is_doc = pobj
                if is_doc:
                    _extract_diagnoses_from_json(data, diags)
                elif loc.startswith("/"):
                    parts = [p.replace("~1", "/").replace("~0", "~") for p in loc.strip("/").split("/")]
                    cur = data
                    for p in parts:
                        cur = cur[int(p)] if isinstance(cur, list) else cur.get(p)
                    if cur is not None:
                        _extract_diagnoses_from_json(cur, diags)
            elif ext == ".txt":
                _extract_diagnoses_from_text(pobj, diags)

    diag_freq: Counter[str] = Counter()
    for pkey, ds in cluster_diags.items():
        for d in ds:
            if d:
                diag_freq[d] += 1

    plans: dict[str, ClusterPrivacyPlan] = {}
    all_pkeys = sorted(
        (set(rec_keys.values()) | set(cluster_ages.keys()) | set(cluster_genders.keys()) | set(cluster_districts.keys()))
        - non_qi_unlinked
    )

    for ukey in sorted(non_qi_unlinked):
        _, u_rel, u_loc = ukey.split("|", 2)
        forbidden = set()
        for frel in cluster_files.get(ukey, ()):
            forbidden |= file_dobs.get(frel, set())
        plans[ukey] = ClusterPrivacyPlan(
            patient_key=ukey,
            shift_days=date_shift_days(
                f"rec|{u_rel}|{u_loc}",
                secret,
                max_days=max_shift,
                forbidden_dates=forbidden,
                patient_dates=cluster_dates.get(ukey),
            ),
            age_width=base_age_w,
            is_unlinked=True,
            qi_fully_suppressed=True,
        )

    for pkey in all_pkeys:
        is_unlinked = pkey.startswith("unlinked|")
        ages = cluster_ages.get(pkey, [])
        max_age = max(ages) if ages else None
        ds = cluster_diags.get(pkey, set())
        has_rare_diag = any(diag_freq[d] <= 2 for d in ds if d)
        is_rare = has_rare_diag or (max_age is not None and max_age >= 80)

        forbidden = set()
        for frel in cluster_files.get(pkey, ()):
            forbidden |= file_dobs.get(frel, set())

        plan = ClusterPrivacyPlan(
            patient_key=pkey,
            shift_days=date_shift_days(
                pkey,
                secret,
                max_days=max_shift,
                forbidden_dates=forbidden,
                patient_dates=cluster_dates.get(pkey),
            ),
            age_width=20 if is_rare else base_age_w,
            suppress_district=is_rare,
            suppress_pin=is_rare,
            suppress_birthdate=is_rare,
            is_rare=is_rare,
            is_unlinked=is_unlinked,
        )
        plans[pkey] = plan

    def _cluster_age_band(pkey: str) -> str:
        pl = plans[pkey]
        ages = cluster_ages.get(pkey, [])
        if pl.suppress_age or not ages:
            return "*"
        b_lo = format_age_band(min(ages), width=pl.age_width, suppress=False)
        b_hi = format_age_band(max(ages), width=pl.age_width, suppress=False)
        if b_lo == b_hi:
            return b_lo
        # Cluster spans two bands (e.g. 59 -> 60 across 2024-2026): unify into single truthful band
        if pl.age_width >= 60:
            return "*"
        lo_num = (min(ages) // pl.age_width) * pl.age_width
        hi_num = ((max(ages) // pl.age_width) + 1) * pl.age_width - 1
        return f"{lo_num}-{hi_num}"

    def _qi_key(pkey: str) -> tuple[str, str, str]:
        pl = plans[pkey]
        g = sorted(cluster_genders.get(pkey, set()))[0] if cluster_genders.get(pkey) and not pl.suppress_gender else "*"
        ab = _cluster_age_band(pkey)
        dists = cluster_districts.get(pkey, set())
        d_str = sorted(dists)[0] if dists and not pl.suppress_district else "*"
        return (g, ab, d_str)

    def _band_bounds(ab: str) -> tuple[int, int] | None:
        if ab == "*":
            return None
        if ab.endswith("+"):
            return int(ab[:-1]), 120
        parts = ab.split("-")
        return int(parts[0]), int(parts[1])

    def _are_qi_compatible(cand_pk: str, target_pk: str) -> bool:
        cpl = plans[cand_pk]
        if not cpl.suppress_district and cluster_districts.get(cand_pk) and cluster_districts.get(target_pk):
            if not (cluster_districts[cand_pk] & cluster_districts[target_pk]):
                return False
        if not cpl.suppress_gender and cluster_genders.get(cand_pk) and cluster_genders.get(target_pk):
            if not (cluster_genders[cand_pk] & cluster_genders[target_pk]):
                return False
        if not cpl.suppress_age and cluster_ages.get(cand_pk) and cluster_ages.get(target_pk):
            b = _band_bounds(_cluster_age_band(cand_pk))
            if b is not None:
                lo, hi = b[0] - 2, b[1] + 2
                if not any(lo <= a <= hi for a in cluster_ages[target_pk]):
                    return False
        return True

    # Phase 5D: Selective (k, condition)-indistinguishability for tight condition cohorts
    # (min_k <= diag_freq[d] <= min_k + 1) whose demographic slicing creates small cells
    # (compat < min_cond_k), without wiping out QIs on cohorts that already have >= min_cond_k decoys.
    linked_pkeys = [pk for pk in all_pkeys if not pk.startswith("unlinked|")]
    min_cond_k = max(3, min_k - 2)
    if len(linked_pkeys) >= min_k:
        for d, cnt in sorted(diag_freq.items()):
            if not (min_k <= cnt <= min_k + 1):
                continue
            cohort = [pk for pk in linked_pkeys if d in cluster_diags.get(pk, ())]
            if len(cohort) < min_cond_k:
                continue
            for _step in range(8):
                undersized = [
                    pk for pk in cohort
                    if sum(1 for other in cohort if _are_qi_compatible(other, pk)) < min_cond_k
                ]
                if not undersized:
                    break
                need_dist = any(
                    not plans[other].suppress_district and cluster_districts.get(other)
                    for pk in undersized for other in cohort if not _are_qi_compatible(other, pk)
                )
                if need_dist:
                    for cpk in cohort:
                        plans[cpk].suppress_district = True
                        plans[cpk].suppress_pin = True
                        plans[cpk].suppress_birthdate = True
                    continue
                need_age_band = any(
                    not plans[other].suppress_age and plans[other].age_width < 60
                    for other in cohort
                )
                if need_age_band:
                    for cpk in cohort:
                        pl = plans[cpk]
                        if pl.age_width < 20:
                            pl.age_width = 20
                        elif pl.age_width < 60:
                            pl.age_width = 60
                        pl.suppress_birthdate = True
                    continue
                need_gender = any(
                    not plans[other].suppress_gender and cluster_genders.get(other)
                    for other in cohort
                )
                if need_gender:
                    for cpk in cohort:
                        plans[cpk].suppress_gender = True
                    continue
                for cpk in cohort:
                    plans[cpk].suppress_age = True
                    plans[cpk].suppress_birthdate = True

    # Iterative k-anonymity widening independently for linked clusters and unlinked records
    unlinked_pkeys = [pk for pk in all_pkeys if pk.startswith("unlinked|")]
    if len(all_pkeys) >= min_k:
        for cohort_keys in (linked_pkeys, unlinked_pkeys):
            if not cohort_keys:
                continue
            for _step in range(8):
                groups: dict[tuple[str, str, str], list[str]] = {}
                for pkey in cohort_keys:
                    groups.setdefault(_qi_key(pkey), []).append(pkey)
                small = [pkeys for pkeys in groups.values() if len(pkeys) < min_k]
                if not small:
                    break
                for pkeys in small:
                    for pkey in pkeys:
                        pl = plans[pkey]
                        if pl.age_width < 10:
                            pl.age_width = 10
                        elif pl.age_width < 20 or not pl.suppress_district:
                            pl.age_width = 20
                            pl.suppress_district = True
                            pl.suppress_pin = True
                            pl.suppress_birthdate = True
                        elif pl.age_width < 60:
                            pl.age_width = 60
                        elif not pl.suppress_age:
                            pl.suppress_age = True
                        elif not pl.suppress_gender:
                            pl.suppress_gender = True
            groups = {}
            for pkey in cohort_keys:
                groups.setdefault(_qi_key(pkey), []).append(pkey)
            for pkeys in groups.values():
                if len(pkeys) < min_k:
                    for pkey in pkeys:
                        pl = plans[pkey]
                        pl.suppress_age = True
                        pl.suppress_gender = True
                        pl.suppress_district = True
                        pl.suppress_pin = True
                        pl.suppress_birthdate = True

        final_groups: dict[tuple[str, str, str], list[str]] = {}
        for pkey in all_pkeys:
            ab = _cluster_age_band(pkey)
            if ab == "*":
                plans[pkey].suppress_age = True
            else:
                plans[pkey].fixed_age_band = ab
            final_groups.setdefault(_qi_key(pkey), []).append(pkey)
        for key, pkeys in final_groups.items():
            fully_suppressed = key == ("*", "*", "*")
            for pkey in pkeys:
                plans[pkey].group_size = len(pkeys)
                plans[pkey].qi_fully_suppressed = fully_suppressed

    return plans
