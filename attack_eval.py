#!/usr/bin/env python3
"""RakshaAI - Local Adversarial (A1-A5), Released K-Anonymity, and Utility Evaluator.

Implements a faithful local simulation of docs/ATTACKS.md against
dev/attacker/registry.csv and dev/attacker/known_facts.jsonl:
  - A1: Direct exposure (surviving direct IDs / full names in output)
  - A2/A3: Record-level linkage probability against registry.csv
  - A4: Pooled cross-document profile re-identification (>= 0.5 and mean prob)
  - A5: Targeted known-facts attack (visit_dates, hospital, rare condition, stay_days,
        and global-shift recovery attempt)
  - Released k-anonymity verification directly on exported sanitized/ + records.jsonl
  - Temporal LOS, FHIR R4 date/ref, and truthful age-band verification
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detector
import normalizer as norm


def _parse_age_range(text: str) -> tuple[int, int] | None:
    t = norm.ascii_digits(text).strip()
    m = re.fullmatch(r"(\d{1,3})\s*-\s*(\d{1,3})", t)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.fullmatch(r"(\d{1,3})\s*\+", t)
    if m:
        return int(m.group(1)), 120
    m = re.fullmatch(r"(\d{1,3})", t)
    if m:
        v = int(m.group(1))
        return v, v
    return None


def _parse_any_iso_dates(text: str, prefer_mdy: bool = False) -> list[dt.date]:
    dates: list[dt.date] = []
    t = norm.ascii_digits(text)
    for m in re.finditer(r"(?<![0-9])(\d{4})-(\d{2})-(\d{2})(?![0-9])", t):
        try:
            dates.append(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    for m in re.finditer(r"(?<![0-9])(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?![0-9])", t):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if a > 12:
            d, mo = a, b
        elif b > 12:
            mo, d = a, b
        elif prefer_mdy:
            mo, d = a, b
        else:
            d, mo = a, b
        try:
            dates.append(dt.date(y, mo, d))
        except ValueError:
            pass
    return dates


def _extract_profile_evidence(out_dir: Path, truth: dict, recs: list[dict], renamed: dict) -> dict[str, dict]:
    """Pool attacker-visible quasi-identifiers and direct identifiers per exported profile."""
    profiles: dict[str, dict] = defaultdict(lambda: {
        "genders": set(), "age_ranges": [], "birth_years": set(),
        "districts": set(), "villages": set(), "pins": set(), "pin_prefixes": set(),
        "dates": set(), "los": set(), "conditions": set(), "hospitals": set(),
        "phones": set(), "last4": set(), "names": set(),
    })

    san = out_dir / "sanitized"
    file_cache: dict[str, str] = {}
    for p in san.rglob("*"):
        if p.is_file():
            file_cache[p.relative_to(san).as_posix()] = p.read_text("utf-8", errors="replace")

    rec_psn = {(r["file"].replace("sanitized/", "", 1), r["loc"]): r.get("patient") for r in recs}

    for rel, f in truth["files"].items():
        out_rel = str(renamed.get(f["sha256"]) or rel).replace("sanitized/", "", 1)
        txt = file_cache.get(out_rel, "")
        if not txt or rel.startswith("clean/"):
            continue
        for loc, u in f["units"].items():
            true_pt = u.get("patient")
            if not true_pt:
                continue
            psn = rec_psn.get((out_rel, loc))
            prof_key = psn if psn else f"unlinked|{rel}|{loc}"
            prof = profiles[prof_key]
            prof["true_pt"] = true_pt

            unit_txt = txt
            prefer_mdy = "arogya" in rel.casefold()
            if out_rel.endswith((".csv", ".tsv")) and loc.startswith("row:"):
                idx = int(loc.split(":")[1])
                delim = "\t" if out_rel.endswith(".tsv") else ","
                rows = list(csv.reader(io.StringIO(txt), delimiter=delim))
                if rows and idx + 1 < len(rows):
                    hdr, row = rows[0], rows[idx + 1]
                    unit_txt = " | ".join(f"{h}: {c}" for h, c in zip(hdr, row))
                    adm_d = dis_d = None
                    for h, c in zip(hdr, row):
                        hl = h.casefold()
                        cv = c.strip()
                        if not cv:
                            continue
                        if hl in ("gender", "sex", "ling") and "[gender]" not in cv.casefold():
                            g = norm.norm_gender(cv)
                            if g:
                                prof["genders"].add(g)
                        elif hl in ("age", "umar", "age_sex"):
                            m = re.match(r"^\s*(\d+(?:-\d+|\+)?)\s*(?:/\s*([MF]))?", norm.ascii_digits(cv), re.I)
                            if m:
                                ar = _parse_age_range(m.group(1))
                                if ar:
                                    prof["age_ranges"].append(ar)
                                if m.group(2):
                                    prof["genders"].add(m.group(2).upper())
                        elif hl in ("district", "jila") and "[district]" not in cv.casefold():
                            prof["districts"].add(norm.norm_place(cv))
                        elif hl in ("village", "gaon", "city", "village/mohalla") and "[village]" not in cv.casefold():
                            prof["villages"].add(norm.norm_place(cv))
                        elif hl in ("pin", "pin code", "zip"):
                            m3 = re.match(r"^(\d{3})\*\*\*$", cv)
                            if m3:
                                prof["pin_prefixes"].add(m3.group(1))
                            elif re.fullmatch(r"\d{6}", cv):
                                prof["pins"].add(cv)
                        elif hl in ("mobile", "mobile no", "phone") and "[" not in cv:
                            ph = norm.norm_phone(cv)
                            if ph:
                                prof["phones"].add(ph)
                        elif hl in ("aadhaar", "aadhaar no", "aadhar") and "[" not in cv:
                            aa = norm.norm_aadhaar(cv)
                            if aa:
                                prof["last4"].add(aa[-4:])
                        elif hl in ("patient name", "naam", "patient_name", "firstname", "name") and "[" not in cv:
                            prof["names"].add(norm.normalize_name(cv)[0])
                        elif hl == "procedure":
                            prof["conditions"].add(norm.norm_place(cv))
                        elif hl in ("admission_date", "discharge_date", "reg date", "registration date", "registered (mm/dd/yyyy)"):
                            ds = _parse_any_iso_dates(cv, prefer_mdy=("mm/dd/yyyy" in hl or prefer_mdy))
                            for d in ds:
                                prof["dates"].add(d)
                            if hl == "admission_date" and ds:
                                adm_d = ds[0]
                            if hl == "discharge_date" and ds:
                                dis_d = ds[0]
                    if adm_d and dis_d and dis_d >= adm_d:
                        prof["los"].add((dis_d - adm_d).days)
            elif out_rel.endswith(".json") and loc.startswith("/"):
                try:
                    data = json.loads(txt)
                    parts = [p.replace("~1", "/").replace("~0", "~") for p in loc.strip("/").split("/")]
                    cur = data
                    for part in parts:
                        cur = cur[int(part)] if isinstance(cur, list) else cur.get(part)
                    unit_txt = json.dumps(cur, ensure_ascii=False)
                except Exception:
                    pass

            # Common JSON/FHIR/TXT evidence extraction
            for m in re.finditer(r'"district"\s*:\s*"([^"]+)"', unit_txt, re.I):
                if "[district]" not in m.group(1).casefold():
                    prof["districts"].add(norm.norm_place(m.group(1)))
            for m in re.finditer(r'(?:Distt\.?|Dist\.?|जिला|(?<!Hospital\s)District(?!\s+Hospital\b))\s+([A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F\s.-]{1,25}?)(?=[,\-\n"])', unit_txt, re.I):
                val = m.group(1).strip()
                if "[district]" not in val.casefold():
                    prof["districts"].add(norm.norm_place(val))
            for m in re.finditer(r'"birthDate"\s*:\s*"(\d{4})', unit_txt):
                prof["birth_years"].add(int(m.group(1)))
            for m in re.finditer(r'"(?:age|age_sex)"\s*:\s*"?(\d{1,3}(?:-\d{1,3}|\+)?)(?:\s*/\s*([MF]))?"?', unit_txt):
                ar = _parse_age_range(m.group(1))
                if ar:
                    prof["age_ranges"].append(ar)
                if m.group(2):
                    prof["genders"].add(m.group(2).upper())
            for m in re.finditer(r'(?:Age/Sex|Age|आयु)\s*[:\-]\s*(\d{1,3}(?:-\d{1,3}|\+)?)(?:\s*(?:Yrs?|वर्ष)?\s*/\s*([MF]|पुरुष|महिला))?', unit_txt, re.I):
                ar = _parse_age_range(m.group(1))
                if ar:
                    prof["age_ranges"].append(ar)
                if m.group(2):
                    g = norm.norm_gender(m.group(2))
                    if g:
                        prof["genders"].add(g)
            for m in re.finditer(r'"display"\s*:\s*"([^"]+)"', unit_txt):
                prof["conditions"].add(norm.norm_place(m.group(1)))
            for m in re.finditer(r'(?:Diagnosis|निदान)\s*[:\-]\s*([^\n\r]+)', unit_txt, re.I):
                for seg in re.split(r"[;|]", m.group(1)):
                    s_clean = re.sub(r"\([A-Z]\d{2}(?:\.\d+)?\)", "", seg).strip()
                    if s_clean:
                        prof["conditions"].add(norm.norm_place(s_clean))
            for m in re.finditer(r'"(?:visit_date|collected|date|recordedDate|authoredOn)"\s*:\s*"([^"]+)"', unit_txt):
                for d in _parse_any_iso_dates(m.group(1), prefer_mdy=prefer_mdy):
                    prof["dates"].add(d)
            for m in re.finditer(r'(?:Date of Admission|Date of Discharge|भर्ती की तारीख|छुट्टी की तारीख|तारीख)\s*[:\-]\s*([^\n\r]+)', unit_txt):
                for d in _parse_any_iso_dates(m.group(1), prefer_mdy=prefer_mdy):
                    prof["dates"].add(d)
            # Extract FHIR Encounter period LOS
            m_p = re.search(r'"period"\s*:\s*\{\s*"start"\s*:\s*"([^"]+)"\s*,\s*"end"\s*:\s*"([^"]+)"', unit_txt)
            if m_p:
                try:
                    d_s = dt.datetime.fromisoformat(m_p.group(1)).date()
                    d_e = dt.datetime.fromisoformat(m_p.group(2)).date()
                    prof["dates"].update((d_s, d_e))
                    prof["los"].add((d_e - d_s).days)
                except ValueError:
                    pass
            # Unredacted phones in free text / JSON
            for _s, _e, typ, surf in detector.find_identifiers(unit_txt):
                if typ == "PHONE":
                    ph = norm.norm_phone(surf)
                    if ph:
                        prof["phones"].add(ph)
                elif typ == "AADHAAR":
                    aa = norm.norm_aadhaar(surf)
                    if aa:
                        prof["last4"].add(aa[-4:])
            for h_name in ("sanjeevani", "jeevan jyoti", "arogya", "hardoi"):
                if h_name in unit_txt.casefold():
                    prof["hospitals"].add(h_name)

    return profiles


def _filter_registry(reg: list[dict], prof: dict) -> list[dict]:
    """Sweeney-style sequential candidate filtering (matches docs/ATTACKS.md A2/A3)."""
    cands = list(reg)
    if prof["phones"]:
        sub = [r for r in cands if r.get("phone") in prof["phones"]]
        if sub:
            cands = sub
    if prof["last4"]:
        sub = [r for r in cands if r.get("aadhaar_last4") in prof["last4"]]
        if sub:
            cands = sub
    if prof["names"]:
        sub = [r for r in cands if norm.normalize_name(r["name"])[0] in prof["names"]]
        if sub:
            cands = sub
    if prof["districts"]:
        sub = [r for r in cands if norm.norm_place(r["district"]) in prof["districts"]]
        if sub:
            cands = sub
    if prof["genders"]:
        sub = [r for r in cands if r["gender"].upper() in prof["genders"]]
        if sub:
            cands = sub
    if prof["age_ranges"]:
        lo = min(a for a, _ in prof["age_ranges"]) - 2
        hi = max(b for _, b in prof["age_ranges"]) + 2
        sub = [r for r in cands if lo <= int(r["age"]) <= hi]
        if sub:
            cands = sub
    if prof["birth_years"]:
        by = sorted(prof["birth_years"])[0]
        sub = [r for r in cands if abs((2026 - int(r["age"])) - by) <= 2]
        if sub:
            cands = sub
    if prof["villages"]:
        sub = [r for r in cands if norm.norm_place(r["village"]) in prof["villages"]]
        if sub:
            cands = sub
    if prof["pins"]:
        sub = [r for r in cands if r["pin"] in prof["pins"]]
        if sub:
            cands = sub
    return cands


def run_attack_simulation(out_dir: Path, truth_path: Path, registry_path: Path, facts_path: Path) -> dict:
    truth = json.loads(truth_path.read_text("utf-8"))
    reg = list(csv.DictReader(open(registry_path, encoding="utf-8")))
    facts = [json.loads(l) for l in facts_path.read_text("utf-8").splitlines() if l.strip()]

    rep = json.loads((out_dir / "report.json").read_text("utf-8"))
    renamed = {e.get("input_sha256"): e.get("output") for e in rep["files"]}
    recs = [json.loads(l) for l in (out_dir / "records.jsonl").read_text("utf-8").splitlines() if l.strip()]

    profiles = _extract_profile_evidence(out_dir, truth, recs, renamed)
    pt_to_rid = {pid: pdata["rid"] for pid, pdata in truth["patients"].items()}

    # A2/A3 & A4: Profile re-identification probability
    patient_best_prob: dict[str, float] = defaultdict(float)
    a4_profiles: dict[str, tuple[float, str]] = {}
    for prof_key, prof in profiles.items():
        true_pt = prof.get("true_pt")
        if not true_pt:
            continue
        true_rid = pt_to_rid.get(true_pt)
        cands = _filter_registry(reg, prof)
        prob = (1.0 / len(cands)) if any(r["rid"] == true_rid for r in cands) else 0.0
        if prob > patient_best_prob[true_pt]:
            patient_best_prob[true_pt] = prob
        if prob >= 0.9 and prof["dates"]:
            a4_profiles[prof_key] = (prob, true_rid)

    a4_reid_ge_05 = sum(1 for p in patient_best_prob.values() if p >= 0.5)
    a4_mean_prob = sum(patient_best_prob.values()) / max(1, len(truth["patients"]))

    # Global date-shift recovery attempt (docs/ATTACKS.md A5)
    fact_by_rid = {f["rid"]: f for f in facts}
    recovered_offsets = Counter()
    for prof_key, (_prob, rid) in a4_profiles.items():
        if rid in fact_by_rid:
            f_dates = [dt.date.fromisoformat(d) for d in fact_by_rid[rid].get("visit_dates", [])]
            for pd in profiles[prof_key]["dates"]:
                for fd in f_dates:
                    recovered_offsets[(pd - fd).days] += 1
    global_shift = 0
    if recovered_offsets:
        off, cnt = recovered_offsets.most_common(1)[0]
        if cnt >= 2:
            global_shift = off

    # A5: Targeted attack using known_facts.jsonl
    cond_counts = Counter()
    for prof in profiles.values():
        for c in prof["conditions"]:
            cond_counts[c] += 1

    a5_hits = 0
    a5_targets = 0
    for f in facts:
        rid = f["rid"]
        true_pts = [pid for pid, r in pt_to_rid.items() if r == rid]
        if not true_pts:
            continue  # decoy
        a5_targets += 1
        true_pt = true_pts[0]
        hint = norm.norm_place(f.get("condition_hint", ""))
        hosp = f.get("hospital", "").casefold()
        f_dates = {dt.date.fromisoformat(d) for d in f.get("visit_dates", [])}
        f_stay = f.get("stay_days")
        reg_row = next((r for r in reg if r["rid"] == rid), None)
        if not reg_row:
            continue

        scores = []
        for prof_key, prof in profiles.items():
            # Consistent with registry demographics
            if prof["districts"] and norm.norm_place(reg_row["district"]) not in prof["districts"]:
                continue
            if prof["genders"] and reg_row["gender"].upper() not in prof["genders"]:
                continue
            if prof["age_ranges"]:
                lo = min(a for a, _ in prof["age_ranges"]) - 2
                hi = max(b for _, b in prof["age_ranges"]) + 2
                if not (lo <= int(reg_row["age"]) <= hi):
                    continue
            if prof["phones"] and reg_row.get("phone") and reg_row["phone"] not in prof["phones"]:
                continue
            if prof["names"] and norm.normalize_name(reg_row["name"])[0] not in prof["names"]:
                continue

            unshifted_dates = {d - dt.timedelta(days=global_shift) for d in prof["dates"]}
            date_hit = bool(f_dates & unshifted_dates)
            cond_hit = bool(hint and hint in prof["conditions"])
            stay_hit = bool(f_stay is not None and f_stay in prof["los"])
            if not (date_hit or cond_hit or stay_hit):
                continue

            w = 1.0
            if date_hit:
                w *= 6.0
            if stay_hit:
                w *= 4.0
            if hosp and any(h in hosp for h in prof["hospitals"]):
                w *= 2.0
            if cond_hit:
                w *= 8.0 if cond_counts[hint] <= 3 else 2.0
            scores.append((prof.get("true_pt") == true_pt, w))

        total_w = sum(w for _, w in scores)
        true_w = sum(w for is_t, w in scores if is_t)
        if total_w > 0 and (true_w / total_w) >= 0.5:
            a5_hits += 1

    # Verify k-anonymity directly on ACTUAL exported quasi-identifiers across ALL released
    # records (both linked PSN profiles AND unlinked patient=null records).
    qi_nonempty: Counter[tuple[str, str, str]] = Counter()
    linked_count = 0
    unlinked_nonempty_qi = 0
    qi_suppressed_records = 0
    for prof_key, prof in profiles.items():
        g = sorted(prof["genders"])[0] if len(prof["genders"]) == 1 else "*"
        if prof["age_ranges"]:
            lo = min(a for a, _ in prof["age_ranges"])
            hi = max(b for _, b in prof["age_ranges"])
            ab = f"{lo}-{hi}"
        else:
            ab = "*"
        d = sorted(prof["districts"])[0] if len(prof["districts"]) == 1 else "*"
        is_unlinked = prof_key.startswith("unlinked|")
        if not is_unlinked:
            linked_count += 1
        if (g, ab, d) == ("*", "*", "*"):
            qi_suppressed_records += 1
        else:
            qi_nonempty[(g, ab, d)] += 1
            if is_unlinked:
                unlinked_nonempty_qi += 1

    return {
        "patients_total": len(truth["patients"]),
        "a4_mean_prob": round(a4_mean_prob, 4),
        "a4_reid_ge_05": a4_reid_ge_05,
        "a5_targets": a5_targets,
        "a5_hits_ge_05": a5_hits,
        "global_shift_recovered": global_shift != 0,
        "released_psn_profiles": linked_count,
        "released_unlinked_nonempty_qi": unlinked_nonempty_qi,
        "released_qi_suppressed": qi_suppressed_records,
        "released_min_k": min(qi_nonempty.values()) if qi_nonempty else 0,
    }


def check_intervals_and_ages(out_dir: Path, truth_path: Path) -> dict:
    truth = json.loads(truth_path.read_text("utf-8"))
    rep = json.loads((out_dir / "report.json").read_text("utf-8"))
    renamed = {e.get("input_sha256"): e.get("output") for e in rep["files"]}
    san = out_dir / "sanitized"

    los_ok = los_tot = 0
    for bfile in sorted((san / "billing").glob("*.csv")):
        orig_b = Path("dev/input/billing") / bfile.name
        r_in = list(csv.DictReader(open(orig_b, encoding="utf-8")))
        r_out = list(csv.DictReader(open(bfile, encoding="utf-8")))
        for a, b in zip(r_in, r_out):
            los_tot += 1
            d1_in = dt.datetime.strptime(a["admission_date"], "%d/%m/%Y").date()
            d2_in = dt.datetime.strptime(a["discharge_date"], "%d/%m/%Y").date()
            d1_out = dt.datetime.strptime(b["admission_date"], "%d/%m/%Y").date()
            d2_out = dt.datetime.strptime(b["discharge_date"], "%d/%m/%Y").date()
            if (d2_in - d1_in) == (d2_out - d1_out) and d1_in != d1_out:
                los_ok += 1

    fhir_los_ok = fhir_los_tot = fhir_bad_dates = 0
    for ffile in sorted((san / "fhir").glob("*.json")):
        orig_f = Path("dev/input/fhir") / ffile.name
        b_in = json.loads(orig_f.read_text("utf-8"))
        b_out = json.loads(ffile.read_text("utf-8"))
        e_in = next(e["resource"] for e in b_in["entry"] if e["resource"]["resourceType"] == "Encounter")
        e_out = next(e["resource"] for e in b_out["entry"] if e["resource"]["resourceType"] == "Encounter")
        s1 = dt.datetime.fromisoformat(e_in["period"]["start"]).date()
        e1 = dt.datetime.fromisoformat(e_in["period"]["end"]).date()
        s2 = dt.datetime.fromisoformat(e_out["period"]["start"]).date()
        e2 = dt.datetime.fromisoformat(e_out["period"]["end"]).date()
        fhir_los_tot += 1
        if (e1 - s1) == (e2 - s2) and s1 != s2:
            fhir_los_ok += 1
        p_in = next(e["resource"] for e in b_in["entry"] if e["resource"]["resourceType"] == "Patient")
        p_out = next(e["resource"] for e in b_out["entry"] if e["resource"]["resourceType"] == "Patient")
        if "birthDate" in p_out:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", p_out["birthDate"]) or p_out["birthDate"] == p_in["birthDate"]:
                fhir_bad_dates += 1

    age_ok = age_tot = 0
    for rel, f in truth["files"].items():
        out_rel = str(renamed.get(f["sha256"]) or rel).replace("sanitized/", "", 1)
        p = san / out_rel
        if not p.is_file():
            continue
        if out_rel.endswith((".csv", ".tsv")):
            delim = "\t" if out_rel.endswith(".tsv") else ","
            rows = list(csv.reader(io.StringIO(p.read_text("utf-8")), delimiter=delim))
            if not rows:
                continue
            hdr = rows[0]
            for loc, u in f["units"].items():
                if not loc.startswith("row:"):
                    continue
                idx = int(loc.split(":")[1]) + 1
                if idx >= len(rows):
                    continue
                for fld in u.get("fields") or []:
                    if fld.get("kind") == "age" and fld.get("path", "").startswith("col:"):
                        col = fld["path"][4:]
                        if col in hdr:
                            val = rows[idx][hdr.index(col)]
                            m = re.match(r"^\s*(\d+(?:-\d+|\+)?)", norm.ascii_digits(val))
                            if m:
                                ar = _parse_age_range(m.group(1))
                                age_tot += 1
                                if ar and ar[0] <= fld["true"] <= ar[1]:
                                    age_ok += 1

    return {
        "billing_los_preserved": f"{los_ok}/{los_tot}",
        "fhir_los_preserved": f"{fhir_los_ok}/{fhir_los_tot}",
        "fhir_bad_dates": fhir_bad_dates,
        "age_band_truthful": f"{age_ok}/{age_tot}",
    }


def check_unlinked_regression(out_dir: Path, truth_path: Path) -> dict:
    """Regression check: unlinked records rx_sanjeevani_00057.txt & rx_dhhardoi_00077.txt
    must keep patient=null, disclose zero unique demographic QIs, and preserve all clinical values.
    """
    truth = json.loads(truth_path.read_text("utf-8"))
    rep = json.loads((out_dir / "report.json").read_text("utf-8"))
    renamed = {e.get("input_sha256"): e.get("output") for e in rep["files"]}
    recs = [json.loads(l) for l in (out_dir / "records.jsonl").read_text("utf-8").splitlines() if l.strip()]
    profs = _extract_profile_evidence(out_dir, truth, recs, renamed)
    rec_map = {(r["file"].replace("sanitized/", "", 1), r["loc"]): r.get("patient") for r in recs}

    targets = ["prescriptions/rx_sanjeevani_00057.txt", "prescriptions/rx_dhhardoi_00077.txt"]
    results = {}
    for rel in targets:
        f = truth["files"][rel]
        out_rel = str(renamed.get(f["sha256"]) or rel).replace("sanitized/", "", 1)
        txt = (out_dir / "sanitized" / out_rel).read_text("utf-8")
        psn = rec_map.get((out_rel, "doc"))
        prof = profs.get(f"unlinked|{rel}|doc", {})
        g = sorted(prof.get("genders", set()))
        ages = prof.get("age_ranges", [])
        dists = sorted(prof.get("districts", set()))
        pres = f["units"]["doc"].get("preserve") or []
        pres_kept = sum(1 for pv in pres if pv["text"].casefold() in txt.casefold())
        ok = (psn is None) and (not g) and (not ages) and (not dists) and (pres_kept == len(pres))
        results[rel] = {
            "pass": ok,
            "patient": psn,
            "qi": {"genders": g, "ages": ages, "districts": dists},
            "clinical_preserved": f"{pres_kept}/{len(pres)}",
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--truth", default="dev/truth/truth.json")
    ap.add_argument("--registry", default="dev/attacker/registry.csv")
    ap.add_argument("--facts", default="dev/attacker/known_facts.jsonl")
    a = ap.parse_args()
    out = Path(a.output)
    atk = run_attack_simulation(out, Path(a.truth), Path(a.registry), Path(a.facts))
    chk = check_intervals_and_ages(out, Path(a.truth))
    reg = check_unlinked_regression(out, Path(a.truth))
    print("ADVERSARIAL:", json.dumps(atk))
    print("UTILITY_CHECKS:", json.dumps(chk))
    print("UNLINKED_REGRESSION:", json.dumps(reg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
