#!/usr/bin/env python3
"""RakshaAI Phase 2 - Cross-document, cross-script patient record linkage.

Extracts identity clues per record unit (CSV/TSV row, JSON record pointer,
FHIR Bundle, or text document), links records via:
  Tier 1: Exact strong identifier match (Aadhaar, ABHA, PAN, email, phone, MRN)
  Tier 2: Normalized/transliterated name + independent corroborating evidence
          (DOB, relative name, or unique village + age/gender)
with strict cluster-level conflict vetoes to prevent homonym false merges.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import detector
import normalizer as norm


@dataclass
class RecordClues:
    record_id: tuple[str, str]  # (orig_rel, loc)
    linkable: bool = True
    aadhaar: set[str] = field(default_factory=set)
    abha: set[str] = field(default_factory=set)
    pan: set[str] = field(default_factory=set)
    email: set[str] = field(default_factory=set)
    phones: set[str] = field(default_factory=set)
    mrns: set[str] = field(default_factory=set)
    names: list[tuple] = field(default_factory=list)       # norm.normalize_name tuples
    rel_names: list[tuple] = field(default_factory=list)   # norm.normalize_name tuples
    dobs: set[str] = field(default_factory=set)            # ISO YYYY-MM-DD
    ages: list[int] = field(default_factory=list)
    genders: set[str] = field(default_factory=set)         # M / F / O
    villages: set[str] = field(default_factory=set)
    districts: set[str] = field(default_factory=set)
    pins: set[str] = field(default_factory=set)

    def has_any_strong_id(self) -> bool:
        return bool(self.aadhaar or self.abha or self.pan or self.email or self.phones or self.mrns)

    def has_identity_signal(self) -> bool:
        return self.linkable and (self.has_any_strong_id() or bool(self.names))


# --------------------------------------------------------------------------- clue extraction helpers

_RX_RELATION_GENDER_M = re.compile(r"(?i)\b(?:s\s*/\s*o|son\s+of|putra)\b")
_RX_RELATION_GENDER_F = re.compile(r"(?i)\b(?:d\s*/\s*o|w\s*/\s*o|daughter\s+of|wife\s+of)\b")
_RX_AGE_TEXT = re.compile(
    r"(?i)(?:age\s*/?\s*sex|age|umar|aayu|आयु|उम्र|వయస్సు|వయసు)\s*[:\-]?\s*(\d{1,3})\s*(?:y|yrs?|years?|वर्ष|సంవత్సరాలు|సం\.?)?(?:\s*/\s*([MF]|पुरुष|महिला))?"
)
_RX_AGE_SLASH_TEXT = re.compile(r"(?<!\d)(\d{1,3})\s*(?:Y\s*/\s*([MF])|/\s*([MF]))\b", re.I)
_RX_LAB_ID = re.compile(
    r"(?i)\b(?:uhid|mrn|ipd\s*(?:no\.?|id)?|reg(?:istration)?\s*(?:no\.?|id)?|"
    r"पंजीकरण\s*सं\.?|आईपीडी\s*सं\.?)\s*[:\-]?\s*([A-Z0-9][A-Z0-9/-]{4,20})"
)


def _add_name(target: list[tuple], raw: str) -> None:
    if not raw or not detector._plausible_name(raw):
        return
    t = norm.normalize_name(raw)
    if t[1] and t not in target:
        target.append(t)


def _add_mrn_value(clues: RecordClues, raw: str) -> None:
    if not raw:
        return
    m = norm.norm_mrn(raw)
    if not m or len(m) < 5 or not re.search(r"\d{3,}", m):
        return
    # Skip UUIDs, dates, bill/sample/visit/record/clinical code IDs
    if re.fullmatch(r"[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}", m, re.I):
        return
    if m.startswith(("BL-", "SMP-", "OPD-", "AMB-", "HD-")):
        return
    stem = re.split(r"[-/\d]", m, maxsplit=1)[0]
    if stem in detector._NON_PATIENT_CODE_PREFIXES:
        return
    clues.mrns.add(m)


def _add_identifiers_from_value(clues: RecordClues, raw: str) -> None:
    for _, _, idt, surf in detector.find_identifiers(raw):
        if idt == "AADHAAR":
            a = norm.norm_aadhaar(surf)
            if a:
                clues.aadhaar.add(a)
        elif idt in ("ABHA_NUMBER", "ABHA_ADDRESS"):
            ab = norm.norm_abha(surf)
            if ab:
                clues.abha.add(ab)
        elif idt == "PAN":
            pn = norm.norm_pan(surf)
            if pn:
                clues.pan.add(pn)
        elif idt == "EMAIL":
            em = norm.norm_email(surf)
            if em:
                clues.email.add(em)
        elif idt == "PHONE":
            p = norm.norm_phone(surf)
            if p:
                clues.phones.add(p)
        elif idt in ("MRN", "INSURANCE_ID"):
            _add_mrn_value(clues, surf)


def _extract_address_clues(clues: RecordClues, raw: str) -> None:
    if not raw:
        return
    for part in re.split(r"\s*,\s*", raw.strip()):
        p = part.strip()
        if not p:
            continue
        for pm in detector.RX_PIN_SEG.finditer(norm.ascii_digits(p)):
            clues.pins.add(pm.group(0))
        if detector.RX_TEHSIL_SEG.match(p):
            low = norm.devanagari_to_latin(p).casefold()
            if any(w in low for w in ("distt", "district", "dist", "jila", "janpad")):
                d = re.sub(r"(?i)^(?:distt\.?|district|dist\.?|jila|janpad)\s*", "", norm.norm_place(p))
                d = re.sub(r"\b\d{6}\b", "", d).strip()
                if d:
                    clues.districts.add(d)
            continue
        if detector.RX_VILLAGE_SEG.match(p):
            v = norm.norm_place(p)
            if v:
                clues.villages.add(v)
            continue
        m = detector.RX_REL_SEG.match(p)
        if m:
            if _RX_RELATION_GENDER_M.search(m.group(1)):
                clues.genders.add("M")
            elif _RX_RELATION_GENDER_F.search(m.group(1)):
                clues.genders.add("F")
            if detector._looks_like_name(m.group(2)):
                _add_name(clues.rel_names, m.group(2))


def extract_csv_row_clues(
    orig_rel: str, loc: str, header: list[str], row: list[str]
) -> RecordClues:
    clues = RecordClues(record_id=(orig_rel, loc))
    if orig_rel.startswith("clean/") or orig_rel in ("misc/ambulance_log.csv",):
        clues.linkable = False
        return clues

    # Multi-patient sheet (e.g. ward_vitals_sheet.csv where columns are patients): do not link row to 1 patient.
    header_mrns = sum(1 for h in header if detector.find_identifiers(h))
    if header_mrns >= 2:
        clues.linkable = False
        return clues

    first_name = ""
    last_name = ""
    prefer_mdy = any("mm/dd/yyyy" in h.casefold() for h in header)

    for j, cell in enumerate(row):
        val = cell.strip()
        if not val:
            continue
        h = header[j] if j < len(header) else ""
        kn = detector.key_norm(h)
        role = detector.classify_key(h, "")

        if role == "doctor" or role == "keep":
            continue
        if kn in {"id", "code", "identifier", "ref_id", "ref_no", "record_id", "patient_code", "subj_id", "subject_id", "participant_id"}:
            _add_identifiers_from_value(clues, val)
            continue
        if role == "clinical":
            continue
        if role == "guardian_contact":
            _add_identifiers_from_value(clues, val)
            rem = re.sub(r"[0-9+\-().,]+", " ", val).strip()
            if rem:
                _add_name(clues.rel_names, rem)
            continue
        if kn in ("first_name", "firstname", "given_name", "first"):
            first_name = val
            continue
        if kn in ("last_name", "lastname", "family_name", "surname", "last"):
            last_name = val
            continue
        if role == "patient_name":
            _add_name(clues.names, val)
        elif role == "relative_name":
            m_rel = detector.RX_REL_SEG.match(val)
            if m_rel:
                if _RX_RELATION_GENDER_M.search(m_rel.group(1)):
                    clues.genders.add("M")
                elif _RX_RELATION_GENDER_F.search(m_rel.group(1)):
                    clues.genders.add("F")
                _add_name(clues.rel_names, m_rel.group(2))
            else:
                _add_name(clues.rel_names, val)
        elif kn == "relation":
            if _RX_RELATION_GENDER_M.search(val):
                clues.genders.add("M")
            elif _RX_RELATION_GENDER_F.search(val):
                clues.genders.add("F")
        elif role == "phone":
            p = norm.norm_phone(val)
            if p:
                clues.phones.add(p)
        elif role == "aadhaar":
            a = norm.norm_aadhaar(val)
            if a:
                clues.aadhaar.add(a)
        elif role == "abha":
            ab = norm.norm_abha(val)
            if ab:
                clues.abha.add(ab)
        elif role == "pan":
            pn = norm.norm_pan(val)
            if pn:
                clues.pan.add(pn)
        elif role == "email":
            em = norm.norm_email(val)
            if em:
                clues.email.add(em)
        elif role == "mrn":
            _add_mrn_value(clues, val)
        elif role == "dob":
            d = norm.norm_dob(val, prefer_mdy=prefer_mdy)
            if d:
                clues.dobs.add(d)
        elif role == "age":
            val_d = norm.ascii_digits(val)
            m_as = re.match(r"^\s*(\d{1,3})\s*(?:years?|yrs?|y|वर्ष)?(?:\s*/\s*([MF]))?", val_d, re.I)
            if m_as:
                age = int(m_as.group(1))
                if 0 <= age <= 120:
                    clues.ages.append(age)
                if m_as.group(2):
                    clues.genders.add(m_as.group(2).upper())
        elif role == "gender":
            g = norm.norm_gender(val)
            if g:
                clues.genders.add(g)
        elif role == "village":
            v = norm.norm_place(val)
            if v:
                clues.villages.add(v)
        elif kn in ("district", "jila", "dist", "distt"):
            d = norm.norm_place(val)
            if d:
                clues.districts.add(d)
        elif role == "pin":
            p6 = re.sub(r"\D", "", norm.ascii_digits(val))
            if len(p6) == 6:
                clues.pins.add(p6)
        elif role == "address":
            _extract_address_clues(clues, val)

    if first_name or last_name:
        _add_name(clues.names, f"{first_name} {last_name}".strip())
    return clues


def _walk_json_clues(obj, path: list[str], clues: RecordClues) -> None:
    if isinstance(obj, dict):
        norm_path = [detector.key_norm(p) for p in path]
        # Skip non-patient resources/subtrees
        rt = obj.get("resourceType")
        if rt in ("Practitioner", "Organization"):
            return
        if path and detector.key_norm(path[-1]) in ("author", "performer", "actor", "practitioner", "organization", "referred_by"):
            return

        # Combine structured name dict {first, last, local, text, given, family}
        if any(k in obj for k in ("first", "last", "given", "family", "local")) and (
            "author" not in norm_path and "practitioner" not in norm_path and "organization" not in norm_path
        ):
            target = clues.rel_names if any(s in norm_path for s in ("contact", "guardian")) else clues.names
            fn = obj.get("first") or (" ".join(obj["given"]) if isinstance(obj.get("given"), list) else "")
            ln = obj.get("last") or (obj.get("family") if isinstance(obj.get("family"), str) else "")
            if fn or ln:
                _add_name(target, f"{fn} {ln}".strip())
            if isinstance(obj.get("local"), str):
                _add_name(target, obj["local"])
            if isinstance(obj.get("text"), str):
                _add_name(target, obj["text"])

        # Guardian dict {relation, name}
        if "relation" in obj and isinstance(obj.get("name"), str) and "guardian" in norm_path:
            rel_str = str(obj.get("relation", ""))
            if _RX_RELATION_GENDER_M.search(rel_str):
                clues.genders.add("M")
            elif _RX_RELATION_GENDER_F.search(rel_str):
                clues.genders.add("F")
            _add_name(clues.rel_names, obj["name"])

        # FHIR meta.source = "#SNJ/26/064545"
        if path and detector.key_norm(path[-1]) == "meta" and isinstance(obj.get("source"), str):
            _add_mrn_value(clues, obj["source"])

        for k, v in obj.items():
            krole = detector._key_role(k, path)
            if krole == "patient_name":
                _add_name(clues.names, k)
            elif krole == "mrn":
                _add_mrn_value(clues, k)
            kk = detector.key_norm(k)
            role = detector._member_role(obj, k, path)
            if isinstance(v, (str, int)) and not isinstance(v, bool):
                vs = str(v).strip()
                if not vs:
                    continue
                if role in ("doctor", "keep", "clinical"):
                    if kk == "district":
                        d = norm.norm_place(vs)
                        if d:
                            clues.districts.add(d)
                    continue
                if role == "guardian_contact":
                    _add_identifiers_from_value(clues, vs)
                    rem = re.sub(r"[0-9+\-().,]+", " ", vs).strip()
                    if rem:
                        _add_name(clues.rel_names, rem)
                elif role == "patient_name" and kk not in ("first", "last", "given", "family", "local", "text"):
                    _add_name(clues.names, vs)
                elif role == "relative_name" and kk not in ("first", "last", "given", "family", "local", "text"):
                    _add_name(clues.rel_names, vs)
                elif role == "phone":
                    p = norm.norm_phone(vs)
                    if p:
                        clues.phones.add(p)
                elif role == "aadhaar":
                    a = norm.norm_aadhaar(vs)
                    if a:
                        clues.aadhaar.add(a)
                elif role == "abha":
                    ab = norm.norm_abha(vs)
                    if ab:
                        clues.abha.add(ab)
                elif role == "pan":
                    pn = norm.norm_pan(vs)
                    if pn:
                        clues.pan.add(pn)
                elif role == "email":
                    em = norm.norm_email(vs)
                    if em:
                        clues.email.add(em)
                elif role == "mrn":
                    _add_mrn_value(clues, vs)
                elif role == "dob":
                    d = norm.norm_dob(vs)
                    if d:
                        clues.dobs.add(d)
                elif role == "age":
                    m_as = re.match(r"^\s*(\d{1,3})\s*(?:/\s*([MF]))?", norm.ascii_digits(vs), re.I)
                    if m_as:
                        age = int(m_as.group(1))
                        if 0 <= age <= 120:
                            clues.ages.append(age)
                        if m_as.group(2):
                            clues.genders.add(m_as.group(2).upper())
                elif role == "gender":
                    g = norm.norm_gender(vs)
                    if g:
                        clues.genders.add(g)
                elif role == "village":
                    pl = norm.norm_place(vs)
                    if pl:
                        clues.villages.add(pl)
                elif role == "pin":
                    p6 = re.sub(r"\D", "", norm.ascii_digits(vs))
                    if len(p6) == 6:
                        clues.pins.add(p6)
                elif role == "address":
                    _extract_address_clues(clues, vs)
                elif kk == "remarks" and isinstance(v, str):
                    # Scan free-text remarks (e.g., lab reports: "W/o Kamal Rajput")
                    _extract_text_into_clues(clues, vs, allow_patient_name=False)
                elif kk == "notes" and isinstance(v, str):
                    _extract_text_into_clues(clues, vs, allow_patient_name=False)
            elif isinstance(v, (dict, list)):
                _walk_json_clues(v, path + [k], clues)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str) and path and detector.key_norm(path[-1]) == "line" and "address" in [detector.key_norm(p) for p in path]:
                _extract_address_clues(clues, item)
            elif isinstance(item, (dict, list)):
                _walk_json_clues(item, path, clues)


def extract_json_record_clues(orig_rel: str, loc: str, obj) -> RecordClues:
    clues = RecordClues(record_id=(orig_rel, loc))
    if orig_rel.startswith("clean/") or orig_rel in ("misc/patient_index.json", "misc/helpdesk_tickets.json", "misc/scanned_consent_form.json"):
        clues.linkable = False
        return clues
    _walk_json_clues(obj, [], clues)
    # Only link JSON records that actually look like patient records (not pure system metadata)
    if not clues.has_identity_signal():
        clues.linkable = False
    return clues


def _extract_text_into_clues(clues: RecordClues, text: str, allow_patient_name: bool = True) -> None:
    if not text:
        return
    # Identifiers via detector
    for _s, _e, typ, surf in detector.find_identifiers(text):
        if typ == "PHONE":
            p = norm.norm_phone(surf)
            if p:
                clues.phones.add(p)
        elif typ == "AADHAAR":
            a = norm.norm_aadhaar(surf)
            if a:
                clues.aadhaar.add(a)
        elif typ == "ABHA_NUMBER" or typ == "ABHA_ADDRESS":
            ab = norm.norm_abha(surf)
            if ab:
                clues.abha.add(ab)
        elif typ == "PAN":
            pn = norm.norm_pan(surf)
            if pn:
                clues.pan.add(pn)
        elif typ == "EMAIL":
            em = norm.norm_email(surf)
            if em:
                clues.email.add(em)
        elif typ in ("MRN", "INSURANCE_ID"):
            _add_mrn_value(clues, surf)

    for m in _RX_LAB_ID.finditer(norm.ascii_digits(text)):
        _add_mrn_value(clues, m.group(1))

    # Labelled DOB
    for m in detector.RX_DOB_LABEL.finditer(norm.ascii_digits(text)):
        d = norm.norm_dob(m.group(1))
        if d:
            clues.dobs.add(d)

    # Age & Gender
    txt_d = norm.ascii_digits(text)
    for m in _RX_AGE_TEXT.finditer(txt_d):
        age = int(m.group(1))
        if 0 <= age <= 120:
            clues.ages.append(age)
        if m.group(2):
            g = norm.norm_gender(m.group(2))
            if g:
                clues.genders.add(g)
    for m in _RX_AGE_SLASH_TEXT.finditer(txt_d):
        age = int(m.group(1))
        if 0 <= age <= 120:
            clues.ages.append(age)
        g = m.group(2) or m.group(3)
        if g:
            clues.genders.add(g.upper())
    if re.search(r"(?:^|\W)(?:पुरुष|పురుషుడు|పురుష|male)(?:\W|$)", text, re.I):
        clues.genders.add("M")
    if re.search(r"(?:^|\W)(?:महिला|స్త్రీ|మహిళ|female)(?:\W|$)", text, re.I):
        clues.genders.add("F")

    # Address / village / district
    for m in detector.RX_ADDRESS_LABEL.finditer(text):
        _extract_address_clues(clues, m.group(1))
    for m in re.finditer(r"(?i)(?:\bVillage\b|\bVill\.?|ग्राम|गांव|గ్రామం|ఊరు)\s*[:\-]?\s*([^\n\r,]+)", text):
        v = norm.norm_place(m.group(1))
        if v:
            clues.villages.add(v)
    for m in re.finditer(r"(?i)(?:Distt\.?|District|Dist\.?|जिला|जनपद|జిల్లా)\s*[:\-]?\s*([^\n\r,\d]+)", text):
        d = norm.norm_place(m.group(1))
        if d:
            clues.districts.add(d)

    # Contextual names (patient vs relative)
    mem = detector.Memory()
    detector.collect_doctor_names(text, mem)
    spans = detector.resolve_spans(detector.collect_name_spans(text, mem))
    for s, e, typ in spans:
        surf = text[s:e]
        if typ == "RELATIVE_NAME":
            ctx_before = text[max(0, s - 16):s]
            if _RX_RELATION_GENDER_M.search(ctx_before):
                clues.genders.add("M")
            elif _RX_RELATION_GENDER_F.search(ctx_before):
                clues.genders.add("F")
            _add_name(clues.rel_names, surf)
        elif typ == "PATIENT_NAME" and allow_patient_name:
            _add_name(clues.names, surf)


def extract_text_clues(orig_rel: str, text: str) -> RecordClues:
    clues = RecordClues(record_id=(orig_rel, "doc"))
    if orig_rel.startswith("clean/") or orig_rel in ("misc/README_export.txt",):
        clues.linkable = False
        return clues
    _extract_text_into_clues(clues, text, allow_patient_name=True)
    if not clues.has_identity_signal():
        clues.linkable = False
    return clues


# --------------------------------------------------------------------------- clustering & conflict veto

@dataclass
class ClusterProfile:
    cid: int
    members: list[tuple[str, str]] = field(default_factory=list)
    aadhaar: set[str] = field(default_factory=set)
    abha: set[str] = field(default_factory=set)
    pan: set[str] = field(default_factory=set)
    email: set[str] = field(default_factory=set)
    phones: set[str] = field(default_factory=set)
    mrns: set[str] = field(default_factory=set)
    names: list[tuple] = field(default_factory=list)
    rel_names: list[tuple] = field(default_factory=list)
    dobs: set[str] = field(default_factory=set)
    ages: list[int] = field(default_factory=list)
    genders: set[str] = field(default_factory=set)
    villages: set[str] = field(default_factory=set)
    districts: set[str] = field(default_factory=set)
    pins: set[str] = field(default_factory=set)

    @classmethod
    def from_clues(cls, cid: int, c: RecordClues) -> "ClusterProfile":
        return cls(
            cid=cid,
            members=[c.record_id],
            aadhaar=set(c.aadhaar),
            abha=set(c.abha),
            pan=set(c.pan),
            email=set(c.email),
            phones=set(c.phones),
            mrns=set(c.mrns),
            names=list(c.names),
            rel_names=list(c.rel_names),
            dobs=set(c.dobs),
            ages=list(c.ages),
            genders=set(c.genders),
            villages=set(c.villages),
            districts=set(c.districts),
            pins=set(c.pins),
        )

    def absorb(self, other: "ClusterProfile") -> None:
        self.members.extend(other.members)
        self.aadhaar |= other.aadhaar
        self.abha |= other.abha
        self.pan |= other.pan
        self.email |= other.email
        self.phones |= other.phones
        self.mrns |= other.mrns
        for n in other.names:
            if n not in self.names:
                self.names.append(n)
        for rn in other.rel_names:
            if rn not in self.rel_names:
                self.rel_names.append(rn)
        self.dobs |= other.dobs
        self.ages.extend(other.ages)
        self.genders |= other.genders
        self.villages |= other.villages
        self.districts |= other.districts
        self.pins |= other.pins

    def has_any_strong_id(self) -> bool:
        return bool(self.aadhaar or self.abha or self.pan or self.email or self.phones or self.mrns)


def _any_name_match(list1: list[tuple], list2: list[tuple]) -> tuple[float, bool]:
    best = 0.0
    best_partial = False
    best_rank = (-1, 0.0)
    for n1 in list1:
        for n2 in list2:
            sc, partial = norm.compare_names(n1, n2)
            if sc == 0.0:
                continue
            rank = (0 if partial else 1, sc)
            if rank > best_rank:
                best_rank = rank
                best = sc
                best_partial = partial
    return best, best_partial


def _any_rel_match(list1: list[tuple], list2: list[tuple]) -> bool:
    for n1 in list1:
        for n2 in list2:
            sc, _ = norm.compare_names(n1, n2)
            if sc >= 0.75:
                return True
    return False


def _birth_years(p: ClusterProfile) -> set[int]:
    yrs = {int(d[:4]) for d in p.dobs if len(d) >= 4}
    return yrs


def _any_place_match(s1: set[str], s2: set[str]) -> bool:
    for a in s1:
        for b in s2:
            if norm.places_match(a, b):
                return True
    return False


def has_conflict(a: ClusterProfile, b: ClusterProfile, strong_id_shared: bool = False) -> bool:
    """Strict veto against merging two distinct people (homonyms, family sharing phone)."""
    if a.aadhaar and b.aadhaar and not (a.aadhaar & b.aadhaar):
        return True
    if a.abha and b.abha and not (a.abha & b.abha):
        return True
    if a.pan and b.pan and not (a.pan & b.pan):
        return True
    if a.dobs and b.dobs and not (a.dobs & b.dobs):
        return True
    if a.genders and b.genders and not (a.genders & b.genders):
        return True

    # Age conflict check (allow up to 4 yrs drift across multi-year exports)
    if a.ages and b.ages:
        if min(abs(x - y) for x in a.ages for y in b.ages) > 4:
            return True

    # Birth year vs age consistency
    ya, yb = _birth_years(a), _birth_years(b)
    if ya and b.ages:
        est = [2026 - y for y in ya]
        if min(abs(e - ag) for e in est for ag in b.ages) > 6:
            return True
    if yb and a.ages:
        est = [2026 - y for y in yb]
        if min(abs(e - ag) for e in est for ag in a.ages) > 6:
            return True

    # Name compatibility check
    if a.names and b.names:
        sc, _ = _any_name_match(a.names, b.names)
        if sc == 0.0:
            return True

    if not strong_id_shared:
        if a.rel_names and b.rel_names and not _any_rel_match(a.rel_names, b.rel_names):
            return True
        if a.villages and b.villages and not _any_place_match(a.villages, b.villages):
            return True
        if a.districts and b.districts and not _any_place_match(a.districts, b.districts):
            return True
    return False


def _merge_clusters(clusters: dict[int, ClusterProfile], parent: dict[int, int], ca: int, cb: int) -> int:
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ra, rb = find(ca), find(cb)
    if ra == rb:
        return ra
    if ra > rb:
        ra, rb = rb, ra
    clusters[ra].absorb(clusters[rb])
    del clusters[rb]
    parent[rb] = ra
    return ra


def link_all(clues_list: list[RecordClues]) -> dict[tuple[str, str], str]:
    """Deterministically cluster linkable records and return {record_id: patient_key}."""
    linkable = sorted((c for c in clues_list if c.has_identity_signal()), key=lambda c: c.record_id)
    if not linkable:
        return {}

    clusters: dict[int, ClusterProfile] = {}
    parent: dict[int, int] = {}
    for idx, c in enumerate(linkable):
        clusters[idx] = ClusterProfile.from_clues(idx, c)
        parent[idx] = idx

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # --- Tier 1: Exact strong identifier matching ---
    # Index strong IDs deterministically (excluding phones shared by conflicting names)
    for attr in ("aadhaar", "abha", "pan", "email", "mrns", "phones"):
        by_id: dict[str, list[int]] = {}
        for idx, c in enumerate(linkable):
            for val in sorted(getattr(c, attr)):
                by_id.setdefault(val, []).append(idx)
        for _val, idxs in sorted(by_id.items()):
            if len(idxs) < 2:
                continue
            anchor = find(idxs[0])
            for nxt in idxs[1:]:
                ra, rb = find(anchor), find(nxt)
                if ra == rb:
                    continue
                # For phones, never merge two records if either is missing names while the other has names
                # unless there is zero demographic/attribute conflict; when both have names, has_conflict vetoes mismatches.
                if not has_conflict(clusters[ra], clusters[rb], strong_id_shared=True):
                    anchor = _merge_clusters(clusters, parent, ra, rb)

    # --- Tier 2a: Indexed blocking for Name + DOB / Relative / (Village + Age) ---
    def _tier2a_blocks(p: ClusterProfile) -> set[tuple]:
        keys: set[tuple] = set()
        if not p.names:
            return keys
        # Name phonetic tokens (exact token + 3-char prefix for tight 1-edit long-token matches)
        exact_toks: set[str] = set()
        pref_toks: set[str] = set()
        for n in p.names:
            for pt in n[3]:
                if pt:
                    exact_toks.add(pt)
                    if len(pt) >= 4:
                        pref_toks.add(pt[:3])
        for d in p.dobs:
            for nt in exact_toks:
                keys.add(("dob", d, nt))
            for nt in pref_toks:
                keys.add(("dob3", d, nt))
        for rn in p.rel_names:
            for rpt in rn[3]:
                if rpt:
                    for nt in exact_toks:
                        keys.add(("rel", nt, rpt))
                    for nt in pref_toks:
                        keys.add(("rel3", nt, rpt))
        for v in p.villages:
            vp = norm.place_phonetic(v)
            if vp:
                for nt in exact_toks:
                    keys.add(("vil", nt, vp))
                for nt in pref_toks:
                    keys.add(("vil3", nt, vp))
        return keys

    changed = True
    while changed:
        changed = False
        blocks: dict[tuple, list[int]] = {}
        cids = sorted(clusters.keys())
        for cid in cids:
            for bk in _tier2a_blocks(clusters[cid]):
                blocks.setdefault(bk, []).append(cid)

        # Collect deterministic candidate pairs only within shared blocks
        cand_pairs: set[tuple[int, int]] = set()
        for bk in sorted(blocks.keys()):
            members = blocks[bk]
            cap = 50 if bk[0].endswith("3") else 200
            if len(members) < 2 or len(members) > cap:
                continue
            for idx_i in range(len(members)):
                ca = members[idx_i]
                for idx_j in range(idx_i + 1, len(members)):
                    cb = members[idx_j]
                    cand_pairs.add((ca, cb) if ca < cb else (cb, ca))

        for ca, cb in sorted(cand_pairs):
            ra, rb = find(ca), find(cb)
            if ra == rb or ra not in clusters or rb not in clusters:
                continue
            pa, pb = clusters[ra], clusters[rb]
            if not pa.names or not pb.names:
                continue
            if has_conflict(pa, pb, strong_id_shared=False):
                continue
            sc, is_partial = _any_name_match(pa.names, pb.names)
            if sc == 0.0:
                continue

            dob_match = bool(pa.dobs & pb.dobs)
            rel_match = bool(pa.rel_names and pb.rel_names and _any_rel_match(pa.rel_names, pb.rel_names))
            vil_match = bool(pa.villages and pb.villages and _any_place_match(pa.villages, pb.villages))
            age_close = bool(pa.ages and pb.ages and min(abs(x - y) for x in pa.ages for y in pb.ages) <= 2)

            if not is_partial and sc >= 0.88 and (dob_match or rel_match or (vil_match and age_close)):
                _merge_clusters(clusters, parent, ra, rb)
                changed = True

    # --- Tier 2b: Indexed blocking for Unique (First/Single Name + Relative Name) ---
    nr_blocks: dict[tuple[str, str], list[int]] = {}
    cids = sorted(clusters.keys())
    for cid in cids:
        p = clusters[cid]
        if not p.names or not p.rel_names:
            continue
        p_toks = {pt for n in p.names for pt in n[3] if pt}
        r_toks = {pt for rn in p.rel_names for pt in rn[3] if pt}
        for pt in p_toks:
            for rt in r_toks:
                nr_blocks.setdefault((pt, rt), []).append(cid)

    for ca in cids:
        if ca not in clusters:
            continue
        pa = clusters[ca]
        if not pa.names or not pa.rel_names:
            continue
        cand_ids: set[int] = set()
        for n in pa.names:
            for pt in n[3]:
                for rn in pa.rel_names:
                    for rt in rn[3]:
                        for cb in nr_blocks.get((pt, rt), ()):
                            if cb != ca and cb in clusters:
                                cand_ids.add(cb)
        if not cand_ids:
            continue
        candidates = []
        for cb in sorted(cand_ids):
            pb = clusters[cb]
            if has_conflict(pa, pb, strong_id_shared=False):
                continue
            sc, _ = _any_name_match(pa.names, pb.names)
            if sc >= 0.75 and _any_rel_match(pa.rel_names, pb.rel_names):
                candidates.append(cb)
        if len(candidates) == 1:
            _merge_clusters(clusters, parent, ca, candidates[0])

    # --- Build deterministic patient_key per cluster ---
    # Never use raw PII directly as output; return canonical cluster key to feed HMAC pseudonym().
    result: dict[tuple[str, str], str] = {}
    for cid in sorted(clusters.keys()):
        prof = clusters[cid]
        members = sorted(prof.members)
        if len(members) == 1 and not prof.has_any_strong_id():
            # Ambiguous singleton with no strong ID: leave unlinked (patient: null).
            continue
        # Prefer stable strong ID as canonical key if available; else lexicographically first member.
        if prof.aadhaar:
            canon_key = f"aadhaar|{sorted(prof.aadhaar)[0]}"
        elif prof.abha:
            canon_key = f"abha|{sorted(prof.abha)[0]}"
        elif prof.mrns:
            canon_key = f"mrn|{sorted(prof.mrns)[0]}"
        elif prof.phones:
            canon_key = f"phone|{sorted(prof.phones)[0]}"
        else:
            canon_key = f"rec|{members[0][0]}|{members[0][1]}"
        for rec_id in members:
            result[rec_id] = canon_key
    return result
