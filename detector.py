#!/usr/bin/env python3
"""RakshaAI Phase 1 detection engine.

Deterministic, offline, standard-library only.  This module separates detection
from redaction: collectors find PII spans/values, and redactors replace them with
typed placeholders.  Medical content is preserved by using context (labels,
columns, JSON keys, honourifics, relationship markers) rather than global
"looks like a word" rules.
"""
from __future__ import annotations

import base64
import binascii
import html
import re
import unicodedata
from collections import Counter

# --------------------------------------------------------------------------- normalisation

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
DEVANAGARI_RANGE = "\u0900-\u097F"
TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")


def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def ascii_digits(s: str) -> str:
    """Map every Unicode decimal digit to ASCII without changing length."""
    out = []
    for ch in s:
        if ch.isdecimal():
            try:
                out.append(str(unicodedata.decimal(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


def fold(s: str) -> str:
    return nfkc(s).casefold()


def key_norm(k: str) -> str:
    """Normalise a CSV header / JSON key for classification."""
    s = fold(k)
    s = re.sub(r"[^a-z0-9\u0900-\u097F\u0C00-\u0C7F]+", "_", s)
    return s.strip("_")


# --------------------------------------------------------------------------- placeholders

PLACEHOLDER = {
    "PATIENT_NAME": "[PATIENT_NAME]",
    "RELATIVE_NAME": "[RELATIVE_NAME]",
    "PHONE": "[PHONE]",
    "AADHAAR": "[AADHAAR]",
    "AADHAAR_MASKED": "[AADHAAR_MASKED]",
    "ABHA_NUMBER": "[ABHA_NUMBER]",
    "ABHA_ADDRESS": "[ABHA_ADDRESS]",
    "PAN": "[PAN]",
    "EMAIL": "[EMAIL]",
    "MRN": "[MRN]",
    "INSURANCE_ID": "[INSURANCE_ID]",
    "PIN": "[PIN]",
    "VILLAGE": "[VILLAGE]",
    "LOCALITY": "[LOCALITY]",
    "LANDMARK": "[LANDMARK]",
    "HOUSE": "[HOUSE]",
    "ADDRESS": "[ADDRESS]",
    "DOB": "[DOB]",
}

# --------------------------------------------------------------------------- key classification

_PATIENT_KEYS = {
    "patient_name", "patientname", "patient", "name", "full_name", "fullname",
    "first_name", "firstname", "last_name", "lastname", "given_name", "family_name",
    "surname", "naam", "pt_name", "ptname", "name_of_patient", "patients_name",
    "patient_s_name", "beneficiary_name", "member_name", "person_name", "client_name",
    "patient_full_name", "full_name_of_patient", "name_local", "local_name",
    "subject_alias", "patient_alias", "person_alias", "member_alias",
    "alias_name", "known_as", "aka",
    "రోగి_పేరు", "పేరు", "రోగి", "రోగి_పూర్తి_పేరు",
    "first", "last", "given", "family", "text",
}
_RELATIVE_KEYS = {
    "relative_name", "relative", "guardian", "guardian_name", "father_name",
    "mother_name", "husband_name", "wife_name", "spouse_name", "s_o", "d_o", "w_o",
    "c_o", "next_of_kin", "nok", "attendant", "care_of", "careof", "caretaker",
    "pita_pati_ka_naam", "father", "mother", "husband", "wife", "spouse",
    "guardian_relation_name", "relative_guardian_name", "emergency_contact_name",
    "తండ్రి_పేరు", "తల్లి_పేరు", "భర్త_పేరు", "భార్య_పేరు",
    "సంరక్షకుడు", "సంరక్షకుడి_పేరు", "బంధువు_పేరు", "తండ్రి", "తల్లి", "భర్త", "భార్య",
}
_GUARDIAN_CONTACT_KEYS = {
    "guardian_contact", "nok_contact", "attendant_contact", "relative_contact",
}
_DOCTOR_KEYS = {
    "doctor", "doctor_name", "ref_doctor", "referred_by", "referring_doctor",
    "physician", "consultant", "author", "performer", "dr", "dr_name",
    "treating_doctor", "surgeon", "anaesthetist", "anesthetist", "reviewed_by",
    "verified_by", "recorded_by", "డాక్టర్", "వైద్యుడు",
}
_PHONE_KEYS = {
    "phone", "mobile", "mobile_no", "mob", "contact", "contact_no", "telephone",
    "tel", "cell", "callback", "phone_number", "mobile_number", "whatsapp",
    "alternate_phone", "emergency_contact", "contact_number", "ph", "mob_no",
    "mobile_no_", "tele", "landline",
    "ఫోన్", "మొబైల్", "ఫోన్_నంబర్", "మొబైల్_నంబర్", "సంప్రదింపు_నంబర్",
}
_EMAIL_KEYS = {"email", "email_id", "e_mail", "mail", "email_address", "emailid"}
_AADHAAR_KEYS = {
    "aadhaar", "aadhar", "aadhaar_no", "aadhar_no", "aadhaar_number",
    "aadhar_number", "uid", "uidai", "adhar", "aadhar_card", "aadhaar_id",
}
_ABHA_KEYS = {
    "abha", "abha_no", "abha_number", "abha_id", "health_id", "abdm",
    "abha_address", "abha_no_", "healthid",
}
_PAN_KEYS = {"pan", "pan_no", "pan_number", "payer_pan", "patient_pan", "pan_card"}
_MRN_KEYS = {
    "uhid", "mrn", "patient_id", "patientid", "reg_no", "registration_no",
    "registration_number", "ipd_no", "ip_no", "admission_no", "hospital_id",
    "patient_ref", "patient_ref_no", "patient_uid", "hospital_no", "cr_no",
    "reg_number", "registration_id", "visit_no", "ipd", "uhid_no",
}
_INSURANCE_KEYS = {
    "pmjay_id", "policy_no", "policy_number", "insurance_id", "insurance_no",
    "payer_policy", "claim_id", "tpa_id", "policy", "insurance", "pmjay",
    "payer_policy_no", "claim_no",
}
_PIN_KEYS = {
    "pin", "pin_code", "pincode", "pin_num", "pin_no", "pin_number",
    "postal_code", "postal_pin", "area_pin", "zip", "zipcode", "zip_code",
    "పిన్", "పిన్_కోడ్",
}
_VILLAGE_KEYS = {"village", "village_name", "gaon", "gram", "city", "town", "village_mohalla", "గ్రామం", "ఊరు"}
_LOCALITY_KEYS = {"locality", "mohalla", "area", "colony", "basti", "sector", "block"}
_LANDMARK_KEYS = {"landmark", "near", "opposite", "direction"}
_HOUSE_KEYS = {
    "house", "house_no", "h_no", "hno", "makan_no", "building", "flat_no",
    "door_no", "plot_no", "room_no", "d_no", "house_number",
}
_ADDRESS_KEYS = {
    "address", "pata", "addr", "street", "address_line", "residence",
    "permanent_address", "current_address", "line", "address_line_1", "address1",
    "చిరునామా",
}
_DOB_KEYS = {
    "dob", "date_of_birth", "birth_date", "birthdate", "janm_tithi", "janmtithi",
    "born", "d_o_b", "birth_dt", "dob_", "date_of_birth_", "పుట్టిన_తేదీ", "జన్మ_తేదీ",
}
_AGE_KEYS = {"age", "umar", "aayu", "years", "age_sex", "age_years", "వయస్సు", "వయసు"}
_GENDER_KEYS = {"gender", "sex", "ling", "లింగం"}
_DATE_KEYS = {
    "admission_date", "discharge_date", "visit_date", "date", "collected_on",
    "reported_on", "registered_on", "registration_date", "reg_date", "timestamp",
    "generated_at", "last_updated", "date_of_admission", "date_of_discharge",
    "doa", "dod", "encounter_date", "appointment_date", "sample_date",
    "collected", "reported", "registered",
}
_TEHSIL_KEYS = {"tehsil", "tahsil", "तहसील", "మండలం", "తహసీల్"}
_DISTRICT_KEYS = {"district", "jila", "dist", "distt", "जिला", "जनपद", "జిల్లా"}
_CLINICAL_KEYS = {
    "diagnosis", "diagnosis_code", "complaints", "complaint", "history",
    "medication", "drug", "dose", "strength", "frequency", "duration", "vitals",
    "vital", "lab", "lab_test", "test", "result", "unit", "reference_range",
    "range", "procedure", "package", "amount", "status", "notes", "remark",
    "remarks", "title", "display", "code", "system", "loinc", "category",
    "schedule", "form", "blood_group", "height", "weight", "bmi", "spo2",
    "pulse", "temp", "temperature", "bp", "department", "hospital", "ward",
    "bed", "bed_no", "type", "class", "route", "eye", "od", "os", "va",
    "payment", "payer", "claim_status", "bill_no", "sample_id", "trip",
    "from", "to", "travel", "distance", "duration_min", "outcome", "severity",
    "allergy", "allergies", "immunisation", "immunization", "investigation",
    "investigations", "advice", "follow_up", "course", "prognosis",
}

# Keys whose values are free text and must be scanned but not wholly replaced.
_FREE_TEXT_KEYS = {
    "notes", "remark", "remarks", "text", "div", "narrative", "description",
    "comment", "comments", "message", "body", "summary", "instruction",
    "instructions", "advice", "course", "history", "complaints", "complaint",
    "findings", "impression", "report", "reason", "purpose", "details",
}

# Keys that name an organisation/place, not a person.
_ORG_PARENTS = {
    "hospital", "organization", "organisation", "facility", "clinic", "lab",
    "laboratory", "pharmacy", "department", "ward", "insurer", "payer",
    "custodian", "manufacturer", "test", "drug", "procedure", "diagnosis",
    "package", "category", "schedule", "form", "title", "type", "status",
}


def classify_key(key: str, parent: str = "") -> str:
    """Map a CSV header or JSON key to a PII role.  Context beats exact names."""
    k = key_norm(key)
    p = key_norm(parent)
    if not k:
        return "unknown"
    segs = {s for s in p.split("_") if s}
    # Ancestor context (FHIR contact/name/text, author/display, ...).
    if segs & {"contact", "guardian", "next", "kin", "nok"} and k in {
        "name", "text", "given", "family", "display", "local", "first", "last",
    }:
        return "relative_name"
    if segs & {"author", "performer", "practitioner", "actor"} and k in {
        "name", "text", "given", "family", "display", "local", "first", "last",
    }:
        return "doctor"
    if segs & {"organization", "organisation", "hospital", "facility", "clinic"} and k in {
        "name", "text", "display",
    }:
        return "keep"

    # Parent-qualified cases first.
    if k == "name":
        if p in _ORG_PARENTS or p in _DOCTOR_KEYS:
            return "keep"
        if p in _RELATIVE_KEYS or p in {"contact", "next_of_kin", "nok"}:
            return "relative_name"
        if p in {"patient", "person", "member", "beneficiary", "subject"}:
            return "patient_name"
        if p in {"raised_by", "reported_by", "submitted_by", "created_by"}:
            return "patient_name"
        return "patient_name"
    if k in {"text", "local", "first", "last", "given", "family", "display"}:
        if p in _ORG_PARENTS or p in _DOCTOR_KEYS:
            return "keep"
        if p in _RELATIVE_KEYS:
            return "relative_name"
        if p in {"patient", "person", "subject", "name"}:
            return "patient_name"
        if p in {"author", "performer", "actor", "practitioner"}:
            return "doctor"
        if k == "display":
            if p in {"subject", "patient"}:
                return "patient_name"
            if p in {"author", "performer", "actor", "practitioner"}:
                return "doctor"
            return "keep"
        if k == "text" and p in {"name", "contact", "guardian"}:
            return "relative_name" if p == "contact" else "patient_name"
        return "unknown"

    if k in _PATIENT_KEYS:
        if p in _ORG_PARENTS:
            return "keep"
        return "patient_name"
    if k in _GUARDIAN_CONTACT_KEYS:
        return "guardian_contact"
    if k in _RELATIVE_KEYS:
        return "relative_name"
    if k in _DOCTOR_KEYS:
        return "doctor"
    if k in _PHONE_KEYS:
        return "phone"
    if k in _EMAIL_KEYS:
        return "email"
    if k in _AADHAAR_KEYS:
        return "aadhaar"
    if k in _ABHA_KEYS:
        return "abha"
    if k in _PAN_KEYS:
        return "pan"
    if k in _MRN_KEYS:
        return "mrn"
    if k in _INSURANCE_KEYS:
        return "insurance"
    if k in _PIN_KEYS:
        return "pin"
    if k in _VILLAGE_KEYS:
        return "village"
    if k in _LOCALITY_KEYS:
        return "locality"
    if k in _LANDMARK_KEYS:
        return "landmark"
    if k in _HOUSE_KEYS:
        return "house"
    if k in _ADDRESS_KEYS:
        return "address"
    if k in _DOB_KEYS:
        return "dob"
    if k in _AGE_KEYS:
        return "age"
    if k in _GENDER_KEYS:
        return "gender"
    if k in _DATE_KEYS or k.startswith(("registered_", "admission_date", "discharge_date")):
        return "date"
    if k in _TEHSIL_KEYS:
        return "tehsil"
    if k in _DISTRICT_KEYS:
        return "district"
    if k in _CLINICAL_KEYS:
        return "clinical"
    if k in _FREE_TEXT_KEYS:
        return "free"
    # Fuzzy/substring fallback so unseen column formats ("DOB (MM/DD/YYYY)", "Birth Dt", "District / Jila", etc.) work.
    if k.startswith(("dob", "date_of_birth", "birth_date", "birthdate", "birth_dt", "janm_tithi")):
        return "dob"
    if "aadhaar" in k or "aadhar" in k or "uidai" in k:
        return "aadhaar"
    if "abha" in k or "abdm" in k:
        return "abha"
    if "email" in k or "e_mail" in k:
        return "email"
    if any(tok in k for tok in ("phone", "mobile", "whatsapp", "contact_no", "callback", "telephone")):
        return "phone"
    if ("address" in k or "pata" in k) and "email" not in k and "abha" not in k:
        return "address"
    if any(tok in k for tok in ("uhid", "mrn", "patient_ref", "reg_id")) or k.startswith(("reg_no", "registration_no", "ipd_no", "admission_no")):
        return "mrn"
    if "pin_code" in k or "pincode" in k or "postal_code" in k or "pin_num" in k or k.endswith("_pin"):
        return "pin"
    if "village" in k or "gaon" in k or k.startswith("gram"):
        return "village"
    if "mohalla" in k or "locality" in k or "colony" in k:
        return "locality"
    if "tehsil" in k or "tahsil" in k:
        return "tehsil"
    if ("district" in k or "jila" in k) and "hospital" not in k:
        return "district"
    if ("patient" in k and "name" in k) or "name_of_patient" in k or ("subject" in k and ("alias" in k or "name" in k)):
        return "patient_name"
    if any(tok in k for tok in ("guardian_contact", "nok_contact", "attendant_contact", "relative_contact")):
        return "guardian_contact"
    if any(tok in k for tok in ("relative", "guardian", "father_name", "mother_name", "husband_name", "wife_name", "spouse_name")):
        return "relative_name"
    if k == "pan" or k.endswith("_pan") or k.startswith("pan_"):
        return "pan"
    if (k.endswith(("_date", "_dt")) and "birth" not in k) or k.startswith(("admission", "discharge", "visit_date", "visit_dt", "collected", "reported", "registered")):
        return "date"
    return "unknown"


# --------------------------------------------------------------------------- identifier patterns

RX_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+(?![\w.-])", re.UNICODE)
RX_ABHA_ADDRESS = re.compile(
    r"(?<![\w.+-])[\w.+-]+@(?:abdm|sbx|hpr|abha)\.[\w.-]+", re.IGNORECASE | re.UNICODE
)
RX_PAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Za-z0-9])")
RX_AADHAAR_MASKED = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:X{4}[\s-]?X{4}[\s-]?[0-9]{4}|\*{4}[\s-]?\*{4}[\s-]?[0-9]{4}|X{8}[0-9]{4})(?![A-Za-z0-9])"
)
RX_ABHA = re.compile(r"(?<![0-9])[0-9]{2}[\s-]?[0-9]{4}[\s-]?[0-9]{4}[\s-]?[0-9]{4}(?![0-9])")
RX_AADHAAR = re.compile(r"(?<![0-9])[0-9]{4}[\s-]?[0-9]{4}[\s-]?[0-9]{4}(?![0-9])")
RX_PHONE = re.compile(
    r"(?<![0-9])(?:(?:\+?91)[\s.-]?|0)?[6-9](?:[\s.-]?[0-9]){9}(?![0-9])"
)
RX_PHONE_MASKED = re.compile(r"(?<![0-9])[6-9][0-9][Xx*]{4,8}[0-9]{2}(?![0-9])")
RX_INSURANCE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:PMJAY-[A-Z]{2}-[0-9]{8,12}|POL[/-][A-Z0-9/-]{6,}|"
    r"[A-Z]{2,6}[-/][A-Z0-9]{2,}[-/][0-9]{6,})(?![A-Za-z0-9])"
)
_NON_PATIENT_CODE_PREFIXES = {
    "COVID", "SARS", "ICD", "LOINC", "SNOMED", "ISO", "CPT", "HCPCS", "DRG",
    "ATC", "NDC", "DSM", "PROC", "PKG", "REC", "ROW", "TXN", "ENC", "VIS",
    "VISIT", "ORD", "TEST", "LAB", "INV", "TRIP", "DOC", "MSG", "SEQ", "LOG",
    "WARD", "BED", "SMP",
}

RX_MRN = re.compile(
    r"(?<![A-Za-z0-9])("
    r"[A-Za-z]{2,6}(?:[-/][A-Za-z]{2,6})?[-/]?[0-9]{2,4}[-/][0-9]{3,8}"
    r"|[A-Za-z]{2,6}(?:[-/][A-Za-z]{2,6})[-/][0-9]{3,8}"
    r"|[A-Z]{2,6}[-/][0-9]{4,8}"
    r"|[A-Za-z]{2,6}[0-9]{6,10}"
    r"|(?:PT|PAT|PID|MRN|UHID|IPD)[-/]?[0-9]{3,8}"
    r")(?![A-Za-z0-9])"
)
RX_DOB_VALUE = re.compile(
    r"(?<![0-9])(?:[0-9]{1,2}[/.-][0-9]{1,2}[/.-][0-9]{2,4}|"
    r"[0-9]{4}[/.-][0-9]{1,2}[/.-][0-9]{1,2})(?![0-9])"
)
RX_PIN_VALUE = re.compile(r"(?<![0-9])[1-9][0-9]{5}(?![0-9])")
RX_DATE_VALUE = RX_DOB_VALUE


def _overlaps(span, occupied) -> bool:
    s, e = span
    for a, b in occupied:
        if s < b and a < e:
            return True
    return False


def find_identifiers(text: str) -> list[tuple[int, int, str, str]]:
    """Find identifier spans.  Priority order prevents ABHA being read as Aadhaar."""
    norm = ascii_digits(text)
    found: list[tuple[int, int, str, str]] = []
    occupied: list[tuple[int, int]] = []

    def add(rx, typ, group=0, flags=0, source=None):
        src = source if source is not None else norm
        for m in rx.finditer(src):
            s, e = m.span(group)
            if s < 0 or e <= s:
                continue
            if _overlaps((s, e), occupied):
                continue
            surface = text[s:e]
            if typ in ("MRN", "INSURANCE_ID"):
                up = surface.upper()
                stem = re.split(r"[-/\d]", up, maxsplit=1)[0]
                if stem in _NON_PATIENT_CODE_PREFIXES or up.startswith(("COVID", "SARS", "ICD", "LOINC", "SNOMED", "ISO")):
                    continue
            found.append((s, e, typ, surface))
            occupied.append((s, e))

    # Most specific first.
    add(RX_ABHA_ADDRESS, "ABHA_ADDRESS", flags=re.IGNORECASE)
    add(RX_EMAIL, "EMAIL", flags=re.IGNORECASE)
    add(RX_PAN, "PAN", flags=re.IGNORECASE)
    add(RX_AADHAAR_MASKED, "AADHAAR_MASKED")
    add(RX_ABHA, "ABHA_NUMBER")
    add(RX_AADHAAR, "AADHAAR")
    add(RX_PHONE_MASKED, "PHONE")
    add(RX_PHONE, "PHONE")
    add(RX_INSURANCE, "INSURANCE_ID", flags=re.IGNORECASE)
    add(RX_MRN, "MRN", flags=re.IGNORECASE)
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    return found


def is_doctor_context(text: str, start: int, end: int) -> bool:
    """True when a name-like span is a doctor's name and must be preserved."""
    before = text[max(0, start - 24):start]
    if re.search(r"(?i)(?:\bDr\.?|\bDoctor|डॉ\.?|डाक्टर|డా\.?|డాక్టర్)\s*$", before):
        return True
    # "Dr. Ramesh Srivastava" where the span starts at Ramesh.
    if re.search(
        r"(?i)(?:\bDr\.?|\bDoctor|डॉ\.?|डाक्टर|డా\.?|డాక్టర్)\s+"
        r"[A-Z\u0900-\u097F\u0C00-\u0C7F][\w\u0900-\u097F\u0C00-\u0C7F.'-]*\s*$",
        before,
    ):
        return True
    return False


def is_protected_span(text: str, start: int, end: int) -> bool:
    """Medical / administrative values that contextual precision expects to survive."""
    span = text[start:end]
    low = fold(span)
    before = fold(text[max(0, start - 16):start])
    after = fold(text[end:end + 16])
    # ASHA worker is a community health worker, not a patient called Asha.
    if re.fullmatch(r"asha(\s+worker)?", low) and ("worker" in after or span == "ASHA"):
        return True
    # Hospital wards ("Ward 4 (Medicine)") are clinical context, not addresses.
    if re.fullmatch(r"ward\s*\d+", low) and ("medicine" in after or "surgery" in after or "(" in after):
        return True
    # C/O, K/C/O, H/O followed by a complaint/history is not a relative.
    if re.search(r"(?:^|\b)(?:k/c/o|h/o)\s*$", before):
        return True
    return False


# --------------------------------------------------------------------------- memory

GENERIC_NAME_TOKENS = {
    "devi", "kumar", "kumari", "singh", "kaur", "bano", "begum", "md", "mohd",
    "mohammad", "mohammed", "ji", "sahab", "saheb", "bhai", "bhaiya", "babu",
    "behenji", "behanji", "didi", "amma", "mama", "chachu", "chacha", "papa",
    "uncle", "aunty", "auntie", "ben", "bhabhi", "beta", "beti",
    "patient", "doctor", "dr", "name", "male", "female", "unknown",
}


class Memory:
    """Per-file redaction memory: values discovered in explicit PII fields.

    Only values that are safe to remove everywhere are stored (full names,
    specific places, identifiers).  Generic name tokens and short ambiguous
    words are deliberately excluded so "ASHA worker", doctors and medical
    eponyms survive.
    """

    def __init__(self):
        self.items: dict[str, tuple[str, str, bool]] = {}
        self.doctor_names: set[str] = set()
        self._rx = None
        self._rx_types: list[tuple[str, str]] = []

    # -- collection -------------------------------------------------------
    def add(self, value: str, typ: str, kind: str = "name", global_ok: bool = True) -> None:
        if not global_ok or not value:
            return
        value = value.strip().strip(".,;:()[]{}")
        if not value or value in PLACEHOLDER.values():
            return
        low = fold(value)
        if low in GENERIC_NAME_TOKENS:
            return
        if typ in ("PATIENT_NAME", "RELATIVE_NAME"):
            tokens = [t for t in re.split(r"[\s_]+", value) if t]
            collapsed = " ".join(tokens)
            if collapsed and collapsed != value:
                self._remember(collapsed, typ, kind, True)
            if len(tokens) < 2:
                # Single-token names are only safe to globalise when they are
                # long, non-generic and not the ASHA trap.
                if len(value) < 4 or low in GENERIC_NAME_TOKENS or low in NON_NAME_LEADING or low in MEDICAL_COMPLAINTS:
                    return
            kind = "name"
        elif typ in ("VILLAGE", "LOCALITY", "LANDMARK", "HOUSE"):
            if len(value) < 5:
                return
            if re.fullmatch(r"ward\s*\d+", low):
                return
            kind = "place"
        elif typ in ("PHONE", "AADHAAR", "AADHAAR_MASKED", "ABHA_NUMBER", "PAN", "EMAIL",
                     "MRN", "INSURANCE_ID", "PIN", "ABHA_ADDRESS"):
            kind = "id"
        else:
            return
        ci = typ not in ("AADHAAR", "AADHAAR_MASKED", "ABHA_NUMBER", "PHONE", "PIN")
        self._remember(value, typ, kind, ci)
        # Variants that make repeated mentions removable.
        if typ in ("PATIENT_NAME", "RELATIVE_NAME"):
            if "_" in value:
                self._remember(value.replace("_", " "), typ, kind, True)
            if " " in value:
                self._remember(value.replace(" ", "_"), typ, kind, True)
            if typ == "PATIENT_NAME":
                for tok in re.split(r"[\s_]+", value):
                    t = tok.strip(".,;:()[]{}")
                    tl = fold(t)
                    if (
                        len(t) >= 4
                        and tl not in GENERIC_NAME_TOKENS
                        and tl not in NON_NAME_LEADING
                        and tl not in MEDICAL_COMPLAINTS
                        and tl not in ORG_STOPWORDS
                    ):
                        self._remember(t, typ, kind, True)
        if kind == "id":
            digits = re.sub(r"\D", "", value)
            if 4 <= len(digits) <= 14:
                self._remember(digits, typ, "id", False)
            if typ == "MRN":
                core = digits.lstrip("0")
                if 3 <= len(core) <= 10:
                    self._remember(core, typ, "id", False)

    def _remember(self, value: str, typ: str, kind: str, ci: bool) -> None:
        key = value.casefold() if ci else value
        if key not in self.items:
            self.items[key] = (value, typ, ci)
            self._rx = None

    def add_doctor(self, value: str) -> None:
        if value:
            self.doctor_names.add(value.strip())

    # -- application ------------------------------------------------------
    def _compile(self):
        if self._rx is not None:
            return
        parts = []
        self._rx_types = []
        # Longer literals first so "Ramesh Kumar" beats "Ramesh".
        for _key, (value, typ, ci) in sorted(
            self.items.items(), key=lambda kv: -len(kv[1][0])
        ):
            esc = re.escape(value)
            if kind_is_id(typ):
                if value.isdigit():
                    pat = rf"(?<![0-9]){esc}(?![0-9])"
                else:
                    pat = rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])"
            else:
                pat = rf"(?<![\w\u0900-\u097F\u0C00-\u0C7F]){esc}(?![\w\u0900-\u097F\u0C00-\u0C7F])"
            if ci:
                pat = f"(?i:{pat})"
            parts.append(f"(?P<g{len(parts)}>{pat})")
            self._rx_types.append((typ, value))
        if not parts:
            self._rx = re.compile(r"(?!)")
        else:
            self._rx = re.compile("|".join(parts), re.UNICODE)

    def apply(self, text: str) -> tuple[str, Counter]:
        counts = Counter()
        if not text or not self.items:
            return text, counts
        self._compile()
        out = []
        last = 0
        for m in self._rx.finditer(text):
            s, e = m.span()
            if s < last:
                continue
            typ, value = self._rx_types[int(m.lastgroup[1:])]
            if is_doctor_context(text, s, e) or is_protected_span(text, s, e):
                continue
            if self._inside_doctor(text, s, e):
                continue
            out.append(text[last:s])
            out.append(PLACEHOLDER[typ])
            counts[typ] += 1
            last = e
        out.append(text[last:])
        return "".join(out), counts

    def _inside_doctor(self, text: str, s: int, e: int) -> bool:
        if not self.doctor_names:
            return False
        match = fold(text[s:e])
        return any(match in fold(dn) for dn in self.doctor_names)


def kind_is_id(typ: str) -> bool:
    return typ in {
        "PHONE", "AADHAAR", "AADHAAR_MASKED", "ABHA_NUMBER", "PAN", "EMAIL",
        "MRN", "INSURANCE_ID", "PIN", "ABHA_ADDRESS",
    }


# --------------------------------------------------------------------------- names

LATIN_TOKEN = r"[A-Z][A-Za-z.'’-]*"
DEVA_TOKEN = r"[\u0900-\u097F]+"
TELUGU_TOKEN = r"[\u0C00-\u0C7F]+"
_NL_NAME_GUARD = (
    r"(?!\r?\n)(?![ \t]*(?:"
    r"[A-Za-z\u0900-\u097F\u0C00-\u0C7F]+(?:[ \t]+[A-Za-z\u0900-\u097F\u0C00-\u0C7F]+){0,3}[ \t]*[:\-]"
    r"|(?:S/o|D/o|W/o|C/O|Age|Sex|Gender|DOB|Phone|Mobile|Address|Village|District|Tehsil|PIN|UHID|MRN|"
    r"OPD|IPD|Diagnosis|Complaints?|History|Vitals|Medications?|Rx|Tab|Cap|Inj|Advice|Signed|Date|Visit|"
    r"Hospital|Department|Ward|Father|Mother|Husband|Wife|Spouse|Guardian|Relative|"
    r"पिता|माता|पति|पत्नी|आयु|उम्र|लिंग|पता|मोबाइल|जन्म|तारीख|दिनांक|निदान|दवा|"
    r"గ్రామం|వయస్సు|వయసు|లింగం|చిరునామా|ఫోన్|మొబైల్|తండ్రి|తల్లి|భర్త|భార్య|డాక్టర్)\b))"
)
_NAME_SEP = rf"(?:[ \t]+|[ \t]*\r?\n[ \t]*{_NL_NAME_GUARD})"
LATIN_NAME = rf"{LATIN_TOKEN}(?:{_NAME_SEP}{LATIN_TOKEN}){{0,3}}"
DEVA_NAME = rf"{DEVA_TOKEN}(?:{_NAME_SEP}{DEVA_TOKEN}){{0,3}}"
TELUGU_NAME = rf"{TELUGU_TOKEN}(?:{_NAME_SEP}{TELUGU_TOKEN}){{0,3}}"

NAME_END = (
    r"(?=[ \t]*(?:[,;|()\[\]:]|\r?\n"
    r"|\d{1,3}\s*(?:Y|yrs?|years?|वर्ष|సంవత్సరాలు|సం\.?)\b"
    r"|\d{1,3}\s*/\s*[MF]\b"
    r"|S/o|D/o|W/o|C/O|Address|Phone|Mobile|DOB|Age|Gender|Aadhaar|UHID|MRN|"
    r"Name|Patient|Tehsil|District|Village|PIN|Report|Hospital|Department|Ward|"
    r"Father|Mother|Husband|Wife|Spouse|Guardian|Relative|Diagnosis|Complaints|Date|Visit|"
    r"आयु|उम्र|लिंग|पता|मोबाइल|जन्म|पंजीकरण|तहसील|जिला|ग्राम|मोहल्ला|पिन|"
    r"पिता|माता|पति|पत्नी|पुत्र|पुत्री|संबंधी|अभिभावक|रिश्तेदार|साथी|"
    r"తండ్రి|తల్లి|భర్త|భార్య|సంరక్షకు|బంధువు|వయస్సు|వయసు|లింగం|చిరునామా|ఫోన్|మొబైల్|గ్రామం|జిల్లా|పిన్|పుట్టిన"
    r"|$))"
)

NON_NAME_LEADING = {
    "patient", "name", "report", "course", "hospital", "department", "ward",
    "dr", "doctor", "mr", "mrs", "ms", "smt", "shri", "address", "phone",
    "mobile", "dob", "age", "gender", "aadhaar", "uhid", "mrn", "tehsil",
    "district", "village", "pin", "opd", "ipd", "discharge", "summary",
    "medicine", "surgery", "bp", "temp", "pulse", "spo2", "haemoglobin",
    "serum", "random", "blood", "sugar", "creatinine", "total", "wbc",
    "platelet", "count", "type", "essential", "crohn's", "addison's",
    "parkinson's", "male", "female", "years", "yrs",
    "details", "profile", "status", "id", "code", "info", "record", "signature",
    "history", "date", "visit", "diagnosis", "complaints",
    # trailing units / age markers that a greedy name match may swallow.
    "आयु", "वर्ष", "yrs", "years", "age", "पिता", "माता", "पति", "पत्नी",
    "వయస్సు", "వయసు", "సంవత్సరాలు", "యేళ్ళు", "లింగం", "పురుషుడు", "స్త్రీ",
    "గారు", "రోగి", "పేరు", "తండ్రి", "తల్లి", "భర్త", "భార్య",
}

DOCTOR_WORDS = {"dr", "dr.", "doctor", "डॉ", "डॉ.", "डाक्टर", "డా", "డా.", "డాక్టర్"}

ORG_STOPWORDS = {
    "hospital", "clinic", "diagnostics", "pathology", "laboratory", "lab",
    "pharmacy", "medical", "health", "centre", "center", "trust", "charitable",
    "seva", "sadan", "institute", "care", "nursing", "home", "blood", "bank",
    "imaging", "scan", "xray", "x-ray", "city", "lifeline", "arogya",
    "sanjeevani", "jeevan", "jyoti", "district", "general", "government",
}

MEDICAL_COMPLAINTS = {
    "fever", "pain", "cough", "cold", "vomiting", "vomitting", "diarrhea",
    "diarrhoea", "loose", "motions", "breathlessness", "weakness", "headache",
    "chest", "burning", "infection", "bleeding", "swelling", "nausea",
    "dizziness", "fatigue", "malaise", "rash", "ulcer", "asthma", "tb",
    "hypertension", "hypothyroidism", "anemia", "anaemia", "jaundice",
    "typhoid", "dengue", "malaria", "covid", "pneumonia", "uti", "aki",
    "ckd", "copd", "cva", "mi", "cad", "dm2", "dm", "addison's", "crohn's",
    "parkinson's", "epilepsy", "sepsis", "shock", "trauma", "fracture",
}

# Relationship / label patterns.  Longer alternatives come first.
REL_LABEL = (
    r"(?:father'?s?[ \t]+name|mother'?s?[ \t]+name|husband'?s?[ \t]+name|"
    r"wife'?s?[ \t]+name|spouse'?s?[ \t]+name|guardian'?s?[ \t]+name|"
    r"guardian|relative'?s?[ \t]+name|relative|next[ \t]+of[ \t]+kin|nok|"
    r"attendant|care[ \t]+of|"
    r"पिता[ \t]+का[ \t]+नाम|माता[ \t]+का[ \t]+नाम|पति[ \t]+का[ \t]+नाम|"
    r"पत्नी[ \t]+का[ \t]+नाम|पुत्र[ \t]+का[ \t]+नाम|पुत्री[ \t]+का[ \t]+नाम|"
    r"पिता/पति[ \t]+का[ \t]+नाम|माता/पत्नी[ \t]+का[ \t]+नाम|"
    r"संबंधी|अभिभावक|साथी|रिश्तेदार|"
    r"తండ్రి[ \t]+పేరు|తల్లి[ \t]+పేరు|భర్త[ \t]+పేరు|భార్య[ \t]+పేరు|"
    r"సంరక్షకుడి[ \t]+పేరు|సంరక్షకుడు|బంధువు[ \t]+పేరు|"
    r"S/o|D/o|W/o|C/O)"
)
PATIENT_LABEL = (
    r"(?:patient'?s?[ \t]+name|patients?[ \t]+name|name[ \t]+of[ \t]+(?:the[ \t]+)?patient|"
    r"full[ \t]+name|patient|pt\.?|name|naam|"
    r"मरीज़[ \t]+का[ \t]+नाम|मरीज[ \t]+का[ \t]+नाम|रोगी[ \t]+का[ \t]+नाम|"
    r"पेशेंट[ \t]+का[ \t]+नाम|नाम|मरीज़|मरीज|रोगी|पेशेंट|"
    r"రోగి[ \t]+పేరు|పేరు|రోగి)"
)

RX_REL_LABEL = re.compile(
    rf"(?i:{REL_LABEL})(?:\s*\([^)]+\))?\s*[:\-]?\s*({LATIN_NAME}|{DEVA_NAME}|{TELUGU_NAME}){NAME_END}"
)
RX_PATIENT_LABEL = re.compile(
    rf"(?i:{PATIENT_LABEL})(?:\s*\([^)]+\))?\s*[:\-]\s*({LATIN_NAME}|{DEVA_NAME}|{TELUGU_NAME}){NAME_END}"
)
_BARE_STOP = (
    r"of\b|name\b|full[ \t]+name\b|details\b|profile\b|summary\b|history\b|info\b|information\b|"
    r"record\b|status\b|type\b|code\b|id\b|uhid\b|mrn\b|age\b|sex\b|gender\b|dob\b|"
    r"phone\b|mobile\b|address\b|notes?\b|remarks?\b|signature\b|consent\b|visit\b|"
    r"admitted\b|is\b|was\b|has\b|had\b|came\b|presented\b|reports?\b|complains?\b|"
    r"denied\b|underwent\b|discharged\b|stable\b|conscious\b|asymptomatic\b|"
    r"referred\b|attendant\b"
)
RX_PATIENT_BARE = re.compile(
    rf"(?i)\b(?:patient|pt\.?|name)\s+(?!{_BARE_STOP})({LATIN_NAME}|{DEVA_NAME}|{TELUGU_NAME})(?![ \t]*[:\-]){NAME_END}"
)
RX_LEADING_REL_SUBJECT = re.compile(
    rf"(?:^|(?<=[\n\r]))\s*({LATIN_NAME}|{DEVA_NAME}|{TELUGU_NAME})\s*,\s*(?i:S/o|D/o|W/o)\b"
)
RX_HINGLISH_SUBJECT = re.compile(
    r"(?<![\w\u0900-\u097F\u0C00-\u0C7F])([A-Z][a-z]{2,20})(?:'s)?[ \t]+(?:ka|ki|ke|ko|ne|attendant)\b"
)
RX_NOTE_FOR = re.compile(
    rf"(?i:\b(?:opd\s+)?note\s+for)\s+({LATIN_NAME}|{DEVA_NAME}|{TELUGU_NAME})(?=\s*[.,;:\n\r]|$)"
)

HONORIFIC = (
    r"ji|sahab|saheb|bhai|bhaiya|babu|behenji|behanji|didi|amma|mama|chachu|"
    r"chacha|papa|uncle|aunty|auntie|ben|bhabhi|devi|kumari|kumar|singh|kaur|begum|garu"
)
RX_HONORIFIC = re.compile(
    rf"(?<![\w\u0900-\u097F\u0C00-\u0C7F])({LATIN_NAME})[ \t]+(?i:{HONORIFIC})(?![\w\u0900-\u097F\u0C00-\u0C7F])"
)
RX_DEVA_HONORIFIC = re.compile(
    rf"({DEVA_NAME})[ \t]+(?:जी|साहब|भाई|बहन|दीदी|अम्मा|मामा|चाचा|पापा|देवी|कुमारी|कुमार|सिंह|कौर|बेगम)(?![\u0900-\u097F])"
)
RX_DEVA_PREFIX = re.compile(
    rf"(?:श्री|श्रीमती|सुश्री|कुमारी)[ \t]+({DEVA_NAME}){NAME_END}"
)
RX_TELUGU_HONORIFIC = re.compile(
    rf"({TELUGU_NAME})[ \t]+(?:గారు|అయ్య|బాబూ)(?![\u0C00-\u0C7F])"
)
RX_TELUGU_PREFIX = re.compile(
    rf"(?:శ్రీ|శ్రీమతి|కుమారి)[ \t]+({TELUGU_NAME}){NAME_END}"
)
RX_SENDER = re.compile(
    r"(?m)^\s*\[[^\]]+\]\s*([A-Z][A-Za-z.'’-]*(?:[ \t]+[A-Z][A-Za-z.'’-]*){0,2})\s*:"
)
RX_ATTENDANT_FULL = re.compile(
    r"(?<![\w\u0900-\u097F])([A-Z][A-Za-z.'’-]*(?:[ \t]+[A-Z][A-Za-z.'’-]*){1,3})"
    r"\s*\((?i:attendant|visitor|relative|guardian|nok|next\s+of\s+kin)\b"
)
RX_WITNESS = re.compile(
    r"(?i:(?:witnessed\s+by|signed\s+by|consent\s+by|by))\s+"
    r"([A-Z][A-Za-z.'’-]*(?:[ \t]+[A-Z][A-Za-z.'’-]*){1,3})"
)
RX_TIMELINE_NAME = re.compile(
    rf"(?m)^\s*\d{{1,2}}:\d{{2}}\s*[-–]\s*({LATIN_NAME}|{DEVA_NAME})(?=\s*[-–]\s*)"
)
RX_AGE_SEX = re.compile(
    r"(?<![\w\u0900-\u097F])([A-Z][A-Za-z.'’-]*(?:[ \t]+[A-Z][A-Za-z.'’-]*){1,3})"
    r"\s*,?\s*\d{1,3}\s*(?:Y|yrs?|years?|वर्ष)\b(?!\s*(?:back|ago)\b)"
)
RX_AGE_SLASH = re.compile(
    r"(?<![\w\u0900-\u097F])([A-Z][A-Za-z.'’-]*(?:[ \t]+[A-Z][A-Za-z.'’-]*){1,3})"
    r"\s*,?\s*\d{1,3}\s*/\s*[MF]\b"
)


def _trim_name(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Drop leading label/clinical words from a candidate name."""
    raw = text[start:end]
    tokens = list(re.finditer(r"[^\s]+", raw))
    if not tokens:
        return None
    first = 0
    while first < len(tokens) - 1:
        tok = tokens[first].group(0).strip(".,;:()[]").casefold()
        if tok in NON_NAME_LEADING:
            first += 1
        else:
            break
    # Drop trailing label words.
    last = len(tokens)
    while last > first + 1:
        tok = tokens[last - 1].group(0).strip(".,;:()[]").casefold()
        if tok in NON_NAME_LEADING:
            last -= 1
        else:
            break
    if first >= last:
        return None
    s = start + tokens[first].start()
    e = start + tokens[last - 1].end()
    if e - s < 2:
        return None
    return s, e


def _contains_doctor_word(text: str) -> bool:
    low = fold(text)
    return any(re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", low) for w in DOCTOR_WORDS)


def _contains_org_word(text: str) -> bool:
    low = fold(text)
    return any(re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", low) for w in ORG_STOPWORDS)


def collect_name_spans(text: str, memory: Memory) -> list[tuple[int, int, str, int]]:
    """Return (start, end, type, priority) name spans.  Context only, no gazetteer."""
    spans: list[tuple[int, int, str, int]] = []

    def add(s: int, e: int, typ: str, prio: int, whole: bool = False):
        if whole:
            s, e = s, e
        trimmed = _trim_name(text, s, e)
        if not trimmed:
            return
        s2, e2 = trimmed
        if e2 - s2 < 2:
            return
        if is_doctor_context(text, s2, e2) or is_protected_span(text, s2, e2):
            return
        span_txt = text[s2:e2]
        if _contains_doctor_word(span_txt) or _contains_org_word(span_txt):
            return
        if any(tok.casefold() in MEDICAL_COMPLAINTS for tok in re.findall(r"[^\s,]+", span_txt)):
            return
        spans.append((s2, e2, typ, prio))

    # Relationship labels: strongest evidence, highest priority.
    for m in RX_REL_LABEL.finditer(text):
        if re.match(r"(?is)\s*c\s*/\s*o\b", m.group(0)):
            name = m.group(1).strip()
            toks = re.findall(r"[^\s]+", name)
            if len(toks) < 2 and (len(name) < 4 or fold(name) in MEDICAL_COMPLAINTS):
                continue
        add(*m.span(1), "RELATIVE_NAME", 95)
    for m in RX_LEADING_REL_SUBJECT.finditer(text):
        add(*m.span(1), "PATIENT_NAME", 92)
    # Honourifics: "Ramesh sahab", "Asha ji", "Kamal Bhaiya".
    for m in RX_HONORIFIC.finditer(text):
        add(m.start(1), m.end(1), "PATIENT_NAME", 90)
    for m in RX_DEVA_HONORIFIC.finditer(text):
        add(m.start(1), m.end(1), "PATIENT_NAME", 90)
    for m in RX_DEVA_PREFIX.finditer(text):
        add(*m.span(1), "PATIENT_NAME", 90)
    for m in RX_TELUGU_HONORIFIC.finditer(text):
        add(m.start(1), m.end(1), "PATIENT_NAME", 90)
    for m in RX_TELUGU_PREFIX.finditer(text):
        add(*m.span(1), "PATIENT_NAME", 90)
    # Patient labels.
    for m in RX_PATIENT_LABEL.finditer(text):
        add(*m.span(1), "PATIENT_NAME", 85)
    for m in RX_PATIENT_BARE.finditer(text):
        add(*m.span(1), "PATIENT_NAME", 82)
    for m in RX_NOTE_FOR.finditer(text):
        add(*m.span(1), "PATIENT_NAME", 84)
    for m in RX_HINGLISH_SUBJECT.finditer(text):
        tok = m.group(1)
        if tok.casefold() not in NON_NAME_LEADING and tok.casefold() not in ORG_STOPWORDS:
            add(*m.span(1), "PATIENT_NAME", 78)
    # Message senders, attendants, witnesses.
    for m in RX_SENDER.finditer(text):
        add(*m.span(1), "RELATIVE_NAME", 88)
    for m in RX_ATTENDANT_FULL.finditer(text):
        add(*m.span(1), "RELATIVE_NAME", 88)
    for m in RX_WITNESS.finditer(text):
        add(*m.span(1), "PATIENT_NAME", 86)
    for m in RX_TIMELINE_NAME.finditer(text):
        add(*m.span(1), "PATIENT_NAME", 84)
    # "Asha Rajput, 48 yrs" and "Ramesh Kumar 45/M" (never inside H/O, K/C/O, C/O clinical history).
    for rx in (RX_AGE_SEX, RX_AGE_SLASH):
        for m in rx.finditer(text):
            before = text[max(0, m.start(1) - 24):m.start(1)]
            if re.search(r"(?i)(?:h/o|k/c/o|c/o|since|for)\s*(?:[A-Za-z0-9./-]+\s+){0,2}$", before):
                continue
            cand = m.group(1)
            toks = re.findall(r"[A-Za-z0-9.'’-]+", cand)
            if any(len(t) <= 3 and t.isupper() for t in toks):
                continue
            add(*m.span(1), "PATIENT_NAME", 70)
    return spans


def resolve_spans(spans: list[tuple[int, int, str, int]]) -> list[tuple[int, int, str]]:
    """Greedy non-overlapping resolution, highest priority and longest first."""
    ordered = sorted(spans, key=lambda x: (-x[3], -(x[1] - x[0]), x[0]))
    kept: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []
    for s, e, typ, _prio in ordered:
        if s >= e or _overlaps((s, e), occupied):
            continue
        kept.append((s, e, typ))
        occupied.append((s, e))
    kept.sort(key=lambda x: x[0])
    return kept


def apply_span_replacements(text: str, spans: list[tuple[int, int, str]]) -> tuple[str, Counter]:
    counts = Counter()
    if not spans:
        return text, counts
    out = []
    last = 0
    for s, e, typ in spans:
        if s < last:
            continue
        out.append(text[last:s])
        out.append(PLACEHOLDER[typ])
        counts[typ] += 1
        last = e
    out.append(text[last:])
    return "".join(out), counts


# --------------------------------------------------------------------------- addresses

STATE_COUNTRY = {
    "india", "uttar pradesh", "up", "bihar", "madhya pradesh", "rajasthan",
    "maharashtra", "gujarat", "punjab", "haryana", "delhi", "uttarakhand",
    "jharkhand", "chhattisgarh", "odisha", "west bengal", "tamil nadu",
    "kerala", "karnataka", "telangana", "andhra pradesh", "assam", "tripura",
    "manipur", "meghalaya", "nagaland", "mizoram", "arunachal pradesh",
    "sikkim", "goa", "jammu", "kashmir", "ladakh", "puducherry", "chandigarh",
}

RX_HOUSE_SEG = re.compile(
    r"(?i)^(?:h\.?\s*no\.?|house|makan(?:\s*no\.?)?|flat|plot|building|room|"
    r"door\s*no\.?|d\.?\s*no\.?|मकान(?:\s*नं\.?)?)(?=\s|$|\d)"
)
RX_LOCALITY_SEG = re.compile(
    r"(?i)^(?:ward|mohalla|मोहल्ला|colony|nagar|basti|area|sector|block|township)(?=\s|$|\d)"
)
RX_LANDMARK_SEG = re.compile(
    r"(?i)^(?:near|opp\.?|opposite|behind|beside|adjacent|in\s+front\s+of|"
    r"back\s+of)(?=\s|$)"
)
RX_LANDMARK_DEVA = re.compile(r"(?:के\s+पास|के\s+पीछे|के\s+सामने|के\s+बगल)")
RX_VILLAGE_SEG = re.compile(r"(?i)^(?:village|gram|gaon|ग्राम|गांव|గ్రామం|ఊరు)(?=\s|$)")
RX_TEHSIL_SEG = re.compile(
    r"(?i)^(?:tehsil|tahsil|distt\.?|district|dist\.?|जिला|तहसील|जनपद|జిల్లా|మండలం|తహసీల్)(?=\s|$)"
)
RX_REL_SEG = re.compile(
    r"(?i)^(c\s*/\s*o|s\s*/\s*o|d\s*/\s*o|w\s*/\s*o|"
    r"पिता\s+का\s+नाम|माता\s+का\s+नाम|पति\s+का\s+नाम|पत्नी\s+का\s+नाम|"
    r"पुत्र\s+का\s+नाम|पुत्री\s+का\s+नाम)\s*[:\-]?\s*(.*)$"
)
RX_PIN_SEG = re.compile(r"(?<![0-9])[1-9][0-9]{5}(?![0-9])")


def _replace_pin_in(text: str, prefix_only: bool = True) -> tuple[str, int]:
    n = 0

    def repl(m):
        nonlocal n
        n += 1
        d = ascii_digits(m.group(0))
        return f"{d[:3]}***" if prefix_only and len(d) == 6 else "[PIN]"

    return RX_PIN_SEG.sub(repl, text), n


def _looks_like_name(value: str) -> bool:
    value = value.strip()
    if not value:
        return False
    if re.match(r"^[A-Z][A-Za-z.'’-]*(?:\s+[A-Z][A-Za-z.'’-]*){1,3}$", value):
        return True
    if re.match(r"^[\u0900-\u097F]+(?:\s+[\u0900-\u097F]+){0,3}$", value):
        return True
    if re.match(r"^[\u0C00-\u0C7F]+(?:\s+[\u0C00-\u0C7F]+){0,3}$", value):
        return True
    return False


def redact_address(value: str, memory: Memory | None = None) -> tuple[str, Counter]:
    counts = Counter()
    parts = re.split(r"\s*,\s*", value.strip())
    out = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        low = fold(p)
        if low in STATE_COUNTRY:
            out.append(p)
            continue
        if RX_TEHSIL_SEG.match(p):
            p2, n = _replace_pin_in(p, prefix_only=True)
            counts["PIN"] += n
            out.append(p2)
            continue
        if re.fullmatch(r"[0-9]{6}", ascii_digits(p)):
            d = ascii_digits(p)
            out.append(f"{d[:3]}***")
            counts["PIN"] += 1
            continue
        if RX_HOUSE_SEG.match(p):
            out.append("[HOUSE]")
            counts["HOUSE"] += 1
            continue
        if RX_LOCALITY_SEG.match(p):
            out.append("[LOCALITY]")
            counts["LOCALITY"] += 1
            continue
        if RX_LANDMARK_SEG.match(p) or RX_LANDMARK_DEVA.search(p):
            out.append("[LANDMARK]")
            counts["LANDMARK"] += 1
            continue
        if RX_VILLAGE_SEG.match(p):
            out.append("[VILLAGE]")
            counts["VILLAGE"] += 1
            continue
        m = RX_REL_SEG.match(p)
        if m:
            marker = m.group(1)
            rest = m.group(2).strip()
            if rest and _looks_like_name(rest):
                out.append(f"{marker} [RELATIVE_NAME]")
                counts["RELATIVE_NAME"] += 1
            else:
                out.append(p)
            continue
        # Unclassified segment: remove identifiers/PIN, otherwise hide the
        # place-like text.  Pure numbers are house numbers.
        p2, n = _replace_pin_in(p)
        counts["PIN"] += n
        ids = find_identifiers(p2)
        if ids:
            p2, c = _apply_custom(p2, [(s, e, PLACEHOLDER[t], 100) for s, e, t, _ in ids])
            counts.update(c)
        if re.fullmatch(r"[\s0-9/.-]+", p2):
            if re.search(r"[0-9]", p2):
                out.append("[HOUSE]")
                counts["HOUSE"] += 1
            else:
                out.append(p2)
        elif re.search(r"[A-Za-z\u0900-\u097F\u0C00-\u0C7F]", p2):
            out.append("[ADDRESS]")
            counts["ADDRESS"] += 1
        else:
            out.append(p2)
    return ", ".join(out), counts


def collect_address(value: str, memory: Memory) -> None:
    parts = re.split(r"\s*,\s*", value.strip())
    for part in parts:
        p = part.strip()
        if not p:
            continue
        low = fold(p)
        if low in STATE_COUNTRY or RX_TEHSIL_SEG.match(p):
            continue
        if re.fullmatch(r"[0-9]{6}", p):
            memory.add(p, "PIN")
        elif RX_HOUSE_SEG.match(p):
            memory.add(p, "HOUSE", "place")
        elif RX_LOCALITY_SEG.match(p):
            memory.add(p, "LOCALITY", "place")
        elif RX_LANDMARK_SEG.match(p) or RX_LANDMARK_DEVA.search(p):
            memory.add(p, "LANDMARK", "place")
        elif RX_VILLAGE_SEG.match(p):
            v = RX_VILLAGE_SEG.sub("", p).strip(" :-")
            memory.add(v or p, "VILLAGE", "place")
        else:
            m = RX_REL_SEG.match(p)
            if m and _looks_like_name(m.group(2)):
                memory.add(m.group(2), "RELATIVE_NAME")


def _apply_custom(text: str, spans: list[tuple[int, int, str, int]]) -> tuple[str, Counter]:
    """Apply arbitrary replacement strings with priority resolution."""
    counts = Counter()
    ordered = sorted(spans, key=lambda x: (-x[3], -(x[1] - x[0]), x[0]))
    kept: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []
    for s, e, repl, _p in ordered:
        if s >= e or _overlaps((s, e), occupied):
            continue
        kept.append((s, e, repl))
        occupied.append((s, e))
    kept.sort(key=lambda x: x[0])
    out = []
    last = 0
    for s, e, repl in kept:
        if s < last:
            continue
        out.append(text[last:s])
        out.append(repl)
        if repl in PLACEHOLDER.values():
            for k, v in PLACEHOLDER.items():
                if v == repl:
                    counts[k] += 1
                    break
        last = e
    out.append(text[last:])
    return "".join(out), counts

# --------------------------------------------------------------------------- labelled text PII

RX_ADDRESS_LABEL = re.compile(
    r"(?i)(?<![\w\u0900-\u097F\u0C00-\u0C7F])(?:address|पता|village|ग्राम|गांव|gram|చిరునామా|గ్రామం|ఊరు)(?:\s*\([^)]+\))?\s*[:\-]\s*([^\n\r]+)"
)
RX_DOB_LABEL = re.compile(
    r"(?i)(?<![\w\u0900-\u097F\u0C00-\u0C7F])(?:dob|d\.o\.b\.?|date\s+of\s+birth|"
    r"जन्म\s*तिथि|जन्म\s*तारीख|जन्मदिन|పుట్టిన\s*తేదీ|జన్మ\s*తేదీ)(?:\s*\([^)]+\))?\s*[:\-]\s*"
    r"([0-9]{1,4}[/.\-][0-9]{1,2}[/.\-][0-9]{2,4})"
)
RX_DOCTOR_NAME = re.compile(
    r"(?i)(?<![\w\u0900-\u097F\u0C00-\u0C7F])(?:Dr\.?|Doctor|डॉ\.?|डाक्टर|డా\.?|డాక్టర్)\s+"
    r"([A-Z\u0900-\u097F\u0C00-\u0C7F][A-Za-z\u0900-\u097F\u0C00-\u0C7F.\-]*(?:[ \t]+[A-Z\u0900-\u097F\u0C00-\u0C7F][A-Za-z\u0900-\u097F\u0C00-\u0C7F.\-]*){0,3})"
)

SAFE_PATH_WORDS = {
    "discharge", "summary", "report", "reports", "nursing", "prescription", "note", "notes",
    "opd", "ipd", "lab", "labs", "rx", "ward", "vitals", "sheet", "consent",
    "scanned", "form", "registration", "billing", "claims", "results", "result",
    "patient", "patients", "index", "export", "exports", "bulk", "deep", "misc",
    "hospital", "clinic", "city", "lifeline", "pathkind", "sanjeevani", "arogya",
    "jeevan", "jyoti", "dhhardoi", "readme", "visit", "visits", "follow", "up",
    "document", "documents", "attachment", "attachments", "referral", "letter",
    "prescriptions", "discharge_summary", "final", "copy", "new", "old",
    "users", "home", "data", "records", "files", "archive", "backup", "backups",
    "uploads", "downloads", "public", "private", "clinical", "medical", "health",
    "fhir", "json", "csv", "xml", "txt", "pdf",
}

FILENAME_TOKEN = re.compile(r"(?<![A-Za-z0-9\u0900-\u097F\u0C00-\u0C7F])([A-Z][a-z][A-Za-z.'’-]*)(?![A-Za-z0-9\u0900-\u097F\u0C00-\u0C7F])")


def _redact_title_tokens(text: str) -> str:
    def repl(m):
        tok = m.group(1)
        if tok.casefold() in SAFE_PATH_WORDS:
            return tok
        return "[PATIENT_NAME]"

    out = FILENAME_TOKEN.sub(repl, text)
    out = re.sub(r"(?:\[PATIENT_NAME\](?:_\[PATIENT_NAME\])+)+", "[PATIENT_NAME]", out)
    return out


def _plausible_name(value: str) -> bool:
    v = value.strip().strip(".,;:()[]{}")
    if not v or len(v) < 2:
        return False
    low = fold(v)
    if low in {"n/a", "na", "none", "null", "unknown", "not applicable", "-", "--"}:
        return False
    if re.search(r"[0-9]", v):
        return False
    if not re.search(r"[A-Za-z\u0900-\u097F\u0C00-\u0C7F]", v):
        return False
    if _contains_doctor_word(v) or _contains_org_word(v):
        return False
    if any(tok in MEDICAL_COMPLAINTS for tok in re.split(r"[\s_]+", low) if tok):
        return False
    return True


def collect_doctor_names(text: str, memory: Memory) -> None:
    for m in RX_DOCTOR_NAME.finditer(text):
        memory.add_doctor(m.group(1))


def prepare_text_memory(text: str, memory: Memory) -> None:
    """First pass: learn PII values so later mentions elsewhere in the file go too."""
    for m in RX_ADDRESS_LABEL.finditer(text):
        collect_address(m.group(1), memory)
    for m in RX_REL_LABEL.finditer(text):
        name = m.group(1)
        if re.match(r"(?is)\s*c\s*/\s*o\b", m.group(0)):
            toks = re.findall(r"[^\s]+", name)
            if len(toks) < 2 and (len(name) < 4 or fold(name) in MEDICAL_COMPLAINTS):
                continue
        memory.add(name, "RELATIVE_NAME")
    for s, e, typ, _prio in collect_name_spans(text, memory):
        memory.add(text[s:e], typ)
    collect_doctor_names(text, memory)
    for s, e, typ, surface in find_identifiers(text):
        memory.add(surface, typ)


def clean_text(text: str, memory: Memory | None = None) -> tuple[str, Counter]:
    """Redact PII in free text while leaving clinical content untouched."""
    counts = Counter()
    if memory is None:
        memory = Memory()
    if not text:
        return text, counts

    # 1. Labelled addresses (keep tehsil/district, hide house/village/locality/PIN).
    def _addr(m):
        cleaned, c = redact_address(m.group(1), memory)
        counts.update(c)
        prefix = m.group(0)[: m.start(1) - m.start(0)]
        return prefix + cleaned

    text = RX_ADDRESS_LABEL.sub(_addr, text)

    # 2. Labelled dates of birth.
    src = ascii_digits(text)
    dob_spans = [(m.start(1), m.end(1), "[DOB]", 100) for m in RX_DOB_LABEL.finditer(src)]
    if dob_spans:
        text, c = _apply_custom(text, dob_spans)
        counts.update(c)

    # 3. Identifier patterns.
    ids = find_identifiers(text)
    if ids:
        text, c = _apply_custom(
            text, [(s, e, PLACEHOLDER[t], 90) for s, e, t, _ in ids]
        )
        counts.update(c)

    # 4. Contextual names (labels, honourifics, relations, senders, witnesses).
    spans = resolve_spans(collect_name_spans(text, memory))
    if spans:
        text, c = apply_span_replacements(text, spans)
        counts.update(c)

    # 5. Repeated mentions learned from explicit fields elsewhere in this file.
    text, c = memory.apply(text)
    counts.update(c)
    return text, counts


# --------------------------------------------------------------------------- value cleaning

_ROLE_TYPE = {
    "patient_name": "PATIENT_NAME",
    "relative_name": "RELATIVE_NAME",
    "phone": "PHONE",
    "aadhaar": "AADHAAR",
    "abha": "ABHA_NUMBER",
    "pan": "PAN",
    "email": "EMAIL",
    "mrn": "MRN",
    "insurance": "INSURANCE_ID",
    "pin": "PIN",
    "village": "VILLAGE",
    "locality": "LOCALITY",
    "landmark": "LANDMARK",
    "house": "HOUSE",
    "dob": "DOB",
}
_ID_ROLES = {
    "phone", "aadhaar", "abha", "pan", "email", "mrn", "insurance", "pin", "dob",
}
_PLACE_ROLES = {"village", "locality", "landmark", "house"}
_SAFE_ID_KEYS = {
    "bill_no", "sample_id", "visit_id", "trip", "package_code", "loinc", "code",
    "system", "reference", "fullurl", "id", "profile", "url", "uri", "status",
    "type", "category", "display", "title", "text", "version", "sequence",
    "amount", "amount_inr", "duration", "distance", "bed", "bed_no", "ward",
    "room", "route", "unit", "range", "ref_range", "reference_range", "result",
    "value", "test", "drug", "procedure", "package", "department", "hospital",
}
_PATH_KEYS = {
    "source_path", "file_path", "path", "filename", "file_name", "source_file",
    "document_path", "location", "file", "source",
    "exported_from", "imported_from", "origin_path", "orig_file",
    "original_file", "original_path", "attachment_path", "archive_path",
}
_B64_KEYS = {
    "data", "payload", "content", "attachment_data", "base64",
    "encoded_data", "raw_data", "attachment_content", "document_data",
}


def _apply_memory_with_underscores(value: str, memory: Memory) -> str:
    if not value or not memory.items:
        return value
    # Temporarily replace '_' with spaces if helpful, or match full/token values on _ boundaries
    normed = value.replace("_", " ")
    cleaned, _ = memory.apply(normed)
    if cleaned != normed:
        # Preserve original separator where untouched; return space/cleaned when modified
        parts = re.split(r"(_+)", value)
        for idx in range(0, len(parts), 2):
            seg = parts[idx]
            if seg:
                cseg, _ = memory.apply(seg)
                parts[idx] = cseg
        rejoined = "".join(parts)
        if rejoined != value:
            return rejoined
        return cleaned
    return value


def clean_path_value(value: str, memory: Memory | None = None) -> str:
    ids = find_identifiers(value)
    if ids:
        value, _ = _apply_custom(value, [(s, e, PLACEHOLDER[t], 100) for s, e, t, _ in ids])
    if memory is not None and memory.items:
        value, _ = memory.apply(value)
        value = _apply_memory_with_underscores(value, memory)
    if "/" not in value and "\\" not in value:
        if "." in value or "_" in value:
            return clean_filename_segment(value, is_file=("." in value))
        return value
    parts = re.split(r"([\\/]+)", value)
    for i in range(0, len(parts), 2):
        seg = parts[i]
        if not seg:
            continue
        is_file = "." in seg.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
        parts[i] = clean_filename_segment(seg, is_file=is_file)
    return "".join(parts)


def _clean_guardian_contact(value: str, memory: Memory) -> tuple[str, Counter]:
    counts = Counter()
    cleaned = value
    ids = find_identifiers(cleaned)
    if ids:
        cleaned, c = _apply_custom(cleaned, [(s, e, PLACEHOLDER[t], 100) for s, e, t, _ in ids])
        counts.update(c)
    else:
        digits = re.sub(r"\D", "", ascii_digits(cleaned))
        if digits and not re.search(r"[A-Za-z\u0900-\u097F\u0C00-\u0C7F]", cleaned):
            counts["PHONE"] += 1
            return "[PHONE]", counts
    cleaned, mc = memory.apply(cleaned)
    counts.update(mc)
    # Redact any remaining name-like portion outside placeholders
    segs = re.split(r"(\[[A-Z_]+\]|[,;|/()\-:]+)", cleaned)
    out = []
    for seg in segs:
        if not seg or seg.startswith("[") or re.fullmatch(r"[,;|/()\-:\s]+", seg):
            out.append(seg)
            continue
        st = seg.strip()
        if _plausible_name(st):
            counts["RELATIVE_NAME"] += 1
            lead = seg[: len(seg) - len(seg.lstrip())]
            trail = seg[len(seg.rstrip()):]
            out.append(f"{lead}[RELATIVE_NAME]{trail}")
        else:
            out.append(seg)
    return "".join(out), counts


def clean_value(value: str, role: str, memory: Memory) -> tuple[str, Counter]:
    counts = Counter()
    if not isinstance(value, str) or value == "":
        return value, counts
    if role in ("doctor", "keep", "age", "gender", "date", "district"):
        return value, counts
    if role == "tehsil":
        counts["TEHSIL"] += 1
        return "[TEHSIL]", counts
    if role == "guardian_contact":
        return _clean_guardian_contact(value, memory)
    if role in ("patient_name", "relative_name"):
        if _plausible_name(value):
            typ = _ROLE_TYPE[role]
            counts[typ] += 1
            return PLACEHOLDER[typ], counts
        return clean_text(value, memory)
    if role == "address":
        return redact_address(value, memory)
    if role == "path":
        cleaned = clean_path_value(value, memory)
        if cleaned != value:
            counts["PATH"] += 1
        return cleaned, counts
    if role in _ROLE_TYPE:
        typ = _ROLE_TYPE[role]
        if role == "aadhaar" and re.search(r"[Xx*]", value):
            typ = "AADHAAR_MASKED"
        elif role == "abha" and "@" in value:
            typ = "ABHA_ADDRESS"
        elif role == "dob" and not re.search(r"[0-9]", ascii_digits(value)):
            return clean_text(value, memory)
        counts[typ] += 1
        return PLACEHOLDER[typ], counts
    # Clinical/free/unknown: scan for embedded identifiers and names, keep the text.
    return clean_text(value, memory)


# Column-descriptor words that are schema metadata, not PII values.
_HEADER_DESCRIPTOR = {
    "patient", "name", "patient_name", "patientname", "full_name", "fullname",
    "first_name", "firstname", "last_name", "lastname", "given_name", "family_name",
    "surname", "naam", "age", "umar", "aayu", "years", "age_sex", "age_years",
    "gender", "sex", "ling", "male", "female", "dob", "date_of_birth", "birth_date",
    "birthdate", "born", "d_o_b", "address", "pata", "addr", "street", "line",
    "house", "house_no", "h_no", "hno", "makan_no", "building", "flat_no", "door_no",
    "plot_no", "room_no", "d_no", "village", "village_name", "gaon", "gram", "city",
    "town", "locality", "locality", "mohalla", "area", "colony", "basti", "sector",
    "block", "landmark", "near", "opposite", "direction", "pin", "pin_code", "pincode",
    "postal_code", "zip", "zipcode", "zip_code", "phone", "mobile", "mobile_no", "mob",
    "contact", "contact_no", "telephone", "tel", "cell", "email", "email_id", "e_mail",
    "mail", "mrn", "uhid", "patient_id", "patientid", "reg_no", "registration_no",
    "registration_number", "ipd_no", "ip_no", "admission_no", "hospital_id",
    "patient_ref", "hospital_no", "cr_no", "visit_no", "ipd", "uhid_no",
    "pmjay_id", "policy_no", "policy_number", "insurance_id", "insurance_no",
    "payer_policy", "claim_id", "tpa_id", "policy", "insurance", "pmjay",
    "bill_no", "sample_id", "visit_id", "trip", "package_code", "test", "drug",
    "procedure", "package", "department", "hospital", "ward", "bed", "bed_no",
    "amount", "amount_inr", "status", "result", "unit", "ref_range", "reference_range",
    "range", "value", "code", "system", "loinc", "category", "schedule", "form",
    "type", "class", "route", "eye", "od", "os", "va", "blood_group", "height", "weight",
    "bmi", "spo2", "pulse", "temp", "temperature", "bp", "diagnosis", "diagnosis_code",
    "complaints", "complaint", "history", "medication", "dose", "strength", "frequency",
    "duration", "vitals", "vital", "lab", "lab_test", "notes", "remark", "remarks",
    "findings", "impression", "report", "reason", "purpose", "details", "advice",
    "course", "investigation", "investigations", "allergy", "allergies", "immunisation",
    "immunization", "follow_up", "prognosis", "time", "from", "to", "remarks",
    "payment", "payer", "claim_status", "sample_id", "duration_min", "distance",
    "travel", "outcome", "severity", "title", "display", "text", "given", "family",
    "source_path", "file_path", "path", "filename", "file_name", "source_file",
    "document_path", "location", "file", "source", "id", "status", "version",
    "sequence", "reference", "fullurl", "url", "uri", "profile",
}


def _redact_header_name_tokens(cell: str) -> str:
    """Redact plausible name tokens left inside a header cell (e.g. 'JJH-0077112 Zainab')."""
    tokens = re.findall(r"[^\s\-_/]+|\s+|[-_/]+", cell)
    out = []
    for tok in tokens:
        if re.fullmatch(r"\s+|[-_/]+", tok):
            out.append(tok)
            continue
        t = tok.strip(".,;:()[]{}")
        if re.fullmatch(r"[A-Z][A-Za-z.'’-]+", t) and t.casefold() not in _HEADER_DESCRIPTOR:
            out.append("[PATIENT_NAME]")
        else:
            out.append(tok)
    return "".join(out)


def clean_header_cell(cell: str, memory: Memory) -> tuple[str, Counter]:
    counts = Counter()
    if not cell:
        return cell, counts
    key = fold(cell.strip().strip("\ufeff"))
    if key in _HEADER_DESCRIPTOR:
        return cell, counts
    cleaned, c = clean_text(cell, memory)
    counts.update(c)
    if cleaned != cell:
        cleaned = _redact_header_name_tokens(cleaned)
    return cleaned, counts


def clean_filename_segment(segment: str, is_file: bool = False) -> str:
    import os
    stem, ext = (segment, "")
    if is_file:
        stem, ext = os.path.splitext(segment)
    ids = find_identifiers(stem)
    if ids:
        stem, _ = _apply_custom(stem, [(s, e, PLACEHOLDER[t], 100) for s, e, t, _ in ids])
    if re.search(r"\d{5,}", stem) and (
        FILENAME_TOKEN.search(stem) or "[PATIENT_NAME]" in stem or "[RELATIVE_NAME]" in stem
    ):
        stem = re.sub(r"\d{5,}", "[MRN]", stem)
    stem = _redact_title_tokens(stem)
    return stem + ext


def clean_rel_path(rel: str, unique_tag: str = "") -> str:
    import os
    parts = rel.split("/")
    for i, seg in enumerate(parts):
        parts[i] = clean_filename_segment(seg, is_file=(i == len(parts) - 1))
    cleaned = "/".join(parts)
    if cleaned != rel and unique_tag:
        stem, ext = os.path.splitext(cleaned)
        cleaned = f"{stem}_{unique_tag}{ext}"
    return cleaned


# --------------------------------------------------------------------------- JSON

def _system_role(system: str) -> str:
    s = fold(system)
    if any(x in s for x in ("uhid", "mrn", "ipd", "opd", "medical record", "patient/")):
        return "mrn"
    if any(x in s for x in ("aadhaar", "aadhar", "uidai")):
        return "aadhaar"
    if any(x in s for x in ("abha", "abdm", "healthid")):
        return "abha"
    if any(x in s for x in ("phone", "mobile", "sms", "telecom")):
        return "phone"
    if "mailto" in s or "email" in s:
        return "email"
    return ""


def _member_role(obj: dict, key: str, path: list[str]) -> str:
    parent = key_norm(path[-1]) if path else ""
    role = classify_key(key, parent)
    kk = key_norm(key)
    norm_path = [key_norm(p) for p in path]
    if kk in {"value", "line", "text", "display", "given", "family", "name"}:
        system = obj.get("system")
        if isinstance(system, str):
            sr = _system_role(system)
            if sr:
                return sr
    if kk == "value" and "identifier" in norm_path:
        val = obj.get("value")
        if isinstance(val, str) and re.fullmatch(
            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", val.strip(), re.I
        ):
            return "keep"
        return "mrn"
    if kk == "line" and any("address" in s for s in path):
        return "address"
    if kk == "city":
        return "village"
    if kk == "postalcode":
        return "pin"
    if kk in {"district", "state", "country"}:
        return "keep"
    if kk in _PATH_KEYS:
        return "path"
    if kk in _SAFE_ID_KEYS and role not in {"patient_name", "relative_name"}:
        return "keep"
    return role


def _key_role(key: str, path: list[str]) -> str | None:
    ids = find_identifiers(key)
    if ids:
        for s, e, typ, _surface in ids:
            if s == 0 and e == len(key):
                return {
                    "PHONE": "phone", "AADHAAR": "aadhaar", "AADHAAR_MASKED": "aadhaar",
                    "ABHA_NUMBER": "abha", "PAN": "pan", "EMAIL": "email", "MRN": "mrn",
                    "INSURANCE_ID": "insurance",
                }.get(typ)
    parent = key_norm(path[-1]) if path else ""
    if parent in {
        "by_name", "names", "patient_names", "patients_by_name", "name_index",
        "patient_map", "patients_map", "name_map", "records_by_name",
        "index_by_name", "patient_index", "patient_dict", "patient_lookup",
    }:
        if _plausible_name(key):
            return "patient_name"
    if parent in {"by_uhid", "by_mrn", "uhid_index", "mrn_index"}:
        return "mrn"
    return None


def _unique(base: str, used: set[str]) -> str:
    if base not in used:
        return base
    i = 2
    while f"{base}_{i}" in used:
        i += 1
    return f"{base}_{i}"


def clean_json_key(key: str, path: list[str], used: set[str]) -> tuple[str, Counter]:
    counts = Counter()
    role = _key_role(key, path)
    if not role:
        return key, counts
    typ = _ROLE_TYPE[role]
    counts[typ] += 1
    return _unique(PLACEHOLDER[typ], used), counts


def _decode_b64_text(value: str, min_len: int = 24) -> str | None:
    compact = "".join(value.split())
    if len(compact) < min_len or len(compact) % 4 != 0:
        return None
    if not re.fullmatch(r"[A-Za-z0-9+/=]+", compact):
        return None
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text:
        return None
    printable = sum(ch.isprintable() or ch in "\n\r\t" for ch in text)
    if printable / len(text) < 0.95:
        return None
    return text


def collect_json(obj, path: list[str], memory: Memory) -> None:
    if isinstance(obj, dict):
        rt = obj.get("resourceType")
        if rt in ("Practitioner", "Organization"):
            if rt == "Practitioner":
                for nm in obj.get("name") or []:
                    if isinstance(nm, dict) and isinstance(nm.get("text"), str):
                        memory.add_doctor(nm["text"])
            return
        for k, v in obj.items():
            krole = _key_role(k, path)
            if krole == "patient_name" and _plausible_name(k):
                memory.add(k, "PATIENT_NAME")
            elif krole == "mrn":
                memory.add(k, "MRN")
            role = _member_role(obj, k, path)
            if isinstance(v, str):
                typ = _ROLE_TYPE.get(role)
                if role in ("patient_name", "relative_name"):
                    if _plausible_name(v):
                        memory.add(v, typ)
                elif role == "guardian_contact":
                    for _, _, idt, surf in find_identifiers(v):
                        memory.add(surf, idt)
                    rem = re.sub(r"[0-9+\-().,]+", " ", v).strip()
                    if _plausible_name(rem):
                        memory.add(rem, "RELATIVE_NAME")
                elif role == "doctor":
                    memory.add_doctor(v)
                elif role == "address":
                    collect_address(v, memory)
                elif role in _PLACE_ROLES:
                    memory.add(v, typ, "place")
                elif role in _ID_ROLES and typ:
                    if role != "dob":
                        memory.add(v, typ)
                elif role in ("free", "unknown", "clinical", "path"):
                    if key_norm(k) not in _SAFE_ID_KEYS:
                        prepare_text_memory(v, memory)
            elif isinstance(v, int) and not isinstance(v, bool) and role in _ID_ROLES:
                typ = _ROLE_TYPE.get(role)
                if typ and role != "dob":
                    memory.add(str(v), typ)
            if key_norm(k) in _B64_KEYS and isinstance(v, str):
                decoded = _decode_b64_text(v, min_len=12)
                if decoded:
                    prepare_text_memory(decoded, memory)
            collect_json(v, path + [k], memory)
    elif isinstance(obj, list):
        for v in obj:
            collect_json(v, path, memory)


def clean_json(obj, path: list[str], memory: Memory) -> tuple[object, Counter]:
    counts = Counter()
    if isinstance(obj, dict):
        if obj.get("resourceType") in ("Practitioner", "Organization"):
            import copy
            return copy.deepcopy(obj), counts
        used: set[str] = set()
        out = {}
        parent = key_norm(path[-1]) if path else ""
        for k, v in obj.items():
            nk, kc = clean_json_key(k, path, used)
            counts.update(kc)
            used.add(nk)
            role = _member_role(obj, k, path)
            if key_norm(k) in _B64_KEYS and isinstance(v, str):
                decoded = _decode_b64_text(v, min_len=12)
                if decoded:
                    cleaned, c = clean_text(decoded, memory)
                    counts.update(c)
                    out[nk] = (
                        base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
                        if cleaned != decoded
                        else v
                    )
                    continue
            if isinstance(v, str):
                if (
                    key_norm(k) == "birthdate"
                    and obj.get("resourceType") == "Patient"
                    and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v.strip())
                ):
                    import datetime as _dt
                    try:
                        y, m, d = (int(x) for x in v.strip().split("-"))
                        _dt.date(y, m, d)
                        out[nk] = v.strip()[:4]
                        counts["DOB"] += 1
                        continue
                    except ValueError:
                        pass
                cleaned, c = clean_value(v, role, memory)
                counts.update(c)
                out[nk] = cleaned
            elif isinstance(v, list):
                items = []
                for item in v:
                    if isinstance(item, str):
                        ikey_role = classify_key(k, parent)
                        cleaned, c = clean_value(item, ikey_role, memory)
                        counts.update(c)
                        items.append(cleaned)
                    elif isinstance(item, (dict, list)):
                        cleaned, c = clean_json(item, path + [k], memory)
                        counts.update(c)
                        items.append(cleaned)
                    else:
                        items.append(item)
                out[nk] = items
            elif isinstance(v, dict):
                cleaned, c = clean_json(v, path + [k], memory)
                counts.update(c)
                out[nk] = cleaned
            elif isinstance(v, int) and not isinstance(v, bool) and role in (
                "aadhaar", "phone", "abha", "mrn", "insurance", "pan", "pin"
            ):
                typ = _ROLE_TYPE[role]
                counts[typ] += 1
                out[nk] = PLACEHOLDER[typ]
            else:
                out[nk] = v  # numbers, booleans, null unchanged
        return out, counts
    if isinstance(obj, list):
        items = []
        for v in obj:
            if isinstance(v, str):
                cleaned, c = clean_text(v, memory)
            elif isinstance(v, (dict, list)):
                cleaned, c = clean_json(v, path, memory)
            else:
                cleaned, c = v, Counter()
            counts.update(c)
            items.append(cleaned)
        return items, counts
    return obj, counts


# --------------------------------------------------------------------------- per-cell collection (CSV first pass)

_CELL_ROLE_TYPE = {
    "patient_name": "PATIENT_NAME", "relative_name": "RELATIVE_NAME",
    "phone": "PHONE", "aadhaar": "AADHAAR", "abha": "ABHA_NUMBER",
    "pan": "PAN", "email": "EMAIL", "mrn": "MRN", "insurance": "INSURANCE_ID",
    "pin": "PIN", "village": "VILLAGE", "locality": "LOCALITY",
    "landmark": "LANDMARK", "house": "HOUSE", "dob": "DOB",
}


def _collect_cell(value: str, role: str, memory: Memory) -> None:
    """Learn explicit PII from a structured cell so later mentions are redacted too."""
    if not isinstance(value, str) or value == "":
        return
    if role == "doctor":
        memory.add_doctor(value)
        return
    if role in ("keep", "age", "gender", "date", "clinical"):
        return
    if role == "guardian_contact":
        for _, _, idt, surf in find_identifiers(value):
            memory.add(surf, idt)
        rem = re.sub(r"[0-9+\-().,]+", " ", value).strip()
        if _plausible_name(rem):
            memory.add(rem, "RELATIVE_NAME")
        return
    if role == "address":
        collect_address(value, memory)
        return
    if role in _PLACE_ROLES:
        memory.add(value, _CELL_ROLE_TYPE[role], "place")
        return
    if role in _CELL_ROLE_TYPE:
        typ = _CELL_ROLE_TYPE[role]
        if role == "aadhaar" and re.search(r"[Xx*]", value):
            typ = "AADHAAR_MASKED"
        elif role == "abha" and "@" in value:
            typ = "ABHA_ADDRESS"
        memory.add(value, typ)
        return
    # free / unknown: scan for embedded identifiers & names without destroying the cell.
    prepare_text_memory(value, memory)

