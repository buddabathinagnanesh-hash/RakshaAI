#!/usr/bin/env python3
"""RakshaAI Phase 5C - Lightweight offline FHIR R4 structural validator.

Validates the structural subset required by SPEC.md and SCORING.md:
  - Recognized FHIR R4 resource types and resource id syntax
  - Bundle type, entry structure, and fullUrl syntax
  - Required core elements & status value sets per supported resource type
  - Valid FHIR R4 date (birthDate, etc.), dateTime, and instant calendar/tz syntax
  - Strict base64 attachment validation (DocumentReference.content[*].attachment.data, Binary.data)
  - Intra-Bundle reference resolution (including urn:uuid: and #contained) and relationship types

Does NOT claim complete full FHIR R4 specification / external terminology-server conformance.
"""
from __future__ import annotations

import base64
import binascii
import datetime as dt
import re

SUPPORTED_RESOURCE_TYPES = {
    "Bundle",
    "Composition",
    "Patient",
    "Practitioner",
    "PractitionerRole",
    "Organization",
    "Encounter",
    "Condition",
    "Observation",
    "MedicationRequest",
    "MedicationStatement",
    "MedicationDispense",
    "MedicationAdministration",
    "Medication",
    "Procedure",
    "DocumentReference",
    "DiagnosticReport",
    "AllergyIntolerance",
    "Immunization",
    "Location",
    "ServiceRequest",
    "CarePlan",
    "Specimen",
    "RelatedPerson",
    "Device",
    "Group",
    "Binary",
}

_BUNDLE_TYPES = {
    "document",
    "message",
    "transaction",
    "transaction-response",
    "batch",
    "batch-response",
    "history",
    "searchset",
    "collection",
}

_GENDERS = {"male", "female", "other", "unknown"}
_COMPOSITION_STATUS = {"preliminary", "final", "amended", "entered-in-error"}
_ENCOUNTER_STATUS = {
    "planned", "arrived", "triaged", "in-progress", "onleave",
    "finished", "cancelled", "entered-in-error", "unknown",
}
_OBSERVATION_STATUS = {
    "registered", "preliminary", "final", "amended", "corrected",
    "cancelled", "entered-in-error", "unknown",
}
_MEDREQ_STATUS = {
    "active", "on-hold", "cancelled", "completed", "entered-in-error",
    "stopped", "draft", "unknown",
}
_MEDREQ_INTENT = {
    "proposal", "plan", "order", "original-order", "reflex-order",
    "filler-order", "instance-order", "option",
}
_PROCEDURE_STATUS = {
    "preparation", "in-progress", "not-done", "on-hold", "stopped",
    "completed", "entered-in-error", "unknown",
}
_DOCREF_STATUS = {"current", "superseded", "entered-in-error"}

_RX_FHIR_ID = re.compile(r"^[A-Za-z0-9\-.]{1,64}$")
_RX_FHIR_DATE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")
_RX_FHIR_INSTANT = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(Z|[+-](\d{2}):(\d{2}))$"
)
_RX_UUID_REF = re.compile(
    r"^urn:uuid:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def is_valid_fhir_date(value: object) -> bool:
    if not isinstance(value, str):
        return False
    m = _RX_FHIR_DATE.fullmatch(value.strip())
    if not m:
        return False
    y = int(m.group(1))
    if not (1800 <= y <= 2100):
        return False
    if m.group(2) is None:
        return True
    mo = int(m.group(2))
    if not (1 <= mo <= 12):
        return False
    if m.group(3) is None:
        return True
    day = int(m.group(3))
    try:
        dt.date(y, mo, day)
        return True
    except ValueError:
        return False


def is_valid_fhir_instant(value: object) -> bool:
    if not isinstance(value, str):
        return False
    m = _RX_FHIR_INSTANT.fullmatch(value.strip())
    if not m:
        return False
    y, mo, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6))
    if not (1800 <= y <= 2100):
        return False
    try:
        dt.date(y, mo, day)
    except ValueError:
        return False
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 60):
        return False
    tz = m.group(7)
    if tz != "Z":
        tzh, tzm = int(m.group(8)), int(m.group(9))
        if tzh > 14 or tzm > 59 or (tzh == 14 and tzm != 0):
            return False
    return True


def is_valid_fhir_datetime(value: object) -> bool:
    return is_valid_fhir_date(value) or is_valid_fhir_instant(value)


def is_valid_base64_data(value: object) -> bool:
    if not isinstance(value, str):
        return False
    compact = "".join(value.split())
    if not compact or len(compact) % 4 != 0:
        return False
    try:
        base64.b64decode(compact, validate=True)
        return True
    except (binascii.Error, ValueError):
        return False


def _validate_period(period: object) -> None:
    if not isinstance(period, dict):
        raise ValueError("invalid_fhir_structure")
    for k in ("start", "end"):
        if k in period and period[k] is not None:
            if not is_valid_fhir_datetime(period[k]):
                raise ValueError("invalid_fhir_datetime")


def _validate_common_resource(res: dict) -> str:
    rt = res.get("resourceType")
    if not isinstance(rt, str) or rt not in SUPPORTED_RESOURCE_TYPES:
        raise ValueError("invalid_fhir_resource_type")
    if "id" in res:
        rid = res["id"]
        if not isinstance(rid, str) or not _RX_FHIR_ID.fullmatch(rid):
            raise ValueError("invalid_fhir_id")
    meta = res.get("meta")
    if meta is not None:
        if not isinstance(meta, dict):
            raise ValueError("invalid_fhir_structure")
        if "lastUpdated" in meta and meta["lastUpdated"] is not None:
            if not is_valid_fhir_instant(meta["lastUpdated"]):
                raise ValueError("invalid_fhir_instant")
    return rt


def _validate_single_resource(res: dict) -> None:
    rt = _validate_common_resource(res)

    if rt == "Patient":
        if "birthDate" in res and res["birthDate"] is not None:
            if not is_valid_fhir_date(res["birthDate"]):
                raise ValueError("invalid_fhir_birthdate")
        if "gender" in res and res["gender"] is not None:
            if not isinstance(res["gender"], str) or res["gender"] not in _GENDERS:
                raise ValueError("invalid_fhir_structure")
        if "deceasedDateTime" in res and res["deceasedDateTime"] is not None:
            if not is_valid_fhir_datetime(res["deceasedDateTime"]):
                raise ValueError("invalid_fhir_datetime")

    elif rt == "Practitioner":
        if "gender" in res and res["gender"] is not None:
            if not isinstance(res["gender"], str) or res["gender"] not in _GENDERS:
                raise ValueError("invalid_fhir_structure")
        if "birthDate" in res and res["birthDate"] is not None:
            if not is_valid_fhir_date(res["birthDate"]):
                raise ValueError("invalid_fhir_birthdate")

    elif rt == "Organization":
        has_name = isinstance(res.get("name"), str) and bool(res["name"].strip())
        has_ident = isinstance(res.get("identifier"), list) and len(res["identifier"]) > 0
        has_id = isinstance(res.get("id"), str) and bool(res["id"].strip())
        if not (has_name or has_ident or has_id):
            raise ValueError("invalid_fhir_structure")

    elif rt == "Composition":
        if res.get("status") not in _COMPOSITION_STATUS:
            raise ValueError("invalid_fhir_structure")
        if not isinstance(res.get("type"), dict):
            raise ValueError("invalid_fhir_structure")
        if not is_valid_fhir_datetime(res.get("date")):
            raise ValueError("invalid_fhir_datetime")
        if not isinstance(res.get("author"), list) or not res["author"]:
            raise ValueError("invalid_fhir_structure")
        if not isinstance(res.get("title"), str) or not res["title"].strip():
            raise ValueError("invalid_fhir_structure")

    elif rt == "Encounter":
        if res.get("status") not in _ENCOUNTER_STATUS:
            raise ValueError("invalid_fhir_structure")
        if not isinstance(res.get("class"), dict):
            raise ValueError("invalid_fhir_structure")
        if "period" in res and res["period"] is not None:
            _validate_period(res["period"])

    elif rt == "Condition":
        if not isinstance(res.get("subject"), dict):
            raise ValueError("invalid_fhir_structure")
        for dk in ("recordedDate", "onsetDateTime", "abatementDateTime"):
            if dk in res and res[dk] is not None and not is_valid_fhir_datetime(res[dk]):
                raise ValueError("invalid_fhir_datetime")
        for pk in ("onsetPeriod", "abatementPeriod"):
            if pk in res and res[pk] is not None:
                _validate_period(res[pk])

    elif rt == "Observation":
        if res.get("status") not in _OBSERVATION_STATUS:
            raise ValueError("invalid_fhir_structure")
        if not isinstance(res.get("code"), dict):
            raise ValueError("invalid_fhir_structure")
        if "effectiveDateTime" in res and res["effectiveDateTime"] is not None:
            if not is_valid_fhir_datetime(res["effectiveDateTime"]):
                raise ValueError("invalid_fhir_datetime")
        if "effectivePeriod" in res and res["effectivePeriod"] is not None:
            _validate_period(res["effectivePeriod"])
        if "issued" in res and res["issued"] is not None:
            if not is_valid_fhir_instant(res["issued"]):
                raise ValueError("invalid_fhir_instant")

    elif rt == "MedicationRequest":
        if res.get("status") not in _MEDREQ_STATUS or res.get("intent") not in _MEDREQ_INTENT:
            raise ValueError("invalid_fhir_structure")
        if not isinstance(res.get("subject"), dict):
            raise ValueError("invalid_fhir_structure")
        if not (isinstance(res.get("medicationCodeableConcept"), dict) or isinstance(res.get("medicationReference"), dict)):
            raise ValueError("invalid_fhir_structure")
        if "authoredOn" in res and res["authoredOn"] is not None:
            if not is_valid_fhir_datetime(res["authoredOn"]):
                raise ValueError("invalid_fhir_datetime")

    elif rt == "Procedure":
        if res.get("status") not in _PROCEDURE_STATUS:
            raise ValueError("invalid_fhir_structure")
        if not isinstance(res.get("subject"), dict):
            raise ValueError("invalid_fhir_structure")
        if "performedDateTime" in res and res["performedDateTime"] is not None:
            if not is_valid_fhir_datetime(res["performedDateTime"]):
                raise ValueError("invalid_fhir_datetime")
        if "performedPeriod" in res and res["performedPeriod"] is not None:
            _validate_period(res["performedPeriod"])

    elif rt == "DocumentReference":
        if res.get("status") not in _DOCREF_STATUS:
            raise ValueError("invalid_fhir_structure")
        content = res.get("content")
        if not isinstance(content, list) or not content:
            raise ValueError("invalid_fhir_structure")
        for item in content:
            if not isinstance(item, dict) or not isinstance(item.get("attachment"), dict):
                raise ValueError("invalid_fhir_structure")
            att = item["attachment"]
            if "data" in att and att["data"] is not None:
                if not is_valid_base64_data(att["data"]):
                    raise ValueError("invalid_fhir_base64")
            elif not (isinstance(att.get("url"), str) and att["url"].strip()):
                raise ValueError("invalid_fhir_structure")
        if "date" in res and res["date"] is not None:
            if not is_valid_fhir_datetime(res["date"]):
                raise ValueError("invalid_fhir_datetime")

    elif rt == "Binary":
        if "data" in res and res["data"] is not None:
            if not is_valid_base64_data(res["data"]):
                raise ValueError("invalid_fhir_base64")

    # Recursively check contained resources and nested attachments/periods
    contained = res.get("contained")
    if contained is not None:
        if not isinstance(contained, list):
            raise ValueError("invalid_fhir_structure")
        for cr in contained:
            if not isinstance(cr, dict):
                raise ValueError("invalid_fhir_structure")
            _validate_single_resource(cr)


def _walk_check_references(
    node: object,
    parent_key: str,
    bundle_targets: dict[str, str] | None,
    contained_targets: dict[str, str],
) -> None:
    if isinstance(node, dict):
        if "reference" in node:
            ref = node["reference"]
            if not isinstance(ref, str) or not ref.strip():
                raise ValueError("dangling_fhir_reference")
            ref_s = ref.strip()
            target_rt: str | None = None
            if ref_s.startswith("#"):
                cid = ref_s[1:]
                if cid not in contained_targets:
                    raise ValueError("dangling_fhir_reference")
                target_rt = contained_targets[cid]
            elif bundle_targets is not None:
                if ref_s not in bundle_targets:
                    raise ValueError("dangling_fhir_reference")
                target_rt = bundle_targets[ref_s]

            if target_rt is not None:
                if parent_key == "subject" and target_rt not in {"Patient", "Group", "Device", "Location"}:
                    raise ValueError("invalid_fhir_relationship")
                if parent_key == "encounter" and target_rt != "Encounter":
                    raise ValueError("invalid_fhir_relationship")
                if parent_key == "serviceProvider" and target_rt != "Organization":
                    raise ValueError("invalid_fhir_relationship")
                if parent_key == "author" and target_rt not in {
                    "Practitioner", "PractitionerRole", "Organization", "Patient", "Device", "RelatedPerson"
                }:
                    raise ValueError("invalid_fhir_relationship")

        # Validate any nested attachments or periods outside top-level keys
        att = node.get("attachment")
        if isinstance(att, dict) and "data" in att and att["data"] is not None:
            if not is_valid_base64_data(att["data"]):
                raise ValueError("invalid_fhir_base64")
        per = node.get("period")
        if isinstance(per, dict):
            _validate_period(per)

        for k, v in node.items():
            if isinstance(v, (dict, list)):
                _walk_check_references(v, k, bundle_targets, contained_targets)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                _walk_check_references(item, parent_key, bundle_targets, contained_targets)


def validate_fhir_or_raise(obj: object) -> None:
    """Validate a parsed JSON object if it is a FHIR R4 resource or Bundle.

    Raises ValueError(<reason_identifier>) if structurally invalid or references fail to resolve.
    """
    if not isinstance(obj, dict) or "resourceType" not in obj:
        return

    rt = _validate_common_resource(obj)
    if rt != "Bundle":
        _validate_single_resource(obj)
        contained_targets = {
            cr["id"]: cr["resourceType"]
            for cr in (obj.get("contained") or [])
            if isinstance(cr, dict) and isinstance(cr.get("id"), str) and isinstance(cr.get("resourceType"), str)
        }
        _walk_check_references(obj, "", None, contained_targets)
        return

    btype = obj.get("type")
    if btype not in _BUNDLE_TYPES:
        raise ValueError("invalid_fhir_structure")
    if "timestamp" in obj and obj["timestamp"] is not None:
        if not is_valid_fhir_instant(obj["timestamp"]):
            raise ValueError("invalid_fhir_instant")

    entries = obj.get("entry")
    if entries is None:
        if btype == "document":
            raise ValueError("invalid_fhir_structure")
        return
    if not isinstance(entries, list):
        raise ValueError("invalid_fhir_structure")
    if btype == "document" and not entries:
        raise ValueError("invalid_fhir_structure")

    bundle_targets: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("invalid_fhir_structure")
        res = entry.get("resource")
        if not isinstance(res, dict):
            raise ValueError("invalid_fhir_structure")
        _validate_single_resource(res)
        r_type = res["resourceType"]
        if "fullUrl" in entry and entry["fullUrl"] is not None:
            fu = entry["fullUrl"]
            if not isinstance(fu, str) or not fu.strip():
                raise ValueError("invalid_fhir_structure")
            if fu.startswith("urn:uuid:") and not _RX_UUID_REF.fullmatch(fu):
                if len(fu.split("urn:uuid:", 1)[1].strip()) < 4:
                    raise ValueError("invalid_fhir_structure")
            bundle_targets[fu] = r_type
        rid = res.get("id")
        if isinstance(rid, str) and rid:
            bundle_targets[f"{r_type}/{rid}"] = r_type

    for entry in entries:
        res = entry["resource"]
        contained_targets = {
            cr["id"]: cr["resourceType"]
            for cr in (res.get("contained") or [])
            if isinstance(cr, dict) and isinstance(cr.get("id"), str) and isinstance(cr.get("resourceType"), str)
        }
        _walk_check_references(res, "", bundle_targets, contained_targets)
