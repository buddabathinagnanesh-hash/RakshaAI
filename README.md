# RakshaAI — Offline Multilingual Healthcare Privacy Firewall

**Yugaantar DevForge · Track 3: Secret Wards · Team `raksha-ai`**

RakshaAI is an offline, CPU-only, deterministic, LLM-free healthcare privacy firewall built strictly on the Python 3.11+ standard library. It detects and redacts multilingual PII across English, Hindi (Devanagari), Hinglish, and Telugu, links patient records across heterogeneous hospital exports with keyed HMAC pseudonyms, defends against linkage and background-knowledge attacks through collision-aware date shifting and $k$-anonymity generalization, and validates FHIR R4 structural integrity prior to export.

---

## Team & Repository

- **Team Name:** `raksha-ai` (`raksha.toml`)
- **Public GitHub Repository:** https://github.com/buddabathinagnanesh-hash/RakshaAI
- **Models Declared:** **None** — zero LLMs, zero transformers, zero pretrained weights, and zero neural models (`requirements.txt` installs no external packages).

---

## 1. Challenge Objective & Pipeline Architecture

Hospital exports mix CSV, TSV, nested JSON, FHIR R4 Bundles, and clinical notes across `UTF-8`, `UTF-8-BOM`, `UTF-16`, and `cp1252` encodings, multiple Indian scripts, and hidden channels (filenames, CSV headers, JSON dictionary keys, metadata paths, base64 payloads). RakshaAI eliminates personal identifier exposure while preserving diagnoses, medications, dosages, vitals, laboratory results, hospital stay durations, and visit intervals.

```text
  Input Tree (CSV, TSV, JSON, FHIR R4, TXT, malformed/unsupported)
     │
     ▼  Pass 1: Safe Ingestion & FHIR Pre-Validation (main.py, fhir_validator.py)
  ├─ Decode UTF-8-BOM / UTF-16 / UTF-8 / cp1252 (reject corrupt/NUL bytes)
  ├─ Quarantine unsupported, empty, malformed, depth > 200 JSON, invalid FHIR
  └─ Extract identity clues in memory (linker.py) per CSV row, JSON pointer, FHIR, TXT
     │
     ▼  Cross-Script Linkage & Privacy Planning (in memory only)
  ├─ Normalizer (normalizer.py): NFKC, Indic digits, Deva/Telugu -> Latin, phonetic keys
  ├─ Linker (linker.py): Tier 1 strong IDs + O(N) Tier 2 blocking + conflict vetoes
  ├─ Keyed HMAC-SHA256 Pseudonyms: PSN-XXXXXX (main.py)
  └─ Privacy Planner (privacy.py): collision-aware date shifts, (k, condition) & k=5
     │
     ▼  Pass 2: Contextual Redaction & Verified Export (detector.py, main.py, fhir_validator.py)
  ├─ Contextual PII redaction across content + hidden channels; preserve clinical probes
  ├─ Inject PSN-XXXXXX, generalize age/location/dates, re-validate FHIR R4 structure
  └─ Export UTF-8 sanitized/, records.jsonl, and report.json (raksha-report/1)
```

---

## 2. Unique Selling Propositions (USP)

1. **Zero-Dependency, Offline, CPU-Only, LLM-Free Execution:** Built exclusively with Python 3.11+ standard library modules (`ast`-verified zero network imports and zero external runtime packages), avoiding sandbox network flags and setup failures.
2. **Multilingual & Cross-Script Contextual Detection:** Combines specificity-ordered identifier extraction, cross-script support (**English, Hindi/Devanagari, Hinglish, and Telugu**), hidden-channel sanitization (headers, JSON keys, metadata paths, base64 payloads, HMAC-tagged filenames), and medical-meaning guards (`Dr.`/`डॉ.`/`డా.`, dosages `1-0-1`/`BD x 5 days`, `C/O`/`K/C/O`/`H/O` complaints & durations, `ASHA worker`, `Ward N`).
3. **High-Precision Cross-File Patient Linkage:** Replaces brittle full-string similarity with independent token-level name matching and cluster-level demographic/ID `has_conflict()` vetoes, preventing homonym false merges (`Ramesh Kumar` ≠ `Rameshwar Kumar`, shared surnames/phones) while linking cross-script records with $O(N)$ blocking.
4. **Stable Keyed HMAC Pseudonymization:** Issues non-reversible `PSN-XXXXXX` identifiers (Crockford base32 from `HMAC-SHA256(RAKSHA_SECRET, canonical_key)`) stored consistently in both `records.jsonl` and inside every exported record, leaving ambiguous singletons unlinked (`patient: null`).
5. **Measured Privacy–Utility Balance:** Pairs per-patient date shifting (preserving exact visit intervals and inpatient length of stay) with demographic $k = 5$ anonymity (separating linked clusters and unlinked records) and selective `(k, condition)` widening on tight diagnosis cohorts (`freq` 5–6) and rare/elderly clusters (`freq <= 2` or `age >= 80`).
6. **Collision-Aware Deterministic Date Shifting:** Prevents shifted clinical/registration dates from colliding with redacted `DOB` calendar dates inside the same file, eliminating false-positive `DOB` leak detections across arbitrary release secrets.

---

## 3. Core Modules & Collision-Aware Date Shifting

- **Multilingual PII & Chaos Hardening ([`detector.py`](detector.py)):** Specificity-ordered extraction (`ABHA_ADDRESS`, `EMAIL`, `PAN`, `AADHAAR_MASKED`, `ABHA_NUMBER`, `AADHAAR` including Indic digits and integer JSON leaves, `PHONE`, `INSURANCE_ID`, `MRN`) ignores clinical/system code stems (`PROC-`, `CPT-`, `ICD-`, `REC-`, `LAB-`, etc.). Context rules cover Devanagari, Telugu (`\u0C00-\u0C7F`, `రోగి పేరు`, `వయస్సు`, `గారు`), Hindi relationship terminators (`पिता`/`माता`/`पति`/`पत्नी`), multi-line wrapped names, guarded bare labels, JSON keys (`patient_map`), path fields (`source_path`, `exported_from`), base64 attachments (`_B64_KEYS`), and HMAC-tagged filenames.
- **Cross-Script Normalization & Linkage ([`normalizer.py`](normalizer.py), [`linker.py`](linker.py)):** Transliterates Devanagari and Telugu to Latin, builds vowel-anchored Indian phonetic keys, matches via Tier 1 exact IDs and indexed Tier 2 blocks (`_tier2a_blocks`, `nr_blocks`), and enforces conflict vetoes on mismatched Aadhaar/ABHA/PAN/DOB/gender, age drift > 4 years, incompatible names, or conflicting relatives/villages.
- **Collision-Aware Deterministic Date Shifting ([`privacy.py`](privacy.py)):**
  - **Consistent Patient-Level Shifts:** Each patient cluster (and each date-bearing unlinked record) receives one constant non-zero offset `ClusterPrivacyPlan.shift_days` shared across CSV, TSV, JSON, FHIR R4, and TXT exports, preserving exact intervals and hospital stay lengths (`admission_date` ↔ `discharge_date`, `Encounter.period`).
  - **Collision Inventory & Deterministic Retry:** Before assigning shifts in `build_privacy_plans()`, RakshaAI collects redacted `DOB` calendar dates per input file (`file_dobs[orig_rel]`) and shiftable dates per cluster (`cluster_dates[pkey]`), uniting `file_dobs` across all source files touched by that cluster (including duplicate exports). `date_shift_days()` preserves Attempt `0` (`HMAC-SHA256(secret, b"shift|" + key)`); if any `(date + offset)` collides with `file_dobs`, it deterministically tries `shift|{key}|{attempt}` (`attempts 1..64`), followed by an exhaustive deterministic cyclic sweep over `[-180, +180] \ {0}`.
  - **500-Secret Verification Sweep:** Tested on `dev/input` across **500 deterministic secrets** (`audit-probe-1` through `audit-probe-500`) checking `build_privacy_plans()` + both registration CSVs. The legacy shift collided with redacted `DOB` `30/10/2025` on `Mahesh Chauhan` (`row:0`) under 4 secrets (`audit-probe-20`, `274`, `329`, `370`) — triggering `2 / 3,230` leaks in duplicate files — and triggered `164` total cluster-secret retries across `140` distinct secrets overall. With collision-aware retries enabled, **0/500** secrets produced `30/10/2025` collisions (`0` offsets fell outside `[-180, +180]`), and **23/23** full end-to-end subprocess runs (`practice`, `audit-probe-20`, `my-test-secret-123456`, all 7 Mahesh-retry secrets, plus sampled retry secrets) passed `validate_output.py` and `check_dev.py` with **`0 / 3,230`** leaks.
  - **Rare Out-of-Range Fallback Disclosure:** If every non-zero offset in `[-180, +180]` (configured via `date_shift_max_days: 180` in [`config/policy.yaml`](config/policy.yaml)) collides with redacted DOBs in shared files, `date_shift_days()` deterministically steps outside `±180` days (`±(max_days + step)`) to guarantee finite termination and zero DOB collisions. While unseen in realistic corpora (`0 / 500` secrets on `dev/input`), triggering this fallback on contrived dense-DOB inputs exceeds the internal `policy.yaml` bound of `±180` days (and above `±365` days would forfeit `SCORING.md`'s shifted-DOB utility tier).
- **FHIR R4 Offline Structural Validation ([`fhir_validator.py`](fhir_validator.py)):** Pre-ingestion and post-transform checks validate supported R4 `resourceType`s (`27` types), `id` syntax, strict calendar/timezone `date`/`dateTime`/`instant` syntax, strict base64 attachments, required fields/statuses across core clinical resources, and intra-Bundle `urn:uuid:` / `#contained` reference resolution while keeping `Practitioner` and `Organization` resources intact.

---

## 4. Security Design

- **Environment Key Isolation:** `RAKSHA_SECRET` is loaded strictly from the environment variable (`os.environ.get("RAKSHA_SECRET", "")`) in [`main.py`](main.py) and passed in memory to HMAC operations. It is never stored alongside data, config files, logs, reports, or outputs (`check_submission.py --run` verified zero exposure across outputs and logs).
- **Keyed Cryptographic Pseudonymization:** Patient pseudonyms (`PSN-XXXXXX`), file rename tags (`fname|...`), and date-shift seeds (`shift|...`) are derived via `HMAC-SHA256(RAKSHA_SECRET, ...)` rather than plain hashing, preventing dictionary inversion (`A6`) and ensuring unlinkability across secrets (`A7`).
- **Volatile In-Memory Intermediates (Zero Disk Temp Files):** Pass 1 parses documents into volatile Python memory (`parsed_docs`, `all_clues`) and Pass 2 writes only sanitized UTF-8 outputs directly to `{output}/`. The runtime imports neither `tempfile` nor `logging` and writes zero plaintext intermediate files to disk, `TMPDIR`, or `HOME`.
- **PII-Free Logging, Reporting & Quarantine Hygiene:** Standard output emits only aggregate numeric counts (`files N sanitized M quarantined K records R`). `report.json` identifies files solely by `input_sha256` and cleaned output paths, sanitizing quarantine reasons to identifier names or exception class names (never raw cell text or filenames). Unsupported, empty, corrupt, undecodable, over-deep (`depth > 200`), or invalid FHIR files are excluded from `sanitized/` and recorded as `"status": "quarantined"` without copying raw bytes.
- **Limitation — Encryption at Rest Not Implemented:** Dedicated cryptographic encryption at rest (e.g., AES-GCM or Fernet for raw staging or persisted encrypted quarantine storage) is **not implemented** in runtime code. In the challenge sandbox ([`SANDBOX.md`](../docs/SANDBOX.md)), `{input}` is mounted read-only and `{output}` contains only UTF-8 released deliverables with zero intermediate disk caches; deploying this pipeline on a stateful host holding raw inputs or on-disk quarantine archives requires adding an external/storage AES-GCM/Fernet encryption layer and separate KMS key management.

---

## 5. Output Contract & Execution

`run` command declared in [`raksha.toml`](raksha.toml):

```bash
python main.py --input {input} --output {output}
```

Outputs written to `{output}/`:
- `sanitized/` — UTF-8 mirrored directory preserving original formats (or quarantined if broken/unsupported/malformed FHIR).
- `records.jsonl` — One JSON object per record (`file`, `loc`, `patient` pseudonym or `null` when deliberately unlinked), with `PSN-XXXXXX` injected directly inside exported records.
- `report.json` — `raksha-report/1` schema reporting every `input_sha256`, `status` (`sanitized`/`quarantined`), counts, entities, timing, RSS, and privacy summary.

```bash
# Runtime requires Python 3.11+ standard library only
pip install -r requirements.txt

# Windows PowerShell
$env:RAKSHA_SECRET = "practice"
python main.py --input ../dev/input --output ../out

# Linux / macOS
RAKSHA_SECRET=practice python3 main.py --input ../dev/input --output ../out
```

---

## 6. Verified Practice Results (`dev/input`, `RAKSHA_SECRET=practice`)

| Check / Evaluator Tool | Measured Practice Result |
|---|---|
| Official Submission Checker (`check_submission.py --repo solution --run`) | **`READY TO SUBMIT`** (`exit code 0 in 1.8s`, `CONTRACT OK`, determinism & key separation passed, `0` secret leaks) |
| Output Contract (`validate_output.py`) | **`CONTRACT OK`** (`200` files: `192` sanitized, `8` quarantined, `821` records) |
| PII Leakage (`check_dev.py`) | **`0 / 3,230` (0.0%)** across Latin (`0.0%`), Devanagari (`0.0%`), Hinglish (`0.0%`), and all 6 channels (`content`, `filename`, `base64`, `metadata`, `key`, `header`) |
| Canaries & Raw Broken Copies (`check_dev.py`) | **`0 / 4`** canaries, **`0`** raw copies |
| Medical Data Kept (`check_dev.py`) | **`4,763 / 4,855` (98.1%)** preserved (diagnoses, meds, doses, labs, vitals, doctors) |
| Patient Linking (`check_dev.py`) | **Precision `1.00`, Recall `1.00`, F0.5 `1.00`**, wrong merges **`0`** |
| Exported Pseudonym Consistency (direct `records.jsonl` audit) | **`772 / 772` (100%)** non-null `PSN-XXXXXX` tokens present inside exported record content |
| Local Attack Simulation (`attack_eval.py`) | A4 mean probability **`0.0059`** (`0 / 48 >= 0.5`), A5 hits **`1 / 14`**, minimum released **`k = 5`**, `global_shift_recovered = false` |
| Temporal, Age Bands & FHIR Checks (`attack_eval.py`) | Billing LOS **`22 / 22`**, FHIR LOS **`19 / 19`**, **`0`** FHIR bad dates / broken refs, truthful age bands **`102 / 102`** |
| Runtime (`dev/input`, Windows local environment) | **`~1.61–1.86s`** (`check_submission.py`: **`1.8s`**; `report.json` typically `1.6s`) |

---

## 7. Unseen-Format & Generalization Testing Status

Only tests actually executed locally are reported below; **hidden evaluator success is not claimed**:

- **Locally Executed Generalization & Stress Checks:**
  - **Multi-secret collision & determinism stress testing:** Verified `0 / 3,230` PII leaks, `CONTRACT OK`, `k = 5`, and `22/22` / `19/19` LOS preservation under `practice`, `audit-probe-20`, and `my-test-secret-123456`; eliminated `164` date collisions across `500` secrets (`audit-probe-1..500`) with `23/23` full end-to-end subprocess checks passing; confirmed byte-identical `sanitized/` and `records.jsonl` across repeat runs with the same secret and distinct pseudonyms/shifts across secrets.
  - **Previously run local synthetic Phase 5A–5C suites** (carried from earlier development checkpoints on synthetic inputs): `1,000`-patient linkage scaling (`1.12–1.41s`, `1000/1000`, `Ramesh ≠ Rameshwar`), Telugu/Hindi/multi-line/JSON/CSV chaos checks, and `8/8` malformed FHIR bundle quarantine checks (`fhir_validator.py`). *(No standalone unseen-format chaos dataset benchmark simulating held-out column renames / swapped date formats end-to-end was newly generated after the final Phase 6 date-shifting edit.)*
  - **Static Code Audit:** AST inspection confirmed zero non-stdlib imports, zero network calls, and zero dev truth patient entities/canaries hardcoded in executable Python literals.
- **What Remains Unverified:**
  - True **unseen hidden datasets** (especially the unseen-format chaos round with novel column names, unseen honorifics, novel labels, and unseen date formats).
  - Official **Linux sandbox** resource limits (`2` pinned CPUs, `4,096 MB` process-tree RSS, `/proc` peak memory measurement) and the official organizers' sealed `raksha-eval` scoring and attacker runs.

---

## 8. Known Limitations

1. **Residual Practice A5 Re-identification (`1 / 14`):** Target `PT00046` stays identifiable in local `A5` simulation (`0.9412`) because single-occurrence `visceral leishmaniasis kala azar` (`cnt = 1`) paired with `Whipple procedure`, `Jeevan Jyoti`, and `stay_days = 4` uniquely distinguishes the patient (`0.6667` even if rare diagnoses alone are stripped). Eliminating it requires deleting both rare clinical diagnoses (`50` truth probes) and stay lengths; RakshaAI preserves clinical utility instead.
2. **Offline FHIR R4 Subset Scope:** [`fhir_validator.py`](fhir_validator.py) checks structural R4 rules matching `SPEC.md` and `SCORING.md` (`27` resource types, core fields across `11` resource types, `date`/`dateTime`/`instant` syntax, base64, intra-Bundle refs) and is **not** full HL7 FHIR R4 or external terminology validation. Unseen FHIR attributes outside `_FHIR_CLINICAL_DATE_KEYS` (e.g., `Observation.issued`, `Condition.onsetDateTime`, non-Encounter periods) are left unshifted.
3. **No Cryptographic Encryption at Rest:** Dedicated AES-GCM / Fernet encryption for raw staging or persisted quarantine disk files is not implemented (runtime relies on volatile in-memory processing and environment-variable key isolation).
4. **Windows Test Environment & Linux Sandbox Gap:** All verified timings (~`1.8s`) ran on Windows where POSIX `resource` and `/proc/self/status` are absent, so `report.resources.peak_rss_mb` reports `0.0` on Windows and Linux sandbox RSS/CPU behavior is unverified locally.
5. **Date-Format, Unseen-Format & Trade-Off Edge Cases:**
   - Under an adversarial file blocking all `360` offsets in `[-180, +180] \ {0}`, `date_shift_days()` steps outside `±180` (`policy.yaml`) rather than emitting a DOB collision.
   - An unseen MDY CSV lacking `"mm/dd/yyyy"` in its DOB header could misread ambiguous DOBs inside `file_dobs` (parsed before `file_prefer_mdy` inference); 2-digit-year DOBs or base64/unlabelled DOBs do not populate `file_dobs`; shifted `Patient.birthDate` is not checked against extra DOBs in multi-patient JSON files; [`_RX_DAY_MONTH`](privacy.py) uses non-leap `2026` (`29 Feb` skipped) and maps 4-char month names (`June`, `July`, `Sept`) to short 3-letter names.
   - Heuristic practice references (`SAFE_PATH_WORDS` hospital tokens, 5 `misc/` non-linkable paths in `linker.py`/`main.py`, `2026` age anchor in `linker.py`) may behave conservatively on structurally novel inputs; selective `(k, condition)` and `k = 5` protections suppress demographic QIs on `29` released profiles (trading `92` district probes while preserving `102/102` numeric age bands).
