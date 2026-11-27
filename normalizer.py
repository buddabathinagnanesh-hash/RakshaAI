#!/usr/bin/env python3
"""RakshaAI Phase 2 - Deterministic offline multilingual & phonetic normalizer.

Handles NFKC, Devanagari digits, Devanagari-to-Latin transliteration,
Indian name spelling/phonetic equivalence, and identifier/date/gender normalization.
Zero external dependencies or network calls.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata
from difflib import SequenceMatcher

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")

# --------------------------------------------------------------------------- Telugu -> Latin

_TELUGU_INDEP_VOWELS = {
    "అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "ee", "ఉ": "u", "ఊ": "oo",
    "ఋ": "ri", "ఎ": "e", "ఏ": "e", "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au",
}

_TELUGU_MATRAS = {
    "ా": "a", "ి": "i", "ీ": "ee", "ు": "u", "ూ": "oo",
    "ృ": "ri", "ె": "e", "ే": "e", "ై": "ai", "ొ": "o", "ో": "o", "ౌ": "au",
}

_TELUGU_CONSONANTS = {
    "క": "k", "ఖ": "kh", "గ": "g", "ఘ": "gh", "ఙ": "ng",
    "చ": "ch", "ఛ": "chh", "జ": "j", "ఝ": "jh", "ఞ": "ny",
    "ట": "t", "ఠ": "th", "డ": "d", "ఢ": "dh", "ణ": "n",
    "త": "t", "థ": "th", "ద": "d", "ధ": "dh", "న": "n",
    "ప": "p", "ఫ": "ph", "బ": "b", "భ": "bh", "మ": "m",
    "య": "y", "ర": "r", "ఱ": "r", "ల": "l", "ళ": "l", "వ": "v",
    "శ": "sh", "ష": "sh", "స": "s", "హ": "h",
}

_TELUGU_LABIALS = {"ప", "ఫ", "బ", "భ", "మ"}

# --------------------------------------------------------------------------- Devanagari -> Latin

_DEVA_INDEP_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}

_DEVA_MATRAS = {
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}

_DEVA_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}

_DEVA_NUKTA = {
    "क": "q", "ख": "kh", "ग": "gh", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y",
}

_LABIAL_CONSONANTS = {"प", "फ", "ब", "भ", "म"}


def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def ascii_digits(s: str) -> str:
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


def _transliterate_deva_word(word: str) -> str:
    out: list[str] = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        nxt = word[i + 1] if i + 1 < n else ""

        if ch in _DEVA_INDEP_VOWELS:
            out.append(_DEVA_INDEP_VOWELS[ch])
            i += 1
            continue

        if ch in _DEVA_CONSONANTS:
            base = _DEVA_CONSONANTS[ch]
            if nxt == "़":
                base = _DEVA_NUKTA.get(ch, base)
                i += 1
                nxt = word[i + 1] if i + 1 < n else ""
            out.append(base)
            if nxt == "्":  # virama suppresses inherent 'a'
                i += 2
                continue
            if nxt in _DEVA_MATRAS:
                out.append(_DEVA_MATRAS[nxt])
                i += 2
                continue
            # Inherent 'a': keep word-internally unless followed by another matra/virama;
            # suppress final schwa on multi-syllable words (except short 1-char or conjuncts).
            is_end = (i + 1 >= n) or (i + 2 == n and word[i + 1] in {"ं", "ँ", "ः"})
            if not is_end or len(out) == 1:
                out.append("a")
            i += 1
            continue

        if ch == "ं":
            out.append("m" if nxt in _LABIAL_CONSONANTS else "n")
            i += 1
            continue
        if ch == "ँ":
            out.append("n")
            i += 1
            continue
        if ch == "ः":
            out.append("h")
            i += 1
            continue
        if ch in _DEVA_MATRAS:
            out.append(_DEVA_MATRAS[ch])
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _transliterate_telugu_word(word: str) -> str:
    out: list[str] = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        nxt = word[i + 1] if i + 1 < n else ""
        if ch in _TELUGU_INDEP_VOWELS:
            out.append(_TELUGU_INDEP_VOWELS[ch])
            i += 1
            continue
        if ch in _TELUGU_CONSONANTS:
            out.append(_TELUGU_CONSONANTS[ch])
            if nxt == "్":
                i += 2
                continue
            if nxt in _TELUGU_MATRAS:
                out.append(_TELUGU_MATRAS[nxt])
                i += 2
                continue
            is_end = (i + 1 >= n) or (i + 2 == n and word[i + 1] in {"ం", "ః"})
            if not is_end or len(out) == 1:
                out.append("a")
            i += 1
            continue
        if ch == "ం":
            out.append("m" if nxt in _TELUGU_LABIALS else "n")
            i += 1
            continue
        if ch == "ః":
            out.append("h")
            i += 1
            continue
        if ch in _TELUGU_MATRAS:
            out.append(_TELUGU_MATRAS[ch])
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def telugu_to_latin(text: str) -> str:
    """Deterministic Telugu-to-Latin transliteration preserving word boundaries."""
    s = ascii_digits(nfkc(text))
    if not TELUGU_RE.search(s):
        return s
    parts = re.split(r"([\u0C00-\u0C7F]+)", s)
    for idx, part in enumerate(parts):
        if part and TELUGU_RE.search(part):
            parts[idx] = _transliterate_telugu_word(part)
    return "".join(parts)


def devanagari_to_latin(text: str) -> str:
    """Deterministic Indic (Devanagari/Telugu)-to-Latin transliteration preserving word boundaries."""
    s = ascii_digits(nfkc(text))
    if DEVANAGARI_RE.search(s):
        parts = re.split(r"([\u0900-\u097F]+)", s)
        for idx, part in enumerate(parts):
            if part and DEVANAGARI_RE.search(part):
                parts[idx] = _transliterate_deva_word(part)
        s = "".join(parts)
    if TELUGU_RE.search(s):
        s = telugu_to_latin(s)
    return s


# --------------------------------------------------------------------------- name normalization

_HONORIFIC_TOKENS = {
    "dr", "doctor", "mr", "mrs", "ms", "smt", "shri", "shree", "sri", "kumari",
    "ji", "sahab", "saheb", "bhai", "bhaiya", "babu", "behenji", "behanji",
    "didi", "amma", "mama", "chachu", "chacha", "papa", "uncle", "aunty",
    "auntie", "ben", "bhabhi", "late", "garu", "ayya",
}

_NAME_SPELLING_MAP = {
    "md": "mohammad",
    "mohd": "mohammad",
    "mohammed": "mohammad",
    "muhammad": "mohammad",
    "mohamad": "mohammad",
    "muhammed": "mohammad",
    "hareesh": "harish",
    "parvathi": "parvati",
    "shanthi": "shanti",
    "suneeta": "sunita",
    "reeta": "rita",
    "geeta": "gita",
    "seeta": "sita",
    "meera": "mira",
    "neeraj": "niraj",
    "rajesh": "rajesh",
    "rajpoot": "rajput",
    "kureshi": "qureshi",
    "shaik": "shaikh",
    "sheikh": "shaikh",
    "sheik": "shaikh",
    "zenab": "zainab",
    "fatma": "fatima",
    "irfaan": "irfan",
    "brajesh": "brijesh",
    "pandeya": "pandey",
    "pande": "pandey",
    "chaudhari": "chaudhary",
    "choudhary": "chaudhary",
    "chauhaan": "chauhan",
    "tiwary": "tiwari",
    "tewari": "tiwari",
    "varma": "verma",
    "srivastav": "srivastava",
    "shrivastava": "srivastava",
}


def _strip_diacritics(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)
    )


def _phonetic_token(tok: str) -> str:
    """Vowel-anchored Indian phonetic signature (preserves leading vowel!)."""
    if not tok:
        return ""
    t = tok.casefold()
    t = _NAME_SPELLING_MAP.get(t, t)
    # Normalize common Indian digraphs & transliteration equivalents.
    t = t.replace("aa", "a").replace("ee", "i").replace("oo", "u").replace("ae", "e")
    t = t.replace("ph", "f").replace("sh", "s").replace("chh", "ch")
    t = t.replace("th", "t").replace("dh", "d").replace("bh", "b")
    t = t.replace("gh", "g").replace("kh", "k").replace("zh", "j")
    t = t.replace("q", "k").replace("w", "v").replace("z", "j").replace("x", "ks")
    # Collapse repeated adjacent characters.
    t = re.sub(r"(.)\1+", r"\1", t)
    if len(t) <= 2:
        return t
    # Keep initial char (including vowel so Asha != Usha), drop medial/trailing vowels.
    head = t[0]
    tail = re.sub(r"[aeiouy]+", "", t[1:])
    sig = head + tail
    return re.sub(r"(.)\1+", r"\1", sig)


def normalize_name(name: str) -> tuple[str, tuple[str, ...], str, tuple[str, ...]]:
    """Return (canon_full, canon_tokens, phonetic_full, phonetic_tokens)."""
    if not name:
        return "", (), "", ()
    s = devanagari_to_latin(name)
    s = _strip_diacritics(s).casefold()
    s = re.sub(r"[^a-z\s]+", " ", s)
    raw_tokens = [t for t in s.split() if t and t not in _HONORIFIC_TOKENS]
    canon_tokens = tuple(_NAME_SPELLING_MAP.get(t, t) for t in raw_tokens)
    phon_tokens = tuple(_phonetic_token(t) for t in canon_tokens if _phonetic_token(t))
    return " ".join(canon_tokens), canon_tokens, " ".join(phon_tokens), phon_tokens


def tokens_similar(t1: str, t2: str, p1: str, p2: str) -> bool:
    if not t1 or not t2:
        return False
    if t1 == t2 or (p1 and p1 == p2):
        return True
    if t1[0] != t2[0] and not ({t1[0], t2[0]} <= {"j", "z"} or {t1[0], t2[0]} <= {"k", "q"} or {t1[0], t2[0]} <= {"v", "w"}):
        return False
    # Allow only tight 1-char spelling variants on longer tokens (never Ramesh vs Rameshwar or Kumar vs Kumari)
    if min(len(t1), len(t2)) >= 6 and abs(len(t1) - len(t2)) <= 1 and SequenceMatcher(None, t1, t2).ratio() >= 0.88:
        return True
    return False


def compare_names(n1: tuple, n2: tuple) -> tuple[float, bool]:
    """Compare two normalized name tuples -> (score in [0, 1], is_partial_single_token).

    Compares tokens independently; shared surnames alone never establish a match.
    Returns (0.0, False) if incompatible.
    """
    c1, ct1, p1, pt1 = n1
    c2, ct2, p2, pt2 = n2
    if not ct1 or not ct2:
        return 0.0, False
    if c1 == c2:
        return 1.0, len(ct1) == 1
    if p1 == p2 and len(pt1) == len(pt2):
        return 0.96, len(ct1) == 1

    # Single-token vs multi-token (e.g., "Zainab" vs "Zainab Siddiqui"):
    if len(ct1) == 1 or len(ct2) == 1:
        single_c, single_p = (ct1[0], pt1[0]) if len(ct1) == 1 else (ct2[0], pt2[0])
        other_ct, other_pt = (ct2, pt2) if len(ct1) == 1 else (ct1, pt1)
        if tokens_similar(single_c, other_ct[0], single_p, other_pt[0]):
            return 0.75, True
        if len(other_ct) > 1 and any(
            tokens_similar(single_c, oc, single_p, op) for oc, op in zip(other_ct[1:], other_pt[1:])
        ):
            return 0.65, True
        return 0.0, False

    # Same-length multi-token names (or swapped order like "Patel Sunita" vs "Sunita Patel"):
    # every token pair must match independently (no full-string ratio shortcut).
    if len(ct1) == len(ct2):
        if all(tokens_similar(a, b, pa, pb) for a, b, pa, pb in zip(ct1, ct2, pt1, pt2)):
            return 0.94, False
        if len(ct1) == 2 and all(
            tokens_similar(a, b, pa, pb) for a, b, pa, pb in zip(ct1, reversed(ct2), pt1, reversed(pt2))
        ):
            return 0.92, False
        return 0.0, False

    # Different multi-token lengths (e.g., middle initial or missing middle name):
    # require matching first AND last token independently.
    if tokens_similar(ct1[0], ct2[0], pt1[0], pt2[0]) and tokens_similar(ct1[-1], ct2[-1], pt1[-1], pt2[-1]):
        return 0.88, False
    return 0.0, False


# --------------------------------------------------------------------------- identifier & attribute normalization

def norm_phone(s: str) -> str:
    if not s or re.search(r"[Xx*]", s):
        return ""
    digits = re.sub(r"\D", "", ascii_digits(s))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) == 10 and digits[0] in "6789":
        return digits
    return ""


def norm_aadhaar(s: str) -> str:
    if not s or re.search(r"[Xx*]", s):
        return ""
    digits = re.sub(r"\D", "", ascii_digits(s))
    return digits if len(digits) == 12 else ""


def norm_abha(s: str) -> str:
    if not s:
        return ""
    s_clean = ascii_digits(nfkc(s)).strip().casefold()
    if "@" in s_clean:
        return s_clean
    digits = re.sub(r"\D", "", s_clean)
    return digits if len(digits) == 14 else ""


def norm_pan(s: str) -> str:
    s_clean = ascii_digits(nfkc(s)).strip().upper()
    return s_clean if re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", s_clean) else ""


def norm_email(s: str) -> str:
    s_clean = nfkc(s).strip().casefold()
    return s_clean if "@" in s_clean and "." in s_clean else ""


def norm_mrn(s: str) -> str:
    s_clean = ascii_digits(nfkc(s)).strip().lstrip("#").upper()
    if not s_clean:
        return ""
    # Normalize separators to '-' while preserving prefixes (SNJ-26-064127, JJH-0076900, UHID-010607, ADM000161).
    s_clean = re.sub(r"[/\s_]+", "-", s_clean)
    return s_clean


def norm_gender(s: str) -> str:
    if not s:
        return ""
    g = devanagari_to_latin(s).strip().casefold()
    if g in {"m", "male", "purush", "purushudu", "man", "boy"}:
        return "M"
    if g in {"f", "female", "mahila", "stri", "stree", "woman", "girl"}:
        return "F"
    if g in {"o", "other", "t", "transgender"}:
        return "O"
    return ""


def norm_place(s: str) -> str:
    if not s:
        return ""
    p = devanagari_to_latin(s)
    p = _strip_diacritics(p).casefold()
    p = re.sub(r"\b(?:village|vill\.?|gram|gaon|tehsil|tahsil|distt\.?|district|dist\.?)\b", " ", p)
    p = re.sub(r"[^a-z0-9\s]+", " ", p)
    return " ".join(p.split())


def place_phonetic(place: str) -> str:
    toks = norm_place(place).split()
    return " ".join(_phonetic_token(t) for t in toks if _phonetic_token(t))


def places_match(p1: str, p2: str) -> bool:
    if not p1 or not p2:
        return False
    if p1 == p2:
        return True
    ph1, ph2 = place_phonetic(p1), place_phonetic(p2)
    if ph1 and ph1 == ph2:
        return True
    return SequenceMatcher(None, p1, p2).ratio() >= 0.86


def norm_dob(s: str, prefer_mdy: bool = False) -> str:
    """Normalize a DOB string to ISO YYYY-MM-DD when unambiguous (or hint-guided)."""
    if not s:
        return ""
    t = ascii_digits(nfkc(s)).strip()
    m = re.fullmatch(r"(\d{4})[/.-](\d{1,2})[/.-](\d{1,2})", t)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return dt.date(y, mo, d).isoformat()
        except ValueError:
            return ""
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", t)
    if m:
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
            return dt.date(y, mo, d).isoformat()
        except ValueError:
            return ""
    return ""
