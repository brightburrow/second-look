"""Deterministic 18-identifier HIPAA Safe Harbor (45 CFR 164.514(b)(2)) PHI detector, scrubber, and interval-preserving date shifter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import hashlib
import re
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

HIPAA_IDENTIFIER_CATEGORIES: tuple[str, ...] = (
    "NAMES",
    "GEOGRAPHIC_SUBDIVISIONS",
    "DATES_AND_AGE_OVER_89",
    "TELEPHONE_NUMBERS",
    "FAX_NUMBERS",
    "EMAIL_ADDRESSES",
    "SSN",
    "MRN",
    "HEALTH_PLAN_BENEFICIARY",
    "ACCOUNT_NUMBERS",
    "CERTIFICATE_LICENSE_NUMBERS",
    "VEHICLE_IDENTIFIERS",
    "DEVICE_IDENTIFIERS",
    "WEB_URLS",
    "IP_ADDRESSES",
    "BIOMETRIC_IDENTIFIERS",
    "FULL_FACE_PHOTOS",
    "OTHER_UNIQUE_IDENTIFYING_CODES",
)

_ALLOWED_TERMS_URLS: frozenset[str] = frozenset(
    {
        "https://alphagenome.google/terms",
        "https://www.oncokb.org/terms",
    }
)

# Common biomedical / clinical stopwords that must never be scrubbed if passed accidentally in known_names.
_PROTECTED_BIOMED_TOKENS: frozenset[str] = frozenset(
    {
        "alt",
        "ast",
        "alp",
        "ldh",
        "wbc",
        "rbc",
        "anc",
        "alc",
        "inr",
        "ggt",
        "tsh",
        "psa",
        "cea",
        "mri",
        "pet",
        "dna",
        "rna",
        "ngs",
        "wes",
        "wgs",
        "ihc",
        "fish",
        "pcr",
        "tp53",
        "idh1",
        "idh2",
        "atrx",
        "tert",
        "mgmt",
        "egfr",
        "kras",
        "nras",
        "braf",
        "erbb2",
        "her2",
        "pik3ca",
        "pten",
        "brca1",
        "brca2",
        "palb2",
        "met",
        "alk",
        "ros1",
        "ret",
        "ntrk1",
        "ntrk2",
        "ntrk3",
        "dll3",
        "cdkn2a",
        "cdkn2b",
        "dpyd",
        "ugt1a1",
        "tpmt",
        "nudt15",
        "cyp2d6",
        "cyp2c19",
        "cyp3a4",
        "pole",
        "pold1",
        "grade",
        "stage",
        "normal",
        "patient",
        "doctor",
        "clinic",
        "hospital",
        "cancer",
        "tumor",
        "glioma",
        "astrocytoma",
        "carcinoma",
        "sarcoma",
        "lymphoma",
        "melanoma",
        "leukemia",
    }
)

_MONTH_TO_NUM: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_FULL_MONTH_NAMES: tuple[str, ...] = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

_ABBR_MONTH_NAMES: tuple[str, ...] = (
    "",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

_MONTH_ALTERNATION = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

# Date patterns
_ISO_DATE_RE = re.compile(
    r"\b(?P<year>(?:19|20)\d{2})(?P<sep>[-/])(?P<month>1[0-2]|0[1-9])(?P=sep)(?P<day>3[01]|[12]\d|0[1-9])\b"
)
_SLASH_MDY_RE = re.compile(
    r"\b(?P<month>1[0-2]|0?[1-9])/(?P<day>3[01]|[12]\d|0?[1-9])/(?P<year>(?:19|20)\d{2})\b"
)
_DMY_MON_RE = re.compile(
    rf"\b(?P<day>3[01]|[12]\d|0?[1-9])(?P<sep>[-\s])(?P<mon>{_MONTH_ALTERNATION})\.?(?P=sep)(?P<year>(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
_MDY_TEXT_RE = re.compile(
    rf"\b(?P<mon>{_MONTH_ALTERNATION})\.?\s+(?P<day>3[01]|[12]\d|0?[1-9])(?P<comma>,?)\s+(?P<year>(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)

# Explicit DOB / birth-date pattern (always PHI even on open research boards)
_DOB_RE = re.compile(
    rf"\b(?:DOB|D\.O\.B\.|Date\s+of\s+Birth|Birth\s*date|Born(?:\s+on)?)\s*[:=#-]?\s*"
    rf"(?:(?:19|20)\d{{2}}[-/](?:1[0-2]|0?[1-9])[-/](?:3[01]|[12]\d|0?[1-9])"
    rf"|(?:1[0-2]|0?[1-9])[-/](?:3[01]|[12]\d|0?[1-9])[-/](?:19|20)?\d{{2}}"
    rf"|{_MONTH_ALTERNATION}\.?\s+(?:3[01]|[12]\d|0?[1-9]),?\s+(?:19|20)\d{{2}}"
    rf"|(?:3[01]|[12]\d|0?[1-9])[-\s]{_MONTH_ALTERNATION}\.?[-\s](?:19|20)\d{{2}})",
    re.IGNORECASE,
)

# Ages > 89 (HIPAA 45 CFR 164.514(b)(2)(i)(C): aggregate all ages > 89 into 90+)
_AGE_OVER_89_HYPHEN_RE = re.compile(
    r"\b(?P<age>9\d|1[0-3]\d)(?P<suffix>\s*(?:-\s*year(?:s)?[\s-]+old|\s+years?\s+old|-?yo\b|\s*y/o\b|\s*yrs?\s+old))",
    re.IGNORECASE,
)
_AGE_OVER_89_PREFIX_RE = re.compile(
    r"\b(?P<prefix>age(?:d)?\s*[:=]?\s*)(?P<age>9\d|1[0-3]\d)\b(?P<unit>\s*(?:years?(?:\s+old)?|yrs?|y\.?o\.?)?)",
    re.IGNORECASE,
)

# 1. Labeled Name headers (Patient / Relative / Provider)
_LABELED_NAME_RE = re.compile(
    r"\b(?P<label>(?:Patient|Pt|Subject|Member|Subscriber|Relative|Spouse|Mother|Father|Emergency\s+Contact|"
    r"Ordering\s+(?:Physician|Provider|MD)|Attending\s+(?:Physician|Oncologist|MD)|Referring\s+(?:Physician|Provider|MD))"
    r"(?:\s+Name)?\s*:\s*)"
    r"(?P<name>(?:Dr\.?\s+)?[A-Z][a-z]{1,25}(?:[-'][A-Z]?[a-z]{1,25})?(?:,?\s+(?:[A-Z]\.?\s+)?[A-Z][a-z]{1,25}(?:[-'][A-Z]?[a-z]{1,25})?){1,2}"
    r"(?:,?\s*(?:MD|DO|PhD|NP|PA-C|RN))?)",
)
_DR_HONORIFIC_NAME_RE = re.compile(
    r"\bDr\.?\s+[A-Z][a-z]{1,25}(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]{1,25}\b"
)

# 2. Geographic subdivisions smaller than a State
_STREET_ADDR_RE = re.compile(
    r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?[A-Z][A-Za-z0-9.]{1,25}(?:\s+[A-Z][A-Za-z0-9.]{1,25}){0,3}\s+"
    r"(?:Street|St\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Road|Rd\.?|Drive|Dr\.?|Lane|Ln\.?|"
    r"Court|Ct\.?|Way|Place|Pl\.?|Parkway|Pkwy\.?|Circle|Cir\.?|Terrace|Ter\.?|Highway|Hwy\.?)\b"
    r"(?:\s*(?:,?\s*(?:Apt|Apartment|Suite|Ste|Unit|Fl|Floor|#)\.?\s*[A-Za-z0-9-]+))?"
)
_PO_BOX_RE = re.compile(r"\bP\.?\s*O\.?\s*Box\s+\d{1,7}\b", re.IGNORECASE)
_LABELED_GEO_RE = re.compile(
    r"\b(?P<label>(?:Street\s+Address|Home\s+Address|Mailing\s+Address|City|County|Municipality|Precinct)\s*:\s*)"
    r"(?P<val>[^\r\n;|]{2,80})",
    re.IGNORECASE,
)
_ZIP_LABELED_RE = re.compile(
    r"\b(?P<label>ZIP(?:\s*Code)?|Postal\s+Code)\s*[:=#]?\s*(?P<zip>\d{5}(?:-\d{4})?)\b",
    re.IGNORECASE,
)
_STATE_ZIP_RE = re.compile(
    r"\b(?P<state>AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|"
    r"MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)"
    r"(?P<sep>,?\s+)(?P<zip>\d{5}(?:-\d{4})?)\b"
)

# 4 & 5. Fax & Telephone numbers (check Fax before Phone so Fax labels classify accurately)
_FAX_RE = re.compile(
    r"\b(?:Fax|Facsimile)(?:\s*(?:No|Number|#))?\s*[:=]?\s*"
    r"(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(
    r"(?:(?P<label>\b(?:Tel|Telephone|Phone|Mobile|Cell)(?:\s*(?:No|Number|#))?\s*[:=]?\s*)"
    r"(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"
    r"|(?<![A-Za-z0-9_/.:-])(?:\+?1[-.\s])?(?:\(\d{3}\)\s*|\d{3}[-.])\d{3}[-.]\d{4}\b)",
    re.IGNORECASE,
)

# 6. Email addresses
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b")

# 7. Social Security Numbers
_SSN_RE = re.compile(
    r"(?:\b(?:SSN|Social\s+Security(?:\s*(?:No|Number|#))?)\s*[:=#-]?\s*(?:\d{3}[-\s]?\d{2}[-\s]?\d{4})\b"
    r"|(?<![A-Za-z0-9_/.:-])\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b)",
    re.IGNORECASE,
)

# 8. Medical Record Numbers
_MRN_RE = re.compile(
    r"\b(?:MRN|Medical\s+Record(?:\s*(?:No|Number|#|ID))?|Patient\s+ID|Chart\s*(?:No|Number|#|ID))\s*[:=#-]?\s*"
    r"[A-Za-z0-9][A-Za-z0-9_-]{3,24}\b",
    re.IGNORECASE,
)

# 9. Health plan beneficiary numbers
_BENEFICIARY_RE = re.compile(
    r"\b(?:Health\s+Plan(?:\s*(?:ID|#|No))?|Beneficiary(?:\s*(?:ID|#|No|Number))?|"
    r"Member\s*ID|Subscriber\s*ID|Policy\s*(?:No|Number|#)|Group\s*Policy\s*#|"
    r"Medicare(?:\s*(?:ID|#|No))|Medicaid(?:\s*(?:ID|#|No))|HICN|MBI)\s*[:=#-]?\s*"
    r"[A-Za-z0-9][A-Za-z0-9_-]{4,24}\b",
    re.IGNORECASE,
)

# 10. Account numbers
_ACCOUNT_RE = re.compile(
    r"\b(?:Account\s*(?:No|Number|#|ID)|Acct\.?\s*(?:No|#|:)|Billing\s*(?:Account|ID|#)|"
    r"Financial\s+(?:Number|Class\s+ID)|Encounter\s*#|FIN\s*#?)\s*[:=#-]?\s*"
    r"[A-Za-z0-9][A-Za-z0-9_-]{4,24}\b",
    re.IGNORECASE,
)

# 11. Certificate / license numbers
_LICENSE_RE = re.compile(
    r"\b(?:(?:Driver'?s?|Medical|State|Physician|Nursing)\s+License(?:\s*(?:No|Number|#))?|"
    r"Certificate\s*(?:No|Number|#)|DEA\s*(?:No|Number|#|:)|NPI\s*(?:No|Number|#|:))\s*[:=#-]?\s*"
    r"[A-Za-z0-9][A-Za-z0-9_-]{4,24}\b",
    re.IGNORECASE,
)

# 12. Vehicle identifiers & license plates
_VEHICLE_RE = re.compile(
    r"\b(?:VIN|Vehicle\s*(?:ID|Identifier|Serial(?:\s*#)?)|License\s+Plate(?:\s*(?:No|#))?)\s*[:=#-]?\s*"
    r"[A-HJ-NPR-Z0-9][A-Za-z0-9-]{4,20}\b",
    re.IGNORECASE,
)

# 13. Device identifiers & serial numbers
_DEVICE_RE = re.compile(
    r"\b(?:Device\s*(?:Serial(?:\s*(?:No|#))?|ID|Identifier)|Implant\s*(?:Serial|ID)|"
    r"UDI|Pacemaker\s+Serial|Port\s+Lot/Serial|Lot/Serial\s*#)\s*[:=#-]?\s*"
    r"[A-Za-z0-9][A-Za-z0-9_()-]{3,32}\b",
    re.IGNORECASE,
)

# 14. Web URLs
_URL_RE = re.compile(
    r"(?:https?://[^\s<>\"')\],]+|\bwww\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}[^\s<>\"')\],]*)",
    re.IGNORECASE,
)

# 15. IPv4 and IPv6 addresses
_IPV4_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9_.-])\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b(?![.\d])")
_IPV6_RE = re.compile(
    r"(?<![A-Za-z0-9_:])(?:"
    r"(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){2,5}(?::[0-9A-Fa-f]{1,4}){1,2}"
    r")(?!:[0-9A-Fa-f])"
)

# 16. Biometric identifiers
_BIOMETRIC_RE = re.compile(
    r"\b(?:Biometric\s*(?:ID|Hash|Template)|Fingerprint\s*(?:ID|Hash)|Voiceprint\s*(?:ID|Hash)|"
    r"Retinal\s+Scan\s*ID|Iris\s+Scan\s*ID)\s*[:=#-]?\s*[A-Za-z0-9][A-Za-z0-9_-]{2,40}\b",
    re.IGNORECASE,
)

# 17. Full-face photos & comparable images
_PHOTO_RE = re.compile(
    r"\b(?:Full[- ]Face\s+Photo(?:graph)?|Patient\s+Photo(?:graph)?|Facial\s+Image(?:\s*(?:URI|ID|File))?|"
    r"BurnedInAnnotation\s*[:=]\s*YES)\b(?:\s*[:=#-]?\s*[^\s,;)\]]+)?",
    re.IGNORECASE,
)

# 18. Other unique identifying numbers, characteristics, or codes (accession IDs, specimen barcodes, OS user paths)
_ACCESSION_RE = re.compile(
    r"\b(?:Accession\s*(?:No|Number|#|ID)|Surgical\s+Path(?:ology)?\s*(?:No|#)|"
    r"Specimen\s*(?:Barcode|Accession|ID|#)|Case\s+Accession)\s*[:=#-]?\s*"
    r"[A-Za-z0-9][A-Za-z0-9_-]{3,28}\b",
    re.IGNORECASE,
)
_USER_HOME_PATH_RE = re.compile(
    r"(?:(?:/Users|/home)/[A-Za-z0-9._-]+(?:/[^\s\"'`<>|)\],;]*)?"
    r"|[A-Za-z]:\\Users\\[^\\\s\"'`<>|)\],;]+(?:\\[^\s\"'`<>|)\],;]*)?)"
)


@dataclass(frozen=True)
class PhiFinding:
    """Single detected HIPAA Safe Harbor identifier occurrence."""

    category: str
    identifier_index: int
    start: int
    end: int
    masked_excerpt: str


def _mask_phi_value(raw: str, category: str) -> str:
    clean = " ".join(raw.split())
    if len(clean) <= 6:
        return f"[PHI:{category}]"
    return f"{clean[:2]}***[PHI:{category}]"


def _is_valid_ipv4(match: re.Match[str], full_text: str) -> bool:
    parts = [int(match.group(i)) for i in range(1, 5)]
    if any(p < 0 or p > 255 for p in parts):
        return False
    # Exclude DOI prefixes like "10.1056/..." or OID/LOINC prefixes preceded by "DOI" / "OID"
    prefix = full_text[max(0, match.start() - 12) : match.start()].lower()
    if "doi" in prefix or "oid" in prefix or "v" == prefix[-1:]:
        return False
    suffix = full_text[match.end() : min(len(full_text), match.end() + 2)]
    if suffix.startswith("/"):
        # Allow CIDR /8../32 only; reject DOI slashes like 10.1038/s41586
        cidr_tail = full_text[match.end() + 1 : min(len(full_text), match.end() + 4)]
        if not re.match(r"^(?:[0-9]|[12][0-9]|3[0-2])\b", cidr_tail):
            return False
    return True


def _compile_known_name_patterns(known_names: Sequence[str]) -> list[re.Pattern[str]]:
    tokens_to_match: list[str] = []
    seen: set[str] = set()
    for raw_name in known_names:
        if not raw_name or not str(raw_name).strip():
            continue
        cleaned = " ".join(str(raw_name).strip().split())
        if len(cleaned) >= 3 and cleaned.lower() not in _PROTECTED_BIOMED_TOKENS and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            tokens_to_match.append(cleaned)
        # Also split individual first/last name tokens >= 3 chars (skipping honorifics/credentials)
        for part in re.split(r"[\s,;/]+", cleaned):
            p_clean = part.strip(".'\"()")
            p_low = p_clean.lower()
            if (
                len(p_clean) >= 3
                and p_low not in {"dr", "mr", "mrs", "ms", "md", "do", "phd", "rn", "np", "jr", "sr", "ii", "iii"}
                and p_low not in _PROTECTED_BIOMED_TOKENS
                and p_low not in seen
            ):
                seen.add(p_low)
                tokens_to_match.append(p_clean)
    tokens_to_match.sort(key=len, reverse=True)
    return [
        re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(tok)}(?![A-Za-z0-9_-])", re.IGNORECASE)
        for tok in tokens_to_match
    ]


def _safe_construct_date(year: int, month: int, day: int) -> Optional[date]:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def derive_case_date_offset_days(case_id: str, *, salt: str = "second-look-hipaa-shift") -> int:
    """Derive a deterministic non-zero negative date offset in `[-330, -37]` days for a case."""
    digest = hashlib.sha256(f"{salt}:{case_id}".encode("utf-8")).digest()
    span = 330 - 37 + 1
    magnitude = 37 + (int.from_bytes(digest[:4], "big") % span)
    return -magnitude


def shift_dates_preserving_intervals(text: str, offset_days: int) -> str:
    """Shift all recognized full dates by `offset_days` while preserving exact clinical day intervals."""
    if not text:
        return text
    if isinstance(offset_days, bool) or not isinstance(offset_days, int):
        raise ValueError(f"offset_days must be an integer, got {offset_days!r}")
    if offset_days == 0:
        return text
    delta = timedelta(days=offset_days)

    def _shift_iso(m: re.Match[str]) -> str:
        dt = _safe_construct_date(int(m.group("year")), int(m.group("month")), int(m.group("day")))
        if dt is None:
            return m.group(0)
        shifted = dt + delta
        sep = m.group("sep")
        return f"{shifted.year:04d}{sep}{shifted.month:02d}{sep}{shifted.day:02d}"

    _ABBR_MON_TOKENS = frozenset(
        {"jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
    )

    def _shift_mdy_slash(m: re.Match[str]) -> str:
        dt = _safe_construct_date(int(m.group("year")), int(m.group("month")), int(m.group("day")))
        if dt is None:
            return m.group(0)
        shifted = dt + delta
        m_raw = m.group("month")
        d_raw = m.group("day")
        m_str = f"{shifted.month:02d}" if len(m_raw) == 2 else str(shifted.month)
        d_str = f"{shifted.day:02d}" if len(d_raw) == 2 else str(shifted.day)
        return f"{m_str}/{d_str}/{shifted.year:04d}"

    def _shift_dmy_mon(m: re.Match[str]) -> str:
        mon_raw = m.group("mon")
        mon_clean = mon_raw.lower().rstrip(".")
        mon_num = _MONTH_TO_NUM.get(mon_clean)
        if mon_num is None:
            return m.group(0)
        dt = _safe_construct_date(int(m.group("year")), mon_num, int(m.group("day")))
        if dt is None:
            return m.group(0)
        shifted = dt + delta
        sep = m.group("sep")
        use_abbr = mon_clean in _ABBR_MON_TOKENS
        new_mon = _ABBR_MONTH_NAMES[shifted.month] if use_abbr else _FULL_MONTH_NAMES[shifted.month]
        d_raw = m.group("day")
        d_str = f"{shifted.day:02d}" if len(d_raw) == 2 else str(shifted.day)
        return f"{d_str}{sep}{new_mon}{sep}{shifted.year:04d}"

    def _shift_mdy_text(m: re.Match[str]) -> str:
        mon_raw = m.group("mon")
        mon_clean = mon_raw.lower().rstrip(".")
        mon_num = _MONTH_TO_NUM.get(mon_clean)
        if mon_num is None:
            return m.group(0)
        dt = _safe_construct_date(int(m.group("year")), mon_num, int(m.group("day")))
        if dt is None:
            return m.group(0)
        shifted = dt + delta
        use_abbr = mon_clean in _ABBR_MON_TOKENS
        new_mon = _ABBR_MONTH_NAMES[shifted.month] if use_abbr else _FULL_MONTH_NAMES[shifted.month]
        comma = m.group("comma") or ""
        return f"{new_mon} {shifted.day}{comma} {shifted.year:04d}"

    out = _ISO_DATE_RE.sub(_shift_iso, text)
    out = _SLASH_MDY_RE.sub(_shift_mdy_slash, out)
    out = _DMY_MON_RE.sub(_shift_dmy_mon, out)
    out = _MDY_TEXT_RE.sub(_shift_mdy_text, out)
    return out


def restore_shifted_dates(text: str, offset_days: int) -> str:
    """Invert `shift_dates_preserving_intervals` by shifting all dates by `-offset_days`."""
    if isinstance(offset_days, bool) or not isinstance(offset_days, int):
        raise ValueError(f"offset_days must be an integer, got {offset_days!r}")
    return shift_dates_preserving_intervals(text, -offset_days)


def detect_hipaa_phi(
    text: str,
    *,
    known_names: Sequence[str] = (),
    allow_public_board_event_dates: bool = False,
    preserve_terms_urls: bool = True,
) -> list[PhiFinding]:
    """Scan `text` across all 18 HIPAA Safe Harbor identifier categories."""
    if not text:
        return []
    findings: list[PhiFinding] = []
    seen_spans: set[tuple[str, int, int]] = set()

    def _add(cat: str, idx: int, start: int, end: int, raw: str) -> None:
        key = (cat, start, end)
        if key not in seen_spans:
            seen_spans.add(key)
            findings.append(
                PhiFinding(
                    category=cat,
                    identifier_index=idx,
                    start=start,
                    end=end,
                    masked_excerpt=_mask_phi_value(raw, cat),
                )
            )

    # 1. Names
    for m in _LABELED_NAME_RE.finditer(text):
        _add("NAMES", 1, m.start("name"), m.end("name"), m.group("name"))
    for m in _DR_HONORIFIC_NAME_RE.finditer(text):
        _add("NAMES", 1, m.start(), m.end(), m.group(0))
    for pat in _compile_known_name_patterns(known_names):
        for m in pat.finditer(text):
            _add("NAMES", 1, m.start(), m.end(), m.group(0))

    # 2. Geographic subdivisions smaller than a State
    for pat in (_STREET_ADDR_RE, _PO_BOX_RE, _LABELED_GEO_RE, _ZIP_LABELED_RE, _STATE_ZIP_RE):
        for m in pat.finditer(text):
            _add("GEOGRAPHIC_SUBDIVISIONS", 2, m.start(), m.end(), m.group(0))

    # 3. Dates (except year) & ages > 89
    for m in _DOB_RE.finditer(text):
        _add("DATES_AND_AGE_OVER_89", 3, m.start(), m.end(), m.group(0))
    for pat in (_AGE_OVER_89_HYPHEN_RE, _AGE_OVER_89_PREFIX_RE):
        for m in pat.finditer(text):
            _add("DATES_AND_AGE_OVER_89", 3, m.start(), m.end(), m.group(0))
    if not allow_public_board_event_dates:
        for pat in (_ISO_DATE_RE, _SLASH_MDY_RE, _DMY_MON_RE, _MDY_TEXT_RE):
            for m in pat.finditer(text):
                _add("DATES_AND_AGE_OVER_89", 3, m.start(), m.end(), m.group(0))

    # 5. Fax numbers (identify fax spans so telephone doesn't double-tag them)
    fax_spans: list[tuple[int, int]] = []
    for m in _FAX_RE.finditer(text):
        fax_spans.append((m.start(), m.end()))
        _add("FAX_NUMBERS", 5, m.start(), m.end(), m.group(0))

    # 4. Telephone numbers
    for m in _PHONE_RE.finditer(text):
        if any(fs <= m.start() and m.end() <= fe for fs, fe in fax_spans):
            continue
        _add("TELEPHONE_NUMBERS", 4, m.start(), m.end(), m.group(0))

    # 6. Email addresses
    for m in _EMAIL_RE.finditer(text):
        _add("EMAIL_ADDRESSES", 6, m.start(), m.end(), m.group(0))

    # 7-13. Structured numeric/alphanumeric identifiers
    typed_patterns: tuple[tuple[str, int, re.Pattern[str]], ...] = (
        ("SSN", 7, _SSN_RE),
        ("MRN", 8, _MRN_RE),
        ("HEALTH_PLAN_BENEFICIARY", 9, _BENEFICIARY_RE),
        ("ACCOUNT_NUMBERS", 10, _ACCOUNT_RE),
        ("CERTIFICATE_LICENSE_NUMBERS", 11, _LICENSE_RE),
        ("VEHICLE_IDENTIFIERS", 12, _VEHICLE_RE),
        ("DEVICE_IDENTIFIERS", 13, _DEVICE_RE),
    )
    for cat, idx, pat in typed_patterns:
        for m in pat.finditer(text):
            _add(cat, idx, m.start(), m.end(), m.group(0))

    # 14. Web URLs
    for m in _URL_RE.finditer(text):
        raw_url = m.group(0).rstrip(".,;:)")
        if preserve_terms_urls and raw_url in _ALLOWED_TERMS_URLS:
            continue
        _add("WEB_URLS", 14, m.start(), m.start() + len(raw_url), raw_url)

    # 15. IP addresses (IPv4 + IPv6)
    for m in _IPV4_CANDIDATE_RE.finditer(text):
        if _is_valid_ipv4(m, text):
            _add("IP_ADDRESSES", 15, m.start(), m.end(), m.group(0))
    for m in _IPV6_RE.finditer(text):
        _add("IP_ADDRESSES", 15, m.start(), m.end(), m.group(0))

    # 16. Biometric identifiers
    for m in _BIOMETRIC_RE.finditer(text):
        _add("BIOMETRIC_IDENTIFIERS", 16, m.start(), m.end(), m.group(0))

    # 17. Full-face photos
    for m in _PHOTO_RE.finditer(text):
        _add("FULL_FACE_PHOTOS", 17, m.start(), m.end(), m.group(0))

    # 18. Other unique identifying numbers/codes (accession IDs, user home paths)
    for pat in (_ACCESSION_RE, _USER_HOME_PATH_RE):
        for m in pat.finditer(text):
            _add("OTHER_UNIQUE_IDENTIFYING_CODES", 18, m.start(), m.end(), m.group(0))

    findings.sort(key=lambda f: (f.start, f.identifier_index))
    return findings


def contains_residual_hipaa_phi(
    text: str,
    *,
    known_names: Sequence[str] = (),
    allow_public_board_event_dates: bool = False,
    preserve_terms_urls: bool = True,
) -> list[str]:
    """Return sorted `CATEGORY:masked_excerpt` tokens if any HIPAA Safe Harbor PHI remains in `text`."""
    findings = detect_hipaa_phi(
        text,
        known_names=known_names,
        allow_public_board_event_dates=allow_public_board_event_dates,
        preserve_terms_urls=preserve_terms_urls,
    )
    return [f"{f.category}:{f.masked_excerpt}" for f in findings]


def redact_clinical_phi(
    text: str,
    *,
    known_names: Sequence[str] = (),
    date_mode: Literal["year_only", "shift", "redact"] = "year_only",
    date_offset_days: Optional[int] = None,
    preserve_terms_urls: bool = True,
) -> str:
    """Scrub all 18 HIPAA Safe Harbor identifier classes from `text`."""
    if not text:
        return text
    out = text

    # 18b. OS home paths first so usernames inside paths do not fragment
    out = _USER_HOME_PATH_RE.sub("[REDACTED_PATH]", out)

    # 14. Web URLs (preserving mandatory attribution URLs when requested)
    def _sub_url(m: re.Match[str]) -> str:
        full = m.group(0)
        trimmed = full.rstrip(".,;:)")
        trailing = full[len(trimmed) :]
        if preserve_terms_urls and trimmed in _ALLOWED_TERMS_URLS:
            return full
        return f"[REDACTED_URL]{trailing}"

    out = _URL_RE.sub(_sub_url, out)

    # 6. Emails
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)

    # 3a. Explicit DOBs (always scrub before generic date coarsening/shifting)
    out = _DOB_RE.sub("DOB: [REDACTED_DOB]", out)

    # 3b. Ages > 89 -> 90+
    out = _AGE_OVER_89_HYPHEN_RE.sub(lambda m: f"90+{m.group('suffix')}", out)
    out = _AGE_OVER_89_PREFIX_RE.sub(lambda m: f"{m.group('prefix')}90+{m.group('unit')}", out)

    # 7-13 & 16-18. Labeled & structured IDs
    out = _SSN_RE.sub("[REDACTED_SSN]", out)
    out = _MRN_RE.sub("[REDACTED_MRN]", out)
    out = _BENEFICIARY_RE.sub("[REDACTED_BENEFICIARY_ID]", out)
    out = _ACCOUNT_RE.sub("[REDACTED_ACCOUNT_ID]", out)
    out = _LICENSE_RE.sub("[REDACTED_LICENSE_ID]", out)
    out = _VEHICLE_RE.sub("[REDACTED_VEHICLE_ID]", out)
    out = _DEVICE_RE.sub("[REDACTED_DEVICE_ID]", out)
    out = _BIOMETRIC_RE.sub("[REDACTED_BIOMETRIC_ID]", out)
    out = _PHOTO_RE.sub("[REDACTED_PHOTO_ID]", out)
    out = _ACCESSION_RE.sub("[REDACTED_ACCESSION_ID]", out)

    # 5 & 4. Fax and Phone
    out = _FAX_RE.sub("Fax: [REDACTED_FAX]", out)
    out = _PHONE_RE.sub(
        lambda m: f"{m.group('label')}[REDACTED_PHONE]" if m.group("label") else "[REDACTED_PHONE]",
        out,
    )

    # 15. IPv4 and IPv6
    out = _IPV4_CANDIDATE_RE.sub(lambda m: "[REDACTED_IP]" if _is_valid_ipv4(m, out) else m.group(0), out)
    out = _IPV6_RE.sub("[REDACTED_IP]", out)

    # 2. Geographic subdivisions smaller than a State
    out = _LABELED_GEO_RE.sub(lambda m: f"{m.group('label')}[REDACTED_ADDRESS]", out)
    out = _PO_BOX_RE.sub("[REDACTED_PO_BOX]", out)
    out = _STREET_ADDR_RE.sub("[REDACTED_ADDRESS]", out)
    out = _ZIP_LABELED_RE.sub(lambda m: f"{m.group('label')}: [REDACTED_ZIP]", out)
    out = _STATE_ZIP_RE.sub(lambda m: f"{m.group('state')}{m.group('sep')}[REDACTED_ZIP]", out)

    # 1. Names (labeled headers, Dr. honorifics, and structured known_names)
    out = _LABELED_NAME_RE.sub(lambda m: f"{m.group('label')}[REDACTED_NAME]", out)
    out = _DR_HONORIFIC_NAME_RE.sub("Dr. [REDACTED_NAME]", out)
    for pat in _compile_known_name_patterns(known_names):
        out = pat.sub("[REDACTED_NAME]", out)

    # 3c. Sub-year dates
    if date_mode == "shift":
        eff_offset = date_offset_days if (date_offset_days is not None and date_offset_days != 0) else -97
        out = shift_dates_preserving_intervals(out, eff_offset)
    elif date_mode == "redact":
        for pat in (_ISO_DATE_RE, _SLASH_MDY_RE, _DMY_MON_RE, _MDY_TEXT_RE):
            out = pat.sub("[REDACTED_DATE]", out)
    else:
        # HIPAA Safe Harbor default: coarsen full dates to 4-digit year only
        out = _ISO_DATE_RE.sub(lambda m: m.group("year"), out)
        out = _SLASH_MDY_RE.sub(lambda m: m.group("year"), out)
        out = _DMY_MON_RE.sub(lambda m: m.group("year"), out)
        out = _MDY_TEXT_RE.sub(lambda m: m.group("year"), out)

    return out


def redact_clinical_phi_obj(
    obj: Any,
    *,
    known_names: Sequence[str] = (),
    date_mode: Literal["year_only", "shift", "redact"] = "year_only",
    date_offset_days: Optional[int] = None,
    preserve_terms_urls: bool = True,
) -> Any:
    """Recursively scrub HIPAA Safe Harbor PHI across nested dicts, lists, tuples, and strings."""
    if isinstance(obj, str):
        return redact_clinical_phi(
            obj,
            known_names=known_names,
            date_mode=date_mode,
            date_offset_days=date_offset_days,
            preserve_terms_urls=preserve_terms_urls,
        )
    if isinstance(obj, Mapping):
        return {
            (
                redact_clinical_phi(
                    k,
                    known_names=known_names,
                    date_mode=date_mode,
                    date_offset_days=date_offset_days,
                    preserve_terms_urls=preserve_terms_urls,
                )
                if isinstance(k, str)
                else k
            ): redact_clinical_phi_obj(
                v,
                known_names=known_names,
                date_mode=date_mode,
                date_offset_days=date_offset_days,
                preserve_terms_urls=preserve_terms_urls,
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [
            redact_clinical_phi_obj(
                v,
                known_names=known_names,
                date_mode=date_mode,
                date_offset_days=date_offset_days,
                preserve_terms_urls=preserve_terms_urls,
            )
            for v in obj
        ]
    if isinstance(obj, tuple):
        return tuple(
            redact_clinical_phi_obj(
                v,
                known_names=known_names,
                date_mode=date_mode,
                date_offset_days=date_offset_days,
                preserve_terms_urls=preserve_terms_urls,
            )
            for v in obj
        )
    return obj


__all__ = [
    "HIPAA_IDENTIFIER_CATEGORIES",
    "PhiFinding",
    "contains_residual_hipaa_phi",
    "derive_case_date_offset_days",
    "detect_hipaa_phi",
    "redact_clinical_phi",
    "redact_clinical_phi_obj",
    "restore_shifted_dates",
    "shift_dates_preserving_intervals",
]
