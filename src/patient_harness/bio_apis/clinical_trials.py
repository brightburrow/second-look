"""ClinicalTrials.gov API v2 client and deterministic full Exclusion Criteria parser (`TrialEligibilityCard`)."""

from __future__ import annotations

from datetime import date
import hashlib
import html
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field
import yaml

from patient_harness.bio_apis.rate_limiter import BioApiClient
from patient_harness.schemas.contracts import SentenceRef, TrialEligibilityCard

CTGOV_V2_STUDY_URL = "https://clinicaltrials.gov/api/v2/studies/{nct_id}"

INACTIVE_TRIAL_STATUSES: frozenset[str] = frozenset(
    {
        "TERMINATED",
        "SUSPENDED",
        "COMPLETED",
        "WITHDRAWN",
        "NO_LONGER_AVAILABLE",
        "TEMPORARILY_NOT_AVAILABLE",
        "ACTIVE_NOT_RECRUITING",
        "ENROLLING_BY_INVITATION",
        "NOT_YET_RECRUITING",
        "UNKNOWN",
    }
)

_RESTRICTED_OR_FUTURE_TRIAL_STATUSES: frozenset[str] = frozenset(
    {
        "ENROLLING_BY_INVITATION",
        "NOT_YET_RECRUITING",
    }
)


def classify_ctgov_status(overall_status: str) -> tuple[bool, Optional[str]]:
    """Return `(is_actively_recruiting, status_alert)` consistently across CT.gov helpers."""
    norm = (overall_status or "UNKNOWN").strip().upper()
    if norm == "RECRUITING":
        return True, None
    if norm in _RESTRICTED_OR_FUTURE_TRIAL_STATUSES:
        return False, f"INACTIVE_OR_RESTRICTED ({norm})"
    return False, f"CLOSED_OR_INACTIVE ({norm})"

# Pan-oncology fallback checkpoint/target -> agent synonyms; extended via `config/oncology_multiomic.yaml`.
_DEFAULT_CHECKPOINT_TARGET_SYNONYMS: dict[str, tuple[str, ...]] = {
    "vista": ("vsir", "anti-vista", "ci-8993", "jnj-61610588", "ca-170", "hmbd-002", "w0180", "sg7", "k01401"),
    "vsir": ("vsir", "anti-vista", "ci-8993", "jnj-61610588", "ca-170", "hmbd-002", "w0180", "sg7", "k01401"),
    "pd-1": ("pembrolizumab", "nivolumab", "cemiplimab", "dostarlimab", "retifanlimab", "toripalimab", "tislelizumab", "anti-pd-1", "anti-pd1"),
    "pd1": ("pembrolizumab", "nivolumab", "cemiplimab", "dostarlimab", "retifanlimab", "toripalimab", "tislelizumab", "anti-pd-1", "anti-pd1"),
    "pd-l1": ("atezolizumab", "durvalumab", "avelumab", "anti-pd-l1", "anti-pdl1"),
    "pdl1": ("atezolizumab", "durvalumab", "avelumab", "anti-pd-l1", "anti-pdl1"),
    "ctla-4": ("ipilimumab", "tremelimumab", "botensilimab", "anti-ctla-4", "anti-ctla4"),
    "ctla4": ("ipilimumab", "tremelimumab", "botensilimab", "anti-ctla-4", "anti-ctla4"),
    "lag-3": ("relatlimab", "favezelimab", "fianlimab", "anti-lag-3", "anti-lag3"),
    "tigit": ("tiragolumab", "domvanalimab", "vibostolimab", "ociperlimab", "anti-tigit"),
    "met": ("capmatinib", "tepotinib", "savolitinib", "crizotinib", "cabozantinib", "amivantamab", "telisotuzumab"),
    "dll3": ("tarlatamab", "amg 757", "bi 764532", "obrixtamig", "hpn328", "gocatamig", "zl-1310", "ro7616789"),
    "idh1": ("vorasidenib", "ivosidenib", "olutasidenib", "safusidenib", "ag-881", "ag-120"),
    "idh2": ("enasidenib", "vorasidenib", "ag-221", "ag-881"),
    "her2": ("trastuzumab", "pertuzumab", "tucatinib", "lapatinib", "neratinib", "margetuximab", "zanidatamab", "t-dxd", "erbb2"),
    "egfr": ("osimertinib", "erlotinib", "gefitinib", "afatinib", "dacomitinib", "cetuximab", "panitumumab", "amivantamab", "lazertinib"),
    "alk": ("alectinib", "brigatinib", "lorlatinib", "ceritinib", "crizotinib", "ensartinib"),
    "braf": ("dabrafenib", "vemurafenib", "encorafenib", "tovorafenib"),
    "kras": ("sotorasib", "adagrasib", "divarasib", "daraxonrasib", "rmc-6236"),
    "parp": ("olaparib", "niraparib", "rucaparib", "talazoparib", "saruparib"),
    "cdk4": ("palbociclib", "ribociclib", "abemaciclib", "atirmociclib"),
    "trop2": ("sacituzumab", "datopotamab", "dato-dxd", "trodelvy"),
    "fgfr": ("erdafitinib", "pemigatinib", "futibatinib", "infigratinib", "lirafugratinib"),
    "ntrk": ("larotrectinib", "entrectinib", "repotrectinib"),
    "ros1": ("entrectinib", "repotrectinib", "talectrectinib", "crizotinib", "lorlatinib"),
    "ret": ("selpercatinib", "pralsetinib"),
    "bcl2": ("venetoclax", "sonrotoclax", "lisaftoclax"),
    "btk": ("ibrutinib", "acalabrutinib", "zanubrutinib", "pirtobrutinib"),
    "vegf": ("bevacizumab", "ramucirumab", "aflibercept", "axitinib", "lenvatinib", "cabozantinib"),
    "bcma": ("teclistamab", "elranatamab", "idecabtagene", "ciltacabtagene", "belantamab"),
}


def load_checkpoint_target_synonyms(
    config_path: Optional[Path | str] = None,
) -> dict[str, tuple[str, ...]]:
    """Load pan-cancer `checkpoint_target_synonyms` from `config/oncology_multiomic.yaml` merged with defaults."""
    merged: dict[str, list[str]] = {k: list(v) for k, v in _DEFAULT_CHECKPOINT_TARGET_SYNONYMS.items()}
    path = (
        Path(config_path)
        if config_path is not None
        else (Path(__file__).resolve().parents[3] / "config" / "oncology_multiomic.yaml")
    )
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            loaded = None
        if isinstance(loaded, dict) and isinstance(loaded.get("checkpoint_target_synonyms"), dict):
            for key, raw_syns in loaded["checkpoint_target_synonyms"].items():
                k_clean = str(key).strip().lower()
                if not k_clean or not isinstance(raw_syns, list):
                    continue
                existing = merged.get(k_clean, [])
                additions = [str(s).strip().lower() for s in raw_syns if str(s).strip()]
                merged[k_clean] = list(dict.fromkeys([*existing, *additions]))
    return {k: tuple(v) for k, v in merged.items()}


_CHECKPOINT_TARGET_SYNONYMS: dict[str, tuple[str, ...]] = load_checkpoint_target_synonyms()

_SECTION_INCLUSION_RE = re.compile(
    r"^\s*(?:(?:key|main|major|general|core|all)\s+|"
    r"(?:part|cohort|arm|phase|group|stage)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*\s*[-–—:]?\s*)*"
    r"inclusion\s+criteria"
    r"(?:\s*(?:"
    r"\([^)\n]{1,60}\)"
    r"|[-–—]\s*(?:(?:for|of)\s+)?(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+[a-z0-9,&/\-]+){0,6}"
    r"|(?:for|of)\s+(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+(?!\d{1,3}[.)]\s)(?![-*•●◦]\s)[a-z0-9,&/\-]+){0,6}"
    r"|(?:parts?|cohorts?|arms?|phases?|groups?|stages?)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*"
    r"))?\s*:?\s*$",
    re.IGNORECASE,
)
_SECTION_EXCLUSION_RE = re.compile(
    r"^\s*(?:(?:key|main|major|general|core|all)\s+|"
    r"(?:part|cohort|arm|phase|group|stage)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*\s*[-–—:]?\s*)*"
    r"exclusion\s+criteria"
    r"(?:\s*(?:"
    r"\([^)\n]{1,60}\)"
    r"|[-–—]\s*(?:(?:for|of)\s+)?(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+[a-z0-9,&/\-]+){0,6}"
    r"|(?:for|of)\s+(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+(?!\d{1,3}[.)]\s)(?![-*•●◦]\s)[a-z0-9,&/\-]+){0,6}"
    r"|(?:parts?|cohorts?|arms?|phases?|groups?|stages?)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*"
    r"))?\s*:?\s*$",
    re.IGNORECASE,
)
_SECTION_HEADER_INLINE_RE = re.compile(
    r"^\s*(?:(?:key|main|major|general|core|all)\s+|"
    r"(?:part|cohort|arm|phase|group|stage)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*\s*[-–—:]?\s*)*"
    r"(?P<kind>inclusion|exclusion)\s+criteria"
    r"(?:\s*(?:"
    r"\([^)\n]{1,60}\)"
    r"|[-–—]\s*(?:(?:for|of)\s+)?(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+(?!\d{1,3}[.)]\s)(?![-*•●◦]\s)[a-z0-9,&/\-]+){0,6}"
    r"|(?:for|of)\s+(?:all\s+)?(?:parts?|cohorts?|arms?|phases?|groups?|stages?|dose\s+\w+|patients?|subjects?)(?:\s+(?!\d{1,3}[.)]\s)(?![-*•●◦]\s)[a-z0-9,&/\-]+){0,6}"
    r"|(?:parts?|cohorts?|arms?|phases?|groups?|stages?)\s+[a-z0-9]+(?:\s*(?:and|&|/|-)\s*[a-z0-9]+)*"
    r"))?"
    r"\s*(?:"
    r":\s*(?P<after_colon>.+)"
    r"|\s+(?P<inline_bullet>(?:\d{1,3}[.)]|[-*•●◦])\s+.+)"
    r")\s*$",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•●◦]|(?:\d{1,3}|[a-zA-Z])[.)])\s+")

_PRIOR_VACCINE_EXCLUSION_RE = re.compile(
    r"\b(?:prior|previous|history\s+of|received|any)\b.{0,120}\b"
    r"(?:personalized|peptide|neoantigen|cancer|tumor|tumour|dendritic|mrna|idh1?)?\s*"
    r"(?:vaccine|vaccination|vaccines)\b",
    re.IGNORECASE,
)
_LIVE_ATTENUATED_VACCINE_RE = re.compile(
    r"\blive(?:[- ]attenuated)?\s+vaccines?\b",
    re.IGNORECASE,
)
_CANCER_VACCINE_QUALIFIER_RE = re.compile(
    r"\b(?:personalized|peptide|neoantigen|cancer|tumor|tumour|dendritic|mrna|idh1?|autologous)\b",
    re.IGNORECASE,
)
_IDH_INHIBITOR_SYNONYMS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *_DEFAULT_CHECKPOINT_TARGET_SYNONYMS["idh1"],
            *_DEFAULT_CHECKPOINT_TARGET_SYNONYMS["idh2"],
        )
    )
)
_IDH_SYN_ALT = "|".join(re.escape(s) for s in _IDH_INHIBITOR_SYNONYMS)
_PRIOR_IDH_INH_EXCLUSION_RE = re.compile(
    r"\b(?:prior|previous|history\s+of|received|current)\b.{0,100}\b"
    r"(?:idh1?|idh2?|idh1/2|mutant\s+idh)\s*(?:inhibitor|therapy|treatment)\b|"
    rf"\b(?:prior|previous|received)\b.{{0,80}}\b(?:{_IDH_SYN_ALT})\b",
    re.IGNORECASE,
)
_REQ_PRIOR_RT_RE = re.compile(
    r"\b(?:prior|previous|completed|received|following|after|failed)\b.{0,80}\b"
    r"(?:radiation(?:\s+therapy)?|radiotherapy|chemoradiation|chemoradiotherapy|\bRT\b)\b",
    re.IGNORECASE,
)
_REQ_PRIOR_TMZ_RE = re.compile(
    r"\b(?:prior|previous|completed|received|following|after|failed)\b.{0,80}\b"
    r"(?:temozolomide|\bTMZ\b)\b",
    re.IGNORECASE,
)
_REQ_PRIOR_GLIOMA_CRT_RE = re.compile(
    r"\b(?:prior|previous|completed|received|following|after|failed)\b.{0,80}\b"
    r"(?:chemoradiation|chemoradiotherapy)\b",
    re.IGNORECASE,
)
_GLIOMA_CONTEXT_RE = re.compile(
    r"\b(?:glioma|glioblastoma|gbm|astrocytoma|oligodendroglioma|cns\s+tumor)\b",
    re.IGNORECASE,
)
_MENOPAUSE_CONTRACEPTION_RE = re.compile(
    r"\b(?:post[- ]?menopausal|menopaus\w*|childbearing|contracepti\w*|oophorectomy|"
    r"hysterectomy|menses|amenorrhe\w*|reproductive\s+potential)\b",
    re.IGNORECASE,
)
_PERMISSIVE_OPTIONAL_PRIOR_RE = re.compile(
    r"\b(?:can|may|might|could|allowed\s+to|permitted\s+to)\s+have\s+(?:received|had|undergone)\b|"
    r"\b(?:with\s+or\s+without|optional)\b.{0,45}\b(?:radiation|radiotherapy|chemoradiation|chemoradiotherapy)\b|"
    r"\bif\s+(?:previously\s+)?received\b|"
    r"\b(?:recover(?:y|ed)|resolution|resolved)\b.{0,55}\b(?:from|after)\s+(?:prior|previous)\b|"
    r"\b(?:patients?|participants?|subjects?)\s+who\s+have\s+(?:received|had|undergone)\b.{0,90}\b(?:are\s+eligible|are\s+permitted|are\s+allowed|may\s+enroll|may\s+participate)\b",
    re.IGNORECASE,
)
_REQ_RECURRENT_OR_PROGRESSIVE_RE = re.compile(
    r"\b(?:recurrent|relapsed|progressive|progression|radiographic\s+progression|"
    r"measurable\s+(?:enhancing\s+)?disease|contrast[- ]enhancing\s+disease)\b",
    re.IGNORECASE,
)
_NEGATED_PROGRESSION_RE = re.compile(
    r"\b(?:without|no|absence\s+of|free\s+of)\s+(?:any\s+)?(?:evidence\s+of\s+)?"
    r"(?:distant\s+|radiographic\s+|disease\s+|clinical\s+)?"
    r"(?:recurrent|relapsed|progressive|progression)\b|"
    r"\bnon[- ]?(?:recurrent|relapsed|progressive)\b",
    re.IGNORECASE,
)
_EXCLUDE_RT_OR_NO_PRIOR_RT_RE = re.compile(
    r"\bno\s+prior\s+(?:radiation|radiotherapy|temozolomide|tmz)\b",
    re.IGNORECASE,
)
_NO_PRIOR_SYSTEMIC_THERAPY_RE = re.compile(
    r"\b(?:cannot\s+have\s+received\s+any\s+prior\s+(?:systemic\s+)?(?:anti-?cancer\s+)?"
    r"(?:therapy|treatment|chemotherapy)|"
    r"no\s+prior\s+(?:systemic\s+)?(?:anti-?cancer\s+)?(?:therapy|treatment|chemotherapy)|"
    r"treatment[- ]?na[iï]ve|previously\s+untreated|"
    r"has\s+not\s+received\s+(?:any\s+)?prior\s+(?:systemic\s+)?(?:therapy|treatment|chemotherapy))\b",
    re.IGNORECASE,
)
_PATIENT_METASTATIC_RE = re.compile(
    r"\b(?:metastatic|oligometastatic|stage\s*(?:iv|4)\b|distant\s+metastas\w*)\b",
    re.IGNORECASE,
)
_LOCALIZED_RESECTABLE_ONLY_RE = re.compile(
    r"\b(?:localized\b.{0,70}\b(?:upfront\s+)?resectable|upfront\s+resectable|"
    r"curative[- ]intent\s+surgical\s+resection|"
    r"successfully\s+undergone\s+(?:a\s+)?curative[- ]intent\s+(?:surgical\s+)?resection|"
    r"resected\s+(?:pancreatic|non[- ]?metastatic)\b|"
    r"without\s+(?:evidence\s+of\s+)?(?:distant\s+)?metasta(?:sis|ses|tic))\b",
    re.IGNORECASE,
)
_PRIOR_THERAPY_STOPWORDS: frozenset[str] = frozenset(
    {
        "prior", "oral", "daily", "once", "twice", "dose", "dosing", "therapy", "treatment",
        "primary", "care", "started", "since", "meals", "itching", "acid", "vitamin", "folic",
        "tablet", "tablets", "capsule", "capsules", "solution", "cream", "ointment", "topical",
        "extended", "release", "delayed", "agent", "agents", "drug", "drugs", "medicine",
        "medication", "clinical", "record", "patient", "adult", "cancer", "tumor", "tumour",
        "metastatic", "pancreatic", "normal", "other", "active", "study", "years", "months",
        "weeks", "baseline", "blood", "pressure", "for", "with", "from", "units", "every",
        "right", "left", "bilateral", "upper", "lower", "frontal", "temporal", "parietal",
        "occipital", "cerebellar", "brain", "cranial", "surgical", "surgery", "resection",
        "biopsy", "craniotomy", "excision", "ablation", "procedure", "local", "lesion",
        "grade", "stage", "cycle", "cycles", "regimen", "infusion", "first", "second", "third",
    }
)
_LOCAL_ONLY_THERAPY_RE = re.compile(
    r"^\s*(?:prior\s+)?(?:(?:right|left|bilateral|upper|lower|frontal|temporal|parietal|occipital|cerebellar|"
    r"laparoscopic|robotic|partial|total|subtotal|gross\s+total|radical|curative[- ]intent|surgical|"
    r"stereotactic|open|excisional|core|debulking|tumor)\s+)*"
    r"(?:resection|surgery|biopsy|craniotomy|excision|ablation|radiation(?:\s+therapy)?|"
    r"radiotherapy|srs|sbrt|wbrt|proton\s+therapy)(?:\s+only)?\s*$",
    re.IGNORECASE,
)


_US_COUNTRY_NAMES: frozenset[str] = frozenset(
    {"united states", "united states of america", "usa", "us", "u.s.", "u.s.a."}
)

_SITE_RECRUITING_STATUS = "RECRUITING"


def _is_us_country(country: Optional[str]) -> bool:
    if not country:
        return False
    return country.strip().lower() in _US_COUNTRY_NAMES


def _normalize_sex(raw_sex: Optional[str]) -> Optional[str]:
    if not raw_sex or not isinstance(raw_sex, str):
        return None
    norm = raw_sex.strip().upper()
    if norm in {"F", "FEMALE", "FEMALES", "WOMAN", "WOMEN"}:
        return "FEMALE"
    if norm in {"M", "MALE", "MALES", "MAN", "MEN"}:
        return "MALE"
    if norm in {"ALL", "BOTH", "ANY"}:
        return "ALL"
    return None


def _format_age_display(age_years: float) -> str:
    if float(age_years).is_integer():
        return str(int(age_years))
    return f"{age_years:.2f}".rstrip("0").rstrip(".")


def _parse_ctgov_age_years(raw_age: Any) -> Optional[float]:
    if not raw_age or not isinstance(raw_age, str):
        return None
    m = re.match(
        r"^\s*(\d+(?:\.\d+)?)\s*(years?|yrs?|months?|mos?|weeks?|wks?|days?)\s*$",
        raw_age,
        re.IGNORECASE,
    )
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith(("year", "yr")):
        return val
    if unit.startswith(("month", "mo")):
        return val / 12.0
    if unit.startswith(("week", "wk")):
        return val / 52.1775
    return val / 365.25


def _analyze_trial_locations(
    locations: Sequence[Any],
    overall_status: str,
) -> dict[str, Any]:
    """Parse per-site country and individual recruiting status from CT.gov `locations[]`.

    When individual locations carry explicit `status` fields, only locations with
    `status == "RECRUITING"` (on an overall `RECRUITING` study) count toward
    `us_recruiting_sites_count` and `total_recruiting_sites_count`. When no location
    entries include a `status` key (minimal fixtures or legacy records), listed sites
    inherit `overall_status` for recruiting counts.
    """
    valid_locs = [loc for loc in locations if isinstance(loc, Mapping)]
    has_explicit_site_status = any(
        bool(str(loc.get("status") or "").strip()) for loc in valid_locs
    )
    overall_norm = (overall_status or "UNKNOWN").strip().upper()

    countries_set: set[str] = set()
    recruiting_countries_set: set[str] = set()
    us_sites_count = 0
    us_recruiting_sites_count = 0
    total_recruiting_sites_count = 0
    site_status_counts: dict[str, int] = {}
    us_site_status_counts: dict[str, int] = {}

    for loc in valid_locs:
        country = str(loc.get("country") or "").strip()
        is_us = _is_us_country(country)
        if country:
            countries_set.add(country)
            if is_us:
                us_sites_count += 1

        raw_status = str(loc.get("status") or "").strip().upper()
        if has_explicit_site_status:
            eff_status = raw_status or "UNKNOWN"
        else:
            eff_status = overall_norm if overall_norm else "UNKNOWN"

        site_status_counts[eff_status] = site_status_counts.get(eff_status, 0) + 1
        if is_us:
            us_site_status_counts[eff_status] = us_site_status_counts.get(eff_status, 0) + 1

        is_site_recruiting = (
            overall_norm == _SITE_RECRUITING_STATUS and eff_status == _SITE_RECRUITING_STATUS
        )
        if is_site_recruiting:
            total_recruiting_sites_count += 1
            if country:
                recruiting_countries_set.add(country)
            if is_us:
                us_recruiting_sites_count += 1

    global_recruiting_zero_us_sites = (
        overall_norm == _SITE_RECRUITING_STATUS
        and len(valid_locs) > 0
        and us_recruiting_sites_count == 0
    )

    return {
        "countries": sorted(countries_set),
        "recruiting_countries": sorted(recruiting_countries_set),
        "us_sites_count": us_sites_count,
        "us_recruiting_sites_count": us_recruiting_sites_count,
        "total_recruiting_sites_count": total_recruiting_sites_count,
        "global_recruiting_zero_us_sites": global_recruiting_zero_us_sites,
        "site_status_counts": site_status_counts,
        "us_site_status_counts": us_site_status_counts,
        "has_explicit_site_status": has_explicit_site_status,
        "total_listed_sites": len(valid_locs),
    }
_ANTINEOPLASTIC_CUES: tuple[str, ...] = (
    "olaparib", "pembrolizumab", "nivolumab", "ipilimumab", "folfirinox", "mfolfirinox",
    "irinotecan", "oxaliplatin", "fluorouracil", "5-fu", "capecitabine", "gemcitabine",
    "paclitaxel", "nab-paclitaxel", "docetaxel", "cabazitaxel", "cisplatin", "carboplatin",
    "temozolomide", "lomustine", "carmustine", "procarbazine", "vorasidenib", "ivosidenib",
    "enasidenib", "olutasidenib", "osimertinib", "erlotinib", "gefitinib", "afatinib",
    "trastuzumab", "pertuzumab", "bevacizumab", "ramucirumab", "cetuximab", "panitumumab",
    "rucaparib", "niraparib", "talazoparib", "chemotherapy", "immunotherapy", "parp",
    "checkpoint", "sotorasib", "adagrasib", "dabrafenib", "trametinib", "vemurafenib",
    "encorafenib", "cobimetinib", "binimetinib", "palbociclib", "ribociclib", "abemaciclib",
    "venetoclax", "imatinib", "dasatinib", "nilotinib", "bosutinib", "ponatinib", "asciminib",
    "ibrutinib", "acalabrutinib", "zanubrutinib", "pirtobrutinib", "tarlatamab", "capmatinib",
    "tepotinib", "crizotinib", "alectinib", "brigatinib", "lorlatinib", "entrectinib",
    "larotrectinib", "repotrectinib", "selpercatinib", "pralsetinib", "cabozantinib",
    "lenvatinib", "sunitinib", "sorafenib", "pazopanib", "axitinib", "regorafenib",
    "tucatinib", "lapatinib", "neratinib", "erdafitinib", "pemigatinib", "futibatinib",
    "everolimus", "temsirolimus", "alpelisib", "capivasertib", "inavolisib", "belzutifan",
    "atezolizumab", "durvalumab", "avelumab", "cemiplimab", "dostarlimab", "relatlimab",
    "tremelimumab", "rituximab", "obinutuzumab", "daratumumab", "isatuximab", "teclistamab",
    "elranatamab", "brentuximab", "enfortumab", "sacituzumab", "datopotamab", "patritumab",
    "mirvetuximab", "tisotumab", "polatuzumab", "gemtuzumab", "inotuzumab", "loncastuximab",
    "doxorubicin", "epirubicin", "daunorubicin", "idarubicin", "mitoxantrone", "etoposide",
    "topotecan", "vincristine", "vinblastine", "vinorelbine", "eribulin", "pemetrexed",
    "methotrexate", "cyclophosphamide", "ifosfamide", "melphalan", "busulfan", "bendamustine",
    "dacarbazine", "mitomycin", "bleomycin", "cytarabine", "fludarabine", "cladribine",
    "azacitidine", "decitabine", "mercaptopurine", "thioguanine", "hydroxyurea",
    "lenalidomide", "pomalidomide", "thalidomide", "bortezomib", "carfilzomib", "ixazomib",
    "tamoxifen", "fulvestrant", "letrozole", "anastrozole", "exemestane", "abiraterone",
    "enzalutamide", "apalutamide", "darolutamide", "bicalutamide", "leuprolide", "goserelin",
    "degarelix", "folfox", "folfiri", "nalirifox", "r-chop", "abvd", "car-t", "tcr-t",
    "lifileucel", "vaccine", "neoantigen",
)

_ANTINEOPLASTIC_INN_STEM_RE = re.compile(
    r"\b[a-z][a-z0-9-]{2,28}(?:tinib|ciclib|parib|rafenib|metinib|lisib|toclax|sidenib|"
    r"zomib|platin|taxel|tecan|rubicin|mustine|citabine|lutamide|degib|sertib|trectinib|"
    r"percatinib|setinib|brutinib|rasib|tamig|tuzumab|umab|ximab|zomab|vedotin|deruxtecan|"
    r"govitecan|emtansine|soravtansine|ozogamicin|tesirine|mafodotin|leucel|tagene)\b",
    re.IGNORECASE,
)

# Supportive, antimicrobial, cardiovascular, endocrine-replacement, GI, and analgesic medications
# that must NEVER classify a cancer patient as having received prior systemic anticancer therapy.
_SUPPORTIVE_NON_ANTINEOPLASTIC_MEDS: frozenset[str] = frozenset(
    {
        "amoxicillin", "clavulanate", "azithromycin", "ciprofloxacin", "levofloxacin",
        "moxifloxacin", "cephalexin", "ceftriaxone", "cefepime", "piperacillin", "tazobactam",
        "meropenem", "ertapenem", "doxycycline", "minocycline", "vancomycin", "linezolid",
        "trimethoprim", "sulfamethoxazole", "bactrim", "acyclovir", "valacyclovir", "entecavir",
        "tenofovir", "fluconazole", "voriconazole", "posaconazole", "isavuconazole",
        "itraconazole", "ketoconazole", "micafungin", "caspofungin", "atorvastatin",
        "rosuvastatin", "simvastatin", "pravastatin", "lovastatin", "ezetimibe", "fenofibrate",
        "omeprazole", "pantoprazole", "esomeprazole", "lansoprazole", "rabeprazole",
        "dexlansoprazole", "famotidine", "ranitidine", "cimetidine", "vonoprazan", "sucralfate",
        "ondansetron", "granisetron", "palonosetron", "prochlorperazine", "metoclopramide",
        "olanzapine", "aprepitant", "fosaprepitant", "lorazepam", "alprazolam", "clonazepam",
        "diazepam", "zolpidem", "trazodone", "sertraline", "escitalopram", "citalopram",
        "fluoxetine", "paroxetine", "venlafaxine", "duloxetine", "bupropion", "mirtazapine",
        "levothyroxine", "liothyronine", "metformin", "glipizide", "empagliflozin",
        "dapagliflozin", "semaglutide", "sitagliptin", "insulin", "lisinopril", "enalapril",
        "losartan", "valsartan", "amlodipine", "nifedipine", "diltiazem", "verapamil",
        "metoprolol", "atenolol", "carvedilol", "propranolol", "furosemide", "torsemide",
        "hydrochlorothiazide", "spironolactone", "gabapentin", "pregabalin", "levetiracetam",
        "lacosamide", "lamotrigine", "topiramate", "phenytoin", "carbamazepine", "oxcarbazepine",
        "acetaminophen", "paracetamol", "ibuprofen", "naproxen", "celecoxib", "meloxicam",
        "aspirin", "clopidogrel", "apixaban", "rivaroxaban", "edoxaban", "dabigatran",
        "enoxaparin", "heparin", "warfarin", "morphine", "oxycodone", "hydromorphone",
        "fentanyl", "tramadol", "codeine", "dexamethasone", "prednisone", "methylprednisolone",
        "hydrocortisone", "fludrocortisone", "diphenhydramine", "hydroxyzine", "cetirizine",
        "loratadine", "fexofenadine", "filgrastim", "pegfilgrastim", "epoetin", "darbepoetin",
        "eltrombopag", "romiplostim", "allopurinol", "febuxostat", "rasburicase", "leucovorin",
        "mesna", "dexrazoxane", "zoledronic", "denosumab", "alendronate", "cholecalciferol",
        "ergocalciferol", "cyanocobalamin", "biotin", "melatonin", "sennosides", "polyethylene",
        "docusate", "loperamide", "diphenoxylate", "ursodiol", "benzonatate", "albuterol",
        "fluticasone", "tiotropium", "montelukast", "tamsulosin", "finasteride", "sildenafil",
    }
)


def _is_antineoplastic_therapy_entry(raw_entry: str) -> bool:
    """Return True iff `raw_entry` represents a systemic anticancer/antineoplastic drug or regimen (never supportive care or local surgery/RT)."""
    cleaned = (raw_entry or "").strip()
    if not cleaned or _LOCAL_ONLY_THERAPY_RE.fullmatch(cleaned):
        return False
    low = cleaned.lower()
    core_words = _extract_core_drug_words(cleaned)
    if core_words and all(w in _SUPPORTIVE_NON_ANTINEOPLASTIC_MEDS for w in core_words):
        return False
    if any(
        re.search(rf"(?<![a-z0-9]){re.escape(cue)}(?![a-z0-9])", low)
        for cue in _ANTINEOPLASTIC_CUES
    ):
        return True
    if _ANTINEOPLASTIC_INN_STEM_RE.search(low):
        return True
    for syns in _CHECKPOINT_TARGET_SYNONYMS.values():
        if any(re.search(rf"(?<![a-z0-9]){re.escape(syn)}(?![a-z0-9])", low) for syn in syns):
            return True
    return False


def _unescape_ctgov_text(text: str) -> str:
    """Clean CT.gov API markdown/HTML escape sequences (e.g. \\&lt;, \\[hBsAg\\], \\>=, =\\<)."""
    if not text:
        return ""
    cleaned = re.sub(r"\\(&[a-zA-Z#0-9]+;)", r"\1", text)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\\([\[\]<>_=*+~`])", r"\1", cleaned)
    return cleaned


def _extract_core_drug_words(raw_therapy: str) -> list[str]:
    """Extract clean drug-name tokens from a medication/therapy string, ignoring notes/doses/stopwords."""
    stripped = re.sub(r"\([^)]*\)", " ", raw_therapy)
    stripped = re.sub(
        r"\b\d[\d,.]*\s*(?:mg|mcg|ug|g|units?|iu|ml|%)\b.*$", "", stripped, flags=re.IGNORECASE
    )
    stripped = re.sub(
        r"\b(?:started|since|initiated|by\s+primary|for\s+bp|with\s+meals|prn)\b.*$",
        "",
        stripped,
        flags=re.IGNORECASE,
    )
    words = [
        w.lower()
        for w in re.findall(r"[a-z0-9-]{4,}", stripped.lower())
        if w.lower() not in _PRIOR_THERAPY_STOPWORDS and not w.isdigit()
    ]
    return list(dict.fromkeys(words))


class PatientTrialContext(BaseModel):
    """Structured patient treatment history, demographics, and Stage 2A lab profile for deterministic trial eligibility auditing."""

    model_config = ConfigDict(extra="ignore")

    diagnosis: str = ""
    disease_status: Literal[
        "NED", "STABLE", "RECURRENT", "PROGRESSIVE", "NEWLY_DIAGNOSED", "UNKNOWN"
    ] = "STABLE"
    prior_therapies: list[str] = Field(default_factory=list)
    active_medications: list[str] = Field(default_factory=list)
    prior_radiation: bool = False
    prior_temozolomide: bool = False
    prior_personalized_vaccine: bool = False
    claimed_target_or_mechanism: Optional[str] = None
    germline_hazards: list[str] = Field(default_factory=list)
    biomarkers: dict[str, Any] = Field(default_factory=dict)
    actionable_biomarkers: list[str] = Field(default_factory=list)
    age_years: Optional[float] = None
    sex: Optional[str] = None
    patient_country: Optional[str] = None
    allow_conditional_at_progression: bool = False

    # Verified Stage 2A lab & clinical quantitative eligibility fields (all optional)
    anc_per_ul: Optional[float] = None
    platelets_per_ul: Optional[float] = None
    hemoglobin_g_dl: Optional[float] = None
    total_bilirubin_mg_dl: Optional[float] = None
    total_bilirubin_uln_ratio: Optional[float] = None
    ast_uln_ratio: Optional[float] = None
    alt_uln_ratio: Optional[float] = None
    crcl_ml_min: Optional[float] = None
    egfr_ml_min: Optional[float] = None
    qtc_ms: Optional[float] = None
    ecog_ps: Optional[int] = None
    kps_score: Optional[int] = None
    lvef_pct: Optional[float] = None
    bsa_m2: Optional[float] = None
    has_liver_metastases: Optional[bool] = None
    has_gilbert_syndrome: Optional[bool] = None
    prior_systemic_lines_count: Optional[int] = None
    days_since_last_systemic_tx: Optional[int] = None
    days_since_last_rt: Optional[int] = None
    days_since_major_surgery: Optional[int] = None
    last_systemic_tx_modality: Optional[
        Literal[
            "chemotherapy",
            "tki_small_molecule",
            "immunotherapy_mab",
            "nitrosourea_mitomycin",
            "investigational",
            "other",
        ]
    ] = None
    last_systemic_tx_half_life_days: Optional[float] = None
    treat_washout_as_scheduling_caveat: bool = False
    has_active_cns_mets: Optional[bool] = None
    has_treated_stable_cns_mets: Optional[bool] = None
    has_untreated_asymptomatic_cns_mets: Optional[bool] = None
    has_leptomeningeal_disease: Optional[bool] = None

    def effective_has_liver_metastases(self) -> bool:
        if self.has_liver_metastases is not None:
            return bool(self.has_liver_metastases)
        return bool(
            re.search(
                r"\b(?:(?:liver|hepatic)\s+metastas\w*|hepatocellular\s+carcinoma|\bhcc\b)\b",
                self.diagnosis or "",
                re.IGNORECASE,
            )
        )

    def effective_has_gilbert_syndrome(self) -> bool:
        if self.has_gilbert_syndrome is not None:
            return bool(self.has_gilbert_syndrome)
        blob = " ".join([self.diagnosis or "", *self.germline_hazards]).lower()
        return bool(
            re.search(
                r"\bgilbert(?:'?s)?\b|\bugt1a1\s*(?:\*28/\*28|\*6/\*6|\*6/\*28|homozygous|poor\s+metabolizer)\b",
                blob,
            )
        )

    def has_prior_vaccine(self) -> bool:
        if self.prior_personalized_vaccine:
            return True
        combined = " ".join([*self.prior_therapies, *self.active_medications]).lower()
        return any(
            tok in combined
            for tok in ("vaccine", "neoantigen", "peptide vaccine", "personalized vaccine", "dendritic cell")
        )

    def has_prior_idh_inhibitor(self) -> bool:
        combined = " ".join([*self.prior_therapies, *self.active_medications]).lower()
        return any(
            tok in combined
            for tok in (
                *_IDH_INHIBITOR_SYNONYMS,
                "idh inhibitor",
                "idh1 inhibitor",
                "idh2 inhibitor",
                "idh1/2 inhibitor",
            )
        )

    def has_prior_rt(self) -> bool:
        if self.prior_radiation:
            return True
        combined = " ".join(self.prior_therapies).lower()
        return any(tok in combined for tok in ("radiation", "radiotherapy", "chemoradiation"))

    def has_prior_tmz(self) -> bool:
        if self.prior_temozolomide:
            return True
        combined = " ".join(self.prior_therapies).lower()
        return any(tok in combined for tok in ("temozolomide", "tmz"))


def parse_eligibility_criteria(criteria_text: str) -> tuple[list[str], list[str]]:
    """Deterministically parse 100% of Inclusion and Exclusion bullets from CT.gov eligibility text."""
    if not criteria_text or not criteria_text.strip():
        return [], []
    criteria_text = _unescape_ctgov_text(criteria_text)

    inclusions: list[str] = []
    exclusions: list[str] = []
    section: Optional[str] = None
    current_bullet: list[str] = []

    def _flush() -> None:
        nonlocal current_bullet
        if not current_bullet:
            return
        joined = " ".join(part.strip() for part in current_bullet if part.strip()).strip()
        current_bullet = []
        if not joined:
            return
        if section == "exclusion":
            exclusions.append(joined)
        elif section == "inclusion":
            inclusions.append(joined)

    for raw_line in criteria_text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush()
            continue

        if _SECTION_INCLUSION_RE.match(line):
            _flush()
            section = "inclusion"
            continue
        if _SECTION_EXCLUSION_RE.match(line):
            _flush()
            section = "exclusion"
            continue

        # Handle inline headers like "Exclusion Criteria: Prior vaccine..." or
        # "Key Exclusion Criteria for Part 2 1. Active infection..."
        inline_match = _SECTION_HEADER_INLINE_RE.match(line)
        if inline_match:
            _flush()
            section = inline_match.group("kind").lower()
            remainder = (inline_match.group("after_colon") or inline_match.group("inline_bullet") or "").strip()
            if remainder:
                cleaned_rem = _BULLET_PREFIX_RE.sub("", remainder).strip()
                if cleaned_rem:
                    current_bullet.append(cleaned_rem)
            continue

        if section is None:
            section = "inclusion"

        if _BULLET_PREFIX_RE.match(raw_line):
            _flush()
            cleaned = _BULLET_PREFIX_RE.sub("", raw_line).strip()
            if cleaned:
                current_bullet.append(cleaned)
        else:
            # Continuation line or unbulleted criterion line
            if current_bullet and not current_bullet[-1].endswith((".", ";", ":")):
                current_bullet.append(line)
            else:
                _flush()
                current_bullet.append(line)

    _flush()
    return inclusions, exclusions


def _extract_intervention_strings(protocol_section: Mapping[str, Any]) -> tuple[list[str], str]:
    arms_mod = protocol_section.get("armsInterventionsModule") or {}
    raw_interventions = arms_mod.get("interventions") or []
    names: list[str] = []
    full_blob_parts: list[str] = []
    for item in raw_interventions:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "").strip()
        itype = str(item.get("type") or "").strip()
        desc = str(item.get("description") or "").strip()
        others = [str(o).strip() for o in (item.get("otherNames") or []) if str(o).strip()]
        if name:
            label = f"{name} ({itype})" if itype else name
            names.append(label)
            full_blob_parts.append(name)
        full_blob_parts.extend(others)
        if desc:
            full_blob_parts.append(desc)
    return names, " | ".join(full_blob_parts)


def verify_interventions_against_claim(
    *,
    nct_id: str,
    acronym: str,
    title: str,
    interventions: Sequence[str],
    intervention_blob: str,
    claimed_target_or_mechanism: Optional[str],
) -> list[str]:
    """Verify actual study interventions against acronyms and claimed targets/mechanisms.

    Catches acronym traps such as NCT07831369 ("VISTA" = valproic acid + irinotecan + simvastatin)
    being mistaken for an anti-VISTA (VSIR) immune checkpoint inhibitor.
    """
    conflicts: list[str] = []
    if not claimed_target_or_mechanism:
        return conflicts

    claim_low = claimed_target_or_mechanism.strip().lower()
    blob_low = f"{' '.join(interventions)} {intervention_blob}".lower()
    acronym_low = (acronym or "").strip().lower()

    # 1. Explicit VISTA / VSIR checkpoint acronym guard
    is_vista_checkpoint_claim = any(
        tok in claim_low for tok in ("anti-vista", "vista checkpoint", "vista inhibitor", "vsir", "vista antibody")
    ) or (claim_low == "vista")
    if is_vista_checkpoint_claim:
        has_real_vsir_agent = any(syn in blob_low for syn in _CHECKPOINT_TARGET_SYNONYMS["vista"])
        # Check if trial only has acronym "VISTA" while interventions are unrelated drugs (e.g. valproic acid/irinotecan/simvastatin)
        if not has_real_vsir_agent:
            conflicts.append(
                f"ACRONYM_INTERVENTION_MISMATCH ({nct_id}): Acronym '{acronym or 'VISTA'}' tests actual "
                f"interventions [{', '.join(interventions) or 'none listed'}], NOT claimed '{claimed_target_or_mechanism}'."
            )
            return conflicts

    # 2. General known target/drug-class verification
    for target_key, drug_synonyms in _CHECKPOINT_TARGET_SYNONYMS.items():
        if re.search(rf"\b(?:anti-)?{re.escape(target_key)}\b", claim_low):
            direct_target_hit = (
                re.search(rf"\b(?:anti-)?{re.escape(target_key)}\b", blob_low) is not None
                and target_key != acronym_low
            )
            synonym_hit = any(syn in blob_low for syn in drug_synonyms)
            if not (direct_target_hit or synonym_hit):
                conflicts.append(
                    f"ACRONYM_INTERVENTION_MISMATCH ({nct_id}): Claimed mechanism '{claimed_target_or_mechanism}' "
                    f"is unsupported by actual interventions [{', '.join(interventions) or 'none listed'}] "
                    f"(acronym='{acronym}', title='{title[:80]}')."
                )
                return conflicts

    # 3. Generic acronym-only false match: claim appears in acronym/title, but none of the claim's
    # meaningful tokens appear in the actual intervention names/descriptions.
    stop_words = {
        "anti",
        "inhibitor",
        "checkpoint",
        "therapy",
        "treatment",
        "drug",
        "agent",
        "study",
        "trial",
        "target",
        "targeted",
        "pathway",
        "antibody",
        "mab",
        "adc",
        "vaccine",
    }
    claim_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", claim_low)
        if tok not in stop_words
    ]
    if claim_tokens and acronym_low and any(tok == acronym_low for tok in claim_tokens):
        if not any(tok in blob_low for tok in claim_tokens if tok != acronym_low) and acronym_low not in blob_low:
            conflicts.append(
                f"ACRONYM_INTERVENTION_MISMATCH ({nct_id}): Study acronym '{acronym}' does not match "
                f"actual interventions [{', '.join(interventions) or 'none listed'}] for claim '{claimed_target_or_mechanism}'."
            )
    return conflicts


def _make_trial_sentence_ref(
    nct_id: str,
    summary_text: str,
    *,
    sentence_index: Optional[Any] = None,
) -> list[SentenceRef]:
    doc_id = f"ctgov:{nct_id}"
    clean_text = " ".join(summary_text.split()).strip()
    if not clean_text.endswith((".", "!", "?")):
        clean_text = clean_text + "."

    if sentence_index is not None:
        records = sentence_index.index_document(doc_id, clean_text, provenance="BIO_API_GROUNDED")
        if records:
            sids = [r.sentence_idx for r in records[: min(3, len(records))]]
            return [sentence_index.hydrate_ref(doc_id, sids)]

    raw_bytes = clean_text.encode("utf-8")
    return [
        SentenceRef(
            doc_id=doc_id,
            sentence_ids=[1],
            provenance="BIO_API_GROUNDED",
            hydrated_verbatim=clean_text,
            utf8_byte_span=(0, len(raw_bytes)),
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
        )
    ]


_WORD_NUMBERS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}

_NUM_PAT = r"\d+(?:,\d{3})*(?:\.\d+)?"
_CELL_UNIT_SCALE_1000_RE = re.compile(
    r"(?:(?:x|\*)\s*10\s*(?:\^|\*|e)?\s*9\s*/\s*l\b|"
    r"(?:x|\*)\s*10\s*(?:\^|\*|e)?\s*3\s*/\s*(?:ul|mcl|mm3|mm\^3)\b|"
    r"\bk\s*/\s*(?:ul|mcl|mm3|mm\^3)\b|"
    r"\bg\s*/\s*l\b|"
    r"\bthousands?\s*/\s*(?:ul|mcl|mm3)\b|"
    r"\b10\s*\^?\s*9\s*/\s*l\b|"
    r"\b10\s*\^?\s*3\s*/\s*(?:ul|mcl|mm3)\b)",
    re.IGNORECASE,
)
_CELL_UNIT_SCALE_100K_RE = re.compile(
    r"(?:(?:x|\*)\s*10\s*(?:\^|\*|e)?\s*11\s*/\s*l\b|"
    r"(?:x|\*)\s*10\s*(?:\^|\*|e)?\s*5\s*/\s*(?:ul|mcl|mm3|mm\^3)\b|"
    r"\b10\s*\^?\s*11\s*/\s*l\b|"
    r"\b10\s*\^?\s*5\s*/\s*(?:ul|mcl|mm3)\b)",
    re.IGNORECASE,
)
_CELL_UNIT_PER_UL_RE = re.compile(
    r"(?:cells?\s*/\s*(?:ul|mcl|mm3|mm\^3)\b|/\s*(?:ul|mcl|mm3|mm\^3)\b)",
    re.IGNORECASE,
)


def _normalize_quant_text(text: str) -> str:
    """Normalize unicode comparators, units, and verbal inequalities for deterministic regex parsing."""
    s = _unescape_ctgov_text(text)
    replacements = (
        ("≥", ">="),
        ("≤", "<="),
        ("×", "x"),
        ("–", "-"),
        ("—", "-"),
        ("µ", "u"),
        ("μ", "u"),
        ("⁹", "^9"),
        ("³", "^3"),
        ("⁵", "^5"),
        ("²", "^2"),
        ("¹¹", "^11"),
        ("=>", ">="),
        ("=<", "<="),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    # Normalize common verbal comparators carefully
    s = re.sub(r"\bgreater\s+than\s+or\s+equal\s+to\b", ">=", s, flags=re.IGNORECASE)
    s = re.sub(r"\bless\s+than\s+or\s+equal\s+to\b", "<=", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:not\s+more\s+than|no\s+more\s+than|at\s+most|not\s+to\s+exceed|not\s+exceeding)\b", "<=", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:at\s+least|minimum\s+of)\b", ">=", s, flags=re.IGNORECASE)
    s = re.sub(r"\bmore\s+than\b", ">", s, flags=re.IGNORECASE)
    s = re.sub(r"\bgreater\s+than\b", ">", s, flags=re.IGNORECASE)
    s = re.sub(r"\bless\s+than\b", "<", s, flags=re.IGNORECASE)
    return " ".join(s.split())


def _parse_num(raw: str) -> float:
    return float(raw.replace(",", "").strip())


def _word_or_int(raw: str) -> Optional[int]:
    low = raw.strip().lower()
    if low.isdigit():
        return int(low)
    return _WORD_NUMBERS.get(low)


def _convert_cell_count_to_per_ul(val: float, unit_tail: str, *, is_platelets: bool = False) -> float:
    tail = (unit_tail or "").strip()
    if _CELL_UNIT_SCALE_100K_RE.search(tail):
        return val * 100_000.0
    if _CELL_UNIT_SCALE_1000_RE.search(tail):
        return val * 1_000.0
    if _CELL_UNIT_PER_UL_RE.search(tail):
        return val
    # Unitless fallback heuristic grounded in standard clinical hematology scales
    if is_platelets:
        return val * 1_000.0 if val < 1_000.0 else val
    return val * 1_000.0 if val < 50.0 else val


def _strip_exception_parentheticals(text: str, keywords: tuple[str, ...]) -> str:
    """Strip conditional exception clauses (e.g., Gilbert's syndrome or liver-mets relaxations) to keep primary thresholds clean."""
    kw_alt = "|".join(re.escape(k) for k in keywords)
    cleaned = re.sub(rf"\([^)]*(?:{kw_alt})[^)]*\)", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(
        rf"\b(?:or|except|unless)\b[^.;,]*\b(?:{kw_alt})\b[^.;,]*",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned


def _format_num(val: float) -> str:
    if float(val).is_integer():
        return str(int(val))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def _eval_floor(patient_val: float, threshold: float, op: str) -> bool:
    if op == ">":
        return patient_val > threshold
    return patient_val >= threshold - 1e-9


def _eval_ceiling(patient_val: float, threshold: float, op: str) -> bool:
    if op == "<":
        return patient_val < threshold
    return patient_val <= threshold + 1e-9


def evaluate_quantitative_eligibility(
    inclusions: Sequence[str],
    exclusions: Sequence[str],
    patient_context: PatientTrialContext,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministically parse quantitative eligibility cutoffs and evaluate against verified Stage 2A patient fields.

    Returns `(quantitative_eligibility_checks, conflict_messages)`.
    Each check dict has exact keys: `{"criterion", "threshold", "patient_value", "status", "detail"}`.
    """
    checks: list[dict[str, Any]] = []
    conflicts: list[str] = []
    ctx = patient_context

    norm_inclusions = [(b, _normalize_quant_text(b)) for b in inclusions]
    norm_exclusions = [(b, _normalize_quant_text(b)) for b in exclusions]

    def _record(
        criterion: str,
        threshold: str,
        patient_value: Any,
        passed: bool,
        detail: str,
    ) -> None:
        status = "PASS" if passed else "FAIL"
        checks.append(
            {
                "criterion": criterion,
                "threshold": threshold,
                "patient_value": patient_value,
                "status": status,
                "detail": detail,
            }
        )
        if not passed:
            conflicts.append(
                f"QUANTITATIVE_ELIGIBILITY_CONFLICT[{criterion.upper()}]: {detail}"
            )

    # 1. ANC floor (cells/uL, handling x10^9/L == *1000 /uL)
    if ctx.anc_per_ul is not None:
        anc_inc_re = re.compile(
            rf"\b(?:absolute\s+neutrophil\s+count(?:\s*\(anc\))?|anc|neutrophils?)\b"
            rf"[^.;\n<>,]{{0,35}}?(?P<op>>=|>)\s*(?P<val>{_NUM_PAT})\s*"
            rf"(?P<unit>(?:(?:x|\*)\s*10\s*(?:\^|\*|e)?\s*[39]\s*(?:cells?\s*)?/\s*(?:l|ul|mcl|mm3|mm\^3)|"
            rf"10\s*\^?\s*[39]\s*(?:cells?\s*)?/\s*(?:l|ul|mcl|mm3|mm\^3)|"
            rf"(?:cells?|k|thousands?)?\s*/\s*(?:ul|mcl|mm3|mm\^3)|g\s*/\s*l)?)",
            re.IGNORECASE,
        )
        anc_exc_re = re.compile(
            rf"\b(?:absolute\s+neutrophil\s+count(?:\s*\(anc\))?|anc|neutrophils?)\b"
            rf"[^.;\n<>,]{{0,35}}?(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*"
            rf"(?P<unit>(?:(?:x|\*)\s*10\s*(?:\^|\*|e)?\s*[39]\s*(?:cells?\s*)?/\s*(?:l|ul|mcl|mm3|mm\^3)|"
            rf"10\s*\^?\s*[39]\s*(?:cells?\s*)?/\s*(?:l|ul|mcl|mm3|mm\^3)|"
            rf"(?:cells?|k|thousands?)?\s*/\s*(?:ul|mcl|mm3|mm\^3)|g\s*/\s*l)?)",
            re.IGNORECASE,
        )
        anc_candidates: list[tuple[float, str, str]] = []
        for raw_b, nb in norm_inclusions:
            for m in anc_inc_re.finditer(nb):
                thr = _convert_cell_count_to_per_ul(_parse_num(m.group("val")), m.group("unit"), is_platelets=False)
                if 100.0 <= thr <= 10_000.0:
                    anc_candidates.append((thr, m.group("op"), raw_b))
        for raw_b, nb in norm_exclusions:
            for m in anc_exc_re.finditer(nb):
                thr = _convert_cell_count_to_per_ul(_parse_num(m.group("val")), m.group("unit"), is_platelets=False)
                if 100.0 <= thr <= 10_000.0:
                    req_op = ">" if m.group("op") == "<=" else ">="
                    anc_candidates.append((thr, req_op, raw_b))
        if anc_candidates:
            thr, op, src_b = max(anc_candidates, key=lambda x: (x[0], 1 if x[1] == ">" else 0))
            passed = _eval_floor(ctx.anc_per_ul, thr, op)
            thr_str = f"{op} {_format_num(thr)} /uL"
            _record(
                "anc_per_ul",
                thr_str,
                ctx.anc_per_ul,
                passed,
                f"Patient ANC {_format_num(ctx.anc_per_ul)} /uL {'meets' if passed else 'fails'} "
                f"trial requirement {thr_str} ({src_b[:140]}).",
            )

    # 2. Platelets floor (cells/uL, handling 100,000/uL vs 100 x10^9/L)
    if ctx.platelets_per_ul is not None:
        plt_inc_re = re.compile(
            rf"\b(?:platelet(?:\s+count)?s?|plt)\b"
            rf"[^.;\n<>,]{{0,35}}?(?P<op>>=|>)\s*(?P<val>{_NUM_PAT})\s*"
            rf"(?P<unit>(?:(?:x|\*)\s*10\s*(?:\^|\*|e)?\s*(?:11|9|5|3)\s*(?:cells?\s*)?/\s*(?:l|ul|mcl|mm3|mm\^3)|"
            rf"10\s*\^?\s*(?:11|9|5|3)\s*(?:cells?\s*)?/\s*(?:l|ul|mcl|mm3|mm\^3)|"
            rf"(?:cells?|k|thousands?)?\s*/\s*(?:ul|mcl|mm3|mm\^3)|g\s*/\s*l)?)",
            re.IGNORECASE,
        )
        plt_exc_re = re.compile(
            rf"\b(?:platelet(?:\s+count)?s?|plt)\b"
            rf"[^.;\n<>,]{{0,35}}?(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*"
            rf"(?P<unit>(?:(?:x|\*)\s*10\s*(?:\^|\*|e)?\s*(?:11|9|5|3)\s*(?:cells?\s*)?/\s*(?:l|ul|mcl|mm3|mm\^3)|"
            rf"10\s*\^?\s*(?:11|9|5|3)\s*(?:cells?\s*)?/\s*(?:l|ul|mcl|mm3|mm\^3)|"
            rf"(?:cells?|k|thousands?)?\s*/\s*(?:ul|mcl|mm3|mm\^3)|g\s*/\s*l)?)",
            re.IGNORECASE,
        )
        plt_candidates: list[tuple[float, str, str]] = []
        for raw_b, nb in norm_inclusions:
            for m in plt_inc_re.finditer(nb):
                thr = _convert_cell_count_to_per_ul(_parse_num(m.group("val")), m.group("unit"), is_platelets=True)
                if 10_000.0 <= thr <= 500_000.0:
                    plt_candidates.append((thr, m.group("op"), raw_b))
        for raw_b, nb in norm_exclusions:
            for m in plt_exc_re.finditer(nb):
                thr = _convert_cell_count_to_per_ul(_parse_num(m.group("val")), m.group("unit"), is_platelets=True)
                if 10_000.0 <= thr <= 500_000.0:
                    req_op = ">" if m.group("op") == "<=" else ">="
                    plt_candidates.append((thr, req_op, raw_b))
        if plt_candidates:
            thr, op, src_b = max(plt_candidates, key=lambda x: (x[0], 1 if x[1] == ">" else 0))
            passed = _eval_floor(ctx.platelets_per_ul, thr, op)
            thr_str = f"{op} {_format_num(thr)} /uL"
            _record(
                "platelets_per_ul",
                thr_str,
                ctx.platelets_per_ul,
                passed,
                f"Patient platelets {_format_num(ctx.platelets_per_ul)} /uL {'meets' if passed else 'fails'} "
                f"trial requirement {thr_str} ({src_b[:140]}).",
            )

    # 3. Hemoglobin floor (g/dL, converting g/L / 10)
    if ctx.hemoglobin_g_dl is not None:
        hgb_inc_re = re.compile(
            rf"\b(?:ha?emoglobin|hgb|hb)\b[^.;\n<>,]{{0,30}}?(?P<op>>=|>)\s*(?P<val>{_NUM_PAT})\s*"
            rf"(?P<unit>g\s*/\s*dl|gm\s*/\s*dl|g\s*/\s*100\s*ml|g\s*/\s*l|mmol\s*/\s*l)?",
            re.IGNORECASE,
        )
        hgb_exc_re = re.compile(
            rf"\b(?:ha?emoglobin|hgb|hb)\b[^.;\n<>,]{{0,30}}?(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*"
            rf"(?P<unit>g\s*/\s*dl|gm\s*/\s*dl|g\s*/\s*100\s*ml|g\s*/\s*l|mmol\s*/\s*l)?",
            re.IGNORECASE,
        )

        def _hgb_to_g_dl(val: float, unit: str) -> float:
            u = (unit or "").lower().replace(" ", "")
            if u == "g/l":
                return val / 10.0
            if u == "mmol/l":
                return round(val * 1.6114, 2)
            if not u and val >= 50.0:
                return val / 10.0
            return val

        hgb_candidates: list[tuple[float, str, str]] = []
        for raw_b, nb in norm_inclusions:
            for m in hgb_inc_re.finditer(nb):
                thr = _hgb_to_g_dl(_parse_num(m.group("val")), m.group("unit") or "")
                if 5.0 <= thr <= 16.0:
                    hgb_candidates.append((thr, m.group("op"), raw_b))
        for raw_b, nb in norm_exclusions:
            for m in hgb_exc_re.finditer(nb):
                thr = _hgb_to_g_dl(_parse_num(m.group("val")), m.group("unit") or "")
                if 5.0 <= thr <= 16.0:
                    req_op = ">" if m.group("op") == "<=" else ">="
                    hgb_candidates.append((thr, req_op, raw_b))
        if hgb_candidates:
            thr, op, src_b = max(hgb_candidates, key=lambda x: (x[0], 1 if x[1] == ">" else 0))
            passed = _eval_floor(ctx.hemoglobin_g_dl, thr, op)
            thr_str = f"{op} {_format_num(thr)} g/dL"
            _record(
                "hemoglobin_g_dl",
                thr_str,
                ctx.hemoglobin_g_dl,
                passed,
                f"Patient hemoglobin {_format_num(ctx.hemoglobin_g_dl)} g/dL {'meets' if passed else 'fails'} "
                f"trial requirement {thr_str} ({src_b[:140]}).",
            )

    # 4. Total Bilirubin ceiling (<= X x ULN and/or <= X mg/dL, applying Gilbert's syndrome <= 3.0x allowance when applicable!)
    if ctx.total_bilirubin_uln_ratio is not None or ctx.total_bilirubin_mg_dl is not None:
        pt_has_gilbert = ctx.effective_has_gilbert_syndrome()
        bili_subject = r"(?<!direct\s)(?<!conjugated\s)(?<!indirect\s)\b(?:(?:total|serum)\s+bilirubin|bilirubin|tbili|t\.?\s*bili)\b"
        bili_uln_inc_re = re.compile(
            rf"{bili_subject}[^.;\n<>,]{{0,35}}?(?P<op><=|<)\s*(?:(?P<val>{_NUM_PAT})\s*(?:(?:x|times)\s*)?(?:the\s+)?(?:institutional\s+)?)?"
            rf"(?:uln|upper\s+limit\s+of\s+normal)\b",
            re.IGNORECASE,
        )
        bili_uln_exc_re = re.compile(
            rf"{bili_subject}[^.;\n<>,]{{0,35}}?(?P<op>>=|>)\s*(?:(?P<val>{_NUM_PAT})\s*(?:(?:x|times)\s*)?(?:the\s+)?(?:institutional\s+)?)?"
            rf"(?:uln|upper\s+limit\s+of\s+normal)\b",
            re.IGNORECASE,
        )
        bili_gilbert_uln_re = re.compile(
            rf"(?:\([^)]*\bgilbert[^)]*\)|\b(?:or|except|unless)\b[^.;]*\bgilbert[^.;]*)",
            re.IGNORECASE,
        )
        any_uln_ceiling_re = re.compile(
            rf"(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*(?:(?:x|times)\s*)?(?:the\s+)?(?:institutional\s+)?(?:uln|upper\s+limit\s+of\s+normal)\b",
            re.IGNORECASE,
        )
        any_mg_ceiling_re = re.compile(
            rf"(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*(?P<unit>mg\s*/\s*dl|umol\s*/\s*l)\b",
            re.IGNORECASE,
        )
        bili_mg_inc_re = re.compile(
            rf"{bili_subject}[^.;\n<>,]{{0,35}}?(?:(?:<=|<)\s*{_NUM_PAT}\s*(?:(?:x|times)\s*)?(?:the\s+)?(?:institutional\s+)?(?:uln|upper\s+limit\s+of\s+normal)\s*(?:or|/|\()\s*)?"
            rf"(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*(?P<unit>mg\s*/\s*dl|umol\s*/\s*l)\b",
            re.IGNORECASE,
        )
        bili_mg_exc_re = re.compile(
            rf"{bili_subject}[^.;\n<>,]{{0,35}}?(?:(?:>=|>)\s*{_NUM_PAT}\s*(?:(?:x|times)\s*)?(?:the\s+)?(?:institutional\s+)?(?:uln|upper\s+limit\s+of\s+normal)\s*(?:or|/|\()\s*)?"
            rf"(?P<op>>=|>)\s*(?P<val>{_NUM_PAT})\s*(?P<unit>mg\s*/\s*dl|umol\s*/\s*l)\b",
            re.IGNORECASE,
        )

        if ctx.total_bilirubin_uln_ratio is not None:
            bili_uln_cands: list[tuple[float, str, str]] = []
            for raw_b, nb in norm_inclusions:
                gilbert_applied = False
                if pt_has_gilbert and re.search(bili_subject, nb, re.IGNORECASE):
                    for gm in bili_gilbert_uln_re.finditer(nb):
                        for um in any_uln_ceiling_re.finditer(gm.group(0)):
                            g_thr = _parse_num(um.group("val"))
                            if 0.5 <= g_thr <= 10.0:
                                bili_uln_cands.append((g_thr, um.group("op"), raw_b))
                                gilbert_applied = True
                if not gilbert_applied:
                    nb_clean = _strip_exception_parentheticals(nb, ("gilbert",))
                    for m in bili_uln_inc_re.finditer(nb_clean):
                        thr = _parse_num(m.group("val")) if m.group("val") else 1.0
                        if 0.5 <= thr <= 10.0:
                            bili_uln_cands.append((thr, m.group("op"), raw_b))
            for raw_b, nb in norm_exclusions:
                gilbert_applied = False
                if pt_has_gilbert and re.search(bili_subject, nb, re.IGNORECASE):
                    for gm in bili_gilbert_uln_re.finditer(nb):
                        for um in any_uln_ceiling_re.finditer(gm.group(0)):
                            g_thr = _parse_num(um.group("val"))
                            if 0.5 <= g_thr <= 10.0:
                                bili_uln_cands.append((g_thr, um.group("op"), raw_b))
                                gilbert_applied = True
                if not gilbert_applied:
                    nb_clean = _strip_exception_parentheticals(nb, ("gilbert",))
                    for m in bili_uln_exc_re.finditer(nb_clean):
                        thr = _parse_num(m.group("val")) if m.group("val") else 1.0
                        if 0.5 <= thr <= 10.0:
                            req_op = "<" if m.group("op") == ">=" else "<="
                            bili_uln_cands.append((thr, req_op, raw_b))
            if bili_uln_cands:
                thr, op, src_b = min(bili_uln_cands, key=lambda x: (x[0], 0 if x[1] == "<" else 1))
                passed = _eval_ceiling(ctx.total_bilirubin_uln_ratio, thr, op)
                thr_str = f"{op} {_format_num(thr)} x ULN"
                gilb_note = " (Gilbert's syndrome allowance applied)" if pt_has_gilbert and thr > 1.5 else ""
                _record(
                    "total_bilirubin_uln_ratio",
                    thr_str,
                    ctx.total_bilirubin_uln_ratio,
                    passed,
                    f"Patient total bilirubin {_format_num(ctx.total_bilirubin_uln_ratio)}x ULN "
                    f"{'meets' if passed else 'exceeds'} trial ceiling {thr_str}{gilb_note} ({src_b[:140]}).",
                )

        if ctx.total_bilirubin_mg_dl is not None:
            bili_mg_cands: list[tuple[float, str, str]] = []
            for raw_b, nb in norm_inclusions:
                gilbert_applied = False
                if pt_has_gilbert and re.search(bili_subject, nb, re.IGNORECASE):
                    for gm in bili_gilbert_uln_re.finditer(nb):
                        for mm in any_mg_ceiling_re.finditer(gm.group(0)):
                            val = _parse_num(mm.group("val"))
                            unit = mm.group("unit").lower().replace(" ", "")
                            g_thr = round(val / 17.1, 2) if unit == "umol/l" else val
                            if 0.5 <= g_thr <= 10.0:
                                bili_mg_cands.append((g_thr, mm.group("op"), raw_b))
                                gilbert_applied = True
                if not gilbert_applied:
                    nb_clean = _strip_exception_parentheticals(nb, ("gilbert",))
                    for m in bili_mg_inc_re.finditer(nb_clean):
                        val = _parse_num(m.group("val"))
                        unit = m.group("unit").lower().replace(" ", "")
                        thr = round(val / 17.1, 2) if unit == "umol/l" else val
                        if 0.5 <= thr <= 10.0:
                            bili_mg_cands.append((thr, m.group("op"), raw_b))
            for raw_b, nb in norm_exclusions:
                gilbert_applied = False
                if pt_has_gilbert and re.search(bili_subject, nb, re.IGNORECASE):
                    for gm in bili_gilbert_uln_re.finditer(nb):
                        for mm in any_mg_ceiling_re.finditer(gm.group(0)):
                            val = _parse_num(mm.group("val"))
                            unit = mm.group("unit").lower().replace(" ", "")
                            g_thr = round(val / 17.1, 2) if unit == "umol/l" else val
                            if 0.5 <= g_thr <= 10.0:
                                bili_mg_cands.append((g_thr, mm.group("op"), raw_b))
                                gilbert_applied = True
                if not gilbert_applied:
                    nb_clean = _strip_exception_parentheticals(nb, ("gilbert",))
                    for m in bili_mg_exc_re.finditer(nb_clean):
                        val = _parse_num(m.group("val"))
                        unit = m.group("unit").lower().replace(" ", "")
                        thr = round(val / 17.1, 2) if unit == "umol/l" else val
                        if 0.5 <= thr <= 10.0:
                            req_op = "<" if m.group("op") == ">=" else "<="
                            bili_mg_cands.append((thr, req_op, raw_b))
            if bili_mg_cands:
                thr, op, src_b = min(bili_mg_cands, key=lambda x: (x[0], 0 if x[1] == "<" else 1))
                passed = _eval_ceiling(ctx.total_bilirubin_mg_dl, thr, op)
                thr_str = f"{op} {_format_num(thr)} mg/dL"
                gilb_note = " (Gilbert's syndrome allowance applied)" if pt_has_gilbert and thr > 1.5 else ""
                _record(
                    "total_bilirubin_mg_dl",
                    thr_str,
                    ctx.total_bilirubin_mg_dl,
                    passed,
                    f"Patient total bilirubin {_format_num(ctx.total_bilirubin_mg_dl)} mg/dL "
                    f"{'meets' if passed else 'exceeds'} trial ceiling {thr_str}{gilb_note} ({src_b[:140]}).",
                )

    # 5. AST and ALT ceilings (<= X x ULN, applying liver-metastasis <= 5.0x ULN allowance when applicable!)
    if ctx.ast_uln_ratio is not None or ctx.alt_uln_ratio is not None:
        pt_has_liver_mets = ctx.effective_has_liver_metastases()
        liver_exc_clause_re = re.compile(
            r"(?:\([^)]*(?:liver\s+metastas|hepatic\s+metastas|liver\s+involvement|hepatocellular)[^)]*\)|"
            r"\b(?:or|except|unless)\b[^.;]*(?:liver\s+metastas|hepatic\s+metastas|liver\s+involvement|hepatocellular)[^.;]*)",
            re.IGNORECASE,
        )
        liver_uln_ceiling_re = re.compile(
            rf"(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*(?:(?:x|times)\s*)?(?:the\s+)?(?:institutional\s+)?(?:uln|upper\s+limit\s+of\s+normal)\b",
            re.IGNORECASE,
        )
        uln_tail = rf"(?:(?P<val>{_NUM_PAT})\s*(?:(?:x|times)\s*)?(?:the\s+)?(?:institutional\s+)?)?(?:uln|upper\s+limit\s+of\s+normal)\b"
        ast_alt_combo_inc_re = re.compile(
            rf"\b(?:(?:ast|sgot|aspartate\s+aminotransferase)(?:\s*\([^)]*\))?\s*(?:and/or|and|or|/|,)\s*"
            rf"(?:alt|sgpt|alanine\s+aminotransferase)(?:\s*\([^)]*\))?|"
            rf"(?:alt|sgpt|alanine\s+aminotransferase)(?:\s*\([^)]*\))?\s*(?:and/or|and|or|/|,)\s*"
            rf"(?:ast|sgot|aspartate\s+aminotransferase)(?:\s*\([^)]*\))?|"
            rf"transaminases?(?:\s*\([^)]*\))?)\b"
            rf"[^.;\n<>]{{0,25}}?(?P<op><=|<)\s*{uln_tail}",
            re.IGNORECASE,
        )
        ast_alt_combo_exc_re = re.compile(
            rf"\b(?:(?:ast|sgot|aspartate\s+aminotransferase)(?:\s*\([^)]*\))?\s*(?:and/or|and|or|/|,)\s*"
            rf"(?:alt|sgpt|alanine\s+aminotransferase)(?:\s*\([^)]*\))?|"
            rf"(?:alt|sgpt|alanine\s+aminotransferase)(?:\s*\([^)]*\))?\s*(?:and/or|and|or|/|,)\s*"
            rf"(?:ast|sgot|aspartate\s+aminotransferase)(?:\s*\([^)]*\))?|"
            rf"transaminases?(?:\s*\([^)]*\))?)\b"
            rf"[^.;\n<>]{{0,25}}?(?P<op>>=|>)\s*{uln_tail}",
            re.IGNORECASE,
        )
        ast_only_inc_re = re.compile(
            rf"\b(?:ast|sgot|aspartate\s+aminotransferase)(?:\s*\([^)]*\))?\b[^.;\n<>]{{0,20}}?(?P<op><=|<)\s*{uln_tail}",
            re.IGNORECASE,
        )
        ast_only_exc_re = re.compile(
            rf"\b(?:ast|sgot|aspartate\s+aminotransferase)(?:\s*\([^)]*\))?\b[^.;\n<>]{{0,20}}?(?P<op>>=|>)\s*{uln_tail}",
            re.IGNORECASE,
        )
        alt_only_inc_re = re.compile(
            rf"\b(?:alt|sgpt|alanine\s+aminotransferase)(?:\s*\([^)]*\))?\b[^.;\n<>]{{0,20}}?(?P<op><=|<)\s*{uln_tail}",
            re.IGNORECASE,
        )
        alt_only_exc_re = re.compile(
            rf"\b(?:alt|sgpt|alanine\s+aminotransferase)(?:\s*\([^)]*\))?\b[^.;\n<>]{{0,20}}?(?P<op>>=|>)\s*{uln_tail}",
            re.IGNORECASE,
        )

        ast_cands: list[tuple[float, str, str]] = []
        alt_cands: list[tuple[float, str, str]] = []
        ast_alt_subject_re = re.compile(
            r"\b(?:ast|sgot|aspartate\s+aminotransferase|alt|sgpt|alanine\s+aminotransferase|transaminases?)\b",
            re.IGNORECASE,
        )

        for raw_b, nb in norm_inclusions:
            liver_applied = False
            if pt_has_liver_mets and ast_alt_subject_re.search(nb):
                for lm in liver_exc_clause_re.finditer(nb):
                    for um in liver_uln_ceiling_re.finditer(lm.group(0)):
                        l_thr = _parse_num(um.group("val"))
                        if 0.5 <= l_thr <= 15.0:
                            has_ast = bool(re.search(r"\b(?:ast|sgot|aspartate|transaminases?)\b", nb, re.IGNORECASE))
                            has_alt = bool(re.search(r"\b(?:alt|sgpt|alanine|transaminases?)\b", nb, re.IGNORECASE))
                            if has_ast:
                                ast_cands.append((l_thr, um.group("op"), raw_b))
                            if has_alt:
                                alt_cands.append((l_thr, um.group("op"), raw_b))
                            liver_applied = True
            if liver_applied:
                continue
            nb_clean = _strip_exception_parentheticals(
                nb, ("liver metastas", "hepatic metastas", "liver involvement", "hepatocellular")
            )
            combo_hit = False
            for m in ast_alt_combo_inc_re.finditer(nb_clean):
                thr = _parse_num(m.group("val")) if m.group("val") else 1.0
                if 0.5 <= thr <= 15.0:
                    ast_cands.append((thr, m.group("op"), raw_b))
                    alt_cands.append((thr, m.group("op"), raw_b))
                    combo_hit = True
            if not combo_hit:
                for m in ast_only_inc_re.finditer(nb_clean):
                    thr = _parse_num(m.group("val")) if m.group("val") else 1.0
                    if 0.5 <= thr <= 15.0:
                        ast_cands.append((thr, m.group("op"), raw_b))
                for m in alt_only_inc_re.finditer(nb_clean):
                    thr = _parse_num(m.group("val")) if m.group("val") else 1.0
                    if 0.5 <= thr <= 15.0:
                        alt_cands.append((thr, m.group("op"), raw_b))

        for raw_b, nb in norm_exclusions:
            liver_applied = False
            if pt_has_liver_mets and ast_alt_subject_re.search(nb):
                for lm in liver_exc_clause_re.finditer(nb):
                    for um in liver_uln_ceiling_re.finditer(lm.group(0)):
                        l_thr = _parse_num(um.group("val"))
                        if 0.5 <= l_thr <= 15.0:
                            has_ast = bool(re.search(r"\b(?:ast|sgot|aspartate|transaminases?)\b", nb, re.IGNORECASE))
                            has_alt = bool(re.search(r"\b(?:alt|sgpt|alanine|transaminases?)\b", nb, re.IGNORECASE))
                            if has_ast:
                                ast_cands.append((l_thr, um.group("op"), raw_b))
                            if has_alt:
                                alt_cands.append((l_thr, um.group("op"), raw_b))
                            liver_applied = True
            if liver_applied:
                continue
            nb_clean = _strip_exception_parentheticals(
                nb, ("liver metastas", "hepatic metastas", "liver involvement", "hepatocellular")
            )
            combo_hit = False
            for m in ast_alt_combo_exc_re.finditer(nb_clean):
                thr = _parse_num(m.group("val")) if m.group("val") else 1.0
                if 0.5 <= thr <= 15.0:
                    req_op = "<" if m.group("op") == ">=" else "<="
                    ast_cands.append((thr, req_op, raw_b))
                    alt_cands.append((thr, req_op, raw_b))
                    combo_hit = True
            if not combo_hit:
                for m in ast_only_exc_re.finditer(nb_clean):
                    thr = _parse_num(m.group("val")) if m.group("val") else 1.0
                    if 0.5 <= thr <= 15.0:
                        req_op = "<" if m.group("op") == ">=" else "<="
                        ast_cands.append((thr, req_op, raw_b))
                for m in alt_only_exc_re.finditer(nb_clean):
                    thr = _parse_num(m.group("val")) if m.group("val") else 1.0
                    if 0.5 <= thr <= 15.0:
                        req_op = "<" if m.group("op") == ">=" else "<="
                        alt_cands.append((thr, req_op, raw_b))

        if ctx.ast_uln_ratio is not None and ast_cands:
            thr, op, src_b = min(ast_cands, key=lambda x: (x[0], 0 if x[1] == "<" else 1))
            passed = _eval_ceiling(ctx.ast_uln_ratio, thr, op)
            thr_str = f"{op} {_format_num(thr)} x ULN"
            lm_note = " (liver-metastasis allowance applied)" if pt_has_liver_mets and thr > 3.0 else ""
            _record(
                "ast_uln_ratio",
                thr_str,
                ctx.ast_uln_ratio,
                passed,
                f"Patient AST {_format_num(ctx.ast_uln_ratio)}x ULN {'meets' if passed else 'exceeds'} "
                f"trial ceiling {thr_str}{lm_note} ({src_b[:140]}).",
            )

        if ctx.alt_uln_ratio is not None and alt_cands:
            thr, op, src_b = min(alt_cands, key=lambda x: (x[0], 0 if x[1] == "<" else 1))
            passed = _eval_ceiling(ctx.alt_uln_ratio, thr, op)
            thr_str = f"{op} {_format_num(thr)} x ULN"
            lm_note = " (liver-metastasis allowance applied)" if pt_has_liver_mets and thr > 3.0 else ""
            _record(
                "alt_uln_ratio",
                thr_str,
                ctx.alt_uln_ratio,
                passed,
                f"Patient ALT {_format_num(ctx.alt_uln_ratio)}x ULN {'meets' if passed else 'exceeds'} "
                f"trial ceiling {thr_str}{lm_note} ({src_b[:140]}).",
            )

    # 6. Renal CrCl / eGFR floor (>= 50 mL/min, >= 60 mL/min, with BSA de-indexing eGFR * BSA / 1.73 when proxying CrCl!)
    if ctx.crcl_ml_min is not None or ctx.egfr_ml_min is not None:
        renal_inc_re = re.compile(
            rf"\b(?P<metric>creatinine\s+clearance(?:\s*\(crcl\))?|crcl|clcr|"
            rf"(?:estimated\s+)?glomerular\s+filtration\s+rate(?:\s*\(e?gfr\))?|e?gfr)\b"
            rf"[^.;\n<>]{{0,45}}?(?P<op>>=|>)\s*(?P<val>{_NUM_PAT})\s*"
            rf"(?:ml\s*/\s*min(?:\s*/\s*1\.73\s*m\^?2)?)?",
            re.IGNORECASE,
        )
        renal_exc_re = re.compile(
            rf"\b(?P<metric>creatinine\s+clearance(?:\s*\(crcl\))?|crcl|clcr|"
            rf"(?:estimated\s+)?glomerular\s+filtration\s+rate(?:\s*\(e?gfr\))?|e?gfr)\b"
            rf"[^.;\n<>]{{0,45}}?(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*"
            rf"(?:ml\s*/\s*min(?:\s*/\s*1\.73\s*m\^?2)?)?",
            re.IGNORECASE,
        )
        renal_cands: list[tuple[float, str, str, str]] = []  # (thr, op, metric_kind, raw_b)
        for raw_b, nb in norm_inclusions:
            for m in renal_inc_re.finditer(nb):
                thr = _parse_num(m.group("val"))
                if 10.0 <= thr <= 150.0:
                    mk = "egfr" if "gfr" in m.group("metric").lower() else "crcl"
                    renal_cands.append((thr, m.group("op"), mk, raw_b))
        for raw_b, nb in norm_exclusions:
            for m in renal_exc_re.finditer(nb):
                thr = _parse_num(m.group("val"))
                if 10.0 <= thr <= 150.0:
                    mk = "egfr" if "gfr" in m.group("metric").lower() else "crcl"
                    req_op = ">" if m.group("op") == "<=" else ">="
                    renal_cands.append((thr, req_op, mk, raw_b))
        if renal_cands:
            thr, op, mk, src_b = max(renal_cands, key=lambda x: (x[0], 1 if x[1] == ">" else 0))
            has_bsa = ctx.bsa_m2 is not None and ctx.bsa_m2 > 0.0
            if mk == "egfr":
                if ctx.egfr_ml_min is not None:
                    pt_val: Optional[float] = ctx.egfr_ml_min
                    crit_name = "egfr_ml_min"
                    proxy_note = ""
                elif has_bsa and ctx.crcl_ml_min is not None:
                    assert ctx.bsa_m2 is not None
                    pt_val = round(ctx.crcl_ml_min * (1.73 / ctx.bsa_m2), 2)
                    crit_name = "egfr_ml_min"
                    proxy_note = f" (BSA-indexed from CrCl via 1.73/BSA={ctx.bsa_m2} m^2)"
                else:
                    pt_val = ctx.crcl_ml_min
                    crit_name = "crcl_ml_min"
                    proxy_note = " (using CrCl proxy)"
            else:
                if ctx.crcl_ml_min is not None:
                    pt_val = ctx.crcl_ml_min
                    crit_name = "crcl_ml_min"
                    proxy_note = ""
                elif has_bsa and ctx.egfr_ml_min is not None:
                    assert ctx.bsa_m2 is not None
                    pt_val = round(ctx.egfr_ml_min * (ctx.bsa_m2 / 1.73), 2)
                    crit_name = "crcl_ml_min"
                    proxy_note = f" (BSA-deindexed from eGFR * BSA/1.73, BSA={ctx.bsa_m2} m^2)"
                else:
                    pt_val = ctx.egfr_ml_min
                    crit_name = "egfr_ml_min"
                    proxy_note = " (using eGFR proxy)"
            assert pt_val is not None
            passed = _eval_floor(pt_val, thr, op)
            thr_str = f"{op} {_format_num(thr)} mL/min"
            _record(
                crit_name,
                thr_str,
                pt_val,
                passed,
                f"Patient {crit_name.split('_')[0].upper()} {_format_num(pt_val)} mL/min{proxy_note} "
                f"{'meets' if passed else 'fails'} trial floor {thr_str} ({src_b[:140]}).",
            )

    # 7. QTcF / QTc ceiling (<= 470 ms, < 480 ms, sex-specific if specified)
    if ctx.qtc_ms is not None:
        pt_sex_norm = _normalize_sex(ctx.sex)
        qtc_inc_re = re.compile(
            rf"\b(?:qtc[fb]?|corrected\s+qt(?:\s+interval)?)\b[^.;\n<>]{{0,35}}?(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*(?:ms|msec|milliseconds?)?\b",
            re.IGNORECASE,
        )
        qtc_exc_re = re.compile(
            rf"\b(?:qtc[fb]?|corrected\s+qt(?:\s+interval)?)\b[^.;\n<>]{{0,35}}?(?P<op>>=|>)\s*(?P<val>{_NUM_PAT})\s*(?:ms|msec|milliseconds?)?\b",
            re.IGNORECASE,
        )
        qtc_sex_re = re.compile(
            rf"(?P<op><=|<|>=|>)\s*(?P<val>{_NUM_PAT})\s*(?:ms|msec|milliseconds?)?\s*(?:\(?\s*(?:for|in)?\s*)?"
            rf"(?P<sex>males?|men|females?|women)\b",
            re.IGNORECASE,
        )
        qtc_cands: list[tuple[float, str, str]] = []

        def _extract_qtc_from_bullet(raw_b: str, nb: str, is_exclusion: bool) -> None:
            if not re.search(r"\b(?:qtc[fb]?|corrected\s+qt)\b", nb, re.IGNORECASE):
                return
            sex_matches = list(qtc_sex_re.finditer(nb))
            if sex_matches and pt_sex_norm in {"MALE", "FEMALE"}:
                matched_sex = False
                for sm in sex_matches:
                    sm_sex = _normalize_sex(sm.group("sex"))
                    val = _parse_num(sm.group("val"))
                    op_raw = sm.group("op")
                    if sm_sex == pt_sex_norm and 350.0 <= val <= 600.0:
                        if is_exclusion and op_raw in {">", ">="}:
                            qtc_cands.append((val, "<" if op_raw == ">=" else "<=", raw_b))
                            matched_sex = True
                        elif not is_exclusion and op_raw in {"<", "<="}:
                            qtc_cands.append((val, op_raw, raw_b))
                            matched_sex = True
                if matched_sex:
                    return
            pat = qtc_exc_re if is_exclusion else qtc_inc_re
            for m in pat.finditer(nb):
                val = _parse_num(m.group("val"))
                if 350.0 <= val <= 600.0:
                    op_raw = m.group("op")
                    req_op = ("<" if op_raw == ">=" else "<=") if is_exclusion else op_raw
                    qtc_cands.append((val, req_op, raw_b))

        for raw_b, nb in norm_inclusions:
            _extract_qtc_from_bullet(raw_b, nb, is_exclusion=False)
        for raw_b, nb in norm_exclusions:
            _extract_qtc_from_bullet(raw_b, nb, is_exclusion=True)

        if qtc_cands:
            thr, op, src_b = min(qtc_cands, key=lambda x: (x[0], 0 if x[1] == "<" else 1))
            passed = _eval_ceiling(ctx.qtc_ms, thr, op)
            thr_str = f"{op} {_format_num(thr)} ms"
            _record(
                "qtc_ms",
                thr_str,
                ctx.qtc_ms,
                passed,
                f"Patient QTc {_format_num(ctx.qtc_ms)} ms {'meets' if passed else 'exceeds'} "
                f"trial ceiling {thr_str} ({src_b[:140]}).",
            )

    # 7b. Cardiac LVEF floor (LVEF >= 50%, >= 55%, Exclusion LVEF < 50%)
    if ctx.lvef_pct is not None:
        lvef_inc_re = re.compile(
            rf"\b(?:lvef|left\s+ventricular\s+ejection\s+fraction|cardiac\s+ejection\s+fraction|ejection\s+fraction)\b"
            rf"[^.;\n<>]{{0,35}}?(?P<op>>=|>)\s*(?P<val>{_NUM_PAT})\s*%?",
            re.IGNORECASE,
        )
        lvef_exc_re = re.compile(
            rf"\b(?:lvef|left\s+ventricular\s+ejection\s+fraction|cardiac\s+ejection\s+fraction|ejection\s+fraction)\b"
            rf"[^.;\n<>]{{0,35}}?(?P<op><=|<)\s*(?P<val>{_NUM_PAT})\s*%?",
            re.IGNORECASE,
        )
        lvef_cands: list[tuple[float, str, str]] = []
        for raw_b, nb in norm_inclusions:
            for m in lvef_inc_re.finditer(nb):
                val = _parse_num(m.group("val"))
                if 25.0 <= val <= 75.0:
                    lvef_cands.append((val, m.group("op"), raw_b))
        for raw_b, nb in norm_exclusions:
            for m in lvef_exc_re.finditer(nb):
                val = _parse_num(m.group("val"))
                if 25.0 <= val <= 75.0:
                    req_op = ">" if m.group("op") == "<=" else ">="
                    lvef_cands.append((val, req_op, raw_b))
        if lvef_cands:
            thr, op, src_b = max(lvef_cands, key=lambda x: (x[0], 1 if x[1] == ">" else 0))
            passed = _eval_floor(ctx.lvef_pct, thr, op)
            thr_str = f"{op} {_format_num(thr)}%"
            _record(
                "lvef_pct",
                thr_str,
                ctx.lvef_pct,
                passed,
                f"Patient LVEF {_format_num(ctx.lvef_pct)}% {'meets' if passed else 'fails'} "
                f"trial cardiac floor {thr_str} ({src_b[:140]}).",
            )

    # 8. ECOG Performance Status ceiling & Karnofsky Performance Status (KPS) floor (with Buccheri equivalence fallback)
    def _kps_to_buccheri_ecog(kps: int) -> int:
        if kps >= 90:
            return 0
        if kps >= 70:
            return 1
        if kps >= 50:
            return 2
        if kps >= 30:
            return 3
        return 4

    def _ecog_to_buccheri_kps_floor(ecog: int) -> int:
        return {0: 90, 1: 70, 2: 50, 3: 30}.get(ecog, 10)

    eff_ecog: Optional[int] = (
        ctx.ecog_ps
        if ctx.ecog_ps is not None
        else (_kps_to_buccheri_ecog(ctx.kps_score) if ctx.kps_score is not None else None)
    )
    ecog_from_kps_note = (
        f" (via Buccheri equivalence from KPS {ctx.kps_score}%)"
        if (ctx.ecog_ps is None and ctx.kps_score is not None)
        else ""
    )
    if eff_ecog is not None:
        ecog_prefix = r"\b(?:ecog|eastern\s+cooperative\s+oncology\s+group(?:\s*\(ecog\))?)\s*(?:performance\s+status|ps)?(?:\s*\(ps\))?\s*(?:score\s*)?(?:of\s*)?"
        ecog_range_re = re.compile(
            rf"{ecog_prefix}(?:0\s*(?:-|to|or|/|,)\s*(?:1\s*(?:,?\s*or\s*))?(?P<max_val>[0-4]))\b",
            re.IGNORECASE,
        )
        ecog_cmp_inc_re = re.compile(
            rf"{ecog_prefix}(?P<op><=|<)\s*(?P<val>[0-4])\b",
            re.IGNORECASE,
        )
        ecog_zero_only_re = re.compile(
            rf"{ecog_prefix}0\b(?!\s*(?:-|to|or|/|,)\s*[1-4])",
            re.IGNORECASE,
        )
        ecog_exc_re = re.compile(
            rf"{ecog_prefix}(?P<op>>=|>)\s*(?P<val>[0-4])\b",
            re.IGNORECASE,
        )
        ecog_cands: list[tuple[int, str]] = []
        for raw_b, nb in norm_inclusions:
            for m in ecog_range_re.finditer(nb):
                ecog_cands.append((int(m.group("max_val")), raw_b))
            for m in ecog_cmp_inc_re.finditer(nb):
                v = int(m.group("val"))
                ecog_cands.append((v - 1 if m.group("op") == "<" else v, raw_b))
            if not ecog_range_re.search(nb) and not ecog_cmp_inc_re.search(nb) and ecog_zero_only_re.search(nb):
                ecog_cands.append((0, raw_b))
        for raw_b, nb in norm_exclusions:
            for m in ecog_exc_re.finditer(nb):
                v = int(m.group("val"))
                max_allowed = (v - 1) if m.group("op") == ">=" else v
                if max_allowed >= 0:
                    ecog_cands.append((max_allowed, raw_b))
        if ecog_cands:
            max_ecog, src_b = min(ecog_cands, key=lambda x: x[0])
            passed = eff_ecog <= max_ecog
            thr_str = f"<= {max_ecog}"
            _record(
                "ecog_ps",
                thr_str,
                eff_ecog,
                passed,
                f"Patient ECOG PS {eff_ecog}{ecog_from_kps_note} {'meets' if passed else 'exceeds'} "
                f"trial requirement ECOG {thr_str} ({src_b[:140]}).",
            )

    eff_kps: Optional[int] = (
        ctx.kps_score
        if ctx.kps_score is not None
        else (_ecog_to_buccheri_kps_floor(ctx.ecog_ps) if ctx.ecog_ps is not None else None)
    )
    kps_from_ecog_note = (
        f" (via Buccheri equivalence from ECOG {ctx.ecog_ps})"
        if (ctx.kps_score is None and ctx.ecog_ps is not None)
        else ""
    )
    if eff_kps is not None:
        kps_prefix = r"\b(?:karnofsky(?:\s+performance\s+(?:status|scale|score))?(?:\s*\(kps\))?|kps)(?:\s+score)?\s*(?:of\s*)?"
        kps_inc_re = re.compile(rf"{kps_prefix}(?P<op>>=|>)\s*(?P<val>\d{{2,3}})\s*%?", re.IGNORECASE)
        kps_exc_re = re.compile(rf"{kps_prefix}(?P<op><=|<)\s*(?P<val>\d{{2,3}})\s*%?", re.IGNORECASE)
        kps_cands: list[tuple[int, str, str]] = []
        for raw_b, nb in norm_inclusions:
            for m in kps_inc_re.finditer(nb):
                val_i = int(m.group("val"))
                if 30 <= val_i <= 100:
                    kps_cands.append((val_i, m.group("op"), raw_b))
        for raw_b, nb in norm_exclusions:
            for m in kps_exc_re.finditer(nb):
                val_i = int(m.group("val"))
                if 30 <= val_i <= 100:
                    req_op = ">" if m.group("op") == "<=" else ">="
                    kps_cands.append((val_i, req_op, raw_b))
        if kps_cands:
            thr_kps, op, src_b = max(kps_cands, key=lambda x: (x[0], 1 if x[1] == ">" else 0))
            passed = _eval_floor(float(eff_kps), float(thr_kps), op)
            thr_str = f"{op} {thr_kps}"
            _record(
                "kps_score",
                thr_str,
                eff_kps,
                passed,
                f"Patient KPS {eff_kps}{kps_from_ecog_note} {'meets' if passed else 'fails'} "
                f"trial requirement KPS {thr_str} ({src_b[:140]}).",
            )

    # 9. Prior systemic therapy line limits (<= 2 prior lines, no more than 1 prior line, 1-2 prior lines, >= 1 prior line)
    if ctx.prior_systemic_lines_count is not None:
        num_word_pat = r"(?:\d+|zero|one|two|three|four|five|six)"
        lines_noun = (
            r"(?:prior\s+)?"
            r"(?:lines?\s+(?:of\s+)?(?:systemic\s+)?(?:anti-?cancer\s+|cytotoxic\s+|palliative\s+)?"
            r"(?:therapy|therapies|treatment|treatments|chemotherapy|regimens?)?|"
            r"systemic\s+(?:anti-?cancer\s+)?(?:therapy\s+)?(?:lines?|regimens?|therapies|treatments?)|"
            r"(?:anti-?cancer\s+)?(?:regimens?|therapies|treatments?))"
        )
        lines_max_inc_re = re.compile(
            rf"(?P<op><=|<|\bup\s+to\b|\bmaximum\s+of\b)\s*(?P<val>{num_word_pat})\s+prior\s+{lines_noun}\b",
            re.IGNORECASE,
        )
        lines_min_inc_re = re.compile(
            rf"(?P<op>>=|>)\s*(?P<val>{num_word_pat})\s+prior\s+{lines_noun}\b",
            re.IGNORECASE,
        )
        lines_range_inc_re = re.compile(
            rf"\b(?P<lo>{num_word_pat})\s*(?:-|to|or)\s*(?P<hi>{num_word_pat})\s+prior\s+{lines_noun}\b",
            re.IGNORECASE,
        )
        lines_exc_re = re.compile(
            rf"(?P<op>>=|>)\s*(?P<val>{num_word_pat})\s+prior\s+{lines_noun}\b",
            re.IGNORECASE,
        )
        non_systemic_line_re = re.compile(
            r"\b(?:radiation|radiotherapy|surgical|surgery|resection|local\s+therap)\b",
            re.IGNORECASE,
        )

        max_lines_cands: list[tuple[int, str]] = []
        min_lines_cands: list[tuple[int, str]] = []

        for raw_b, nb in norm_inclusions:
            if non_systemic_line_re.search(nb) and not re.search(r"\b(?:systemic|chemotherap|anti-?cancer|regimen|line)\b", nb, re.IGNORECASE):
                continue
            for m in lines_range_inc_re.finditer(nb):
                lo_v = _word_or_int(m.group("lo"))
                hi_v = _word_or_int(m.group("hi"))
                if lo_v is not None and hi_v is not None and lo_v <= hi_v:
                    min_lines_cands.append((lo_v, raw_b))
                    max_lines_cands.append((hi_v, raw_b))
            for m in lines_max_inc_re.finditer(nb):
                v = _word_or_int(m.group("val"))
                if v is not None:
                    op = m.group("op").strip().lower()
                    max_lines_cands.append((v - 1 if op == "<" else v, raw_b))
            for m in lines_min_inc_re.finditer(nb):
                v = _word_or_int(m.group("val"))
                if v is not None:
                    op = m.group("op").strip().lower()
                    min_lines_cands.append((v + 1 if op == ">" else v, raw_b))
            if _NO_PRIOR_SYSTEMIC_THERAPY_RE.search(raw_b):
                max_lines_cands.append((0, raw_b))

        for raw_b, nb in norm_exclusions:
            if non_systemic_line_re.search(nb) and not re.search(r"\b(?:systemic|chemotherap|anti-?cancer|regimen|line)\b", nb, re.IGNORECASE):
                continue
            for m in lines_exc_re.finditer(nb):
                v = _word_or_int(m.group("val"))
                if v is not None:
                    max_allowed = (v - 1) if m.group("op") == ">=" else v
                    if max_allowed >= 0:
                        max_lines_cands.append((max_allowed, raw_b))
            if _NO_PRIOR_SYSTEMIC_THERAPY_RE.search(raw_b):
                max_lines_cands.append((0, raw_b))

        if max_lines_cands:
            max_l, src_b = min(max_lines_cands, key=lambda x: x[0])
            passed = ctx.prior_systemic_lines_count <= max_l
            thr_str = f"<= {max_l} prior line(s)"
            _record(
                "prior_systemic_lines_max",
                thr_str,
                ctx.prior_systemic_lines_count,
                passed,
                f"Patient has {ctx.prior_systemic_lines_count} prior systemic line(s), "
                f"{'meeting' if passed else 'exceeding'} trial ceiling {thr_str} ({src_b[:140]}).",
            )
        if min_lines_cands:
            min_l, src_b = max(min_lines_cands, key=lambda x: x[0])
            passed = ctx.prior_systemic_lines_count >= min_l
            thr_str = f">= {min_l} prior line(s)"
            _record(
                "prior_systemic_lines_min",
                thr_str,
                ctx.prior_systemic_lines_count,
                passed,
                f"Patient has {ctx.prior_systemic_lines_count} prior systemic line(s), "
                f"{'meeting' if passed else 'below'} trial floor {thr_str} ({src_b[:140]}).",
            )

    # 10. Washout window (per-modality systemic therapy, 5-half-lives shorter rule, RT, & major surgery)
    if ctx.days_since_last_systemic_tx is not None:
        import math as _math

        sys_tx_cue_re = re.compile(
            r"\b(?:systemic|chemotherap\w*|anti-?cancer|antineoplastic|cytotoxic|immunotherap\w*|"
            r"monoclonal\s+antibod\w*|checkpoint|small[- ]molecule|tyrosine\s+kinase|\btkis?\b|"
            r"nitrosoureas?|mitomycin|targeted\s+(?:therap\w*|agent)|investigational\s+(?:drug|agent|therap\w*)|"
            r"prior\s+(?:cancer\s+)?(?:therap\w*|treatment)|last\s+(?:dose|systemic))\b",
            re.IGNORECASE,
        )
        non_sys_only_re = re.compile(
            r"\b(?:major\s+surgery|surgical\s+procedure|radiation|radiotherapy|live(?:[- ]attenuated)?\s+vaccine)\b",
            re.IGNORECASE,
        )
        washout_inc_re = re.compile(
            r"(?P<op>>=|>)\s*(?P<val>\d+)\s*(?P<unit>days?|weeks?)\b",
            re.IGNORECASE,
        )
        washout_exc_re = re.compile(
            r"(?P<op>\bwithin\b|<=|<)\s*(?P<val>\d+)\s*(?P<unit>days?|weeks?)\b",
            re.IGNORECASE,
        )
        half_life_shorter_re = re.compile(
            r"\b(?P<hl_n>\d+)\s+half[- ]?lives?\b[^.;]{0,35}\bshorter\b",
            re.IGNORECASE,
        )

        # Infer patient's last systemic modality from context or prior/active therapies when unset
        pt_mod = ctx.last_systemic_tx_modality
        if pt_mod is None:
            tx_blob = " ".join([*ctx.active_medications, *ctx.prior_therapies]).lower()
            if any(k in tx_blob for k in ("lomustine", "carmustine", "mitomycin", "nitrosourea")):
                pt_mod = "nitrosourea_mitomycin"
            elif any(
                k in tx_blob
                for k in ("pembrolizumab", "nivolumab", "ipilimumab", "atezolizumab", "durvalumab", "trastuzumab", "bevacizumab", "rituximab", "cetuximab")
            ):
                pt_mod = "immunotherapy_mab"
            elif re.search(r"\b[a-z0-9-]{4,}(?:tinib|ciclib|parib|rafenib|metinib|sidenib|brutinib|rasib|toclax)\b", tx_blob):
                pt_mod = "tki_small_molecule"

        def _classify_washout_clause_modality(clause_low: str) -> str:
            if re.search(r"\b(?:nitrosoureas?|mitomycin|lomustine|carmustine)\b", clause_low):
                return "nitrosourea_mitomycin"
            if re.search(r"\b(?:major\s+surgery|surgical\s+procedure)\b", clause_low) and not re.search(
                r"\b(?:chemotherap\w*|systemic|tki|immunotherap\w*)\b", clause_low
            ):
                return "surgery_only"
            if re.search(r"\b(?:radiation|radiotherapy|palliative\s+rt)\b", clause_low) and not re.search(
                r"\b(?:chemotherap\w*|systemic|tki|immunotherap\w*)\b", clause_low
            ):
                return "rt_only"
            if re.search(r"\b(?:live(?:[- ]attenuated)?\s+vaccines?)\b", clause_low):
                return "vaccine_only"
            if re.search(r"\b(?:small[- ]molecule|tyrosine\s+kinase|\btkis?\b|oral\s+targeted)\b", clause_low) and not re.search(
                r"\bchemotherap\w*\b", clause_low
            ):
                return "tki_small_molecule"
            if re.search(r"\b(?:monoclonal\s+antibod\w*|immunotherap\w*|checkpoint|biologics?)\b", clause_low) and not re.search(
                r"\bchemotherap\w*\b", clause_low
            ):
                return "immunotherapy_mab"
            return "general_systemic"

        def _is_systemic_washout_bullet(nb: str) -> bool:
            if not sys_tx_cue_re.search(nb):
                return False
            if non_sys_only_re.search(nb) and not re.search(
                r"\b(?:systemic|chemotherap\w*|anti-?cancer|antineoplastic|cytotoxic|immunotherap\w*|"
                r"monoclonal\s+antibod\w*|small[- ]molecule|\btkis?\b|targeted\s+(?:therap\w*|agent)|prior\s+(?:systemic|cancer))\b",
                nb,
                re.IGNORECASE,
            ):
                return False
            return True

        def _extract_clause_washout_cands(raw_b: str, nb: str, is_exclusion: bool) -> list[tuple[int, str, str, str]]:
            if not _is_systemic_washout_bullet(nb):
                return []
            # Split multi-modality bullets into subclauses across semicolons, parentheses, or comma+modality boundaries
            subclauses = [
                c.strip()
                for c in re.split(
                    r"[;()]|,\s*(?=(?:or\s+)?(?:>=|>|<=|<|within|\d+\s+(?:days?|weeks?)\b))",
                    nb,
                )
                if c.strip()
            ]
            pat = washout_exc_re if is_exclusion else washout_inc_re
            parent_has_op = bool(pat.search(nb))
            bare_subclause_dur_re = re.compile(
                r"\b(?P<val>\d+)\s*(?P<unit>days?|weeks?)\b(?!\s*(?:half[- ]?lives?|cycles?))",
                re.IGNORECASE,
            )
            out_cands: list[tuple[int, str, str, str]] = []
            for sc_idx, sc in enumerate(subclauses):
                c_mod = _classify_washout_clause_modality(sc.lower())
                if c_mod in {"surgery_only", "rt_only", "vaccine_only"}:
                    continue
                # Modality-specific subclauses apply strictly to patients on that modality
                if c_mod == "nitrosourea_mitomycin" and pt_mod != "nitrosourea_mitomycin":
                    continue
                if c_mod == "immunotherapy_mab" and pt_mod != "immunotherapy_mab":
                    continue
                if c_mod == "tki_small_molecule" and pt_mod != "tki_small_molecule":
                    continue
                hl_m = half_life_shorter_re.search(sc) or (
                    half_life_shorter_re.search(nb) if len(subclauses) == 1 else None
                )
                explicit_matches = list(pat.finditer(sc))
                if explicit_matches:
                    for m in explicit_matches:
                        days = int(m.group("val")) * (7 if m.group("unit").lower().startswith("week") else 1)
                        if 5 <= days <= 180:
                            if (
                                hl_m
                                and ctx.last_systemic_tx_half_life_days is not None
                                and ctx.last_systemic_tx_half_life_days > 0
                            ):
                                hl_days = int(
                                    _math.ceil(int(hl_m.group("hl_n")) * float(ctx.last_systemic_tx_half_life_days))
                                )
                                days = min(days, max(1, hl_days))
                            if is_exclusion:
                                op_raw = m.group("op").strip().lower()
                                req_op = ">" if op_raw == "<=" else ">="
                            else:
                                req_op = m.group("op")
                            out_cands.append((days, req_op, c_mod, raw_b))
                elif sc_idx > 0 and parent_has_op and c_mod != "general_systemic":
                    # Parenthetical/semicolon modality exception inheriting parent "within" / ">=" operator
                    # e.g., "(6 weeks for nitrosoureas or mitomycin C; 14 days or 5 half-lives, whichever is shorter, for TKIs)"
                    for bm in bare_subclause_dur_re.finditer(sc):
                        days = int(bm.group("val")) * (7 if bm.group("unit").lower().startswith("week") else 1)
                        if 5 <= days <= 180:
                            if (
                                hl_m
                                and ctx.last_systemic_tx_half_life_days is not None
                                and ctx.last_systemic_tx_half_life_days > 0
                            ):
                                hl_days = int(
                                    _math.ceil(int(hl_m.group("hl_n")) * float(ctx.last_systemic_tx_half_life_days))
                                )
                                days = min(days, max(1, hl_days))
                            out_cands.append((days, ">=", c_mod, raw_b))
            return out_cands

        washout_mod_cands: list[tuple[int, str, str, str]] = []
        for raw_b, nb in norm_inclusions:
            washout_mod_cands.extend(_extract_clause_washout_cands(raw_b, nb, is_exclusion=False))
        for raw_b, nb in norm_exclusions:
            washout_mod_cands.extend(_extract_clause_washout_cands(raw_b, nb, is_exclusion=True))

        if washout_mod_cands:
            # Prefer exact modality match (e.g., tki_small_molecule 14d over general 28d) when present
            exact_mod = [c for c in washout_mod_cands if pt_mod and c[2] == pt_mod]
            pool = exact_mod if exact_mod else washout_mod_cands
            min_days, op, _, src_b = max(pool, key=lambda x: (x[0], 1 if x[1] == ">" else 0))
            passed = _eval_floor(float(ctx.days_since_last_systemic_tx), float(min_days), op)
            thr_str = f"{op} {min_days} days"
            if not passed and ctx.treat_washout_as_scheduling_caveat:
                checks.append(
                    {
                        "criterion": "days_since_last_systemic_tx",
                        "threshold": thr_str,
                        "patient_value": ctx.days_since_last_systemic_tx,
                        "status": "SCHEDULING_CAVEAT",
                        "detail": (
                            f"Patient is {ctx.days_since_last_systemic_tx} days from last systemic dose; "
                            f"requires {thr_str} washout window prior to C1D1 ({src_b[:140]})."
                        ),
                    }
                )
            else:
                _record(
                    "days_since_last_systemic_tx",
                    thr_str,
                    ctx.days_since_last_systemic_tx,
                    passed,
                    f"Patient washout ({ctx.days_since_last_systemic_tx} days since last systemic therapy) "
                    f"{'meets' if passed else 'fails'} trial washout requirement {thr_str} ({src_b[:140]}).",
                )

    if ctx.days_since_last_rt is not None:
        rt_only_re = re.compile(r"\b(?:radiation|radiotherapy|palliative\s+rt)\b", re.IGNORECASE)
        rt_exc_re = re.compile(r"(?P<op>\bwithin\b|<=|<)\s*(?P<val>\d+)\s*(?P<unit>days?|weeks?)\b", re.IGNORECASE)
        rt_cands: list[tuple[int, str, str]] = []
        for raw_b, nb in norm_exclusions:
            if rt_only_re.search(nb) and not re.search(r"\b(?:chemotherap\w*|major\s+surgery)\b", nb, re.IGNORECASE):
                for m in rt_exc_re.finditer(nb):
                    d_rt = int(m.group("val")) * (7 if m.group("unit").lower().startswith("week") else 1)
                    if 5 <= d_rt <= 180:
                        req_op = ">" if m.group("op").strip().lower() == "<=" else ">="
                        rt_cands.append((d_rt, req_op, raw_b))
        if rt_cands:
            min_rt_d, op_rt, src_rt = max(rt_cands, key=lambda x: x[0])
            passed_rt = _eval_floor(float(ctx.days_since_last_rt), float(min_rt_d), op_rt)
            _record(
                "days_since_last_rt",
                f"{op_rt} {min_rt_d} days",
                ctx.days_since_last_rt,
                passed_rt,
                f"Patient radiotherapy washout ({ctx.days_since_last_rt} days) "
                f"{'meets' if passed_rt else 'fails'} trial requirement {op_rt} {min_rt_d} days ({src_rt[:140]}).",
            )

    if ctx.days_since_major_surgery is not None:
        surg_only_re = re.compile(r"\b(?:major\s+surgery|major\s+surgical\s+procedure)\b", re.IGNORECASE)
        surg_exc_re = re.compile(r"(?P<op>\bwithin\b|<=|<)\s*(?P<val>\d+)\s*(?P<unit>days?|weeks?)\b", re.IGNORECASE)
        surg_cands: list[tuple[int, str, str]] = []
        for raw_b, nb in norm_exclusions:
            if surg_only_re.search(nb):
                for m in surg_exc_re.finditer(nb):
                    d_sg = int(m.group("val")) * (7 if m.group("unit").lower().startswith("week") else 1)
                    if 7 <= d_sg <= 180:
                        req_op = ">" if m.group("op").strip().lower() == "<=" else ">="
                        surg_cands.append((d_sg, req_op, raw_b))
        if surg_cands:
            min_sg_d, op_sg, src_sg = max(surg_cands, key=lambda x: x[0])
            passed_sg = _eval_floor(float(ctx.days_since_major_surgery), float(min_sg_d), op_sg)
            _record(
                "days_since_major_surgery",
                f"{op_sg} {min_sg_d} days",
                ctx.days_since_major_surgery,
                passed_sg,
                f"Patient surgery washout ({ctx.days_since_major_surgery} days) "
                f"{'meets' if passed_sg else 'fails'} trial requirement {op_sg} {min_sg_d} days ({src_sg[:140]}).",
            )

    # 11. CNS metastases exclusion (distinguishing blanket any-history CNS ban vs active/symptomatic vs asymptomatic-allowed!)
    if (
        ctx.has_active_cns_mets is not None
        or ctx.has_treated_stable_cns_mets is not None
        or ctx.has_untreated_asymptomatic_cns_mets is not None
    ):
        cns_noun_re = re.compile(
            r"\b(?:brain|cns|central\s+nervous\s+system|intracranial)\s+metastas(?:is|es)\b",
            re.IGNORECASE,
        )
        cns_active_qual_re = re.compile(
            r"\b(?:active|untreated|symptomatic|uncontrolled|progressive|unstable|new|steroid[- ]dependent)\b",
            re.IGNORECASE,
        )
        cns_treated_allowed_re = re.compile(
            r"\b(?:treated|stable|controlled)\b[^.;]{0,70}\b(?:eligible|allowed|permitted|may\s+enroll|may\s+participate|except|unless)\b|"
            r"\b(?:unless|except(?:\s+for)?)\b[^.;]{0,70}\b(?:treated|stable)\b",
            re.IGNORECASE,
        )
        cns_asymptomatic_allowed_re = re.compile(
            r"\b(?:asymptomatic(?:\s+untreated)?|untreated\s+asymptomatic)\b[^.;]{0,95}\b(?:eligible|allowed|permitted|may\s+enroll|may\s+participate)\b|"
            r"\b(?:except(?:\s+for)?|unless)\s+(?:untreated\s+)?asymptomatic\b[^.;]{0,70}\bmetastas",
            re.IGNORECASE,
        )
        cns_inc_neg_re = re.compile(
            r"\b(?:no|without|absence\s+of|free\s+of)\s+(?:known\s+|any\s+|history\s+of\s+)?"
            r"(?:(?P<active_q>active|untreated|symptomatic|uncontrolled)\s+)?"
            r"(?:brain|cns|central\s+nervous\s+system|intracranial)\s+metastas(?:is|es)\b",
            re.IGNORECASE,
        )

        cns_src: Optional[str] = None
        bans_all_history = False
        allows_untreated_asymptomatic = False

        for raw_b, nb in norm_exclusions:
            if not cns_noun_re.search(nb):
                continue
            if re.search(
                r"\bactive\s+(?:brain|cns)\s+metastas(?:is|es)\s+(?:are|is)\s+(?:eligible|allowed|permitted)\b",
                nb,
                re.IGNORECASE,
            ):
                continue
            cns_src = raw_b
            allows_untreated_asymptomatic = bool(cns_asymptomatic_allowed_re.search(nb))
            has_treated_exc = bool(cns_treated_allowed_re.search(nb))
            has_active_qual = bool(cns_active_qual_re.search(nb))
            bans_all_history = (not has_active_qual and not has_treated_exc and not allows_untreated_asymptomatic) or bool(
                re.search(
                    r"\b(?:any\s+history\s+of|regardless\s+of\s+treatment|treated\s+or\s+untreated)\b[^.;]{0,60}\b(?:brain|cns)\s+metastas",
                    nb,
                    re.IGNORECASE,
                )
            )
            break

        if cns_src is None:
            for raw_b, nb in norm_inclusions:
                m_inc = cns_inc_neg_re.search(nb)
                if m_inc:
                    cns_src = raw_b
                    allows_untreated_asymptomatic = bool(cns_asymptomatic_allowed_re.search(nb))
                    bans_all_history = (m_inc.group("active_q") is None) and not bool(cns_treated_allowed_re.search(nb))
                    break

        if cns_src is not None:
            pt_active_symp = bool(ctx.has_active_cns_mets)
            pt_untreated_asymp = bool(ctx.has_untreated_asymptomatic_cns_mets)
            pt_treated_stable = bool(ctx.has_treated_stable_cns_mets)
            if bans_all_history:
                cns_conflict = pt_active_symp or pt_untreated_asymp or pt_treated_stable
                thr_label = "no_cns_mets_history_allowed"
            elif allows_untreated_asymptomatic:
                cns_conflict = pt_active_symp
                thr_label = "symptomatic_excluded_asymptomatic_allowed"
            else:
                cns_conflict = pt_active_symp or pt_untreated_asymp
                thr_label = "excluded"
            passed = not cns_conflict
            pt_rep: Any = (
                ctx.has_active_cns_mets
                if (ctx.has_treated_stable_cns_mets is None and ctx.has_untreated_asymptomatic_cns_mets is None)
                else {
                    "active_symptomatic": ctx.has_active_cns_mets,
                    "untreated_asymptomatic": ctx.has_untreated_asymptomatic_cns_mets,
                    "treated_stable": ctx.has_treated_stable_cns_mets,
                }
            )
            _record(
                "active_cns_mets",
                thr_label if thr_label != "excluded" else "excluded",
                pt_rep,
                passed,
                f"Patient CNS metastasis profile ({pt_rep}) "
                f"{'clears' if passed else 'conflicts with'} CNS metastasis criterion ({cns_src[:140]}).",
            )

    # 12. Leptomeningeal disease exclusion (honoring permissive LMD-eligible exception clauses!)
    if ctx.has_leptomeningeal_disease is not None:
        lmd_re = re.compile(
            r"\b(?:leptomeningeal(?:\s+(?:disease|metastas(?:is|es)|involvement|carcinomatosis|spread))?|"
            r"carcinomatous\s+meningitis|meningeal\s+carcinomatosis)\b",
            re.IGNORECASE,
        )
        lmd_allowed_re = re.compile(
            r"\b(?:leptomeningeal|carcinomatous\s+meningitis|meningeal\s+carcinomatosis)\b[^.;]{0,80}"
            r"\b(?:are|is)\s+(?:otherwise\s+)?(?:eligible|allowed|permitted)\b|"
            r"\b(?:except(?:\s+for)?|unless)\s+(?:stable\s+|treated\s+|asymptomatic\s+)?leptomeningeal\b",
            re.IGNORECASE,
        )
        lmd_inc_neg_re = re.compile(
            r"\b(?:no|without|absence\s+of|free\s+of)\s+(?:known\s+)?"
            r"(?:leptomeningeal|carcinomatous\s+meningitis|meningeal\s+carcinomatosis)\b",
            re.IGNORECASE,
        )
        lmd_src: Optional[str] = None
        for raw_b, nb in norm_exclusions:
            if lmd_re.search(nb) and not lmd_allowed_re.search(nb):
                # Ignore procedure washout bullets ("intrathecal therapy within 7 days for leptomeningeal...") when LMD itself isn't excluded
                if re.search(r"\bwithin\s+\d+\s+(?:days?|weeks?)\s+for\s+leptomeningeal\b", nb, re.IGNORECASE):
                    continue
                lmd_src = raw_b
                break
        if lmd_src is None:
            for raw_b, nb in norm_inclusions:
                if lmd_inc_neg_re.search(nb):
                    lmd_src = raw_b
                    break
        if lmd_src is not None:
            passed = not ctx.has_leptomeningeal_disease
            _record(
                "leptomeningeal_disease",
                "excluded",
                ctx.has_leptomeningeal_disease,
                passed,
                f"Patient leptomeningeal disease={ctx.has_leptomeningeal_disease} "
                f"{'clears' if passed else 'conflicts with'} leptomeningeal disease exclusion ({lmd_src[:140]}).",
            )

    return checks, conflicts


def classify_tumor_lineage_for_basket_trials(
    disease_context: Optional[str],
) -> Literal["myeloid", "lymphoid_or_myeloma", "primary_cns", "solid_tumor", "unspecified"]:
    """Classify patient diagnosis lineage so myeloid vs solid-tumor master protocols are strictly lineage-gated."""
    low = " ".join((disease_context or "").split()).strip().lower()
    if not low:
        return "unspecified"
    if re.search(
        r"\b(?:acute\s+myeloid|aml|myelodysplastic|mds|chronic\s+myelomonocytic|cmml|"
        r"myeloproliferative|cml|chronic\s+myeloid|myeloid\s+(?:leukemia|malignan\w*|neoplasm))\b",
        low,
    ):
        return "myeloid"
    if re.search(
        r"\b(?:lymphoma|dlbcl|follicular\s+lymphoma|hodgkin|chronic\s+lymphocytic|cll|"
        r"acute\s+lymphoblastic|all\b|multiple\s+myeloma|waldenstrom)\b",
        low,
    ):
        return "lymphoid_or_myeloma"
    if _GLIOMA_CONTEXT_RE.search(low) or re.search(r"\b(?:medulloblastoma|ependymoma|meningioma)\b", low):
        return "primary_cns"
    return "solid_tumor"


def get_lineage_matched_basket_protocols(disease_context: Optional[str]) -> list[str]:
    """Return ONLY the lineage-eligible cooperative basket protocols for `disease_context`."""
    lineage = classify_tumor_lineage_for_basket_trials(disease_context)
    if lineage == "myeloid":
        return ["NCI MyeloMATCH (NCT05564390)"]
    if lineage == "lymphoid_or_myeloma":
        return ["ASCO TAPUR (NCT02693535)"]
    if lineage in {"solid_tumor", "primary_cns"}:
        return ["NCI ComboMATCH (NCT05564377)", "ASCO TAPUR (NCT02693535)"]
    return ["NCI ComboMATCH (NCT05564377)", "NCI MyeloMATCH (NCT05564390)", "ASCO TAPUR (NCT02693535)"]


def build_non_trial_access_cues(
    biomarker: str,
    eligible_local_trials_count: int,
    *,
    disease_context: Optional[str] = None,
    drug_or_class: Optional[str] = None,
    patient_country: Optional[str] = "United States",
    cohort_verified_zero_local: bool = True,
) -> list[str]:
    """Emit structured, lineage-gated, non-directive discussion cues when a verified actionable biomarker lacks eligible local recruiting trials."""
    clean_bm = " ".join((biomarker or "").split()).strip()
    if not clean_bm or int(eligible_local_trials_count) > 0:
        return []

    disease_phrase = f" in {disease_context.strip()}" if (disease_context and disease_context.strip()) else ""
    agent_phrase = f" ({drug_or_class.strip()})" if (drug_or_class and drug_or_class.strip()) else ""
    region_note = (
        " (US regulatory pathway; confirm regional equivalent if outside the United States)"
        if patient_country and not _is_us_country(patient_country)
        else ""
    )
    lead_in = (
        f"With 0 eligible local recruiting trials identified for verified biomarker {clean_bm}{agent_phrase}{disease_phrase}"
        if cohort_verified_zero_local
        else f"If no eligible local recruiting trials remain across the trial cohort for verified biomarker {clean_bm}{agent_phrase}{disease_phrase}"
    )

    lineage = classify_tumor_lineage_for_basket_trials(disease_context)
    if lineage == "myeloid":
        basket_cue = (
            f"NCI_COOPERATIVE_BASKET_DISCUSSION [{clean_bm}]: Consider discussing myeloid-lineage biomarker-matched "
            f"NCI master protocols — specifically NCI MyeloMATCH (NCT05564390, myeloid malignancies [AML/MDS/CMML]; "
            f"note solid-tumor basket protocols such as NCI ComboMATCH NCT05564377 and ASCO TAPUR NCT02693535 are "
            f"not applicable to myeloid leukemia/MDS) — with the hematologic oncology care team and clinical trials navigator."
        )
    elif lineage == "lymphoid_or_myeloma":
        basket_cue = (
            f"NCI_COOPERATIVE_BASKET_DISCUSSION [{clean_bm}]: Consider discussing lymphoma/myeloma-eligible precision "
            f"registries — specifically ASCO TAPUR (NCT02693535; verify open drug-alteration arm accrual status, noting "
            f"NCI MyeloMATCH NCT05564390 is restricted to myeloid malignancies and NCI ComboMATCH NCT05564377 targets "
            f"solid tumors) — with the oncology care team and clinical trials navigator."
        )
    elif lineage in {"solid_tumor", "primary_cns"}:
        cns_note = " and primary CNS tumor subprotocol eligibility" if lineage == "primary_cns" else ""
        basket_cue = (
            f"NCI_COOPERATIVE_BASKET_DISCUSSION [{clean_bm}]: Consider discussing solid-tumor biomarker-matched NCI "
            f"and cooperative-group master protocols — specifically NCI ComboMATCH (NCT05564377, solid tumors) and "
            f"ASCO TAPUR (NCT02693535; verify open drug-alteration cohort status{cns_note}; note NCI MyeloMATCH "
            f"NCT05564390 is restricted exclusively to myeloid malignancies [AML/MDS] and is not applicable here) — "
            f"with the oncology care team and clinical trials navigator to check whether an open biomarker-matched "
            f"subprotocol is accessible locally or via cooperative network sites."
        )
    else:
        basket_cue = (
            f"NCI_COOPERATIVE_BASKET_DISCUSSION [{clean_bm}]: Consider discussing lineage-appropriate biomarker-matched "
            f"NCI and cooperative-group master protocols — NCI ComboMATCH (NCT05564377, solid tumors), ASCO TAPUR "
            f"(NCT02693535; verify open arm status), or NCI MyeloMATCH (NCT05564390, strictly for myeloid malignancies "
            f"[AML/MDS]) — with the oncology care team and clinical trials navigator."
        )

    return [
        (
            f"FDA_EXPANDED_ACCESS_DISCUSSION [{clean_bm}]: {lead_in}, consider asking the treating oncologist "
            f"whether an FDA Expanded Access / Single-Patient IND (21 CFR 312.310; oncology coordination via FDA "
            f"Project Facilitate) discussion with the drug sponsor and local IRB may be appropriate to explore"
            f"{region_note}."
        ),
        basket_cue,
    ]


def evaluate_cohort_non_trial_access(
    trial_cards: Sequence[TrialEligibilityCard],
    actionable_biomarkers: Sequence[str],
    *,
    disease_context: Optional[str] = None,
    patient_country: Optional[str] = "United States",
) -> dict[str, list[str]]:
    """Evaluate a cohort of `TrialEligibilityCard`s and return non-trial access cues per biomarker with 0 eligible local recruiting trials."""
    cues_by_biomarker: dict[str, list[str]] = {}
    clean_bms = list(dict.fromkeys(" ".join(str(b).split()).strip() for b in actionable_biomarkers if str(b).strip()))
    if not clean_bms:
        return cues_by_biomarker

    local_eligible_cards = [
        tc
        for tc in trial_cards
        if tc.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"}
        and not tc.global_recruiting_zero_us_sites
    ]
    for bm in clean_bms:
        bm_low = bm.lower()
        bm_tokens = [tok for tok in re.findall(r"[a-z0-9]+", bm_low) if len(tok) >= 3]
        matching_local = 0
        for tc in local_eligible_cards:
            blob = " ".join(
                [
                    tc.title,
                    " ".join(tc.interventions),
                    " ".join(str(x) for x in (tc.inclusion_gates.get("all_inclusion_bullets") or [])),
                ]
            ).lower()
            if bm_low in blob or (bm_tokens and all(tok in blob for tok in bm_tokens)):
                matching_local += 1
        cues = build_non_trial_access_cues(
            bm,
            eligible_local_trials_count=matching_local,
            disease_context=disease_context,
            patient_country=patient_country,
            cohort_verified_zero_local=True,
        )
        if cues:
            cues_by_biomarker[bm] = cues
    return cues_by_biomarker


def attach_non_trial_access_cues_to_cards(
    trial_cards: Sequence[TrialEligibilityCard],
    actionable_biomarkers: Sequence[str],
    *,
    disease_context: Optional[str] = None,
    patient_country: Optional[str] = "United States",
) -> list[TrialEligibilityCard]:
    """Return updated `TrialEligibilityCard` copies with cohort-level `non_trial_access_cues` cleanly reconciled (clearing any premature single-card cues when >=1 local eligible trial exists)."""
    stripped_cards = [
        tc.model_copy(update={"non_trial_access_cues": []}) if tc.non_trial_access_cues else tc
        for tc in trial_cards
    ]
    cues_by_bm = evaluate_cohort_non_trial_access(
        stripped_cards,
        actionable_biomarkers,
        disease_context=disease_context,
        patient_country=patient_country,
    )
    flat_cues = list(dict.fromkeys(cue for cues in cues_by_bm.values() for cue in cues))
    updated: list[TrialEligibilityCard] = []
    for tc in stripped_cards:
        if flat_cues and (
            tc.verdict in {"LIKELY_INELIGIBLE", "INACTIVE_TRIAL"} or tc.global_recruiting_zero_us_sites
        ):
            updated.append(tc.model_copy(update={"non_trial_access_cues": list(flat_cues)}))
        else:
            updated.append(tc)
    return updated


def build_trial_eligibility_card(
    study_payload: Mapping[str, Any],
    patient_context: Optional[PatientTrialContext] = None,
    *,
    verified_date: Optional[date] = None,
    sentence_index: Optional[Any] = None,
    defer_cohort_non_trial_cues: bool = False,
) -> TrialEligibilityCard:
    """Deterministically compile a ClinicalTrials.gov v2 study JSON into a `TrialEligibilityCard`.

    Enforces:
      - Non-active statuses (`TERMINATED`, `SUSPENDED`, `COMPLETED`, `WITHDRAWN`, etc.) -> `INACTIVE_TRIAL`.
      - Per-site recruiting verification (`ZERO_RECRUITING_SITES_GLOBALLY`, `ZERO_US_RECRUITING_SITES`, non-US country match).
      - Acronym vs. actual study intervention verification (catches `NCT07831369` "VISTA" trap).
      - 100% Inclusion & Exclusion bullet parsing and matching against antineoplastic prior therapies/status
        (never misclassifying held/completed supportive medications as prior systemic anticancer therapy).
    """
    protocol = study_payload.get("protocolSection")
    if not isinstance(protocol, Mapping):
        raise ValueError("ClinicalTrials.gov v2 payload missing 'protocolSection'")

    ident = protocol.get("identificationModule") or {}
    status_mod = protocol.get("statusModule") or {}
    elig_mod = protocol.get("eligibilityModule") or {}
    loc_mod = protocol.get("contactsLocationsModule") or {}

    nct_id = str(ident.get("nctId") or "").strip().upper()
    if not nct_id:
        raise ValueError("ClinicalTrials.gov v2 payload missing identificationModule.nctId")

    title = str(ident.get("briefTitle") or ident.get("officialTitle") or nct_id).strip()
    acronym = str(ident.get("acronym") or "").strip()
    overall_status = str(status_mod.get("overallStatus") or "UNKNOWN").strip().upper()

    interventions, intervention_blob = _extract_intervention_strings(protocol)

    # Locations -> countries, US sites count, and per-site recruiting status audit
    locations = loc_mod.get("locations") or []
    loc_audit = _analyze_trial_locations(locations, overall_status)
    countries = loc_audit["countries"]
    us_sites_count = loc_audit["us_sites_count"]
    us_recruiting_sites_count = loc_audit["us_recruiting_sites_count"]
    total_recruiting_sites_count = loc_audit["total_recruiting_sites_count"]
    global_recruiting_zero_us_sites = loc_audit["global_recruiting_zero_us_sites"]

    criteria_text = str(elig_mod.get("eligibilityCriteria") or "")
    inclusions, exclusions = parse_eligibility_criteria(criteria_text)

    ctx = patient_context or PatientTrialContext()
    conflicts: list[str] = []

    # 0. Geographic per-site recruiting check: global 0-recruiting-sites check, US site check, & non-US country check
    us_context_applies = ctx.patient_country is None or _is_us_country(ctx.patient_country)
    if (
        overall_status == "RECRUITING"
        and loc_audit["total_listed_sites"] > 0
        and loc_audit["has_explicit_site_status"]
        and total_recruiting_sites_count == 0
    ):
        site_st_str = ", ".join(
            f"{st}={cnt}" for st, cnt in sorted(loc_audit["site_status_counts"].items())
        )
        conflicts.append(
            f"GEOGRAPHIC_AVAILABILITY_CONFLICT[ZERO_RECRUITING_SITES_GLOBALLY]: Trial overallStatus is "
            f"RECRUITING, but 0 of {loc_audit['total_listed_sites']} listed facility site(s) are currently "
            f"RECRUITING globally ({site_st_str})."
        )
    if global_recruiting_zero_us_sites and us_context_applies:
        active_countries_str = ", ".join(loc_audit["recruiting_countries"] or countries) or "none"
        if us_sites_count > 0:
            us_statuses = ", ".join(
                f"{st}={cnt}" for st, cnt in sorted(loc_audit["us_site_status_counts"].items())
            )
            conflicts.append(
                f"GEOGRAPHIC_AVAILABILITY_CONFLICT[ZERO_US_RECRUITING_SITES]: Trial overallStatus is "
                f"RECRUITING globally ({total_recruiting_sites_count} recruiting site(s) in "
                f"{active_countries_str}), but 0 of {us_sites_count} listed US site(s) are currently "
                f"RECRUITING (US site statuses: {us_statuses})."
            )
        else:
            conflicts.append(
                f"GEOGRAPHIC_AVAILABILITY_CONFLICT[ZERO_US_RECRUITING_SITES]: Trial overallStatus is "
                f"RECRUITING globally ({total_recruiting_sites_count} recruiting site(s) in "
                f"{active_countries_str}), but 0 US recruiting sites are open."
            )
    elif (
        not us_context_applies
        and ctx.patient_country
        and overall_status == "RECRUITING"
        and loc_audit["total_listed_sites"] > 0
    ):
        pt_country_low = ctx.patient_country.strip().lower()
        recruiting_countries_low = {c.strip().lower() for c in loc_audit["recruiting_countries"]}
        if pt_country_low not in recruiting_countries_low:
            active_countries_str = ", ".join(loc_audit["recruiting_countries"]) or "none"
            conflicts.append(
                f"GEOGRAPHIC_AVAILABILITY_CONFLICT[ZERO_LOCAL_COUNTRY_RECRUITING_SITES]: Trial has 0 "
                f"recruiting sites in patient country '{ctx.patient_country}' (recruiting countries: {active_countries_str})."
            )

    # 1. Verify actual interventions against acronym & claimed target/mechanism
    intervention_conflicts = verify_interventions_against_claim(
        nct_id=nct_id,
        acronym=acronym,
        title=title,
        interventions=interventions,
        intervention_blob=intervention_blob,
        claimed_target_or_mechanism=ctx.claimed_target_or_mechanism,
    )
    conflicts.extend(intervention_conflicts)

    # 2. Audit EVERY exclusion bullet against patient antineoplastic prior therapies & status
    has_vaccine = ctx.has_prior_vaccine()
    has_idh_inh = ctx.has_prior_idh_inhibitor()
    prior_tokens = [
        t.strip().lower()
        for t in (*ctx.prior_therapies, *ctx.active_medications)
        if len(t.strip()) >= 4 and _is_antineoplastic_therapy_entry(t)
    ]

    has_prior_systemic_cancer_tx = any(
        _is_antineoplastic_therapy_entry(tx) for tx in ctx.prior_therapies
    ) or any(
        _is_antineoplastic_therapy_entry(med) for med in ctx.active_medications
    )
    has_ugt1a1_hazard = any("ugt1a1" in gh.lower() for gh in ctx.germline_hazards)
    is_metastatic_patient = bool(_PATIENT_METASTATIC_RE.search(ctx.diagnosis or ""))
    is_glioma_trial = bool(
        _GLIOMA_CONTEXT_RE.search(f"{title} {criteria_text} {ctx.diagnosis}")
    )

    for idx, bullet in enumerate(exclusions, start=1):
        b_low = bullet.lower()
        matched_bullet = False
        is_live_infectious_vaccine_only = bool(
            _LIVE_ATTENUATED_VACCINE_RE.search(bullet)
            and not _CANCER_VACCINE_QUALIFIER_RE.search(bullet)
        )

        if has_vaccine and not is_live_infectious_vaccine_only and _PRIOR_VACCINE_EXCLUSION_RE.search(bullet):
            conflicts.append(
                f"EXCLUSION_CONFLICT[E{idx}:PRIOR_VACCINE]: Patient has prior personalized/peptide vaccine "
                f"conflicting with exclusion: {bullet}"
            )
            matched_bullet = True

        if has_idh_inh and _PRIOR_IDH_INH_EXCLUSION_RE.search(bullet):
            conflicts.append(
                f"EXCLUSION_CONFLICT[E{idx}:PRIOR_IDH_INHIBITOR]: Patient received IDH inhibitor "
                f"conflicting with exclusion: {bullet}"
            )
            matched_bullet = True

        if has_ugt1a1_hazard and re.search(r"\bugt1a1\b", b_low):
            conflicts.append(
                f"EXCLUSION_CONFLICT[E{idx}:GERMLINE_PGX_HAZARD(UGT1A1)]: Patient germline/PGx profile "
                f"conflicts with UGT1A1 exclusion: {bullet}"
            )
            matched_bullet = True

        if has_prior_systemic_cancer_tx and _NO_PRIOR_SYSTEMIC_THERAPY_RE.search(bullet):
            conflicts.append(
                f"EXCLUSION_CONFLICT[E{idx}:PRIOR_SYSTEMIC_THERAPY_EXCLUDED]: Patient has prior/active "
                f"systemic anticancer therapy conflicting with treatment-naive exclusion: {bullet}"
            )
            matched_bullet = True

        if not matched_bullet and any(
            cue in b_low for cue in ("prior", "previous", "history of", "received", "concurrent", "active")
        ):
            for tok in prior_tokens:
                words = [
                    w for w in _extract_core_drug_words(tok)
                    if w not in _SUPPORTIVE_NON_ANTINEOPLASTIC_MEDS
                ]
                for w in words:
                    if w in {"vaccine", "peptide", "personalized"}:
                        if is_live_infectious_vaccine_only:
                            continue
                        if has_vaccine and re.search(rf"\b{re.escape(w)}s?\b", b_low):
                            conflicts.append(
                                f"EXCLUSION_CONFLICT[E{idx}:PRIOR_THERAPY({w})]: Patient therapy '{tok}' "
                                f"matches exclusion: {bullet}"
                            )
                            matched_bullet = True
                            break
                        continue
                    if len(w) >= 5 and re.search(rf"\b{re.escape(w)}\b", b_low):
                        conflicts.append(
                            f"EXCLUSION_CONFLICT[E{idx}:PRIOR_THERAPY({w})]: Patient therapy '{tok}' "
                            f"matches exclusion: {bullet}"
                        )
                        matched_bullet = True
                        break
                if matched_bullet:
                    break

    # 3. Audit EVERY inclusion bullet for mandatory prior RT/TMZ, treatment-naive, localized-only, or recurrent-only mismatch
    requires_prior_rt = False
    requires_prior_tmz = False
    requires_progression = False

    for idx, bullet in enumerate(inclusions, start=1):
        b_low = bullet.lower()
        if has_prior_systemic_cancer_tx and _NO_PRIOR_SYSTEMIC_THERAPY_RE.search(bullet):
            conflicts.append(
                f"INCLUSION_MISMATCH[I{idx}:REQUIRES_TREATMENT_NAIVE]: Trial requires treatment-naive / "
                f"no prior therapy, conflicting with patient's prior/active anticancer treatment: {bullet}"
            )
        if (
            is_metastatic_patient
            and _LOCALIZED_RESECTABLE_ONLY_RE.search(bullet)
            and not re.search(r"\b(?:oligometastatic|stage\s*(?:iv|4)|distant\s+metastas)\b", b_low)
        ):
            conflicts.append(
                f"INCLUSION_MISMATCH[I{idx}:LOCALIZED_RESECTABLE_ONLY_VS_METASTATIC]: Trial restricts "
                f"enrollment to localized/resected non-metastatic setting, mismatching patient diagnosis "
                f"'{ctx.diagnosis}': {bullet}"
            )

        if not _EXCLUDE_RT_OR_NO_PRIOR_RT_RE.search(bullet):
            is_contraception_clause = bool(_MENOPAUSE_CONTRACEPTION_RE.search(bullet))
            is_optional_prior = bool(_PERMISSIVE_OPTIONAL_PRIOR_RE.search(bullet))
            if not is_contraception_clause and not is_optional_prior:
                if _REQ_PRIOR_RT_RE.search(bullet):
                    requires_prior_rt = True
                    if not ctx.has_prior_rt():
                        conflicts.append(
                            f"INCLUSION_MISMATCH[I{idx}:REQUIRES_PRIOR_RT]: Trial requires prior radiation therapy, "
                            f"which patient has not received: {bullet}"
                        )
                if _REQ_PRIOR_TMZ_RE.search(bullet) or (
                    is_glioma_trial and _REQ_PRIOR_GLIOMA_CRT_RE.search(bullet)
                ):
                    requires_prior_tmz = True
                    if not ctx.has_prior_tmz():
                        conflicts.append(
                            f"INCLUSION_MISMATCH[I{idx}:REQUIRES_PRIOR_TMZ]: Trial requires prior temozolomide (TMZ), "
                            f"which patient has not received: {bullet}"
                        )

        # Strip negated progression phrases (e.g. "without evidence of distant progression") before testing requirement
        bullet_no_neg_prog = _NEGATED_PROGRESSION_RE.sub("", bullet)
        if _REQ_RECURRENT_OR_PROGRESSIVE_RE.search(bullet_no_neg_prog):
            requires_progression = True
            if ctx.disease_status in {"NED", "STABLE"} and not ctx.allow_conditional_at_progression:
                conflicts.append(
                    f"INCLUSION_MISMATCH[I{idx}:RECURRENT_ONLY_VS_{ctx.disease_status}]: Trial requires "
                    f"recurrent/progressive disease, mismatching patient status '{ctx.disease_status}': {bullet}"
                )

    # Also check study title/conditions for recurrent-only requirement if criteria text omitted it
    title_no_neg_prog = _NEGATED_PROGRESSION_RE.sub("", title)
    if not requires_progression and _REQ_RECURRENT_OR_PROGRESSIVE_RE.search(title_no_neg_prog):
        requires_progression = True
        if ctx.disease_status in {"NED", "STABLE"} and not ctx.allow_conditional_at_progression:
            conflicts.append(
                f"INCLUSION_MISMATCH[TITLE:RECURRENT_ONLY_VS_{ctx.disease_status}]: Study title specifies "
                f"recurrent/progressive disease, mismatching patient status '{ctx.disease_status}': {title}"
            )

    # Check structured age eligibility when patient age_years is provided
    if ctx.age_years is not None:
        min_age_raw = elig_mod.get("minimumAge")
        max_age_raw = elig_mod.get("maximumAge")
        min_age_y = _parse_ctgov_age_years(min_age_raw)
        max_age_y = _parse_ctgov_age_years(max_age_raw)
        age_disp = _format_age_display(float(ctx.age_years))
        if min_age_y is not None and float(ctx.age_years) < min_age_y - 1e-9:
            conflicts.append(
                f"INCLUSION_MISMATCH[AGE:BELOW_MIN_AGE]: Patient age {age_disp}y is below "
                f"minimumAge {min_age_raw}."
            )
        if max_age_y is not None and float(ctx.age_years) > max_age_y + 1e-9:
            conflicts.append(
                f"INCLUSION_MISMATCH[AGE:ABOVE_MAX_AGE]: Patient age {age_disp}y exceeds "
                f"maximumAge {max_age_raw}."
            )

    # Check structured sex eligibility when patient sex is provided
    trial_sex_norm = _normalize_sex(str(elig_mod.get("sex") or ""))
    patient_sex_norm = _normalize_sex(ctx.sex)
    if (
        trial_sex_norm in {"FEMALE", "MALE"}
        and patient_sex_norm in {"FEMALE", "MALE"}
        and patient_sex_norm != trial_sex_norm
    ):
        conflicts.append(
            f"INCLUSION_MISMATCH[SEX:RESTRICTED_TO_{trial_sex_norm}]: Trial restricts sex to "
            f"{trial_sex_norm} (patient sex: {patient_sex_norm})."
        )

    # 3b. Quantitative eligibility matching against verified Stage 2A labs & clinical parameters
    quantitative_checks, quant_conflicts = evaluate_quantitative_eligibility(
        inclusions, exclusions, ctx
    )
    conflicts.extend(quant_conflicts)

    # 4. Determine strict verdict consistent with TrialEligibilityCard Pydantic invariant
    verdict: Literal[
        "ELIGIBLE_DISCUSSION",
        "CONDITIONAL_AT_PROGRESSION",
        "LIKELY_INELIGIBLE",
        "INACTIVE_TRIAL",
    ]
    is_actively_recruiting, _ = classify_ctgov_status(overall_status)
    if not is_actively_recruiting or overall_status in INACTIVE_TRIAL_STATUSES:
        verdict = "INACTIVE_TRIAL"
    elif conflicts:
        verdict = "LIKELY_INELIGIBLE"
    elif requires_progression and ctx.disease_status in {"NED", "STABLE"}:
        verdict = "CONDITIONAL_AT_PROGRESSION"
    else:
        verdict = "ELIGIBLE_DISCUSSION"

    # 4b. Non-trial access pathway cues: defer cohort-wide "With 0 eligible local recruiting trials..." claims
    # to `evaluate_cohort_non_trial_access` / `attach_non_trial_access_cues_to_cards` (single-card conditional phrasing
    # is used only when `defer_cohort_non_trial_cues=False`, and stripped/reconciled cleanly at cohort level).
    non_trial_access_cues: list[str] = []
    if (
        not defer_cohort_non_trial_cues
        and ctx.actionable_biomarkers
        and (verdict in {"LIKELY_INELIGIBLE", "INACTIVE_TRIAL"} or global_recruiting_zero_us_sites)
    ):
        seen_cues: set[str] = set()
        for bm in ctx.actionable_biomarkers:
            for cue in build_non_trial_access_cues(
                bm,
                eligible_local_trials_count=0,
                disease_context=ctx.diagnosis or None,
                patient_country=ctx.patient_country or "United States",
                cohort_verified_zero_local=False,
            ):
                if cue not in seen_cues:
                    seen_cues.add(cue)
                    non_trial_access_cues.append(cue)

    inclusion_gates: dict[str, object] = {
        "acronym": acronym,
        "all_inclusion_bullets": inclusions,
        "requires_prior_rt": requires_prior_rt,
        "requires_prior_tmz": requires_prior_tmz,
        "requires_progression": requires_progression,
        "minimum_age": elig_mod.get("minimumAge"),
        "maximum_age": elig_mod.get("maximumAge"),
        "sex": elig_mod.get("sex"),
        "site_status_counts": loc_audit["site_status_counts"],
        "us_site_status_counts": loc_audit["us_site_status_counts"],
        "recruiting_countries": loc_audit["recruiting_countries"],
        "intervention_verification": {
            "claimed_target_or_mechanism": ctx.claimed_target_or_mechanism,
            "mismatch_detected": bool(intervention_conflicts),
            "mismatch_details": intervention_conflicts,
        },
    }

    summary_sentence = (
        f"ClinicalTrials.gov record {nct_id} ({title}) has overallStatus {overall_status} "
        f"with interventions {', '.join(interventions) if interventions else 'none specified'}."
    )
    if criteria_text.strip():
        first_line = " ".join(criteria_text.strip().splitlines()[:3])
        summary_sentence = f"{summary_sentence} Eligibility excerpt: {first_line}"

    sentence_refs = _make_trial_sentence_ref(
        nct_id,
        summary_sentence,
        sentence_index=sentence_index,
    )

    return TrialEligibilityCard(
        nct_id=nct_id,
        title=title,
        overall_status=overall_status,
        verified_date=verified_date or date.today(),
        interventions=interventions,
        countries=countries,
        us_sites_count=us_sites_count,
        us_recruiting_sites_count=us_recruiting_sites_count,
        total_recruiting_sites_count=total_recruiting_sites_count,
        global_recruiting_zero_us_sites=global_recruiting_zero_us_sites,
        inclusion_gates=inclusion_gates,
        all_exclusion_bullets=exclusions,
        exclusion_conflicts_with_patient=conflicts,
        quantitative_eligibility_checks=quantitative_checks,
        non_trial_access_cues=non_trial_access_cues,
        sentence_refs=sentence_refs,
        verdict=verdict,
    )


class ClinicalTrialsClient:
    """Cached read-only ClinicalTrials.gov API v2 fetcher producing audited `TrialEligibilityCard`s."""

    def __init__(self, bio_client: BioApiClient) -> None:
        self.bio_client = bio_client

    def fetch_study(self, nct_id: str) -> dict[str, Any]:
        clean_nct = nct_id.strip().upper()
        if not re.fullmatch(r"NCT\d{8}", clean_nct):
            raise ValueError(f"Invalid NCT identifier: {nct_id!r}")
        url = CTGOV_V2_STUDY_URL.format(nct_id=clean_nct)
        data = self.bio_client.get_json(url)
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected non-object CT.gov payload for {clean_nct}")
        return data

    def fetch_and_evaluate(
        self,
        nct_id: str,
        patient_context: Optional[PatientTrialContext] = None,
        *,
        verified_date: Optional[date] = None,
        sentence_index: Optional[Any] = None,
    ) -> TrialEligibilityCard:
        payload = self.fetch_study(nct_id)
        return build_trial_eligibility_card(
            payload,
            patient_context=patient_context,
            verified_date=verified_date,
            sentence_index=sentence_index,
        )
