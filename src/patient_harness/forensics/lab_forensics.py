"""Stage 2A deterministic lab, medication-timeline, analytical-offset & acute red-flag forensics.

Computes canonical `LabSeriesAudit` objects with explicit full-year (`by_year`) and
`sub_windows` statistics, verifies medication start/hold/restart dates directly
against raw lab peaks, detects <=14-day cross-lab BCP-vs-BCG albumin/globulin
analytical oscillations (suppressing spurious myeloma workups), indexes immutable
immunomonitoring SI records, and runs an Acute Clinical Red-Flag Triage Interrupt
emitting `URGENT_CLINICAL_TRIAGE_ALERT` records.
"""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field
import yaml

from patient_harness.ingest.lab_normalizer import (
    NormalizedLabBundle,
    NormalizedLabSeries,
    normalize_unit_and_value,
    parse_lab_date,
)
from patient_harness.schemas.contracts import (
    ClinicalFindingRecord,
    ImmunomonitoringAssayRecord,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    MedicationTimelineEntry,
    PatientSafetyProfile,
    SentenceRef,
)

# Default adult reference upper/lower bounds used ONLY as a last-resort fallback
# when BOTH chart abnormal/normal flag AND per-draw reference bounds (low/high) are absent.
# Adult clinical chemistry ALT ULNs span 44-55+ U/L across major reference labs; 55.0 U/L
# avoids false-positive flagging of unflagged borderline-normal draws (e.g. ALT 49 U/L).
DEFAULT_REFERENCE_BOUNDS: dict[str, tuple[Optional[float], Optional[float]]] = {
    "ALT": (0.0, 55.0),
    "AST": (0.0, 40.0),
    "ALP": (30.0, 120.0),
    "Total_Bilirubin": (0.0, 1.2),
    "Albumin": (3.5, 5.0),
    "Total_Protein": (6.0, 8.3),
    "Globulin": (2.0, 3.5),
    "AG_Ratio": (1.1, 2.5),
    "Hemoglobin": (12.0, 17.5),
    "WBC": (3.8, 10.8),
    "ANC": (1500.0, 7800.0),
    "Platelets": (150000.0, 450000.0),
    "Creatinine": (0.6, 1.3),
    "Potassium": (3.5, 5.1),
    "Sodium": (135.0, 145.0),
    "Calcium": (8.5, 10.5),
}

_DEFAULT_REFERENCE_UNITS: dict[str, str] = {
    "ALT": "U/L",
    "AST": "U/L",
    "ALP": "U/L",
    "Total_Bilirubin": "mg/dL",
    "Albumin": "g/dL",
    "Total_Protein": "g/dL",
    "Globulin": "g/dL",
    "AG_Ratio": "ratio",
    "Hemoglobin": "g/dL",
    "WBC": "K/uL",
    "ANC": "/uL",
    "Platelets": "/uL",
    "Creatinine": "mg/dL",
    "Potassium": "mmol/L",
    "Sodium": "mmol/L",
    "Calcium": "mg/dL",
}

_REF_BOUNDS_NAME_ALIASES: dict[str, str] = {
    "a/g ratio": "AG_Ratio",
    "a/g_ratio": "AG_Ratio",
    "ag ratio": "AG_Ratio",
    "ag_ratio": "AG_Ratio",
    "absolute neutrophils": "ANC",
    "absolute_neutrophils": "ANC",
    "anc": "ANC",
    "total bilirubin": "Total_Bilirubin",
    "total_bilirubin": "Total_Bilirubin",
    "total protein": "Total_Protein",
    "total_protein": "Total_Protein",
}

_G_PER_L_TO_DL_ANALYTES: frozenset[str] = frozenset(
    {"Hemoglobin", "Albumin", "Globulin", "Total Protein", "Total_Protein"}
)

_THOUSAND_COUNT_UNITS: frozenset[str] = frozenset(
    {
        "k/ul",
        "10*3/ul",
        "10^3/ul",
        "x10^3/ul",
        "x10*3/ul",
        "x10e3/ul",
        "10e3/ul",
        "10x3/ul",
        "x10(3)/ul",
        "10^3/mm3",
        "10*3/mm3",
        "x10^3/mm3",
        "x10*3/mm3",
        "x10e3/mm3",
        "10^9/l",
        "10*9/l",
        "x10^9/l",
        "x10*9/l",
        "x10e9/l",
        "10e9/l",
        "10x9/l",
        "x10(9)/l",
        "thousand/ul",
        "thou/ul",
        "thou/mm3",
        "k/mm3",
        "k/mm^3",
        "k/cmm",
    }
)

DEFAULT_BCP_BCG_CONFIG: dict[str, Any] = {
    "window_days": 14,
    "albumin_delta_g_dl": 0.4,
    "globulin_inverse_delta_g_dl": 0.4,
    "ag_ratio_low_threshold": 1.1,
    "require_cross_lab_difference": True,
    "suppress_false_myeloma_workup_flag": True,
}

DEFAULT_RED_FLAG_CONFIG: dict[str, Any] = {
    "alt_uln_u_l": 44.0,
    "ast_uln_u_l": 40.0,
    "severe_transaminitis_uln_multiplier": 5.0,
    "hys_law_alt_uln_multiplier": 3.0,
    "hys_law_tbil_uln_mg_dl": 1.2,
    "hys_law_tbil_uln_multiplier": 2.0,
    "hys_law_alp_uln_u_l": 120.0,
    "hys_law_alp_uln_max_multiplier": 2.0,
    "hys_law_window_days": 7,
    "potassium_critical_high_mmol_l": 6.0,
    "potassium_critical_low_mmol_l": 2.8,
    "potassium_urgent_grade3_low_mmol_l": 2.8,
    "sodium_critical_low_mmol_l": 120.0,
    "sodium_critical_high_mmol_l": 160.0,
    "calcium_critical_high_mg_dl": 13.0,
    "calcium_critical_low_mg_dl": 7.0,
    "magnesium_critical_low_mg_dl": 0.9,
    "glucose_critical_low_mg_dl": 45.0,
    "glucose_critical_high_mg_dl": 450.0,
    "creatinine_critical_high_mg_dl": 4.0,
    "hemoglobin_critical_low_g_dl": 7.0,
    "platelets_critical_low_per_ul": 50000.0,
    "platelets_urgent_grade3_low_per_ul": 50000.0,
    "anc_critical_low_per_ul": 500.0,
    "radiology_emergent_keywords": [
        "midline shift",
        "herniation",
        "uncal herniation",
        "tonsillar herniation",
        "subfalcine herniation",
        "transtentorial herniation",
        "acute hemorrhage",
        "intracranial hemorrhage",
        "subarachnoid hemorrhage",
        "subdural hematoma",
        "epidural hematoma",
        "acute mass effect",
        "worsening mass effect",
        "severe mass effect",
        "acute hydrocephalus",
        "obstructive hydrocephalus",
        "spinal cord compression",
        "epidural cord compression",
        "epidural spinal cord compression",
        "cauda equina compression",
        "pulmonary embolism",
        "saddle pulmonary embolism",
        "cardiac tamponade",
        "pericardial tamponade",
        "tension pneumothorax",
        "superior vena cava syndrome",
        "svc syndrome",
        "bowel perforation",
        "pneumoperitoneum",
        "acute bowel obstruction",
        "airway compromise",
    ],
}

_ABNORMAL_FLAGS: frozenset[str] = frozenset(
    {
        "H",
        "HH",
        "HIGH",
        "L",
        "LL",
        "LOW",
        "CRIT",
        "CRITICAL",
        "ABNORMAL",
        "ABN",
        "A",
        "PANIC",
        "*",
    }
)

_NORMAL_FLAGS: frozenset[str] = frozenset(
    {
        "N",
        "NORM",
        "NORMAL",
        "WNL",
        "WITHIN NORMAL LIMITS",
        "NEGATIVE",
        "NEG",
        "OK",
        "-",
    }
)

_MONTH_ABBR: tuple[str, ...] = (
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

# Canonical analyte harmonization table for raw EHR series collapsing (100% case-agnostic)
CANONICAL_LAB_SYNONYMS: dict[str, dict[str, Any]] = {
    "ALT": {
        "unit_canonical": "U/L",
        "aliases": (
            "alt",
            "alt (sgpt)",
            "alanine aminotransferase",
            "alanine aminotransferase (alt)",
            "alanine transaminase",
            "sgpt",
        ),
    },
    "AST": {
        "unit_canonical": "U/L",
        "aliases": (
            "ast",
            "ast (sgot)",
            "ast (aspartate aminotransferase)",
            "aspartate aminotransferase",
            "aspartate aminotransferase (ast)",
            "sgot",
        ),
    },
    "ALP": {
        "unit_canonical": "U/L",
        "aliases": (
            "alp",
            "alkaline phosphatase",
            "alkaline phosphatase (alp)",
            "alk phos",
        ),
    },
    "Total Bilirubin": {
        "unit_canonical": "mg/dL",
        "aliases": (
            "total bilirubin",
            "bilirubin, total",
            "bilirubin total",
            "total bili",
            "tbil",
        ),
    },
    "Albumin": {
        "unit_canonical": "g/dL",
        "aliases": (
            "albumin",
            "albumin, serum",
            "albumin, serum/plasma",
            "serum albumin",
            "albumin (bcp)",
            "albumin (bcg)",
            "alb",
        ),
    },
    "Total Protein": {
        "unit_canonical": "g/dL",
        "aliases": (
            "total protein",
            "protein, total",
            "protein total",
            "tp",
        ),
    },
    "Globulin": {
        "unit_canonical": "g/dL",
        "aliases": (
            "globulin",
            "globulin, total",
            "total globulin",
            "globulin, calc",
        ),
    },
    "A/G Ratio": {
        "unit_canonical": "ratio",
        "aliases": (
            "a/g ratio",
            "albumin/globulin ratio",
            "a/g ratio (albumin/globulin)",
            "alb/glob ratio",
        ),
    },
    "Hemoglobin": {
        "unit_canonical": "g/dL",
        "aliases": (
            "hemoglobin",
            "hgb",
            "haemoglobin",
        ),
    },
    "WBC": {
        "unit_canonical": "K/uL",
        "aliases": (
            "wbc",
            "wbc count",
            "white blood cell count",
            "leukocytes",
        ),
    },
    "Absolute Neutrophils": {
        "unit_canonical": "K/uL",
        "aliases": (
            "anc",
            "absolute neutrophil count",
            "absolute neutrophils",
            "absolute neutrophils auto",
            "absolute neutrophils, automated",
            "neutrophils, absolute",
            "neutrophils absolute",
        ),
    },
    "Absolute Eosinophils": {
        "unit_canonical": "K/uL",
        "aliases": (
            "absolute eosinophils",
            "eosinophils absolute",
            "eosinophils, absolute",
        ),
    },
    "Platelets": {
        "unit_canonical": "K/uL",
        "aliases": (
            "platelets",
            "platelet count",
            "plt",
        ),
    },
    "Creatinine": {
        "unit_canonical": "mg/dL",
        "aliases": (
            "creatinine",
            "creatinine, serum",
            "creatinine (serum/plasma)",
        ),
    },
    "eGFR": {
        "unit_canonical": "mL/min/1.73m2",
        "aliases": (
            "egfr",
            "egfr (creatinine-based)",
            "estimated gfr",
            "gfr, estimated",
        ),
    },
    "Potassium": {
        "unit_canonical": "mmol/L",
        "aliases": (
            "potassium",
            "potassium (k)",
            "potassium, serum",
            "potassium (serum/plasma)",
            "k+",
        ),
    },
    "Sodium": {
        "unit_canonical": "mmol/L",
        "aliases": (
            "sodium",
            "sodium (na)",
            "sodium, serum",
            "sodium (serum/plasma)",
            "na+",
        ),
    },
    "Calcium": {
        "unit_canonical": "mg/dL",
        "aliases": (
            "calcium",
            "calcium (ca)",
            "calcium, serum",
            "calcium, total",
            "total calcium",
        ),
    },
    "Magnesium": {
        "unit_canonical": "mg/dL",
        "aliases": (
            "magnesium",
            "magnesium, serum",
            "magnesium, plasma",
            "mg",
            "mg2+",
        ),
    },
    "Phosphate": {
        "unit_canonical": "mg/dL",
        "aliases": (
            "phosphate",
            "phosphorus",
            "phosphorus, serum",
            "inorganic phosphorus",
            "po4",
        ),
    },
    "Glucose": {
        "unit_canonical": "mg/dL",
        "aliases": (
            "glucose",
            "blood glucose",
            "serum glucose",
            "plasma glucose",
            "fasting glucose",
            "random glucose",
            "glucose, serum",
            "glucose, plasma",
            "glucose, fasting",
            "glucose, random",
        ),
    },
    "TSH": {
        "unit_canonical": "mIU/L",
        "aliases": (
            "tsh",
            "thyroid stimulating hormone",
            "thyrotropin",
            "tsh, ultrasensitive",
            "tsh, 3rd generation",
            "tsh, high sensitivity",
        ),
    },
    "Free T4": {
        "unit_canonical": "ng/dL",
        "aliases": (
            "free t4",
            "ft4",
            "free thyroxine",
            "thyroxine, free",
            "t4, free",
        ),
    },
    "INR": {
        "unit_canonical": "ratio",
        "aliases": (
            "inr",
            "international normalized ratio",
            "pt-inr",
            "pt/inr",
        ),
    },
    "GGT": {
        "unit_canonical": "U/L",
        "aliases": (
            "ggt",
            "gamma-glutamyl transferase",
            "gamma glutamyl transferase",
            "gamma-gt",
            "ggtp",
        ),
    },
    "Uric Acid": {
        "unit_canonical": "mg/dL",
        "aliases": (
            "uric acid",
            "uric acid, serum",
            "urate",
            "serum urate",
        ),
    },
    "Lipase": {
        "unit_canonical": "U/L",
        "aliases": (
            "lipase",
            "lipase, serum",
            "serum lipase",
        ),
    },
    "Cortisol": {
        "unit_canonical": "ug/dL",
        "aliases": (
            "cortisol",
            "cortisol, serum",
            "cortisol, am",
            "am cortisol",
            "morning cortisol",
        ),
    },
    "Troponin": {
        "unit_canonical": "ng/L",
        "aliases": (
            "troponin",
            "troponin i",
            "troponin t",
            "hs-tni",
            "hs-tnt",
            "ctni",
            "ctnt",
        ),
    },
    "ALC": {
        "unit_canonical": "K/uL",
        "aliases": (
            "alc",
            "absolute lymphocyte count",
            "lymphocytes, absolute",
        ),
    },
    "Anion Gap": {
        "unit_canonical": "mmol/L",
        "aliases": ("anion gap",),
    },
    "LDH": {
        "unit_canonical": "U/L",
        "aliases": ("ldh", "lactate dehydrogenase", "ld"),
    },
}

_CANONICAL_ALIAS_LOOKUP: dict[str, str] = {
    alias: canonical
    for canonical, spec in CANONICAL_LAB_SYNONYMS.items()
    for alias in (canonical.lower(), *spec["aliases"])
}

_SERIES_NOISE_RE = re.compile(
    r"(?:\s*[\(\[]?\s*(?:series|ser\.?|panel|lot|set)\s*#?\s*\d+\s*[\)\]]?|\s*#\s*\d+)\s*$",
    re.IGNORECASE,
)
_METHOD_NOISE_RE = re.compile(
    r"\s*\((?:BCP|BCG|enzymatic|colorimetric|automated|calc(?:ulated)?)\)\s*$",
    re.IGNORECASE,
)
_UNIT_NOISE_RE = re.compile(
    r"\s*\((?:g/dL|g/L|mg/dL|ug/dL|U/L|IU/L|U/mL|mmol/L|mEq/L|K/uL|10\^3/uL|mIU/L|ng/dL|ng/mL|pg/mL|fL)\)\s*$",
    re.IGNORECASE,
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:\bno\b|\bwithout\b|\bnegative\s+for\b|\babsence\s+of\b|\bdenies\b|"
    r"\bfree\s+of\b|\bnot\s+(?:seen|identified|present|evident|demonstrated)\b|"
    r"\brules?\s+out\b|\bno\s+evidence\s+of\b)",
    re.IGNORECASE,
)

_NEGATION_RESET_PIVOT_RE = re.compile(
    r"(?:\b(?:but|however|although|though|yet|except|whereas)\b|"
    r",\s*(?:new|acute|worsening|progressive|developing|increasing|interval|"
    r"with|now|there\s+(?:is|are)|findings?\s+of|concerning\s+for)\b|"
    r"\b(?:now\s+)?(?:shows?|showing|demonstrat(?:es?|ing)|reveals?|revealing|"
    r"consistent\s+with|concerning\s+for)\b)",
    re.IGNORECASE,
)

_UNRELATED_NEGATION_QUALIFIER_RE = re.compile(
    r"\b(?:no|without)\s+(?:prior|previous|comparison|contrast|iv|intravenous|"
    r"available|recent|known|history|other|significant\s+change|interval\s+change)\b",
    re.IGNORECASE,
)


def _default_config_path() -> Optional[Path]:
    candidate = Path(__file__).resolve().parents[3] / "config" / "oncology_multiomic.yaml"
    return candidate if candidate.is_file() else None


def load_forensics_config(
    config_path: Optional[Path | str] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load BCP/BCG offset and acute red-flag thresholds from YAML merged with safe defaults."""
    bcp_cfg = dict(DEFAULT_BCP_BCG_CONFIG)
    rf_cfg = dict(DEFAULT_RED_FLAG_CONFIG)
    rf_cfg["radiology_emergent_keywords"] = list(DEFAULT_RED_FLAG_CONFIG["radiology_emergent_keywords"])

    path = Path(config_path) if config_path is not None else _default_config_path()
    if path is not None and path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            if isinstance(loaded.get("bcp_bcg_analytical_offset"), dict):
                bcp_cfg.update(loaded["bcp_bcg_analytical_offset"])
            raw_rf = loaded.get("acute_red_flag_thresholds")
            if isinstance(raw_rf, dict):
                if "anc_critical_low_per_ul" in raw_rf:
                    rf_cfg["anc_critical_low_per_ul"] = float(raw_rf["anc_critical_low_per_ul"])
                if "platelets_critical_low_per_ul" in raw_rf:
                    rf_cfg["platelets_critical_low_per_ul"] = float(raw_rf["platelets_critical_low_per_ul"])
                if "hemoglobin_critical_low_g_dl" in raw_rf:
                    rf_cfg["hemoglobin_critical_low_g_dl"] = float(raw_rf["hemoglobin_critical_low_g_dl"])
                if "potassium_critical_high_mmol_l" in raw_rf:
                    rf_cfg["potassium_critical_high_mmol_l"] = float(raw_rf["potassium_critical_high_mmol_l"])
                if "potassium_critical_low_mmol_l" in raw_rf:
                    rf_cfg["potassium_critical_low_mmol_l"] = float(raw_rf["potassium_critical_low_mmol_l"])
                if "sodium_critical_low_mmol_l" in raw_rf:
                    rf_cfg["sodium_critical_low_mmol_l"] = float(raw_rf["sodium_critical_low_mmol_l"])
                if "sodium_critical_high_mmol_l" in raw_rf:
                    rf_cfg["sodium_critical_high_mmol_l"] = float(raw_rf["sodium_critical_high_mmol_l"])
                if "calcium_critical_high_mg_dl" in raw_rf:
                    rf_cfg["calcium_critical_high_mg_dl"] = float(raw_rf["calcium_critical_high_mg_dl"])
                for opt_float_key in (
                    "platelets_urgent_grade3_low_per_ul",
                    "potassium_urgent_grade3_low_mmol_l",
                    "calcium_critical_low_mg_dl",
                    "magnesium_critical_low_mg_dl",
                    "glucose_critical_low_mg_dl",
                    "glucose_critical_high_mg_dl",
                    "creatinine_critical_high_mg_dl",
                ):
                    if opt_float_key in raw_rf:
                        rf_cfg[opt_float_key] = float(raw_rf[opt_float_key])
                if "severe_transaminitis_uln_multiplier" in raw_rf:
                    rf_cfg["severe_transaminitis_uln_multiplier"] = float(
                        raw_rf["severe_transaminitis_uln_multiplier"]
                    )
                if "ast_uln_u_l" in raw_rf:
                    rf_cfg["ast_uln_u_l"] = float(raw_rf["ast_uln_u_l"])
                if "alt_uln_u_l" in raw_rf:
                    rf_cfg["alt_uln_u_l"] = float(raw_rf["alt_uln_u_l"])
                if "hys_law_window_days" in raw_rf:
                    rf_cfg["hys_law_window_days"] = int(raw_rf["hys_law_window_days"])
                if isinstance(raw_rf.get("hys_law"), dict):
                    hl = raw_rf["hys_law"]
                    if "alt_uln_multiplier" in hl:
                        rf_cfg["hys_law_alt_uln_multiplier"] = float(hl["alt_uln_multiplier"])
                    if "default_alt_uln_u_l" in hl:
                        rf_cfg["alt_uln_u_l"] = float(hl["default_alt_uln_u_l"])
                    if "default_ast_uln_u_l" in hl:
                        rf_cfg["ast_uln_u_l"] = float(hl["default_ast_uln_u_l"])
                    if "total_bilirubin_uln_multiplier" in hl:
                        rf_cfg["hys_law_tbil_uln_multiplier"] = float(hl["total_bilirubin_uln_multiplier"])
                    if "default_tbil_uln_mg_dl" in hl:
                        rf_cfg["hys_law_tbil_uln_mg_dl"] = float(hl["default_tbil_uln_mg_dl"])
                    if "alp_uln_max_multiplier" in hl:
                        rf_cfg["hys_law_alp_uln_max_multiplier"] = float(hl["alp_uln_max_multiplier"])
                    if "default_alp_uln_u_l" in hl:
                        rf_cfg["hys_law_alp_uln_u_l"] = float(hl["default_alp_uln_u_l"])
                    if "window_days" in hl:
                        rf_cfg["hys_law_window_days"] = int(hl["window_days"])
                if isinstance(raw_rf.get("radiology_emergent_keywords"), list):
                    existing = list(rf_cfg["radiology_emergent_keywords"])
                    for kw in raw_rf["radiology_emergent_keywords"]:
                        kw_s = str(kw).strip().lower()
                        if kw_s and kw_s not in existing:
                            existing.append(kw_s)
                    rf_cfg["radiology_emergent_keywords"] = existing
    return bcp_cfg, rf_cfg


class MedicationPeakAudit(BaseModel):
    """Cross-audit of a medication's start/hold/restart dates against raw lab peaks."""

    medication_name: str
    lab_name: str
    peak_value: float
    peak_unit: str
    peak_date: date
    matched_hold_date: Optional[date] = None
    days_peak_to_hold: Optional[int] = None
    hold_verified_against_peak: bool = False
    matched_restart_date: Optional[date] = None
    post_restart_max_value: Optional[float] = None
    resolved_after_hold: Optional[bool] = None
    discrepancies: list[str] = Field(default_factory=list)


class AnalyticalOffsetFinding(BaseModel):
    """Deterministic detection of <=14-day cross-lab analytical oscillation (e.g. BCP vs BCG albumin)."""

    pattern: str = "BCP_VS_BCG_ALBUMIN_OFFSET"
    suspected_analytical_lab_offset: bool = True
    analytical_offset_suspected: bool = True
    suppress_myeloma_workup: bool = True
    labs_involved: list[str] = Field(default_factory=list)
    evidence_dates: list[date] = Field(default_factory=list)
    max_albumin_delta_g_dl: float = Field(ge=0.0)
    max_globulin_inverse_delta_g_dl: Optional[float] = Field(default=None, ge=0.0)
    min_ag_ratio: Optional[float] = None
    alternating_pattern_confirmed: bool = False
    rationale: str


class UrgentClinicalTriageAlert(BaseModel):
    """Immediate Stage 2A Acute Clinical Red-Flag Triage Interrupt record."""

    alert_type: Literal["URGENT_CLINICAL_TRIAGE_ALERT"] = "URGENT_CLINICAL_TRIAGE_ALERT"
    category: Literal[
        "SEVERE_TRANSAMINITIS",
        "HY_LAW_DILI",
        "CHOLESTATIC_HEPATOBILIARY_HYPERBILIRUBINEMIA",
        "CRITICAL_ELECTROLYTE",
        "CRITICAL_METABOLIC_OR_RENAL",
        "CRITICAL_HEMATOLOGY",
        "EMERGENT_RADIOLOGY",
    ]
    severity: Literal["EMERGENT", "URGENT"] = "EMERGENT"
    temporal_status: Literal["ACTIVE", "HISTORICAL_RESOLVED"] = "ACTIVE"
    event_date: Optional[date] = None
    metric_or_keyword: str
    observed_value: str
    threshold_rule: str
    recommended_escalation: str
    source_id: Optional[str] = None


class LabForensicsReport(BaseModel):
    """Complete Stage 2A deterministic forensics output."""

    lab_audits: list[LabSeriesAudit] = Field(default_factory=list)
    medication_peak_audits: list[MedicationPeakAudit] = Field(default_factory=list)
    analytical_offsets: list[AnalyticalOffsetFinding] = Field(default_factory=list)
    urgent_triage_alerts: list[UrgentClinicalTriageAlert] = Field(default_factory=list)
    immunomonitoring_assays: list[ImmunomonitoringAssayRecord] = Field(default_factory=list)
    suppress_myeloma_workup: bool = False
    patient_safety_profile: Optional[PatientSafetyProfile] = None


def _coerce_optional_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    try:
        s = str(value).strip()
        if not s:
            return None
        fval = float(s)
        return fval if math.isfinite(fval) else None
    except (TypeError, ValueError):
        return None


def _resolve_ref_bounds_key(
    canonical_name: str,
    ref_bounds: Mapping[str, tuple[Optional[float], Optional[float]]],
) -> tuple[Optional[str], Optional[tuple[Optional[float], Optional[float]]]]:
    if canonical_name in ref_bounds:
        return canonical_name, ref_bounds[canonical_name]
    underscored = canonical_name.replace(" ", "_")
    if underscored in ref_bounds:
        return underscored, ref_bounds[underscored]
    aliased = _REF_BOUNDS_NAME_ALIASES.get(canonical_name.strip().lower())
    if aliased and aliased in ref_bounds:
        return aliased, ref_bounds[aliased]
    return None, None


def _norm_unit_token(unit: Optional[str]) -> str:
    return (
        (unit or "")
        .strip()
        .lower()
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("×", "x")
        .replace("/liter", "/l")
        .replace(" ", "")
    )


def _units_equivalent(unit_a: Optional[str], unit_b: Optional[str]) -> bool:
    return _norm_unit_token(unit_a) == _norm_unit_token(unit_b)


def _normalize_value_to_unit(
    canonical_name: str,
    value_num: Optional[float],
    raw_unit: Optional[str],
    target_unit: str,
) -> Optional[float]:
    """Convert a finite numeric lab value into `target_unit` handling SI Calcium/Bilirubin/x10^3 counts."""
    if value_num is None or isinstance(value_num, bool) or not math.isfinite(float(value_num)):
        return None
    val = float(value_num)
    unit_in = (raw_unit or "").strip()
    if not unit_in or not target_unit:
        return val
    u_low = _norm_unit_token(unit_in)
    t_low = _norm_unit_token(target_unit)
    if u_low == t_low:
        return val

    # SI Calcium mmol/L -> mg/dL (* 4.008) and mEq/L -> mg/dL (* 2.004)
    if canonical_name == "Calcium" and t_low == "mg/dl":
        if u_low in {"mmol/l", "mmol/liter"}:
            return round(val * 4.008, 4)
        if u_low in {"meq/l"}:
            return round(val * 2.004, 4)

    # Cell count variants including x10^3/uL and x10^9/L
    if t_low == "/ul" and u_low in _THOUSAND_COUNT_UNITS:
        return round(val * 1000.0, 4)
    if t_low == "k/ul" and u_low in {"/ul", "cells/ul", "/mm3", "1/ul", "10^6/l"}:
        return round(val / 1000.0, 4)
    if t_low == "k/ul" and u_low in _THOUSAND_COUNT_UNITS:
        return val

    converted, out_unit = normalize_unit_and_value(canonical_name, val, unit_in, target_unit)
    if converted is None or not math.isfinite(float(converted)):
        return None
    if not _units_equivalent(out_unit, target_unit):
        return None
    return float(converted)


def _lookup_draw_ref_bounds(
    draw: LabDraw | Mapping[str, Any],
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Extract per-draw `(low, high)` reference bounds from draw attributes, mapping keys, or lookup map."""
    if isinstance(draw, Mapping):
        lo = _coerce_optional_float(
            draw.get("ref_low") if draw.get("ref_low") is not None else draw.get("low")
        )
        hi = _coerce_optional_float(
            draw.get("ref_high") if draw.get("ref_high") is not None else draw.get("high")
        )
        if lo is not None or hi is not None:
            return lo, hi
        if draw_ref_bounds:
            at = str(draw.get("at") or draw.get("draw_date") or "").strip()
            series_id = str(draw.get("raw_series_id") or draw.get("series") or "").strip()
            for key in ((at, series_id), at):
                if key in draw_ref_bounds:
                    return draw_ref_bounds[key]
        return None, None

    lo = _coerce_optional_float(getattr(draw, "ref_low", None))
    if lo is None:
        lo = _coerce_optional_float(getattr(draw, "low", None))
    hi = _coerce_optional_float(getattr(draw, "ref_high", None))
    if hi is None:
        hi = _coerce_optional_float(getattr(draw, "high", None))
    if lo is not None or hi is not None:
        return lo, hi

    if draw_ref_bounds:
        iso = draw.draw_date.isoformat()
        for key in (
            (draw.draw_date, draw.raw_series_id),
            (iso, draw.raw_series_id),
            (draw.draw_date, draw.value_num),
            (iso, draw.value_num),
            draw.draw_date,
            iso,
        ):
            if key in draw_ref_bounds:
                return draw_ref_bounds[key]
    return None, None


def _is_draw_normal(
    canonical_name: str,
    draw: LabDraw | Mapping[str, Any],
    ref_bounds: Mapping[str, tuple[Optional[float], Optional[float]]] = DEFAULT_REFERENCE_BOUNDS,
    *,
    draw_low: Optional[float] = None,
    draw_high: Optional[float] = None,
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
) -> bool:
    """Determine draw normality with strict chart-first precedence.

    Precedence:
      1. Explicit chart `flag` (`H`/`High`/`L`/`Low`/etc. -> abnormal; `N`/`Normal`/`WNL` -> normal).
      2. Per-draw reference bounds (`low`/`high` from draw or `draw_ref_bounds`): evaluated whenever
         chart `flag` is absent (`None`/empty) and at least one per-draw bound is present.
         Never overridden by `DEFAULT_REFERENCE_BOUNDS` (prevents falsely flagging normal
         `ALT 49 U/L` with `flag=None, high=55` against a hardcoded fallback ULN!).
      3. `ref_bounds` / `DEFAULT_REFERENCE_BOUNDS` fallback ONLY when BOTH chart `flag` AND
         per-draw reference bounds (`low`/`high`) are absent.
    """
    if isinstance(draw, Mapping):
        raw_flag = draw.get("abnormal_flag")
        if raw_flag is None or not str(raw_flag).strip():
            raw_flag = draw.get("flag")
        raw_val = draw.get("value_num") if draw.get("value_num") is not None else draw.get("number")
        val_num = _coerce_optional_float(raw_val)
        raw_unit = str(draw.get("unit") or draw.get("unit_canonical") or "").strip()
    else:
        raw_flag = draw.abnormal_flag
        raw_val = draw.value_num
        val_num = _coerce_optional_float(raw_val)
        raw_unit = str(draw.unit_canonical or "").strip()

    if raw_flag is not None:
        flag_up = str(raw_flag).strip().upper()
        if flag_up in _ABNORMAL_FLAGS:
            return False
        if flag_up in _NORMAL_FLAGS:
            return True

    if raw_val is not None and val_num is None:
        # Non-finite numeric values (NaN/Inf, including string forms) are never normal
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            return False
        if isinstance(raw_val, str) and raw_val.strip().lower() in {"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
            return False

    if val_num is None:
        return True

    # Check per-draw reference bounds BEFORE any global DEFAULT_REFERENCE_BOUNDS fallback
    lo = _coerce_optional_float(draw_low)
    hi = _coerce_optional_float(draw_high)
    if lo is None and hi is None:
        lo, hi = _lookup_draw_ref_bounds(draw, draw_ref_bounds)

    if lo is not None or hi is not None:
        if lo is not None and val_num < lo:
            return False
        if hi is not None and val_num > hi:
            return False
        return True

    # Fallback to global reference bounds ONLY when BOTH chart flag and per-draw bounds are absent
    bounds_key, bounds = _resolve_ref_bounds_key(canonical_name, ref_bounds)
    if bounds is None or bounds_key is None:
        return True

    cmp_val = val_num
    target_unit = _DEFAULT_REFERENCE_UNITS.get(bounds_key)
    if target_unit and raw_unit:
        norm_val = _normalize_value_to_unit(bounds_key, val_num, raw_unit, target_unit)
        if norm_val is None:
            return True
        cmp_val = norm_val

    def_lo, def_hi = bounds
    if def_lo is not None and cmp_val < def_lo:
        return False
    if def_hi is not None and cmp_val > def_hi:
        return False
    return True


def is_draw_normal(
    canonical_name: str,
    draw: LabDraw | Mapping[str, Any],
    ref_bounds: Mapping[str, tuple[Optional[float], Optional[float]]] = DEFAULT_REFERENCE_BOUNDS,
    *,
    draw_low: Optional[float] = None,
    draw_high: Optional[float] = None,
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
) -> bool:
    """Public chart-first draw normality evaluator honoring per-draw flags and reference bounds."""
    return _is_draw_normal(
        canonical_name,
        draw,
        ref_bounds,
        draw_low=draw_low,
        draw_high=draw_high,
        draw_ref_bounds=draw_ref_bounds,
    )


def compute_window_stats(
    canonical_name: str,
    draws: Sequence[LabDraw],
    *,
    ref_bounds: Mapping[str, tuple[Optional[float], Optional[float]]] = DEFAULT_REFERENCE_BOUNDS,
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
) -> Optional[LabWindowStats]:
    """Compute exact `LabWindowStats` over all finite numeric draws in a date window."""
    numeric_draws = [
        d for d in draws if d.value_num is not None and math.isfinite(float(d.value_num))
    ]
    if not numeric_draws:
        return None
    numeric_draws.sort(key=lambda d: d.draw_date)
    vals = [float(d.value_num) for d in numeric_draws if d.value_num is not None]
    dates = [d.draw_date for d in numeric_draws]
    all_normal = all(
        _is_draw_normal(canonical_name, d, ref_bounds, draw_ref_bounds=draw_ref_bounds)
        for d in numeric_draws
    )
    return LabWindowStats(
        min_val=min(vals),
        max_val=max(vals),
        count=len(dates),
        all_normal=all_normal,
        dates=dates,
    )


def audit_lab_series(
    canonical_name: str,
    unit_canonical: str,
    draws: Sequence[LabDraw],
    *,
    merged_series_count: int = 1,
    custom_sub_windows: Optional[Mapping[str, tuple[date, date]]] = None,
    treatment_start_date: Optional[date] = None,
    ref_bounds: Mapping[str, tuple[Optional[float], Optional[float]]] = DEFAULT_REFERENCE_BOUNDS,
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
) -> LabSeriesAudit:
    """Build a canonical `LabSeriesAudit` with full-year (`by_year`) and `sub_windows` stats."""
    sorted_draws = sorted(draws, key=lambda d: (d.draw_date, d.performing_lab or "", d.raw_series_id))
    by_year_buckets: dict[str, list[LabDraw]] = {}
    for d in sorted_draws:
        by_year_buckets.setdefault(str(d.draw_date.year), []).append(d)

    by_year: dict[str, LabWindowStats] = {}
    for year_str in sorted(by_year_buckets):
        stats = compute_window_stats(
            canonical_name,
            by_year_buckets[year_str],
            ref_bounds=ref_bounds,
            draw_ref_bounds=draw_ref_bounds,
        )
        if stats is not None:
            by_year[year_str] = stats

    sub_windows: dict[str, LabWindowStats] = {}
    if len(by_year) > 1:
        all_stats = compute_window_stats(
            canonical_name,
            sorted_draws,
            ref_bounds=ref_bounds,
            draw_ref_bounds=draw_ref_bounds,
        )
        if all_stats is not None:
            sub_windows["all_time"] = all_stats

    # Automatically compute explicit Jan-Jul and Aug-Dec sub-windows per year when draws span both
    for year_str, y_draws in sorted(by_year_buckets.items()):
        yr = int(year_str)
        jan_jul = [d for d in y_draws if d.draw_date < date(yr, 8, 1)]
        aug_dec = [d for d in y_draws if d.draw_date >= date(yr, 8, 1)]
        if jan_jul and aug_dec:
            s_early = compute_window_stats(
                canonical_name,
                jan_jul,
                ref_bounds=ref_bounds,
                draw_ref_bounds=draw_ref_bounds,
            )
            s_late = compute_window_stats(
                canonical_name,
                aug_dec,
                ref_bounds=ref_bounds,
                draw_ref_bounds=draw_ref_bounds,
            )
            if s_early is not None:
                sub_windows[f"{year_str}_jan_jul"] = s_early
            if s_late is not None:
                sub_windows[f"{year_str}_aug_dec"] = s_late

    if treatment_start_date is not None:
        pre_draws = [d for d in sorted_draws if d.draw_date < treatment_start_date]
        on_draws = [d for d in sorted_draws if d.draw_date >= treatment_start_date]
        s_pre = compute_window_stats(
            canonical_name,
            pre_draws,
            ref_bounds=ref_bounds,
            draw_ref_bounds=draw_ref_bounds,
        )
        s_on = compute_window_stats(
            canonical_name,
            on_draws,
            ref_bounds=ref_bounds,
            draw_ref_bounds=draw_ref_bounds,
        )
        if s_pre is not None:
            sub_windows["pre_treatment"] = s_pre
        if s_on is not None:
            sub_windows["on_treatment"] = s_on

    if custom_sub_windows:
        for win_name, (start_d, end_d) in custom_sub_windows.items():
            in_win = [d for d in sorted_draws if start_d <= d.draw_date <= end_d]
            s_win = compute_window_stats(
                canonical_name,
                in_win,
                ref_bounds=ref_bounds,
                draw_ref_bounds=draw_ref_bounds,
            )
            if s_win is not None:
                sub_windows[win_name] = s_win

    return LabSeriesAudit(
        canonical_name=canonical_name,
        unit_canonical=unit_canonical,
        merged_series_count=max(1, merged_series_count),
        all_draws=sorted_draws,
        by_year=by_year,
        sub_windows=sub_windows,
        suspected_analytical_lab_offset=False,
        analytical_offset_flags=[],
    )


def validate_full_year_range_claim(
    audit: LabSeriesAudit,
    year: int | str,
    claimed_min: float,
    claimed_max: float,
    *,
    tol: float = 1e-6,
) -> tuple[bool, Optional[str]]:
    """Reject partial-year sub-window ranges masquerading as a full-year lab range.

    For example, prevents `ALT 24-30` (`2026_aug_dec`) from substituting for full-year
    `2026` `ALT 24-49`.
    """
    year_key = str(year)
    full = audit.by_year.get(year_key)
    if full is None:
        return False, f"No full-year {year_key} statistics exist for {audit.canonical_name}"

    if abs(claimed_min - full.min_val) <= tol and abs(claimed_max - full.max_val) <= tol:
        return True, None

    for sw_name, sw_stats in audit.sub_windows.items():
        if abs(claimed_min - sw_stats.min_val) <= tol and abs(claimed_max - sw_stats.max_val) <= tol:
            return (
                False,
                f"Partial-year sub-window '{sw_name}' ({claimed_min:g}-{claimed_max:g}) cannot "
                f"substitute for full-year {year_key} {audit.canonical_name} range "
                f"({full.min_val:g}-{full.max_val:g}, n={full.count})",
            )

    return (
        False,
        f"Claimed {year_key} {audit.canonical_name} range ({claimed_min:g}-{claimed_max:g}) "
        f"mismatches canonical full-year range ({full.min_val:g}-{full.max_val:g}, n={full.count})",
    )


_NON_ONCOLOGY_SUPPORTIVE_ONLY_MEDS: frozenset[str] = frozenset(
    {
        "omeprazole", "pantoprazole", "esomeprazole", "lansoprazole", "rabeprazole",
        "dexlansoprazole", "vonoprazan", "famotidine", "cimetidine", "ranitidine",
        "ondansetron", "granisetron", "prochlorperazine", "metoclopramide", "olanzapine",
        "levothyroxine", "levetiracetam", "lamotrigine", "diltiazem", "hydroxyzine",
        "pancrelipase", "metformin", "atorvastatin", "amlodipine", "lisinopril",
        "acetaminophen", "diphenhydramine", "lorazepam", "dexamethasone", "prednisone",
        "methylprednisolone", "prednisolone", "hydrocortisone", "triamcinolone",
    }
)

_ONCOLOGY_DRUG_NAME_CUE_RE = re.compile(
    r"(?:mab|nib|ciclib|parib|platin|taxel|rubicin|tecan|vedotin|govitecan|zomib|"
    r"imus|vir|bine|tadine|mustine|poside|trexate|uracil|vaccine|neoantigen|car-t|teclistamab|tarlatamab)\b",
    re.IGNORECASE,
)


def _is_probable_oncology_medication(med: MedicationTimelineEntry) -> bool:
    cname = (med.canonical_name or "").strip().lower()
    if not cname or cname in _NON_ONCOLOGY_SUPPORTIVE_ONLY_MEDS:
        return False
    if _ONCOLOGY_DRUG_NAME_CUE_RE.search(cname):
        return True
    if cname in DEFAULT_GASTRIC_PH_DEPENDENT_DRUGS:
        return True
    for tier in ("known", "conditional"):
        spec = DEFAULT_QTC_PROLONGING_DRUGS.get(tier, {}).get(cname)
        if isinstance(spec, Mapping) and spec.get("role") == "oncology":
            return True
    return cname not in _NON_ONCOLOGY_SUPPORTIVE_ONLY_MEDS


def _infer_oncology_treatment_start_date(
    medications: Sequence[MedicationTimelineEntry],
) -> Optional[date]:
    onco_starts = [
        m.start_date
        for m in medications
        if m.start_date is not None and _is_probable_oncology_medication(m)
    ]
    if onco_starts:
        return min(onco_starts)
    all_starts = [m.start_date for m in medications if m.start_date is not None]
    return min(all_starts) if all_starts else None


def audit_medications_against_lab_peaks(
    medications: Sequence[MedicationTimelineEntry],
    lab_audits: Mapping[str, LabSeriesAudit],
    *,
    monitored_labs: Sequence[str] = (
        "ALT",
        "AST",
        "Total_Bilirubin",
        "Creatinine",
        "Lipase",
        "ANC",
        "Platelets",
    ),
    hold_match_window_days: int = 14,
    ref_bounds: Mapping[str, tuple[Optional[float], Optional[float]]] = DEFAULT_REFERENCE_BOUNDS,
) -> list[MedicationPeakAudit]:
    """Verify medication hold and restart dates directly against raw lab peaks and hematologic nadirs."""
    peak_audits: list[MedicationPeakAudit] = []

    _lab_key_aliases: dict[str, tuple[str, ...]] = {
        "Total_Bilirubin": ("Total_Bilirubin", "Total Bilirubin"),
        "Total Bilirubin": ("Total Bilirubin", "Total_Bilirubin"),
        "ANC": ("ANC", "Absolute Neutrophils"),
        "Absolute Neutrophils": ("Absolute Neutrophils", "ANC"),
        "AG_Ratio": ("AG_Ratio", "A/G Ratio"),
        "A/G Ratio": ("A/G Ratio", "AG_Ratio"),
        "Total_Protein": ("Total_Protein", "Total Protein"),
        "Total Protein": ("Total Protein", "Total_Protein"),
    }
    _nadir_labs: dict[str, tuple[str, float, float]] = {
        "ANC": ("/uL", 1000.0, 500.0),
        "Absolute Neutrophils": ("/uL", 1000.0, 500.0),
        "Platelets": ("/uL", 50000.0, 25000.0),
    }
    _extra_default_ulns: dict[str, tuple[str, float]] = {
        "Lipase": ("U/L", 60.0),
        "Creatinine": ("mg/dL", 1.3),
    }

    lab_audits_ci = {k.strip().lower(): v for k, v in lab_audits.items()}

    for med in medications:
        has_holds_or_restarts = bool(med.hold_dates or med.restart_dates)
        is_onco_med = _is_probable_oncology_medication(med)
        for lab_name in monitored_labs:
            audit = None
            for cand_key in _lab_key_aliases.get(lab_name, (lab_name,)):
                if cand_key in lab_audits:
                    audit = lab_audits[cand_key]
                    break
                cand_low = cand_key.strip().lower()
                if cand_low in lab_audits_ci:
                    audit = lab_audits_ci[cand_low]
                    break
            if audit is None:
                continue

            is_nadir_lab = lab_name in _nadir_labs
            if is_nadir_lab:
                target_unit, record_nadir_thresh, severe_unheld_nadir_thresh = _nadir_labs[lab_name]
                uln = None
                bounds_key = "ANC" if "anc" in lab_name.lower() or "neutrophil" in lab_name.lower() else "Platelets"
            else:
                bounds_key, resolved_bounds = _resolve_ref_bounds_key(lab_name, ref_bounds)
                target_unit = _DEFAULT_REFERENCE_UNITS.get(bounds_key or lab_name, "")
                uln = resolved_bounds[1] if resolved_bounds is not None else None
                if (not target_unit or uln is None) and lab_name in _extra_default_ulns:
                    def_u, def_hi = _extra_default_ulns[lab_name]
                    target_unit = target_unit or def_u
                    uln = def_hi if uln is None else uln

            def _scaled(d: LabDraw) -> Optional[float]:
                if d.value_num is None or not math.isfinite(float(d.value_num)):
                    return None
                if is_nadir_lab:
                    return _normalize_count_per_ul(d, bounds_key or lab_name)
                if target_unit and d.unit_canonical:
                    return _normalize_value_to_unit(
                        bounds_key or lab_name, d.value_num, d.unit_canonical, target_unit
                    )
                return float(d.value_num)

            numeric_pairs = [
                (d, sv) for d in audit.all_draws for sv in (_scaled(d),) if sv is not None
            ]
            if not numeric_pairs:
                continue

            # Restrict to draws within [start_date, end_date] when known
            relevant_pairs = [
                (d, sv)
                for d, sv in numeric_pairs
                if (med.start_date is None or d.draw_date >= med.start_date)
                and (med.end_date is None or d.draw_date <= med.end_date)
            ]
            if not relevant_pairs:
                continue

            if is_nadir_lab:
                # Avoid attributing cytopenia nadirs to purely supportive medications unless they carry explicit hold/restart dates
                if not has_holds_or_restarts and not is_onco_med:
                    continue
                peak_draw, peak_val = min(relevant_pairs, key=lambda pair: (pair[1], pair[0].draw_date))
            else:
                if lab_name in {"Creatinine", "Lipase"} and not has_holds_or_restarts and not is_onco_med:
                    continue
                peak_draw, peak_val = max(relevant_pairs, key=lambda pair: (pair[1], pair[0].draw_date))
            peak_unit = target_unit if (target_unit and peak_draw.unit_canonical) else (target_unit or audit.unit_canonical)

            # Match against documented hold dates
            matched_hold: Optional[date] = None
            min_gap: Optional[int] = None
            for hd in med.hold_dates:
                gap = abs((hd - peak_draw.draw_date).days)
                if min_gap is None or gap < min_gap:
                    min_gap = gap
                    matched_hold = hd

            hold_verified = (
                matched_hold is not None
                and min_gap is not None
                and min_gap <= hold_match_window_days
            )

            # Find first restart date on/after matched hold or peak/nadir
            anchor_date = matched_hold or peak_draw.draw_date
            restarts_after = [rd for rd in sorted(med.restart_dates) if rd >= anchor_date]
            matched_restart = restarts_after[0] if restarts_after else None

            post_restart_max: Optional[float] = None
            resolved_after_hold: Optional[bool] = None
            if matched_restart is not None:
                post_vals = [sv for d, sv in numeric_pairs if d.draw_date >= matched_restart]
                if post_vals:
                    if is_nadir_lab:
                        post_restart_max = min(post_vals)
                        recov_floor = 1000.0 if bounds_key == "ANC" else 75000.0
                        resolved_after_hold = post_restart_max > peak_val and post_restart_max >= recov_floor
                    else:
                        post_restart_max = max(post_vals)
                        resolved_after_hold = post_restart_max < peak_val and (
                            uln is None or post_restart_max <= uln * 1.5
                        )

            discrepancies: list[str] = []
            if med.hold_dates and not hold_verified:
                extremum_lbl = "nadir" if is_nadir_lab else "peak"
                discrepancies.append(
                    f"{med.canonical_name} hold date(s) {[d.isoformat() for d in med.hold_dates]} "
                    f"do not align within {hold_match_window_days}d of {lab_name} {extremum_lbl} "
                    f"{peak_val:g} {peak_unit} on {peak_draw.draw_date.isoformat()}"
                )
            elif not med.hold_dates and is_onco_med:
                if is_nadir_lab and peak_val < severe_unheld_nadir_thresh:
                    discrepancies.append(
                        f"Severe {lab_name} nadir ({peak_val:g} {peak_unit} on "
                        f"{peak_draw.draw_date.isoformat()}, CTCAE Grade 4) occurred during {med.canonical_name} "
                        f"without a documented hold date"
                    )
                elif not is_nadir_lab and uln is not None and peak_val >= 3.0 * uln:
                    discrepancies.append(
                        f"Marked {lab_name} elevation ({peak_val:g} {peak_unit} on "
                        f"{peak_draw.draw_date.isoformat()}, >=3x ULN) occurred during {med.canonical_name} "
                        f"without a documented hold date"
                    )
            elif not med.hold_dates and not is_nadir_lab and lab_name in {"ALT", "AST", "Total_Bilirubin"} and uln is not None and peak_val >= 3.0 * uln:
                discrepancies.append(
                    f"Marked {lab_name} elevation ({peak_val:g} {peak_unit} on "
                    f"{peak_draw.draw_date.isoformat()}, >=3x ULN) occurred during {med.canonical_name} "
                    f"without a documented hold date"
                )
            if med.start_date is not None and med.hold_dates:
                for hd in sorted(med.hold_dates):
                    if hd < med.start_date:
                        discrepancies.append(
                            f"Hold date {hd.isoformat()} precedes start date {med.start_date.isoformat()}"
                        )
            if med.restart_dates and med.hold_dates:
                earliest_hold = min(med.hold_dates)
                for rd in sorted(med.restart_dates):
                    if rd < earliest_hold:
                        discrepancies.append(
                            f"Restart date {rd.isoformat()} precedes hold date {earliest_hold.isoformat()}"
                        )

            # Record audit whenever there is a hold/restart to verify OR a clinically abnormal peak/nadir
            should_record = has_holds_or_restarts or (
                (peak_val < record_nadir_thresh) if is_nadir_lab else (uln is not None and peak_val >= 2.0 * uln)
            )
            if should_record:
                peak_audits.append(
                    MedicationPeakAudit(
                        medication_name=med.canonical_name,
                        lab_name=lab_name,
                        peak_value=peak_val,
                        peak_unit=peak_unit,
                        peak_date=peak_draw.draw_date,
                        matched_hold_date=matched_hold,
                        days_peak_to_hold=min_gap,
                        hold_verified_against_peak=hold_verified,
                        matched_restart_date=matched_restart,
                        post_restart_max_value=post_restart_max,
                        resolved_after_hold=resolved_after_hold,
                        discrepancies=discrepancies,
                    )
                )

    return peak_audits


def _normalize_protein_g_dl(draw: LabDraw, lab_name: str) -> Optional[float]:
    if draw.value_num is None or not math.isfinite(float(draw.value_num)):
        return None
    val, out_unit = normalize_unit_and_value(lab_name, float(draw.value_num), draw.unit_canonical, "g/dL")
    if val is None or not math.isfinite(float(val)) or not _units_equivalent(out_unit, "g/dL"):
        return None
    return float(val)


def _normalize_albumin_g_dl(draw: LabDraw) -> Optional[float]:
    return _normalize_protein_g_dl(draw, "Albumin")


def _find_hemolysis_audit(lab_audits: Mapping[str, LabSeriesAudit]) -> Optional[LabSeriesAudit]:
    for key, audit in lab_audits.items():
        low = (audit.canonical_name or key or "").strip().lower()
        if "hemolysis" in low:
            return audit
    return None


def _is_hemolyzed_draw(draw: LabDraw) -> bool:
    flag_up = (draw.abnormal_flag or "").strip().upper()
    raw_low = (draw.value_raw or "").strip().lower()
    if flag_up in _ABNORMAL_FLAGS:
        return True
    if re.search(
        r"(?<![a-z0-9])[1-4]\+(?![a-z0-9])|\b(?:moderate|marked|gross|severe|hemoly(?:z(?:e[ds]?|ing)?|si?s|tic))\b",
        raw_low,
    ) and not re.search(r"\b(?:no|none|negative|normal|absent|without)\s+(?:gross\s+|marked\s+)?hemoly", raw_low):
        return True
    if flag_up in _NORMAL_FLAGS:
        return False
    if re.search(r"\b(?:none|negative|normal|absent)\b", raw_low) and not re.search(r"(?<![a-z0-9])[1-4]\+", raw_low):
        return False
    if draw.value_num is not None and math.isfinite(float(draw.value_num)) and float(draw.value_num) >= 1.0:
        return True
    return False


def _is_hemolysis_free_draw(draw: LabDraw) -> bool:
    if _is_hemolyzed_draw(draw):
        return False
    if draw.value_num is not None and math.isfinite(float(draw.value_num)) and float(draw.value_num) == 0.0:
        return True
    flag_up = (draw.abnormal_flag or "").strip().upper()
    if flag_up in _NORMAL_FLAGS:
        return True
    raw_low = (draw.value_raw or "").strip().lower()
    return bool(re.search(r"\b(?:0\b|none|negative|normal)\b", raw_low))


def _matching_hemo_draws(draw: LabDraw, hemo_by_date: Mapping[date, Sequence[LabDraw]]) -> Sequence[LabDraw]:
    same_day = hemo_by_date.get(draw.draw_date, ())
    if not same_day:
        return ()
    draw_lab = (draw.performing_lab or "").strip().lower()
    if draw_lab:
        lab_matches = [h for h in same_day if (h.performing_lab or "").strip().lower() == draw_lab]
        if lab_matches:
            return lab_matches
        if any((h.performing_lab or "").strip() for h in same_day):
            return ()
    return same_day


def _detect_hemolysis_pseudohyperkalemia(
    lab_audits: dict[str, LabSeriesAudit],
    *,
    window_days: int = 7,
) -> Optional[AnalyticalOffsetFinding]:
    """Detect pre-analytical hemolysis-associated pseudohyperkalemia across paired chemistry draws."""
    k_audit = lab_audits.get("Potassium")
    hemo_audit = _find_hemolysis_audit(lab_audits)
    if k_audit is None or hemo_audit is None:
        return None

    hemo_by_date: dict[date, list[LabDraw]] = {}
    for hd in hemo_audit.all_draws:
        hemo_by_date.setdefault(hd.draw_date, []).append(hd)

    # Propagate performing_lab metadata from same-date Hemolysis Index draws onto Potassium/Creatinine/eGFR
    # when absent so plots and provenance reflect the distinct labs without altering any numeric values.
    for target_name in ("Potassium", "Creatinine", "eGFR"):
        t_audit = lab_audits.get(target_name)
        if t_audit is None:
            continue
        for td in t_audit.all_draws:
            if td.performing_lab:
                continue
            same_day_hemo = [h for h in hemo_by_date.get(td.draw_date, ()) if h.performing_lab]
            if len(same_day_hemo) == 1:
                td.performing_lab = same_day_hemo[0].performing_lab

    hemolyzed_k: list[tuple[LabDraw, float, LabDraw]] = []
    clean_k: list[tuple[LabDraw, float, LabDraw]] = []
    for kd in sorted(k_audit.all_draws, key=lambda x: x.draw_date):
        k_val = _normalize_value_to_unit("Potassium", kd.value_num, kd.unit_canonical, "mmol/L")
        if k_val is None:
            continue
        matched_hemo = _matching_hemo_draws(kd, hemo_by_date)
        is_hemo = any(_is_hemolyzed_draw(h) for h in matched_hemo)
        is_clean = any(_is_hemolysis_free_draw(h) for h in matched_hemo)
        if is_hemo and not is_clean:
            k_flag_up = (kd.abnormal_flag or "").strip().upper()
            if k_val >= 5.2 or (k_flag_up in {"H", "HH", "HIGH"} and k_val >= 5.0):
                h_match = next(h for h in matched_hemo if _is_hemolyzed_draw(h))
                hemolyzed_k.append((kd, k_val, h_match))
        elif is_clean and not is_hemo:
            if 3.5 <= k_val <= 5.1:
                h_match = next(h for h in matched_hemo if _is_hemolysis_free_draw(h))
                clean_k.append((kd, k_val, h_match))

    if not hemolyzed_k or not clean_k:
        return None

    paired_deltas: list[tuple[LabDraw, float, LabDraw, float, float]] = []
    for kd_hi, v_hi, _ in hemolyzed_k:
        for kd_ok, v_ok, _ in clean_k:
            gap = abs((kd_ok.draw_date - kd_hi.draw_date).days)
            if gap <= window_days and (v_hi - v_ok) >= 0.8 - 1e-9:
                paired_deltas.append((kd_hi, v_hi, kd_ok, v_ok, round(v_hi - v_ok, 4)))

    if not paired_deltas:
        return None

    max_k_delta = max(p[4] for p in paired_deltas)
    paired_hi_draws = {id(p[0]): p for p in paired_deltas}
    paired_ok_draws = {id(p[2]): p for p in paired_deltas}
    hi_vals = [p[1] for p in paired_hi_draws.values()]
    ok_vals = [p[3] for p in paired_ok_draws.values()]
    evidence_dates = sorted({d.draw_date for d1, _, d2, _, _ in paired_deltas for d in (d1, d2)})
    labs_involved = sorted(
        {
            lab
            for d in (*(p[0] for p in paired_hi_draws.values()), *(p[2] for p in paired_ok_draws.values()))
            for lab in ((d.performing_lab or "").strip(),)
            if lab
        }
    )
    lab_note = f" across distinct labs ({', '.join(labs_involved)})" if labs_involved else ""
    rationale = (
        f"Pre-analytical hemolysis-associated pseudohyperkalemia offset detected{lab_note}: "
        f"{len(paired_hi_draws)} elevated Potassium draws ({min(hi_vals):.1f}-{max(hi_vals):.1f} mmol/L) "
        f"occurred with documented Hemolysis Index >=1+/abnormal, whereas {len(paired_ok_draws)} paired "
        f"hemolysis-free (grade 0) draws confirmed normokalemia ({min(ok_vals):.1f}-{max(ok_vals):.1f} mmol/L; "
        f"max paired delta {max_k_delta:.1f} mmol/L within <={window_days}d). Standardize routine chemistry "
        f"to promptly processed non-hemolyzed plasma rather than reacting to hemolyzed serum spikes."
    )

    k_audit.suspected_analytical_lab_offset = True
    if rationale not in k_audit.analytical_offset_flags:
        k_audit.analytical_offset_flags.append(rationale)
    hemo_audit.suspected_analytical_lab_offset = True
    if rationale not in hemo_audit.analytical_offset_flags:
        hemo_audit.analytical_offset_flags.append(rationale)

    # Also propagate hemolysis artifact notice onto same-date elevated LDH / AST (with normal ALT)
    hemo_dates = {d1.draw_date for d1, _, _, _, _ in paired_deltas}
    alt_audit = lab_audits.get("ALT")
    alt_by_date = {
        ad.draw_date: _normalize_value_to_unit("ALT", ad.value_num, ad.unit_canonical, "U/L")
        for ad in (alt_audit.all_draws if alt_audit is not None else ())
    }
    for co_name, co_thresh in (("LDH", 240.0), ("AST", 40.0)):
        co_audit = lab_audits.get(co_name)
        if co_audit is None:
            continue
        for cd in co_audit.all_draws:
            if cd.draw_date not in hemo_dates:
                continue
            cv = _normalize_value_to_unit(co_name, cd.value_num, cd.unit_canonical, "U/L")
            if cv is None or cv <= co_thresh:
                continue
            if co_name == "AST":
                same_alt = alt_by_date.get(cd.draw_date)
                if same_alt is not None and same_alt > 55.0:
                    continue
            co_note = (
                f"Concurrent specimen hemolysis on {cd.draw_date.isoformat()} can spuriously elevate "
                f"{co_name} ({cv:g} U/L) via erythrocyte intracellular enzyme release."
            )
            co_audit.suspected_analytical_lab_offset = True
            if co_note not in co_audit.analytical_offset_flags:
                co_audit.analytical_offset_flags.append(co_note)

    return AnalyticalOffsetFinding(
        pattern="HEMOLYSIS_PSEUDOHYPERKALEMIA_OFFSET",
        suspected_analytical_lab_offset=True,
        analytical_offset_suspected=True,
        suppress_myeloma_workup=False,
        labs_involved=labs_involved,
        evidence_dates=evidence_dates,
        max_albumin_delta_g_dl=0.0,
        alternating_pattern_confirmed=len(paired_deltas) >= 2,
        rationale=rationale,
    )


def _detect_additional_preanalytical_and_facility_offsets(
    lab_audits: dict[str, LabSeriesAudit],
) -> list[AnalyticalOffsetFinding]:
    """Detect EDTA pseudothrombocytopenia, leukocytosis/thrombocytosis pseudohyperkalemia, pseudohyponatremia, and cross-lab tumor-marker shifts."""
    extra: list[AnalyticalOffsetFinding] = []

    # 1. EDTA Pseudothrombocytopenia (platelet clumping note OR <=7d jump >=75,000 /uL from <100,000 to >=150,000 /uL)
    plt_audit = lab_audits.get("Platelets")
    if plt_audit is not None:
        clump_re = re.compile(
            r"\b(?:clump\w*|edta|satellit\w*|pseudothrombocytopeni\w*|citrate\s+tube)\b",
            re.IGNORECASE,
        )
        plt_pts: list[tuple[LabDraw, float, bool]] = []
        for d in sorted(plt_audit.all_draws, key=lambda x: x.draw_date):
            pv = _normalize_count_per_ul(d, "Platelets")
            if pv is None:
                continue
            has_clump_note = bool(
                clump_re.search(d.value_raw or "") or clump_re.search(d.abnormal_flag or "")
            )
            plt_pts.append((d, pv, has_clump_note))
        clump_hits = [(d, pv) for d, pv, has_c in plt_pts if has_c and pv < 150000.0]
        swing_dates: list[date] = []
        for i, (d1, v1, _) in enumerate(plt_pts):
            if v1 >= 100000.0:
                continue
            for d2, v2, _ in plt_pts[i + 1 :]:
                if (d2.draw_date - d1.draw_date).days > 7:
                    break
                if v2 >= 150000.0 and (v2 - v1) >= 75000.0:
                    swing_dates.extend([d1.draw_date, d2.draw_date])
        if clump_hits or swing_dates:
            ev_dates = sorted({*(d.draw_date for d, _ in clump_hits), *swing_dates})
            rationale = (
                "Suspected EDTA-dependent pseudothrombocytopenia (in vitro platelet clumping): "
                "confirm low automated platelet counts with peripheral blood smear review and redraw "
                "in sodium citrate or heparinized tube before holding oncology therapy."
            )
            plt_audit.suspected_analytical_lab_offset = True
            if rationale not in plt_audit.analytical_offset_flags:
                plt_audit.analytical_offset_flags.append(rationale)
            extra.append(
                AnalyticalOffsetFinding(
                    pattern="EDTA_PSEUDOTHROMBOCYTOPENIA_OFFSET",
                    suspected_analytical_lab_offset=True,
                    analytical_offset_suspected=True,
                    suppress_myeloma_workup=False,
                    labs_involved=sorted({d.performing_lab for d in plt_audit.all_draws if d.performing_lab}),
                    evidence_dates=ev_dates,
                    max_albumin_delta_g_dl=0.0,
                    rationale=rationale,
                )
            )

    # 2. Extreme Leukocytosis (WBC >= 50 K/uL) or Thrombocytosis (Platelets >= 1,000,000 /uL) Pseudohyperkalemia
    k_audit = lab_audits.get("Potassium")
    wbc_audit = lab_audits.get("WBC")
    if k_audit is not None and (wbc_audit is not None or plt_audit is not None):
        ev_dates_lk: list[date] = []
        for kd in k_audit.all_draws:
            kv = _normalize_value_to_unit("Potassium", kd.value_num, kd.unit_canonical, "mmol/L")
            if kv is None or kv < 5.3:
                continue
            extreme_wbc = any(
                abs((wd.draw_date - kd.draw_date).days) <= 1
                and (_normalize_value_to_unit("WBC", wd.value_num, wd.unit_canonical, "K/uL") or 0.0) >= 50.0
                for wd in (wbc_audit.all_draws if wbc_audit is not None else ())
            )
            extreme_plt = any(
                abs((pd.draw_date - kd.draw_date).days) <= 1
                and (_normalize_count_per_ul(pd, "Platelets") or 0.0) >= 1000000.0
                for pd in (plt_audit.all_draws if plt_audit is not None else ())
            )
            if extreme_wbc or extreme_plt:
                ev_dates_lk.append(kd.draw_date)
        if ev_dates_lk:
            rationale = (
                "Suspected extreme leukocytosis/thrombocytosis-associated pseudohyperkalemia "
                "(WBC >=50 K/uL or Platelets >=1,000 K/uL with elevated K+): pneumatic-tube agitation "
                "or serum clotting can lyse fragile cells in vitro; verify whole-blood/heparinized plasma K+ "
                "walked manually to laboratory alongside 12-lead ECG."
            )
            k_audit.suspected_analytical_lab_offset = True
            if rationale not in k_audit.analytical_offset_flags:
                k_audit.analytical_offset_flags.append(rationale)
            extra.append(
                AnalyticalOffsetFinding(
                    pattern="EXTREME_LEUKOCYTOSIS_THROMBOCYTOSIS_PSEUDOHYPERKALEMIA",
                    suspected_analytical_lab_offset=True,
                    analytical_offset_suspected=True,
                    suppress_myeloma_workup=False,
                    labs_involved=sorted({d.performing_lab for d in k_audit.all_draws if d.performing_lab}),
                    evidence_dates=sorted(set(ev_dates_lk)),
                    max_albumin_delta_g_dl=0.0,
                    rationale=rationale,
                )
            )

    # 3. Pseudohyponatremia (Na < 132 mmol/L with Total Protein >= 10 g/dL or marked hyperglycemia >= 400 mg/dL)
    na_audit = lab_audits.get("Sodium")
    tp_audit = lab_audits.get("Total_Protein") or lab_audits.get("Total Protein")
    glu_audit = lab_audits.get("Glucose")
    if na_audit is not None and (tp_audit is not None or glu_audit is not None):
        pseudo_na_dates: list[date] = []
        for nd in na_audit.all_draws:
            nv = _normalize_value_to_unit("Sodium", nd.value_num, nd.unit_canonical, "mmol/L")
            if nv is None or nv >= 132.0:
                continue
            high_tp = any(
                abs((td.draw_date - nd.draw_date).days) <= 3
                and (_normalize_protein_g_dl(td, "Total_Protein") or 0.0) >= 10.0
                for td in (tp_audit.all_draws if tp_audit is not None else ())
            )
            high_glu = any(
                abs((gd.draw_date - nd.draw_date).days) <= 1
                and (_normalize_value_to_unit("Glucose", gd.value_num, gd.unit_canonical, "mg/dL") or 0.0) >= 400.0
                for gd in (glu_audit.all_draws if glu_audit is not None else ())
            )
            if high_tp or high_glu:
                pseudo_na_dates.append(nd.draw_date)
        if pseudo_na_dates:
            rationale = (
                "Suspected pseudohyponatremia or translocational hyponatremia (Na+ <132 mmol/L paired with "
                "Total Protein >=10 g/dL or Glucose >=400 mg/dL): confirm with direct ion-selective electrode "
                "(blood-gas Na+), serum osmolality, and hyperglycemia-corrected sodium."
            )
            na_audit.suspected_analytical_lab_offset = True
            if rationale not in na_audit.analytical_offset_flags:
                na_audit.analytical_offset_flags.append(rationale)
            extra.append(
                AnalyticalOffsetFinding(
                    pattern="PSEUDOHYPONATREMIA_HYPERPROTEINEMIA_OR_HYPERGLYCEMIA",
                    suspected_analytical_lab_offset=True,
                    analytical_offset_suspected=True,
                    suppress_myeloma_workup=False,
                    labs_involved=sorted({d.performing_lab for d in na_audit.all_draws if d.performing_lab}),
                    evidence_dates=sorted(set(pseudo_na_dates)),
                    max_albumin_delta_g_dl=0.0,
                    rationale=rationale,
                )
            )

    # 4. Cross-facility tumor-marker non-interchangeability alert
    _tm_names = {"cea", "ca-125", "ca 125", "ca125", "ca 19-9", "ca19-9", "ca_19_9", "ca 15-3", "ca 27.29", "psa", "afp", "thyroglobulin"}
    for key, tm_audit in lab_audits.items():
        if tm_audit.canonical_name.strip().lower() not in _tm_names and key.strip().lower() not in _tm_names:
            continue
        ordered_tm = [
            d for d in sorted(tm_audit.all_draws, key=lambda x: x.draw_date)
            if d.value_num is not None and math.isfinite(float(d.value_num))
        ]
        tm_cross_dates: list[date] = []
        tm_labs: set[str] = set()
        for i in range(len(ordered_tm)):
            d1 = ordered_tm[i]
            l1 = (d1.performing_lab or "").strip()
            hi1 = getattr(d1, "ref_high", None)
            for d2 in ordered_tm[i + 1 :]:
                if (d2.draw_date - d1.draw_date).days > 30:
                    break
                l2 = (d2.performing_lab or "").strip()
                hi2 = getattr(d2, "ref_high", None)
                diff_lab = bool(l1 and l2 and l1.lower() != l2.lower())
                diff_ref = hi1 is not None and hi2 is not None and abs(float(hi1) - float(hi2)) > 1e-6
                if not (diff_lab or diff_ref):
                    continue
                v1, v2 = float(d1.value_num), float(d2.value_num)  # type: ignore[arg-type]
                denom = max(abs(v1), abs(v2), 1.0)
                if abs(v2 - v1) / denom >= 0.25:
                    tm_cross_dates.extend([d1.draw_date, d2.draw_date])
                    if l1:
                        tm_labs.add(l1)
                    if l2:
                        tm_labs.add(l2)
        if tm_cross_dates:
            rationale = (
                f"Cross-facility / cross-platform {tm_audit.canonical_name} assay shift detected within <=30 days: "
                "commercial tumor-marker immunoassays (e.g., Roche, Abbott, Beckman, Siemens) are not "
                "analytically interchangeable and require same-laboratory re-baselining before inferring progression."
            )
            tm_audit.suspected_analytical_lab_offset = True
            if rationale not in tm_audit.analytical_offset_flags:
                tm_audit.analytical_offset_flags.append(rationale)
            extra.append(
                AnalyticalOffsetFinding(
                    pattern=f"CROSS_FACILITY_TUMOR_MARKER_ASSAY_SHIFT:{tm_audit.canonical_name.upper()}",
                    suspected_analytical_lab_offset=True,
                    analytical_offset_suspected=True,
                    suppress_myeloma_workup=False,
                    labs_involved=sorted(tm_labs),
                    evidence_dates=sorted(set(tm_cross_dates)),
                    max_albumin_delta_g_dl=0.0,
                    rationale=rationale,
                )
            )

    return extra


def detect_analytical_lab_offsets(
    lab_audits: dict[str, LabSeriesAudit],
    *,
    bcp_bcg_config: Optional[Mapping[str, Any]] = None,
) -> list[AnalyticalOffsetFinding]:
    """Detect <=14-day cross-lab systematic oscillations (e.g., BCP vs BCG albumin, hemolysis K+ offset).

    Sets `suspected_analytical_lab_offset=True` and populates `analytical_offset_flags`
    directly on affected `LabSeriesAudit` models, suppressing spurious myeloma workups.
    """
    cfg = dict(DEFAULT_BCP_BCG_CONFIG)
    if bcp_bcg_config:
        cfg.update(bcp_bcg_config)

    findings: list[AnalyticalOffsetFinding] = []
    hemo_finding = _detect_hemolysis_pseudohyperkalemia(lab_audits)
    if hemo_finding is not None:
        findings.append(hemo_finding)
    findings.extend(_detect_additional_preanalytical_and_facility_offsets(lab_audits))

    window_days = int(cfg["window_days"])
    alb_delta_thresh = float(cfg["albumin_delta_g_dl"])
    glob_delta_thresh = float(cfg["globulin_inverse_delta_g_dl"])
    ag_low_thresh = float(cfg["ag_ratio_low_threshold"])
    require_cross_lab = bool(cfg["require_cross_lab_difference"])

    alb_audit = lab_audits.get("Albumin")
    if alb_audit is None:
        return findings

    alb_draws = [
        (d, _normalize_albumin_g_dl(d))
        for d in sorted(alb_audit.all_draws, key=lambda x: x.draw_date)
    ]
    alb_draws = [(d, v) for d, v in alb_draws if v is not None]
    if len(alb_draws) < 2:
        return findings

    # Check all pairs within <= window_days across distinct performing labs
    cross_pairs: list[tuple[LabDraw, float, LabDraw, float, float]] = []
    for i in range(len(alb_draws)):
        d1, v1 = alb_draws[i]
        lab1 = (d1.performing_lab or "").strip()
        for j in range(i + 1, len(alb_draws)):
            d2, v2 = alb_draws[j]
            gap_days = (d2.draw_date - d1.draw_date).days
            if gap_days > window_days:
                break
            lab2 = (d2.performing_lab or "").strip()
            if require_cross_lab:
                if not lab1 or not lab2 or lab1.lower() == lab2.lower():
                    continue
            delta = abs(v2 - v1)
            if delta >= alb_delta_thresh - 1e-9:
                cross_pairs.append((d1, v1, d2, v2, round(delta, 4)))

    if not cross_pairs:
        return findings

    # Check whether alternating sign oscillation occurred (e.g., high -> low -> high across labs)
    signed_steps = [v2 - v1 for _, v1, _, v2, _ in cross_pairs]
    has_pos = any(s > 0 for s in signed_steps)
    has_neg = any(s < 0 for s in signed_steps)
    alternating = has_pos and has_neg

    max_alb_delta = max(p[4] for p in cross_pairs)
    evidence_dates = sorted({d.draw_date for d1, _, d2, _, _ in cross_pairs for d in (d1, d2)})
    labs_involved = sorted(
        {
            lab
            for d1, _, d2, _, _ in cross_pairs
            for lab in ((d1.performing_lab or "").strip(), (d2.performing_lab or "").strip())
            if lab
        }
    )

    # Cross-check paired inverse Globulin swing (normalizing g/L -> g/dL cleanly)
    max_glob_inv_delta: Optional[float] = None
    glob_audit = lab_audits.get("Globulin")
    if glob_audit is not None:
        glob_by_date_lab: dict[tuple[date, str], float] = {}
        for d in glob_audit.all_draws:
            g_val = _normalize_protein_g_dl(d, "Globulin")
            if g_val is not None:
                glob_by_date_lab[(d.draw_date, (d.performing_lab or "").strip().lower())] = g_val
        for d1, v1, d2, v2, _ in cross_pairs:
            g1 = glob_by_date_lab.get((d1.draw_date, (d1.performing_lab or "").strip().lower()))
            g2 = glob_by_date_lab.get((d2.draw_date, (d2.performing_lab or "").strip().lower()))
            if g1 is not None and g2 is not None:
                alb_diff = v2 - v1
                glob_diff = g2 - g1
                if alb_diff * glob_diff < 0 and abs(glob_diff) >= glob_delta_thresh - 1e-9:
                    val = round(abs(glob_diff), 4)
                    if max_glob_inv_delta is None or val > max_glob_inv_delta:
                        max_glob_inv_delta = val

    # Cross-check low A/G ratio during evidence dates
    min_ag_ratio: Optional[float] = None
    ag_audit = lab_audits.get("AG_Ratio") or lab_audits.get("A/G Ratio")
    if ag_audit is not None:
        ag_vals = [
            float(d.value_num)
            for d in ag_audit.all_draws
            if d.value_num is not None
            and math.isfinite(float(d.value_num))
            and d.draw_date in set(evidence_dates)
        ]
        if ag_vals:
            candidate_min = min(ag_vals)
            if candidate_min < ag_low_thresh:
                min_ag_ratio = candidate_min

    glob_note = (
        f"; inverse Globulin delta {max_glob_inv_delta:.2f} g/dL"
        if max_glob_inv_delta is not None
        else ""
    )
    ag_note = f"; transient low A/G ratio {min_ag_ratio:.2f}" if min_ag_ratio is not None else ""
    osc_note = " (alternating reversal confirmed)" if alternating else ""
    rationale = (
        f"Suspected BCP-vs-BCG cross-lab analytical offset: Albumin shifted by {max_alb_delta:.2f} g/dL "
        f"within <={window_days} days across distinct labs ({', '.join(labs_involved)}){osc_note}"
        f"{glob_note}{ag_note}. Suppress spurious myeloma/SPEP workup until confirmed on same assay methodology."
    )

    # Mark affected LabSeriesAudit models cleanly (avoid duplicate flags on repeat calls)
    alb_audit.suspected_analytical_lab_offset = True
    if rationale not in alb_audit.analytical_offset_flags:
        alb_audit.analytical_offset_flags.append(rationale)
    if glob_audit is not None and max_glob_inv_delta is not None:
        glob_audit.suspected_analytical_lab_offset = True
        if rationale not in glob_audit.analytical_offset_flags:
            glob_audit.analytical_offset_flags.append(rationale)
    if ag_audit is not None and min_ag_ratio is not None:
        ag_audit.suspected_analytical_lab_offset = True
        if rationale not in ag_audit.analytical_offset_flags:
            ag_audit.analytical_offset_flags.append(rationale)

    findings.append(
        AnalyticalOffsetFinding(
            pattern="BCP_VS_BCG_ALBUMIN_OFFSET",
            suspected_analytical_lab_offset=True,
            analytical_offset_suspected=True,
            suppress_myeloma_workup=bool(cfg.get("suppress_false_myeloma_workup_flag", True)),
            labs_involved=labs_involved,
            evidence_dates=evidence_dates,
            max_albumin_delta_g_dl=max_alb_delta,
            max_globulin_inverse_delta_g_dl=max_glob_inv_delta,
            min_ag_ratio=min_ag_ratio,
            alternating_pattern_confirmed=alternating,
            rationale=rationale,
        )
    )
    return findings


def _normalize_count_per_ul(draw: LabDraw, lab_name: str) -> Optional[float]:
    """Convert cell count (`Platelets` or `ANC`) cleanly to `/uL` regardless of `K/uL` vs `/uL`."""
    if draw.value_num is None or not math.isfinite(float(draw.value_num)):
        return None
    u_low = _norm_unit_token(draw.unit_canonical)
    if u_low in _THOUSAND_COUNT_UNITS:
        return float(draw.value_num) * 1000.0
    if u_low in {"/ul", "cells/ul", "/mm3", "1/ul", "10^6/l", ""}:
        return float(draw.value_num)
    converted, out_unit = normalize_unit_and_value(lab_name, float(draw.value_num), draw.unit_canonical, "/uL")
    if converted is None or not math.isfinite(float(converted)) or not _units_equivalent(out_unit, "/uL"):
        return None
    return float(converted)


def _keyword_is_negated(text: str, match_start: int) -> bool:
    """Return True if a matched radiology keyword is negated within the same local clause.

    Resets negation scope on contrastive or new-finding pivots (e.g. ``but``, ``however``,
    ``, new``, ``, acute``, ``shows``) and on unrelated non-finding comma-separated prefixes
    such as ``"No prior scans available, ..."`` or ``"No contrast administered, ..."``.
    """
    clause_start = max(
        text.rfind(".", 0, match_start),
        text.rfind(";", 0, match_start),
        text.rfind("\n", 0, match_start),
    )
    prefix = text[clause_start + 1 : match_start]
    # Limit negation scope to local phrase (~80 chars)
    local_prefix = prefix[-80:]

    # Reset negation scope after the last contrastive/new-finding pivot inside local_prefix,
    # unless a finding verb ("shows"/"demonstrates"/"reveals") is itself negated in the same clause.
    last_pivot = None
    for pm in _NEGATION_RESET_PIVOT_RE.finditer(local_prefix):
        piv_txt = pm.group(0).strip().lower()
        if re.fullmatch(r"(?:shows?|showing|demonstrat(?:es?|ing)|reveals?|revealing)", piv_txt):
            before_verb = local_prefix[: pm.start()]
            if re.search(
                r"\b(?:no|none|not|never|without|neither|does\s+not|did\s+not|do\s+not|fails?\s+to)\b",
                before_verb,
                re.IGNORECASE,
            ):
                continue
        last_pivot = pm
    if last_pivot is not None:
        local_prefix = local_prefix[last_pivot.end() :]

    # If local_prefix ends at a comma and the matched emergent keyword itself starts with a
    # new-finding pivot word (e.g. "No midline shift, acute hemorrhage."), reset negation scope.
    if local_prefix.rstrip().endswith(",") and re.match(
        r"^(?:new|acute|worsening|progressive|developing|increasing|interval|findings?\s+of|concerning\s+for)\b",
        text[match_start:],
        re.IGNORECASE,
    ):
        return False

    # If a comma separates an unrelated non-finding negation (e.g., "No prior scans, ..."),
    # only evaluate negation after that comma.
    if "," in local_prefix:
        comma_parts = local_prefix.split(",")
        kept_parts: list[str] = []
        for idx, part in enumerate(comma_parts):
            if idx < len(comma_parts) - 1 and _UNRELATED_NEGATION_QUALIFIER_RE.search(part):
                kept_parts = []
            else:
                kept_parts.append(part)
        local_prefix = ",".join(kept_parts)

    if _NEGATION_PREFIX_RE.search(local_prefix):
        return True

    # Clause-local post-negation (e.g., "Midline shift: None.", "Herniation: No.", "Spinal cord compression ruled out.")
    post_seg = re.split(r"[.;,\n]", text[match_start : min(len(text), match_start + 80)])[0]
    return bool(
        re.search(
            r"(?:[:=\-]\s*(?:none|no|absent|negative|nil)(?:\s+(?:seen|identified|present|evident|noted|acute))?\s*$|"
            r"\b(?:is|are|was|were)?\s*(?:not\s+(?:seen|identified|present|evident|demonstrated|noted)|absent|ruled\s+out|excluded|negative|none)\s*$)",
            post_seg.strip(),
            re.IGNORECASE,
        )
    )


def _is_non_emergent_radiology_context(text: str, kw: str, match_start: int, match_end: int) -> bool:
    """Exclude benign spinal disc / abdominal hernia phrases and chronic/mild unchanged mass effect."""
    kw_low = kw.strip().lower()
    pre = text[max(0, match_start - 40) : match_start]
    post = text[match_end : min(len(text), match_end + 35)]
    if kw_low == "herniation":
        if re.search(
            r"\b(?:disc|disk|intervertebral|hiatal|paraesophageal|inguinal|umbilical|"
            r"ventral|incisional|diaphragmatic|femoral|schmorl'?s?|foraminal|paracentral|"
            r"broad[- ]based|focal\s+disc|nucleus\s+pulposus)\s+$",
            pre,
            re.IGNORECASE,
        ):
            return True
        if re.match(
            r"^\s+of\s+(?:the\s+)?(?:nucleus\s+pulposus|intervertebral\s+disc|disc|disk|stomach|bowel|fat)\b",
            post,
            re.IGNORECASE,
        ):
            return True
    if kw_low == "mass effect":
        if re.search(
            r"\b(?:mild|minimal|slight|trace|stable|unchanged|decreased|decreasing|"
            r"improved|improving|resolved|resolving|less)\s+(?:local\s+)?$",
            pre,
            re.IGNORECASE,
        ):
            return True
        if re.match(
            r"^\s+(?:is\s+|remains\s+)?(?:unchanged|stable|decreased|improved|minimal|mild)\b",
            post,
            re.IGNORECASE,
        ):
            return True
    return False


def _infer_alert_temporal_status(
    alert_date: Optional[date],
    all_draws: Sequence[LabDraw],
    is_normal_fn: Any,
) -> Literal["ACTIVE", "HISTORICAL_RESOLVED"]:
    if alert_date is None or not all_draws:
        return "ACTIVE"
    latest_d = max(all_draws, key=lambda d: d.draw_date)
    if (latest_d.draw_date - alert_date).days >= 14 and bool(is_normal_fn(latest_d)):
        return "HISTORICAL_RESOLVED"
    return "ACTIVE"


def run_acute_red_flag_triage(
    lab_audits: Mapping[str, LabSeriesAudit],
    *,
    clinical_findings: Sequence[ClinicalFindingRecord] = (),
    radiology_texts: Sequence[tuple[str, Optional[date], str]] = (),
    red_flag_config: Optional[Mapping[str, Any]] = None,
) -> list[UrgentClinicalTriageAlert]:
    """Run deterministic Stage 2A Acute Clinical Red-Flag Triage Interrupt.

    Emits `URGENT_CLINICAL_TRIAGE_ALERT` records for:
      - ALT/AST >= 5x ULN
      - Hy's Law (ALT or AST >= 3x ULN + Total Bilirubin >= 2x ULN within <=7 days)
      - K+ >= 6.0 or <= 2.8 mmol/L; Na <= 120 or >= 160 mmol/L; Ca >= 13.0 mg/dL
      - Hgb <= 7.0 g/dL; Platelets <= 50,000 /uL (<=50 K/uL); ANC <= 500 /uL (<=0.5 K/uL)
      - Unnegated emergent radiology keywords (`midline shift`, `herniation`, `acute hemorrhage`, etc.)
    """
    cfg = dict(DEFAULT_RED_FLAG_CONFIG)
    if red_flag_config:
        cfg.update(red_flag_config)

    alerts: list[UrgentClinicalTriageAlert] = []
    alt_uln = float(cfg["alt_uln_u_l"])
    ast_uln = float(cfg["ast_uln_u_l"])
    severe_mult = float(cfg["severe_transaminitis_uln_multiplier"])
    hys_alt_mult = float(cfg["hys_law_alt_uln_multiplier"])
    tbil_uln = float(cfg["hys_law_tbil_uln_mg_dl"])
    tbil_mult = float(cfg["hys_law_tbil_uln_multiplier"])
    alp_uln = float(cfg["hys_law_alp_uln_u_l"])
    alp_max_mult = float(cfg["hys_law_alp_uln_max_multiplier"])
    hys_window = int(cfg["hys_law_window_days"])

    # 1. Severe transaminitis (ALT/AST >= 5x ULN)
    for enzyme, uln in (("ALT", alt_uln), ("AST", ast_uln)):
        audit = lab_audits.get(enzyme)
        if audit is None or uln <= 0.0:
            continue
        thresh = severe_mult * uln
        for d in audit.all_draws:
            val_u_l = _normalize_value_to_unit(enzyme, d.value_num, d.unit_canonical, "U/L")
            if val_u_l is not None and val_u_l >= thresh:
                t_status = _infer_alert_temporal_status(
                    d.draw_date,
                    audit.all_draws,
                    lambda ld, _e=enzyme, _t=thresh: (
                        (_normalize_value_to_unit(_e, ld.value_num, ld.unit_canonical, "U/L") or _t) < _t
                    ),
                )
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="SEVERE_TRANSAMINITIS",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword=enzyme,
                        observed_value=f"{val_u_l:g} {d.unit_canonical or 'U/L'} ({val_u_l / uln:.1f}x ULN)",
                        threshold_rule=f"{enzyme} >= {severe_mult:g}x ULN ({thresh:g} U/L)",
                        recommended_escalation=(
                            "Immediate treating-oncologist review for Grade >=3 transaminitis "
                            "and hepatotoxic medication evaluation."
                        ),
                        source_id=d.raw_series_id,
                    )
                )

    # 2. Hy's Law (ALT or AST >= 3x ULN + Total Bilirubin >= 2x ULN within <=7 days + ALP < 2x ULN or R >= 5)
    tbil_audit = lab_audits.get("Total_Bilirubin") or lab_audits.get("Total Bilirubin")
    if tbil_audit is not None:
        tbil_draws: list[tuple[LabDraw, float]] = []
        for d in tbil_audit.all_draws:
            tbil_mg_dl = _normalize_value_to_unit("Total_Bilirubin", d.value_num, d.unit_canonical, "mg/dL")
            if tbil_mg_dl is not None and tbil_mg_dl >= tbil_mult * tbil_uln:
                tbil_draws.append((d, tbil_mg_dl))
        alp_audit = lab_audits.get("ALP")
        hys_seen_dates: set[date] = set()
        for tbil_d, tbil_mg_dl in tbil_draws:
            for enzyme, uln in (("ALT", alt_uln), ("AST", ast_uln)):
                enz_audit = lab_audits.get(enzyme)
                if enz_audit is None or uln <= 0.0:
                    continue
                matching_enz: list[tuple[LabDraw, float]] = []
                for ed in enz_audit.all_draws:
                    enz_u_l = _normalize_value_to_unit(enzyme, ed.value_num, ed.unit_canonical, "U/L")
                    if (
                        enz_u_l is not None
                        and enz_u_l >= hys_alt_mult * uln
                        and abs((ed.draw_date - tbil_d.draw_date).days) <= hys_window
                    ):
                        matching_enz.append((ed, enz_u_l))
                if matching_enz and tbil_d.draw_date not in hys_seen_dates:
                    peak_enz, peak_enz_val = max(matching_enz, key=lambda x: x[1])
                    alp_note = ""
                    cholestatic_excluded_from_hys = False
                    if alp_audit is not None and alp_uln > 0.0:
                        near_alp = [
                            (ad, _normalize_value_to_unit("ALP", ad.value_num, ad.unit_canonical, "U/L"))
                            for ad in alp_audit.all_draws
                            if ad.value_num is not None
                            and abs((ad.draw_date - tbil_d.draw_date).days) <= hys_window
                        ]
                        near_alp = [(ad, av) for ad, av in near_alp if av is not None]
                        if near_alp:
                            near_alp.sort(key=lambda pair: abs((pair[0].draw_date - tbil_d.draw_date).days))
                            alp_v = float(near_alp[0][1])
                            r_ratio = (peak_enz_val / uln) / (alp_v / alp_uln) if alp_v > 0.0 else 99.0
                            if alp_v < alp_max_mult * alp_uln:
                                alp_note = f", ALP {alp_v:g} (<{alp_max_mult:g}x ULN hepatocellular)"
                            elif r_ratio >= 5.0:
                                alp_note = f", ALP {alp_v:g} (R={r_ratio:.1f} >= 5 hepatocellular pattern)"
                            else:
                                cholestatic_excluded_from_hys = True
                                alp_note = f", ALP {alp_v:g} (>={alp_max_mult:g}x ULN, R={r_ratio:.1f} < 5 cholestatic/mixed)"
                    hys_seen_dates.add(tbil_d.draw_date)
                    t_status = _infer_alert_temporal_status(
                        tbil_d.draw_date,
                        tbil_audit.all_draws,
                        lambda ld: (
                            (_normalize_value_to_unit("Total_Bilirubin", ld.value_num, ld.unit_canonical, "mg/dL") or 99.0)
                            < tbil_mult * tbil_uln
                        ),
                    )
                    if cholestatic_excluded_from_hys:
                        alerts.append(
                            UrgentClinicalTriageAlert(
                                category="CHOLESTATIC_HEPATOBILIARY_HYPERBILIRUBINEMIA",
                                severity="URGENT",
                                temporal_status=t_status,
                                event_date=tbil_d.draw_date,
                                metric_or_keyword=f"Cholestatic/Mixed Hyperbilirubinemia ({enzyme} + Total_Bilirubin + ALP)",
                                observed_value=(
                                    f"{enzyme} {peak_enz_val:g} U/L + "
                                    f"TBIL {tbil_mg_dl:g} mg/dL{alp_note}"
                                ),
                                threshold_rule=(
                                    f"{enzyme} >= {hys_alt_mult:g}x ULN AND TBIL >= {tbil_mult:g}x ULN "
                                    f"WITH ALP >= {alp_max_mult:g}x ULN and R < 5 (cholestatic exclusion of classical Hy's Law)"
                                ),
                                recommended_escalation=(
                                    "Urgent hepatobiliary evaluation and biliary imaging to assess cholestatic/obstructive "
                                    "vs. mixed liver injury."
                                ),
                                source_id=f"{peak_enz.raw_series_id}+{tbil_d.raw_series_id}",
                            )
                        )
                    else:
                        alerts.append(
                            UrgentClinicalTriageAlert(
                                category="HY_LAW_DILI",
                                severity="EMERGENT",
                                temporal_status=t_status,
                                event_date=tbil_d.draw_date,
                                metric_or_keyword=f"Hy's Law ({enzyme} + Total_Bilirubin)",
                                observed_value=(
                                    f"{enzyme} {peak_enz_val:g} U/L + "
                                    f"TBIL {tbil_mg_dl:g} mg/dL{alp_note}"
                                ),
                                threshold_rule=(
                                    f"{enzyme} >= {hys_alt_mult:g}x ULN ({hys_alt_mult * uln:g} U/L) AND "
                                    f"Total Bilirubin >= {tbil_mult:g}x ULN ({tbil_mult * tbil_uln:g} mg/dL) "
                                    f"without cholestatic ALP >= {alp_max_mult:g}x ULN (or R >= 5)"
                                ),
                                recommended_escalation=(
                                    "Urgent physician evaluation for potential Hy's Law drug-induced liver injury (DILI)."
                                ),
                                source_id=f"{peak_enz.raw_series_id}+{tbil_d.raw_series_id}",
                            )
                        )

    # 3. Critical electrolytes & metabolic/renal crises: K+, Na+, Albumin-corrected Ca, Mg, Glucose, AKI/TLS
    custom_k_lo = bool(red_flag_config and "potassium_critical_low_mmol_l" in red_flag_config)
    k_audit = lab_audits.get("Potassium")
    if k_audit is not None:
        k_hi = float(cfg["potassium_critical_high_mmol_l"])
        k_lo = float(cfg["potassium_critical_low_mmol_l"])
        k_g3_lo = k_lo if custom_k_lo else max(k_lo, float(cfg.get("potassium_urgent_grade3_low_mmol_l", 2.8)))
        hemo_audit = _find_hemolysis_audit(lab_audits)
        hemo_by_date: dict[date, list[LabDraw]] = {}
        if hemo_audit is not None:
            for hd in hemo_audit.all_draws:
                hemo_by_date.setdefault(hd.draw_date, []).append(hd)

        def _is_resolved_hemolyzed_k(draw: LabDraw) -> bool:
            """Return True ONLY when draw has concurrent documented hemolysis AND a subsequent <=7d hemolysis-free normal K+."""
            if not hemo_by_date:
                return False
            same_day_hemo = _matching_hemo_draws(draw, hemo_by_date)
            if not any(_is_hemolyzed_draw(h) for h in same_day_hemo):
                return False
            for other in k_audit.all_draws:
                delta_days = (other.draw_date - draw.draw_date).days
                if 0 <= delta_days <= 7 and other is not draw:
                    ov = _normalize_value_to_unit("Potassium", other.value_num, other.unit_canonical, "mmol/L")
                    if ov is not None and 3.5 <= ov <= 5.1:
                        other_hemo = _matching_hemo_draws(other, hemo_by_date)
                        if any(_is_hemolysis_free_draw(h) for h in other_hemo):
                            return True
            return False

        for d in k_audit.all_draws:
            k_val = _normalize_value_to_unit("Potassium", d.value_num, d.unit_canonical, "mmol/L")
            if k_val is None:
                continue
            t_status = _infer_alert_temporal_status(
                d.draw_date,
                k_audit.all_draws,
                lambda ld: 3.0 <= (_normalize_value_to_unit("Potassium", ld.value_num, ld.unit_canonical, "mmol/L") or 4.0) < k_hi,
            )
            if k_val >= k_hi:
                if _is_resolved_hemolyzed_k(d):
                    continue
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Potassium",
                        observed_value=f"{k_val:g} {d.unit_canonical or 'mmol/L'}",
                        threshold_rule=f"K+ >= {k_hi:g} mmol/L (critical hyperkalemia)",
                        recommended_escalation="Immediate emergent ECG and clinical evaluation for hyperkalemia.",
                        source_id=d.raw_series_id,
                    )
                )
            elif k_val <= k_lo:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Potassium",
                        observed_value=f"{k_val:g} {d.unit_canonical or 'mmol/L'}",
                        threshold_rule=f"K+ <= {k_lo:g} mmol/L (severe hypokalemia)",
                        recommended_escalation="Urgent clinical evaluation for severe hypokalemia and arrhythmia risk.",
                        source_id=d.raw_series_id,
                    )
                )
            elif k_val <= k_g3_lo:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="URGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Potassium",
                        observed_value=f"{k_val:g} {d.unit_canonical or 'mmol/L'}",
                        threshold_rule=f"K+ <= {k_g3_lo:g} mmol/L (CTCAE Grade 3 hypokalemia)",
                        recommended_escalation="Urgent potassium/magnesium repletion review and ECG monitoring.",
                        source_id=d.raw_series_id,
                    )
                )

    na_audit = lab_audits.get("Sodium")
    if na_audit is not None:
        na_lo = float(cfg["sodium_critical_low_mmol_l"])
        na_hi = float(cfg["sodium_critical_high_mmol_l"])
        for d in na_audit.all_draws:
            na_val = _normalize_value_to_unit("Sodium", d.value_num, d.unit_canonical, "mmol/L")
            if na_val is None:
                continue
            if na_val <= na_lo or na_val >= na_hi:
                t_status = _infer_alert_temporal_status(
                    d.draw_date,
                    na_audit.all_draws,
                    lambda ld: na_lo < (_normalize_value_to_unit("Sodium", ld.value_num, ld.unit_canonical, "mmol/L") or 140.0) < na_hi,
                )
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Sodium",
                        observed_value=f"{na_val:g} {d.unit_canonical or 'mmol/L'}",
                        threshold_rule=f"Na+ <= {na_lo:g} or >= {na_hi:g} mmol/L",
                        recommended_escalation="Immediate physician evaluation for critical dysnatremia.",
                        source_id=d.raw_series_id,
                    )
                )

    ca_audit = lab_audits.get("Calcium")
    alb_for_triage = lab_audits.get("Albumin")
    if ca_audit is not None:
        ca_hi = float(cfg["calcium_critical_high_mg_dl"])
        ca_lo = float(cfg.get("calcium_critical_low_mg_dl", 7.0))
        alb_draws_triage = alb_for_triage.all_draws if alb_for_triage is not None else ()
        for d in ca_audit.all_draws:
            ca_mg_dl = _normalize_value_to_unit("Calcium", d.value_num, d.unit_canonical, "mg/dL")
            if ca_mg_dl is None:
                continue
            paired_alb_v = _find_paired_albumin_g_dl(d.draw_date, d.performing_lab, alb_draws_triage, window_days=3)
            eff_ca = round(ca_mg_dl + 0.8 * (4.0 - paired_alb_v), 4) if (paired_alb_v is not None and 0.0 < paired_alb_v < 4.0) else ca_mg_dl
            ca_obs_lbl = (
                f"{eff_ca:g} mg/dL albumin-corrected (measured {ca_mg_dl:g} mg/dL, Alb {paired_alb_v:g} g/dL)"
                if (paired_alb_v is not None and 0.0 < paired_alb_v < 4.0)
                else f"{ca_mg_dl:g} mg/dL"
            )
            t_status = _infer_alert_temporal_status(
                d.draw_date,
                ca_audit.all_draws,
                lambda ld: ca_lo < (_normalize_value_to_unit("Calcium", ld.value_num, ld.unit_canonical, "mg/dL") or 9.0) < ca_hi,
            )
            if eff_ca >= ca_hi:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Calcium",
                        observed_value=ca_obs_lbl,
                        threshold_rule=f"Ca (albumin-corrected) >= {ca_hi:g} mg/dL (critical hypercalcemia)",
                        recommended_escalation="Immediate clinical evaluation for severe hypercalcemia.",
                        source_id=d.raw_series_id,
                    )
                )
            elif eff_ca <= ca_lo:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Calcium",
                        observed_value=ca_obs_lbl,
                        threshold_rule=f"Ca (albumin-corrected) <= {ca_lo:g} mg/dL (severe hypocalcemia)",
                        recommended_escalation="Immediate ionized calcium check, ECG QTc evaluation, and hypocalcemia management.",
                        source_id=d.raw_series_id,
                    )
                )

    mg_audit = lab_audits.get("Magnesium")
    if mg_audit is not None:
        mg_lo = float(cfg.get("magnesium_critical_low_mg_dl", 0.9))
        for d in mg_audit.all_draws:
            mg_val = _normalize_value_to_unit("Magnesium", d.value_num, d.unit_canonical, "mg/dL")
            if mg_val is not None and mg_val <= mg_lo:
                t_status = _infer_alert_temporal_status(
                    d.draw_date,
                    mg_audit.all_draws,
                    lambda ld: (_normalize_value_to_unit("Magnesium", ld.value_num, ld.unit_canonical, "mg/dL") or 2.0) > mg_lo,
                )
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT" if mg_val < 0.7 else "URGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Magnesium",
                        observed_value=f"{mg_val:g} mg/dL",
                        threshold_rule=f"Mg <= {mg_lo:g} mg/dL (severe hypomagnesemia / torsades risk)",
                        recommended_escalation="Urgent magnesium/potassium repletion review and ECG evaluation.",
                        source_id=d.raw_series_id,
                    )
                )

    glu_audit = lab_audits.get("Glucose")
    if glu_audit is not None:
        glu_lo = float(cfg.get("glucose_critical_low_mg_dl", 45.0))
        glu_hi = float(cfg.get("glucose_critical_high_mg_dl", 450.0))
        for d in glu_audit.all_draws:
            glu_val = _normalize_value_to_unit("Glucose", d.value_num, d.unit_canonical, "mg/dL")
            if glu_val is None:
                continue
            if glu_val <= glu_lo or glu_val >= glu_hi:
                t_status = _infer_alert_temporal_status(
                    d.draw_date,
                    glu_audit.all_draws,
                    lambda ld: glu_lo < (_normalize_value_to_unit("Glucose", ld.value_num, ld.unit_canonical, "mg/dL") or 100.0) < glu_hi,
                )
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_METABOLIC_OR_RENAL",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Glucose",
                        observed_value=f"{glu_val:g} mg/dL",
                        threshold_rule=(
                            f"Glucose <= {glu_lo:g} mg/dL (severe hypoglycemia)"
                            if glu_val <= glu_lo
                            else f"Glucose >= {glu_hi:g} mg/dL (hyperglycemic crisis / DKA-HHS screen)"
                        ),
                        recommended_escalation="Immediate clinical evaluation for severe dysglycemia.",
                        source_id=d.raw_series_id,
                    )
                )

    cr_audit = lab_audits.get("Creatinine")
    if cr_audit is not None:
        cr_hi = float(cfg.get("creatinine_critical_high_mg_dl", 4.0))
        for d in cr_audit.all_draws:
            cr_val = _normalize_value_to_unit("Creatinine", d.value_num, d.unit_canonical, "mg/dL")
            if cr_val is not None and cr_val >= cr_hi:
                t_status = _infer_alert_temporal_status(
                    d.draw_date,
                    cr_audit.all_draws,
                    lambda ld: (_normalize_value_to_unit("Creatinine", ld.value_num, ld.unit_canonical, "mg/dL") or 1.0) < cr_hi,
                )
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_METABOLIC_OR_RENAL",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Creatinine",
                        observed_value=f"{cr_val:g} mg/dL",
                        threshold_rule=f"Serum Creatinine >= {cr_hi:g} mg/dL (severe acute/chronic kidney injury)",
                        recommended_escalation="Urgent nephrology / oncology review for severe renal dysfunction and renally cleared drug holds.",
                        source_id=d.raw_series_id,
                    )
                )

    ua_audit = lab_audits.get("Uric_Acid") or lab_audits.get("Uric Acid")
    po4_audit = lab_audits.get("Phosphate") or lab_audits.get("Phosphorus")
    if ua_audit is not None and (po4_audit is not None or k_audit is not None):
        for ud in ua_audit.all_draws:
            ua_val = _normalize_value_to_unit("Uric_Acid", ud.value_num, ud.unit_canonical, "mg/dL")
            if ua_val is None or ua_val < 8.0:
                continue
            paired_po4 = any(
                abs((pd.draw_date - ud.draw_date).days) <= 3
                and (_normalize_value_to_unit("Phosphate", pd.value_num, pd.unit_canonical, "mg/dL") or 0.0) >= 4.5
                for pd in (po4_audit.all_draws if po4_audit is not None else ())
            )
            paired_k_tls = any(
                abs((kd.draw_date - ud.draw_date).days) <= 3
                and (_normalize_value_to_unit("Potassium", kd.value_num, kd.unit_canonical, "mmol/L") or 0.0) >= 5.8
                for kd in (k_audit.all_draws if k_audit is not None else ())
            )
            if paired_po4 or paired_k_tls:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_METABOLIC_OR_RENAL",
                        severity="EMERGENT",
                        event_date=ud.draw_date,
                        metric_or_keyword="Tumor Lysis Syndrome (Cairo-Bishop screen)",
                        observed_value=f"Uric Acid {ua_val:g} mg/dL with concurrent hyperphosphatemia/hyperkalemia",
                        threshold_rule="Uric Acid >= 8.0 mg/dL + Phosphate >= 4.5 mg/dL or K+ >= 5.8 mmol/L within <=3d",
                        recommended_escalation="Immediate oncology evaluation for laboratory/clinical Tumor Lysis Syndrome.",
                        source_id=ud.raw_series_id,
                    )
                )

    # 4. Critical hematology: Hgb <= 7.0, Platelets <= 20K (EMERGENT) / <= 50K (URGENT Grade 3), ANC <= 500 /uL
    hgb_audit = lab_audits.get("Hemoglobin")
    if hgb_audit is not None:
        hgb_lo = float(cfg["hemoglobin_critical_low_g_dl"])
        for d in hgb_audit.all_draws:
            val_g_dl = _normalize_value_to_unit("Hemoglobin", d.value_num, d.unit_canonical, "g/dL")
            if val_g_dl is not None and val_g_dl <= hgb_lo:
                t_status = _infer_alert_temporal_status(
                    d.draw_date,
                    hgb_audit.all_draws,
                    lambda ld: (_normalize_value_to_unit("Hemoglobin", ld.value_num, ld.unit_canonical, "g/dL") or 12.0) > hgb_lo,
                )
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_HEMATOLOGY",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Hemoglobin",
                        observed_value=f"{val_g_dl:g} g/dL",
                        threshold_rule=f"Hgb <= {hgb_lo:g} g/dL (severe anemia)",
                        recommended_escalation="Urgent clinical evaluation for severe anemia / transfusion assessment.",
                        source_id=d.raw_series_id,
                    )
                )

    custom_plt_lo = bool(red_flag_config and "platelets_critical_low_per_ul" in red_flag_config)
    plt_audit = lab_audits.get("Platelets")
    if plt_audit is not None:
        plt_lo = float(cfg["platelets_critical_low_per_ul"])
        plt_g3_lo = plt_lo if custom_plt_lo else max(plt_lo, float(cfg.get("platelets_urgent_grade3_low_per_ul", 50000.0)))
        for d in plt_audit.all_draws:
            val_ul = _normalize_count_per_ul(d, "Platelets")
            if val_ul is not None and val_ul <= plt_g3_lo:
                t_status = _infer_alert_temporal_status(
                    d.draw_date,
                    plt_audit.all_draws,
                    lambda ld: (_normalize_count_per_ul(ld, "Platelets") or 150000.0) > plt_g3_lo,
                )
                eff_thresh = plt_lo if val_ul <= plt_lo else plt_g3_lo
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_HEMATOLOGY",
                        severity="EMERGENT" if val_ul <= min(plt_lo, 20000.0) else "URGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="Platelets",
                        observed_value=f"{val_ul:g} /uL ({val_ul / 1000.0:g} K/uL)",
                        threshold_rule=f"Platelets <= {eff_thresh / 1000.0:g} K/uL ({eff_thresh:g} /uL)",
                        recommended_escalation="Urgent physician review for significant thrombocytopenia and bleeding precautions.",
                        source_id=d.raw_series_id,
                    )
                )

    anc_audit = lab_audits.get("ANC") or lab_audits.get("Absolute Neutrophils")
    if anc_audit is not None:
        anc_lo = float(cfg["anc_critical_low_per_ul"])
        for d in anc_audit.all_draws:
            val_ul = _normalize_count_per_ul(d, "ANC")
            if val_ul is not None and val_ul <= anc_lo:
                t_status = _infer_alert_temporal_status(
                    d.draw_date,
                    anc_audit.all_draws,
                    lambda ld: (_normalize_count_per_ul(ld, "ANC") or 2000.0) > anc_lo,
                )
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_HEMATOLOGY",
                        severity="EMERGENT",
                        temporal_status=t_status,
                        event_date=d.draw_date,
                        metric_or_keyword="ANC",
                        observed_value=f"{val_ul:g} /uL ({val_ul / 1000.0:g} K/uL)",
                        threshold_rule=f"ANC <= {anc_lo / 1000.0:g} K/uL ({anc_lo:g} /uL, severe neutropenia)",
                        recommended_escalation="Immediate oncology evaluation for severe neutropenia / febrile neutropenia precautions.",
                        source_id=d.raw_series_id,
                    )
                )

    # 5. Emergent radiology keywords (negation-aware + benign disc/hernia & chronic mass-effect exclusions)
    rad_items: list[tuple[str, Optional[date], str]] = list(radiology_texts)
    for finding in clinical_findings:
        if finding.category in {"IMAGING", "DONOR_UPDATE"}:
            rad_items.append((finding.finding_id, finding.event_date, finding.summary))

    keywords = sorted(
        {str(k).strip().lower() for k in cfg.get("radiology_emergent_keywords", []) if str(k).strip()},
        key=lambda kw: (-len(kw), kw),
    )
    for src_id, ev_date, text in rad_items:
        matched_kws: set[str] = set()
        claimed_spans: list[tuple[int, int]] = []
        for kw in keywords:
            pat = re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)
            for m in pat.finditer(text):
                if _keyword_is_negated(text, m.start()):
                    continue
                if _is_non_emergent_radiology_context(text, kw, m.start(), m.end()):
                    continue
                if any(m.start() < ce and m.end() > cs for cs, ce in claimed_spans):
                    continue
                claimed_spans.append((m.start(), m.end()))
                if kw not in matched_kws:
                    matched_kws.add(kw)
                    alerts.append(
                        UrgentClinicalTriageAlert(
                            category="EMERGENT_RADIOLOGY",
                            severity="EMERGENT",
                            event_date=ev_date,
                            metric_or_keyword=kw,
                            observed_value=text.strip()[:200],
                            threshold_rule=f"Emergent radiology keyword matched: '{kw}'",
                            recommended_escalation=(
                                "Immediate neuro-oncology / neurosurgical / emergency physician review."
                            ),
                            source_id=src_id,
                        )
                    )

    return alerts


def index_immunomonitoring_assays(
    raw_assays: Sequence[Mapping[str, Any]],
) -> list[ImmunomonitoringAssayRecord]:
    """Index immunomonitoring CD4+/CD8+ Stimulation Indices into immutable typed records."""
    indexed: list[ImmunomonitoringAssayRecord] = []
    for idx, rec in enumerate(raw_assays, start=1):
        assay_date_raw = rec.get("assay_date") or rec.get("date")
        assay_date_val = parse_lab_date(assay_date_raw)
        subset_raw = str(rec.get("t_cell_subset") or rec.get("subset") or "OTHER").upper()
        if "CD4" in subset_raw:
            subset: Literal["CD4+", "CD8+", "OTHER"] = "CD4+"
        elif "CD8" in subset_raw:
            subset = "CD8+"
        else:
            subset = "OTHER"

        src_ref = rec.get("source_ref")
        if isinstance(src_ref, SentenceRef):
            sentence_ref = src_ref
        elif isinstance(src_ref, Mapping):
            sentence_ref = SentenceRef.model_validate(src_ref)
        else:
            raw_sid = rec.get("sentence_id")
            sid_int = idx if (raw_sid is None or isinstance(raw_sid, bool)) else int(raw_sid)
            sentence_ref = SentenceRef(
                doc_id=str(rec.get("doc_id") or f"immunomonitoring_{idx}"),
                sentence_ids=[sid_int],
                provenance="CLINICAL_RECORD",
                hydrated_verbatim=str(rec.get("verbatim") or f"{rec.get('target_peptide')} {subset} SI={rec.get('stimulation_index')}."),
            )

        si_val = _coerce_optional_float(rec.get("stimulation_index"))
        if si_val is None or si_val < 0.0:
            raise ValueError(
                f"Invalid non-negative stimulation_index in immunomonitoring record {idx}: {rec.get('stimulation_index')!r}"
            )
        nc_val = _coerce_optional_float(rec.get("normal_cutoff")) if rec.get("normal_cutoff") is not None else None
        if nc_val is not None and nc_val < 0.0:
            raise ValueError(
                f"Invalid non-negative normal_cutoff in immunomonitoring record {idx}: {rec.get('normal_cutoff')!r}"
            )
        indexed.append(
            ImmunomonitoringAssayRecord(
                assay_date=assay_date_val,
                assay_name=str(rec.get("assay_name") or "ELISPOT"),
                target_peptide=str(rec.get("target_peptide") or rec.get("peptide") or ""),
                t_cell_subset=subset,
                stimulation_index=si_val,
                normal_cutoff=nc_val,
                source_ref=sentence_ref,
            )
        )
    return indexed


def run_lab_forensics(
    normalized_labs: NormalizedLabBundle | Mapping[str, NormalizedLabSeries],
    *,
    medications: Sequence[MedicationTimelineEntry] = (),
    clinical_findings: Sequence[ClinicalFindingRecord] = (),
    radiology_texts: Sequence[tuple[str, Optional[date], str]] = (),
    raw_immunomonitoring: Sequence[Mapping[str, Any]] = (),
    custom_sub_windows: Optional[Mapping[str, tuple[date, date]]] = None,
    patient_safety_profile: Optional[PatientSafetyProfile] = None,
    config_path: Optional[Path | str] = None,
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
) -> LabForensicsReport:
    """Execute full Stage 2A deterministic lab, medication-peak, offset & acute red-flag forensics."""
    bcp_cfg, rf_cfg = load_forensics_config(config_path)
    series_map = (
        normalized_labs.series
        if isinstance(normalized_labs, NormalizedLabBundle)
        else dict(normalized_labs)
    )

    earliest_med_start = _infer_oncology_treatment_start_date(medications)

    audits_by_name: dict[str, LabSeriesAudit] = {}
    for canon_name in sorted(series_map):
        ser = series_map[canon_name]
        audits_by_name[canon_name] = audit_lab_series(
            canonical_name=ser.canonical_name,
            unit_canonical=ser.unit_canonical,
            draws=ser.draws,
            merged_series_count=ser.merged_series_count,
            custom_sub_windows=custom_sub_windows,
            treatment_start_date=earliest_med_start,
            draw_ref_bounds=draw_ref_bounds,
        )

    offsets = detect_analytical_lab_offsets(audits_by_name, bcp_bcg_config=bcp_cfg)
    med_peak_audits = audit_medications_against_lab_peaks(medications, audits_by_name)
    alerts = run_acute_red_flag_triage(
        audits_by_name,
        clinical_findings=clinical_findings,
        radiology_texts=radiology_texts,
        red_flag_config=rf_cfg,
    )
    immune_records = index_immunomonitoring_assays(raw_immunomonitoring)

    updated_profile: Optional[PatientSafetyProfile] = None
    if patient_safety_profile is not None:
        alert_summaries = [
            f"[{a.alert_type}] {a.metric_or_keyword}: {a.observed_value} ({a.threshold_rule})"
            for a in alerts
        ]
        merged_flags = list(dict.fromkeys([*patient_safety_profile.acute_red_flags, *alert_summaries]))
        updated_profile = patient_safety_profile.model_copy(update={"acute_red_flags": merged_flags})

    return LabForensicsReport(
        lab_audits=[audits_by_name[k] for k in sorted(audits_by_name)],
        medication_peak_audits=med_peak_audits,
        analytical_offsets=offsets,
        urgent_triage_alerts=alerts,
        immunomonitoring_assays=immune_records,
        suppress_myeloma_workup=any(o.suppress_myeloma_workup for o in offsets),
        patient_safety_profile=updated_profile,
    )


def _strip_raw_series_noise(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", (name or "").strip())
    prev: Optional[str] = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _SERIES_NOISE_RE.sub("", cleaned).strip()
        cleaned = _METHOD_NOISE_RE.sub("", cleaned).strip()
        cleaned = _UNIT_NOISE_RE.sub("", cleaned).strip()
    return cleaned


def canonicalize_raw_lab_name(name: str, unit: str = "") -> str:
    """Harmonize EHR lab analyte synonym strings into a canonical analyte name.

    Preserves distinct clinical entities (`Hemoglobin A1c`, `Calcium, Ionized`,
    `Alternative Phosphatase`, `% Eosinophils` vs `Absolute Eosinophils`).
    """
    raw = re.sub(r"\s+", " ", (name or "").strip())
    if not raw:
        return ""
    low = raw.lower()
    unit_low = (unit or "").strip().lower()

    # Preserve percentage differential series separate from absolute counts
    if unit_low == "%" and low in {"eosinophils", "neutrophils", "lymphocytes", "monocytes", "basophils"}:
        return raw

    if low in _CANONICAL_ALIAS_LOOKUP:
        return _CANONICAL_ALIAS_LOOKUP[low]

    stripped = _strip_raw_series_noise(raw)
    stripped_low = stripped.lower()
    if stripped_low in _CANONICAL_ALIAS_LOOKUP:
        return _CANONICAL_ALIAS_LOOKUP[stripped_low]

    return stripped or raw


def _format_month_span(dates_iso: Sequence[str]) -> str:
    months: list[int] = []
    for ds in dates_iso:
        if len(ds) >= 7 and ds[5:7].isdigit():
            m = int(ds[5:7])
            if 1 <= m <= 12:
                months.append(m)
    if not months:
        return ""
    first_m, last_m = min(months), max(months)
    if first_m == last_m:
        return _MONTH_ABBR[first_m - 1]
    return f"{_MONTH_ABBR[first_m - 1]}-{_MONTH_ABBR[last_m - 1]}"


def _detect_raw_cross_lab_offset_hint(
    ordered_points: Sequence[Mapping[str, Any]],
    *,
    canonical_name: str,
    max_gap_days: int = 21,
) -> Optional[str]:
    """Detect <= max_gap_days cross-lab reference-range shifts with notable value deltas."""
    dated_pts: list[tuple[date, Mapping[str, Any], float, Optional[float], Optional[float]]] = []
    for pt in ordered_points:
        num = pt.get("number")
        if not isinstance(num, (int, float)) or isinstance(num, bool) or not math.isfinite(float(num)):
            continue
        at = str(pt.get("at") or "").strip()[:10]
        if len(at) != 10:
            continue
        try:
            dt = date.fromisoformat(at)
        except ValueError:
            continue
        lo = _coerce_optional_float(pt.get("low"))
        hi = _coerce_optional_float(pt.get("high"))
        if lo is None and hi is None:
            continue
        dated_pts.append((dt, pt, float(num), lo, hi))

    best: Optional[tuple[float, int, str]] = None
    for i in range(len(dated_pts)):
        d1, p1, v1, lo1, hi1 = dated_pts[i]
        for j in range(i + 1, len(dated_pts)):
            d2, p2, v2, lo2, hi2 = dated_pts[j]
            gap = (d2 - d1).days
            if gap > max_gap_days:
                break
            lo_diff = lo1 is not None and lo2 is not None and abs(lo1 - lo2) > 1e-6
            hi_diff = hi1 is not None and hi2 is not None and abs(hi1 - hi2) > 1e-6
            if not (lo_diff or hi_diff):
                continue
            delta = round(v2 - v1, 4)
            spans = [
                abs(hi - lo)
                for lo, hi in ((lo1, hi1), (lo2, hi2))
                if lo is not None and hi is not None and abs(hi - lo) > 0
            ]
            ref_span = min(spans) if spans else max(abs(v1), abs(v2), 1.0)
            rel_shift = abs(delta) / ref_span
            is_alb_glob = canonical_name in {"Albumin", "Globulin"} and abs(delta) >= 0.4 - 1e-9
            if not (is_alb_glob or rel_shift >= 0.25):
                continue
            unit = str(p1.get("unit") or p2.get("unit") or "").strip()
            unit_sp = f" {unit}" if unit else ""
            ref1 = f"{lo1:g}-{hi1:g}" if lo1 is not None and hi1 is not None else f"lo={lo1}/hi={hi1}"
            ref2 = f"{lo2:g}-{hi2:g}" if lo2 is not None and hi2 is not None else f"lo={lo2}/hi={hi2}"
            hint = (
                f"Cross-lab ref-range shift within {gap}d "
                f"({p1['at']}:{v1:g} [ref {ref1}] vs {p2['at']}:{v2:g} [ref {ref2}], "
                f"delta={delta:+g}{unit_sp}); consider inter-lab assay offset"
            )
            score = rel_shift + (0.5 if is_alb_glob else 0.0)
            if best is None or score > best[0]:
                best = (score, gap, hint)
    return best[2] if best is not None else None


def _unit_compat_bucket(unit: str, canonical_name: str = "") -> str:
    u = (unit or "").strip().lower().replace("μ", "u").replace("µ", "u").replace(" ", "")
    if not u or u in {"—", "-", "n/a", "none"}:
        return ""
    if u in {"u/l", "iu/l", "units/l"}:
        return "u/l"
    if u in {"g/dl", "gm/dl", "g/100ml"}:
        return "g/dl"
    if canonical_name in _G_PER_L_TO_DL_ANALYTES and u in {"g/l", "gm/l"}:
        return "g/dl"
    if u in {"mg/dl"}:
        return "mg/dl"
    if u in {"mmol/l", "meq/l"}:
        return "mmol/l"
    if u in _THOUSAND_COUNT_UNITS:
        return "k/ul"
    if u in {"%", "percent"}:
        return "%"
    return u


def harmonize_raw_lab_series(
    raw_results: Any,
    *,
    include_cross_lab_hints: bool = True,
) -> list[dict[str, Any]]:
    """Harmonize synonymous raw EHR lab series BEFORE computing `by_year` and sub-windows.

    Merges synonym groups (e.g. `ALT`, `ALT (SGPT)`, `Alanine Aminotransferase (ALT)`;
    `AST`, `AST (SGOT)`, `AST (Aspartate Aminotransferase)`, `Aspartate Aminotransferase (AST)`;
    `Albumin`, `Albumin, Serum/Plasma`; `Globulin`, `Globulin, Total`, `Total Globulin`;
    `Hemoglobin series 1..8`), deduplicates identical same-day values while preserving
    cross-lab ref-range differences, honors per-draw flags/bounds before global fallbacks,
    and emits explicit unambiguous `full_year_<YYYY>` + `recent_aug_dec_<YYYY>` fields
    and `cross_lab_offset_hint` when applicable.
    """
    if not isinstance(raw_results, list):
        return []

    # Group raw series by canonical analyte name (splitting only incompatible non-empty unit buckets)
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    canonical_primary_unit: dict[str, str] = {}

    # First pass: determine primary non-empty unit bucket per canonical name (most points wins)
    unit_votes: dict[str, dict[str, int]] = {}
    for series in raw_results:
        if not isinstance(series, Mapping):
            continue
        raw_name = str(series.get("name") or "").strip()
        if not raw_name:
            continue
        raw_unit = str(series.get("unit") or "").strip()
        canon = canonicalize_raw_lab_name(raw_name, raw_unit)
        ub = _unit_compat_bucket(raw_unit, canon)
        if ub:
            pts = series.get("points") if isinstance(series.get("points"), list) else []
            unit_votes.setdefault(canon, {})
            unit_votes[canon][ub] = unit_votes[canon].get(ub, 0) + max(1, len(pts))

    for canon, counts in unit_votes.items():
        canonical_primary_unit[canon] = max(counts, key=lambda k: counts[k])

    group_order: list[tuple[str, str]] = []
    for series in raw_results:
        if not isinstance(series, Mapping):
            continue
        raw_name = str(series.get("name") or "").strip()
        if not raw_name:
            continue
        raw_unit = str(series.get("unit") or "").strip()
        canon = canonicalize_raw_lab_name(raw_name, raw_unit)
        ub = _unit_compat_bucket(raw_unit, canon)
        resolved_ub = ub or canonical_primary_unit.get(canon, "")
        is_g_per_l_conv = (
            canon in _G_PER_L_TO_DL_ANALYTES
            and _norm_unit_token(raw_unit) in {"g/l", "gm/l"}
        )
        effective_series_unit = "g/dL" if is_g_per_l_conv else (raw_unit if raw_unit and raw_unit != "—" else "")
        key = (canon, resolved_ub)
        if key not in grouped:
            grouped[key] = {
                "canonical_name": canon,
                "unit": effective_series_unit,
                "raw_names": [],
                "series_count": 0,
                "points": [],
            }
            group_order.append(key)
        bucket = grouped[key]
        bucket["series_count"] += 1
        if raw_name not in bucket["raw_names"]:
            bucket["raw_names"].append(raw_name)
        if effective_series_unit and (
            not bucket["unit"]
            or (is_g_per_l_conv and _norm_unit_token(bucket["unit"]) in {"g/l", "gm/l"})
        ):
            bucket["unit"] = effective_series_unit
        pts = series.get("points") if isinstance(series.get("points"), list) else []
        for pt in pts:
            if not isinstance(pt, Mapping):
                continue
            at = str(pt.get("at") or "").strip()
            raw_val_obj = pt.get("value") if pt.get("value") is not None else pt.get("number")
            val_str = "" if raw_val_obj is None else str(raw_val_obj).strip()
            num_val = _coerce_optional_float(pt.get("number"))
            if num_val is None and val_str and any(ch.isdigit() for ch in val_str):
                num_val = _coerce_optional_float(val_str.replace(",", ""))
            pt_low = _coerce_optional_float(pt.get("low"))
            pt_high = _coerce_optional_float(pt.get("high"))
            # Normalize g/L -> g/dL for Hemoglobin/Albumin/Globulin/Total Protein (including per-draw bounds!)
            pt_unit = raw_unit or bucket["unit"]
            if canon in _G_PER_L_TO_DL_ANALYTES and _norm_unit_token(pt_unit) in {"g/l", "gm/l"}:
                if num_val is not None:
                    num_val = round(num_val / 10.0, 4)
                    val_str = f"{num_val:g}"
                if pt_low is not None:
                    pt_low = round(pt_low / 10.0, 4)
                if pt_high is not None:
                    pt_high = round(pt_high / 10.0, 4)
                pt_unit = "g/dL"
                if _norm_unit_token(bucket["unit"]) in {"", "g/l", "gm/l"}:
                    bucket["unit"] = "g/dL"
            bucket["points"].append(
                {
                    "at": at,
                    "value": val_str,
                    "number": num_val,
                    "unit": pt_unit,
                    "low": pt_low,
                    "high": pt_high,
                    "flag": str(pt.get("flag")).strip() if pt.get("flag") is not None and str(pt.get("flag")).strip() else None,
                    "series": raw_name,
                }
            )

    summarized: list[dict[str, Any]] = []
    for key in group_order:
        bucket = grouped[key]
        canon = bucket["canonical_name"]
        # Deduplicate exact same-date + same-value points across merged aliases, keeping richest metadata
        dedup_map: dict[tuple[str, str], dict[str, Any]] = {}
        for pt in bucket["points"]:
            val_key = f"{pt['number']:g}" if pt["number"] is not None else pt["value"]
            dkey = (pt["at"], val_key)
            existing = dedup_map.get(dkey)
            if existing is None:
                dedup_map[dkey] = pt
            else:
                ex_score = (
                    int(existing["low"] is not None)
                    + int(existing["high"] is not None) * 2
                    + int(existing["flag"] is not None) * 2
                )
                pt_score = (
                    int(pt["low"] is not None)
                    + int(pt["high"] is not None) * 2
                    + int(pt["flag"] is not None) * 2
                )
                if pt_score > ex_score:
                    dedup_map[dkey] = pt

        ordered = sorted(dedup_map.values(), key=lambda r: (r["at"], r["value"]))
        all_nums = [float(r["number"]) for r in ordered if r["number"] is not None]
        by_year_rows: dict[str, list[dict[str, Any]]] = {}
        recent_draws: list[str] = []
        latest_str = ""

        for r in ordered:
            at = r["at"]
            yr = at[:4] if len(at) >= 4 else "unknown"
            by_year_rows.setdefault(yr, []).append(r)

        digit_years = sorted(yr for yr in by_year_rows if yr.isdigit())
        recent_cutoff_yr = (
            digit_years[-2]
            if len(digit_years) >= 2
            else (digit_years[0] if digit_years else "0000")
        )
        for r in ordered:
            at = r["at"]
            tag = f"{at}:{r['value']}" + (f"({r['flag']})" if r.get("flag") else "")
            if at[:4] >= recent_cutoff_yr:
                recent_draws.append(tag)
            latest_str = tag

        by_year_summary: dict[str, str] = {}
        explicit_year_fields: dict[str, str] = {}
        sub_windows_summary: dict[str, str] = {}

        for yr, y_rows in sorted(by_year_rows.items()):
            y_nums = [float(r["number"]) for r in y_rows if r["number"] is not None]
            if not y_nums:
                continue
            by_year_summary[yr] = f"{min(y_nums):g}-{max(y_nums):g}(n={len(y_nums)})"
            span = _format_month_span([r["at"] for r in y_rows if r["number"] is not None])
            span_suffix = f", {span}" if span else ""
            if yr.isdigit():
                explicit_year_fields[f"full_year_{yr}"] = (
                    f"{min(y_nums):g}-{max(y_nums):g} (n={len(y_nums)}{span_suffix})"
                )
            early_nums = [
                float(r["number"])
                for r in y_rows
                if r["number"] is not None and r["at"] < f"{yr}-08-01"
            ]
            late_nums = [
                float(r["number"])
                for r in y_rows
                if r["number"] is not None and r["at"] >= f"{yr}-08-01"
            ]
            if early_nums and late_nums and yr.isdigit():
                sub_windows_summary[f"{yr}_jan_jul"] = f"{min(early_nums):g}-{max(early_nums):g} (n={len(early_nums)})"
                sub_windows_summary[f"{yr}_aug_dec"] = f"{min(late_nums):g}-{max(late_nums):g} (n={len(late_nums)})"
                if yr >= recent_cutoff_yr:
                    explicit_year_fields[f"recent_aug_dec_{yr}"] = (
                        f"{min(late_nums):g}-{max(late_nums):g} (n={len(late_nums)})"
                    )

        # Evaluate normality across latest year honoring chart flags + per-draw bounds FIRST
        all_normal_by_year: dict[str, bool] = {}
        for yr, y_rows in sorted(by_year_rows.items()):
            num_rows = [r for r in y_rows if r["number"] is not None]
            if num_rows:
                all_normal_by_year[yr] = all(
                    _is_draw_normal(canon, r, DEFAULT_REFERENCE_BOUNDS)
                    for r in num_rows
                )

        entry: dict[str, Any] = {
            "name": canon,
            "unit": bucket["unit"],
            "n": len(ordered),
        }
        if bucket["series_count"] > 1:
            entry["merged_series_count"] = bucket["series_count"]
            if len(bucket["raw_names"]) > 1:
                entry["aliases_merged"] = bucket["raw_names"]
        if all_nums:
            entry["range"] = f"{min(all_nums):g}-{max(all_nums):g}"
        if by_year_summary:
            entry["by_year"] = by_year_summary
        for k_yr, v_yr in explicit_year_fields.items():
            entry[k_yr] = v_yr
        if sub_windows_summary:
            entry["sub_windows"] = sub_windows_summary
        for yr_norm, is_norm in sorted(all_normal_by_year.items()):
            if yr_norm.isdigit():
                entry[f"all_normal_{yr_norm}"] = is_norm
        if include_cross_lab_hints:
            offset_hint = _detect_raw_cross_lab_offset_hint(ordered, canonical_name=canon)
            if offset_hint:
                entry["cross_lab_offset_hint"] = offset_hint
        if recent_draws:
            entry["recent_draws"] = recent_draws
            entry["draws_2025_2026"] = recent_draws
        elif latest_str:
            entry["latest"] = latest_str
        summarized.append(entry)

    return summarized


# =============================================================================
# Wave 1: CTCAE v5.0/v6.0 Lab Auto-Grading, Deterministic Clinical Calculators,
# and Oncology Clinical Pharmacy Safety & Pre-Treatment Screening Forensics
# =============================================================================

CTCAE_SUPPORTED_ANALYTES: tuple[str, ...] = (
    "ANC",
    "Platelets",
    "Hemoglobin",
    "ALT",
    "AST",
    "ALP",
    "Total_Bilirubin",
    "Creatinine",
    "Potassium",
    "Sodium",
    "Calcium",
    "Magnesium",
    "Glucose",
    "TSH",
)

CTCAE_EXTENDED_ANALYTES: tuple[str, ...] = (
    "Albumin",
    "WBC",
    "ALC",
    "Lipase",
    "Phosphate",
)

CTCAE_ALL_ANALYTES: tuple[str, ...] = (
    *CTCAE_SUPPORTED_ANALYTES,
    *CTCAE_EXTENDED_ANALYTES,
)

# Default CTCAE reference bounds (LLN, ULN) in canonical CTCAE units when per-draw bounds are absent.
# Separate from DEFAULT_REFERENCE_BOUNDS to guarantee zero regression on existing normality tests.
CTCAE_DEFAULT_BOUNDS: dict[str, tuple[Optional[float], Optional[float], str]] = {
    "ANC": (1800.0, 7800.0, "/uL"),
    "Platelets": (150000.0, 450000.0, "/uL"),
    "Hemoglobin": (12.0, 17.5, "g/dL"),
    "ALT": (0.0, 44.0, "U/L"),
    "AST": (0.0, 40.0, "U/L"),
    "ALP": (30.0, 120.0, "U/L"),
    "Total_Bilirubin": (0.0, 1.2, "mg/dL"),
    "Creatinine": (0.6, 1.3, "mg/dL"),
    "Potassium": (3.5, 5.1, "mmol/L"),
    "Sodium": (135.0, 145.0, "mmol/L"),
    "Calcium": (8.5, 10.5, "mg/dL"),
    "Magnesium": (1.7, 2.4, "mg/dL"),
    "Glucose": (70.0, 100.0, "mg/dL"),
    "TSH": (0.4, 4.5, "mIU/L"),
    "Albumin": (3.5, 5.0, "g/dL"),
    "WBC": (3.8, 10.8, "K/uL"),
    "ALC": (1.0, 4.8, "K/uL"),
    "Lipase": (0.0, 60.0, "U/L"),
    "Phosphate": (2.5, 4.5, "mg/dL"),
}

_CTCAE_ANALYTE_ALIASES: dict[str, str] = {
    "anc": "ANC",
    "absolute neutrophil count": "ANC",
    "absolute neutrophils": "ANC",
    "absolute_neutrophils": "ANC",
    "neutrophils, absolute": "ANC",
    "neutrophils absolute": "ANC",
    "platelets": "Platelets",
    "platelet count": "Platelets",
    "plt": "Platelets",
    "hemoglobin": "Hemoglobin",
    "haemoglobin": "Hemoglobin",
    "hgb": "Hemoglobin",
    "alt": "ALT",
    "alt (sgpt)": "ALT",
    "alanine aminotransferase": "ALT",
    "alanine transaminase": "ALT",
    "sgpt": "ALT",
    "ast": "AST",
    "ast (sgot)": "AST",
    "aspartate aminotransferase": "AST",
    "sgot": "AST",
    "alp": "ALP",
    "alkaline phosphatase": "ALP",
    "alk phos": "ALP",
    "total_bilirubin": "Total_Bilirubin",
    "total bilirubin": "Total_Bilirubin",
    "bilirubin, total": "Total_Bilirubin",
    "bilirubin total": "Total_Bilirubin",
    "total bili": "Total_Bilirubin",
    "tbil": "Total_Bilirubin",
    "creatinine": "Creatinine",
    "creatinine, serum": "Creatinine",
    "serum creatinine": "Creatinine",
    "cr": "Creatinine",
    "potassium": "Potassium",
    "potassium, serum": "Potassium",
    "potassium (k)": "Potassium",
    "k+": "Potassium",
    "sodium": "Sodium",
    "sodium, serum": "Sodium",
    "sodium (na)": "Sodium",
    "na+": "Sodium",
    "calcium": "Calcium",
    "calcium, serum": "Calcium",
    "calcium, total": "Calcium",
    "total calcium": "Calcium",
    "calcium (ca)": "Calcium",
    "ca": "Calcium",
    "magnesium": "Magnesium",
    "magnesium, serum": "Magnesium",
    "magnesium, plasma": "Magnesium",
    "magnesium (mg)": "Magnesium",
    "mg": "Magnesium",
    "mg2+": "Magnesium",
    "glucose": "Glucose",
    "glucose, serum": "Glucose",
    "glucose, plasma": "Glucose",
    "glucose, fasting": "Glucose",
    "glucose, random": "Glucose",
    "fasting glucose": "Glucose",
    "random glucose": "Glucose",
    "non-fasting glucose": "Glucose",
    "blood glucose": "Glucose",
    "serum glucose": "Glucose",
    "plasma glucose": "Glucose",
    "tsh": "TSH",
    "thyroid stimulating hormone": "TSH",
    "thyrotropin": "TSH",
    "tsh, ultrasensitive": "TSH",
    "tsh, 3rd generation": "TSH",
    "tsh, high sensitivity": "TSH",
    "albumin": "Albumin",
    "albumin, serum": "Albumin",
    "serum albumin": "Albumin",
    "alb": "Albumin",
    "wbc": "WBC",
    "wbc count": "WBC",
    "white blood cell count": "WBC",
    "leukocytes": "WBC",
    "alc": "ALC",
    "absolute lymphocyte count": "ALC",
    "lymphocytes, absolute": "ALC",
    "absolute lymphocytes": "ALC",
    "lipase": "Lipase",
    "lipase, serum": "Lipase",
    "serum lipase": "Lipase",
    "phosphate": "Phosphate",
    "phosphate, serum": "Phosphate",
    "phosphorus": "Phosphate",
    "phosphorus, serum": "Phosphate",
    "inorganic phosphorus": "Phosphate",
    "po4": "Phosphate",
}

# Built-in fallback tables mirroring config/oncology_multiomic.yaml
DEFAULT_GASTRIC_PH_DEPENDENT_DRUGS: dict[str, dict[str, Any]] = {
    "dasatinib": {
        "aliases": ["dasatinib", "sprycel"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "HIGH",
        "antacid_severity": "MODERATE",
        "mechanism": "Markedly pH-dependent aqueous solubility; PPIs and H2RAs substantially decrease dasatinib AUC and Cmax.",
        "spacing_guidance": "Antacids may be considered if separated by at least 2 hours before or after dasatinib; discuss PPI/H2RA alternatives with oncology pharmacist.",
    },
    "erlotinib": {
        "aliases": ["erlotinib", "tarceva"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "Elevated gastric pH decreases erlotinib solubility (PPIs reduce AUC ~46% and Cmax ~61%).",
        "spacing_guidance": "If H2RA is required, FDA labeling discusses dosing erlotinib 10 hours after and at least 2 hours before H2RA; separate antacids by several hours.",
    },
    "gefitinib": {
        "aliases": ["gefitinib", "iressa"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "Sustained gastric pH elevation reduces gefitinib AUC by ~47%.",
        "spacing_guidance": "Review acid-suppressant necessity with oncology pharmacist; H2RAs/antacids generally require timed spacing around gefitinib.",
    },
    "pazopanib": {
        "aliases": ["pazopanib", "votrient"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "Gastric pH elevation reduces pazopanib AUC by ~40%.",
        "spacing_guidance": "Review necessity of PPIs/H2RAs with oncology pharmacist; short-acting antacids separated by several hours are often discussed as alternatives.",
    },
    "sotorasib": {
        "aliases": ["sotorasib", "lumakras", "amg 510"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "HIGH",
        "antacid_severity": "MODERATE",
        "mechanism": "Acid-reducing agents significantly reduce sotorasib exposure (omeprazole lowers AUC ~42% and Cmax ~57%).",
        "spacing_guidance": "FDA label notes avoiding concurrent PPIs/H2RAs; if an antacid is needed, discuss administering sotorasib 4 hours before or 10 hours after a local antacid.",
    },
    "acalabrutinib_capsule": {
        "aliases": ["acalabrutinib_capsule", "acalabrutinib capsule", "calquence capsule"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "HIGH",
        "antacid_severity": "MODERATE",
        "formulation_specific": True,
        "mechanism": "Acalabrutinib capsule solubility drops sharply at elevated gastric pH (PPIs reduce AUC ~43% and Cmax ~72%); note that the maleate tablet formulation overcomes gastric pH dependence.",
        "spacing_guidance": "Confirm with oncology pharmacist whether the capsule vs. pH-independent maleate tablet formulation is dispensed; for capsules, discuss avoiding PPIs and separating H2RAs/antacids by >=2 hours.",
    },
    "acalabrutinib": {
        "aliases": ["acalabrutinib", "calquence"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "HIGH",
        "antacid_severity": "MODERATE",
        "formulation_specific": True,
        "mechanism": "Acalabrutinib capsule formulation has strong gastric-pH-dependent absorption (PPIs reduce AUC ~43%); the newer maleate tablet formulation is pH-independent.",
        "spacing_guidance": "Verify dispensed formulation (capsule vs. maleate tablet) with oncology pharmacist; if capsule is used, review PPI avoidance or H2RA/antacid spacing.",
    },
    "neratinib": {
        "aliases": ["neratinib", "nerlynx"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "PPIs markedly reduce neratinib exposure (AUC ~65%, Cmax ~71% decrease).",
        "spacing_guidance": "Discuss avoiding PPIs with oncology pharmacist; if H2RA or antacid is used, discuss label-recommended spacing (neratinib >=2h before or 10h after H2RA; >=3h from antacids).",
    },
    "bosutinib": {
        "aliases": ["bosutinib", "bosulif"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "PPIs reduce bosutinib Cmax ~46% and AUC ~26% via reduced dissolution at higher gastric pH.",
        "spacing_guidance": "Discuss short-acting antacids or H2RAs separated by >2 hours as potential alternatives to PPIs with the oncology pharmacist.",
    },
    "dacomitinib": {
        "aliases": ["dacomitinib", "vizimpro"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "PPIs reduce dacomitinib AUC ~39% and Cmax ~51%.",
        "spacing_guidance": "Discuss avoiding PPIs with oncology pharmacist; local antacids or spaced H2RAs (dacomitinib >=6h before or 10h after H2RA) may be reviewed.",
    },
    "capmatinib": {
        "aliases": ["capmatinib", "tabrecta", "inc280"],
        "ppi_severity": "MODERATE",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "LOW",
        "mechanism": "Capmatinib demonstrates pH-dependent aqueous solubility in vitro, with modest exposure reduction observed with chronic PPI therapy.",
        "spacing_guidance": "Consider oncology pharmacist medication reconciliation to confirm acid-suppressant necessity and monitor clinical response/tolerability.",
    },
    "selpercatinib": {
        "aliases": ["selpercatinib", "retevmo"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "Gastric pH elevation markedly lowers fasting selpercatinib solubility and systemic AUC/Cmax.",
        "spacing_guidance": "FDA label discusses taking selpercatinib with food if a PPI cannot be avoided, or spacing selpercatinib 2 hours before / 10 hours after an H2RA and 2 hours from local antacids; review with oncology pharmacist.",
    },
    "nilotinib": {
        "aliases": ["nilotinib", "tasigna"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "PPIs reduce nilotinib absorption (AUC ~34%, Cmax ~27% decrease) via sustained gastric pH elevation.",
        "spacing_guidance": "FDA labeling notes avoiding concurrent PPIs; discuss H2RA (~10h before / ~2h after nilotinib) or antacid (~2h spacing) options with the oncology pharmacist.",
    },
    "pexidartinib": {
        "aliases": ["pexidartinib", "turalio"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "MODERATE",
        "mechanism": "PPIs decrease pexidartinib AUC ~50% and Cmax ~55% due to pH-dependent solubility.",
        "spacing_guidance": "Discuss avoiding PPIs with oncology pharmacist; local antacids (+/-2h spacing) or H2RAs (2h before or 10h after) are discussed in labeling.",
    },
    "belumosudil": {
        "aliases": ["belumosudil", "rezurock"],
        "ppi_severity": "HIGH",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "LOW",
        "mechanism": "Rabeprazole/omeprazole co-administration reduces belumosudil AUC by ~80% at standard once-daily dosing.",
        "spacing_guidance": "FDA label discusses twice-daily belumosudil dose adjustment during unavoidable PPI co-administration; review dosing with the oncology pharmacist.",
    },
    "lapatinib": {
        "aliases": ["lapatinib", "tykerb"],
        "ppi_severity": "MODERATE",
        "h2ra_severity": "MODERATE",
        "antacid_severity": "LOW",
        "mechanism": "Esomeprazole decreases lapatinib bioavailability by ~26% via reduced gastric dissolution.",
        "spacing_guidance": "Review chronic acid-suppressant necessity with the oncology pharmacist.",
    },
}

DEFAULT_ACID_REDUCING_AGENTS: dict[str, dict[str, list[str]]] = {
    "ppis": {
        "omeprazole": ["omeprazole", "prilosec"],
        "pantoprazole": ["pantoprazole", "protonix"],
        "esomeprazole": ["esomeprazole", "nexium"],
        "lansoprazole": ["lansoprazole", "prevacid"],
        "rabeprazole": ["rabeprazole", "aciphex"],
        "dexlansoprazole": ["dexlansoprazole", "dexilant"],
        "vonoprazan": ["vonoprazan", "voquezna"],
    },
    "h2ras": {
        "famotidine": ["famotidine", "pepcid"],
        "cimetidine": ["cimetidine", "tagamet"],
        "nizatidine": ["nizatidine", "axid"],
        "ranitidine": ["ranitidine", "zantac"],
    },
    "antacids": {
        "calcium_carbonate": ["calcium carbonate", "rolaids"],
        "aluminum_hydroxide": ["aluminum hydroxide", "alternagel", "amphojel"],
        "magnesium_hydroxide": ["magnesium hydroxide", "milk of magnesia"],
        "sodium_bicarbonate": ["sodium bicarbonate"],
        "tums": ["tums"],
        "maalox": ["maalox", "mylanta", "gaviscon"],
    },
}

DEFAULT_QTC_PROLONGING_DRUGS: dict[str, dict[str, dict[str, Any]]] = {
    "known": {
        "osimertinib": {"role": "oncology", "aliases": ["osimertinib", "tagrisso", "azd9291"]},
        "ribociclib": {"role": "oncology", "aliases": ["ribociclib", "kisqali"]},
        "nilotinib": {"role": "oncology", "aliases": ["nilotinib", "tasigna"]},
        "vandetanib": {"role": "oncology", "aliases": ["vandetanib", "caprelsa"]},
        "arsenic_trioxide": {"role": "oncology", "aliases": ["arsenic trioxide", "trisenox"]},
        "quizartinib": {"role": "oncology", "aliases": ["quizartinib", "vanflyta"]},
        "toremifene": {"role": "oncology", "aliases": ["toremifene", "fareston"]},
        "adagrasib": {"role": "oncology", "aliases": ["adagrasib", "krazati"]},
        "ceritinib": {"role": "oncology", "aliases": ["ceritinib", "zykadia"]},
        "gilteritinib": {"role": "oncology", "aliases": ["gilteritinib", "xospata"]},
        "panobinostat": {"role": "oncology", "aliases": ["panobinostat", "farydak"]},
        "revumenib": {"role": "oncology", "aliases": ["revumenib", "revuforj"]},
        "ondansetron": {"role": "supportive", "aliases": ["ondansetron", "zofran"]},
        "fluconazole": {"role": "supportive", "aliases": ["fluconazole", "diflucan"]},
        "levofloxacin": {"role": "supportive", "aliases": ["levofloxacin", "levaquin"]},
        "moxifloxacin": {"role": "supportive", "aliases": ["moxifloxacin", "avelox"]},
        "ciprofloxacin": {"role": "supportive", "aliases": ["ciprofloxacin", "cipro"]},
        "azithromycin": {"role": "supportive", "aliases": ["azithromycin", "zithromax", "z-pak"]},
        "clarithromycin": {"role": "supportive", "aliases": ["clarithromycin", "biaxin"]},
        "erythromycin": {"role": "supportive", "aliases": ["erythromycin"]},
        "citalopram": {"role": "supportive", "aliases": ["citalopram", "celexa"]},
        "escitalopram": {"role": "supportive", "aliases": ["escitalopram", "lexapro"]},
        "haloperidol": {"role": "supportive", "aliases": ["haloperidol", "haldol"]},
        "prochlorperazine": {"role": "supportive", "aliases": ["prochlorperazine", "compazine"]},
        "methadone": {"role": "supportive", "aliases": ["methadone", "dolophine"]},
        "amiodarone": {"role": "supportive", "aliases": ["amiodarone", "pacerone", "cordarone"]},
    },
    "conditional": {
        "sunitinib": {"role": "oncology", "aliases": ["sunitinib", "sutent"]},
        "encorafenib": {"role": "oncology", "aliases": ["encorafenib", "braftovi"]},
        "lenvatinib": {"role": "oncology", "aliases": ["lenvatinib", "lenvima"]},
        "ivosidenib": {"role": "oncology", "aliases": ["ivosidenib", "tibsovo"]},
        "crizotinib": {"role": "oncology", "aliases": ["crizotinib", "xalkori"]},
        "vemurafenib": {"role": "oncology", "aliases": ["vemurafenib", "zelboraf"]},
        "selpercatinib": {"role": "oncology", "aliases": ["selpercatinib", "retevmo"]},
        "cabozantinib": {"role": "oncology", "aliases": ["cabozantinib", "cabometyx", "cometriq"]},
        "pazopanib": {"role": "oncology", "aliases": ["pazopanib", "votrient"]},
        "sorafenib": {"role": "oncology", "aliases": ["sorafenib", "nexavar"]},
        "lapatinib": {"role": "oncology", "aliases": ["lapatinib", "tykerb"]},
        "vorinostat": {"role": "oncology", "aliases": ["vorinostat", "zolinza"]},
        "romidepsin": {"role": "oncology", "aliases": ["romidepsin", "istodax"]},
        "leuprolide": {"role": "oncology", "aliases": ["leuprolide", "lupron", "eligard"]},
        "degarelix": {"role": "oncology", "aliases": ["degarelix", "firmagon"]},
        "relugolix": {"role": "oncology", "aliases": ["relugolix", "orgovyx"]},
        "granisetron": {"role": "supportive", "aliases": ["granisetron", "kytril", "sancuso"]},
        "voriconazole": {"role": "supportive", "aliases": ["voriconazole", "vfend"]},
        "posaconazole": {"role": "supportive", "aliases": ["posaconazole", "noxafil"]},
        "itraconazole": {"role": "supportive", "aliases": ["itraconazole", "sporanox"]},
        "olanzapine": {"role": "supportive", "aliases": ["olanzapine", "zyprexa"]},
        "quetiapine": {"role": "supportive", "aliases": ["quetiapine", "seroquel"]},
        "metoclopramide": {"role": "supportive", "aliases": ["metoclopramide", "reglan"]},
        "hydroxyzine": {"role": "supportive", "aliases": ["hydroxyzine", "atarax", "vistaril"]},
        "amitriptyline": {"role": "supportive", "aliases": ["amitriptyline", "elavil"]},
        "trazodone": {"role": "supportive", "aliases": ["trazodone", "desyrel"]},
    },
}

DEFAULT_HERBAL_OTC_INTERFERENCES: dict[str, dict[str, Any]] = {
    "st_johns_wort": {
        "flag_code": "HERBAL_CYP3A4_PGP_INDUCTION",
        "severity": "HIGH",
        "aliases": [
            "st. john's wort",
            "st johns wort",
            "st john's wort",
            "saint john's wort",
            "hypericum perforatum",
            "hypericum",
        ],
        "mechanism": "Potent CYP3A4 and P-gp (ABCB1) induction that can substantially lower systemic exposure of oral TKIs, irinotecan, taxanes, and other metabolized anticancer agents.",
        "discussion_cue": "St. John's Wort is a potent CYP3A4/P-gp inducer that may markedly reduce systemic exposure of many oral targeted and cytotoxic oncology therapies; review supplement reconciliation with the oncology pharmacist and care team.",
    },
    "grapefruit_seville_orange": {
        "flag_code": "DIETARY_CYP3A4_INHIBITION",
        "severity": "MODERATE",
        "aliases": [
            "grapefruit",
            "grapefruit juice",
            "seville orange",
            "bitter orange",
            "citrus aurantium",
            "pomelo",
        ],
        "mechanism": "Mechanism-based intestinal CYP3A4 inhibition (furanocoumarins) that can increase plasma exposure and toxicity risk of CYP3A4-substrate oral anticancer therapies.",
        "discussion_cue": "Grapefruit or Seville orange products can inhibit intestinal CYP3A4 and elevate exposure to oral anticancer agents; consider reviewing dietary interactions with the oncology pharmacist.",
    },
    "egcg_green_tea_extract": {
        "flag_code": "EGCG_BORONIC_ACID_CHELATION",
        "severity": "HIGH",
        "interacting_oncology_drugs": ["bortezomib", "velcade", "ixazomib", "ninlaro"],
        "aliases": [
            "egcg",
            "epigallocatechin gallate",
            "green tea extract",
            "green tea supplement",
            "camellia sinensis extract",
            "matcha extract",
        ],
        "mechanism": "Vicinal diol polyphenols (EGCG) directly chelate the boronic-acid moiety of bortezomib, antagonizing proteasome inhibition.",
        "discussion_cue": "Concentrated EGCG/green tea extract can directly chelate boronic-acid proteasome inhibitors (notably bortezomib) and impair antitumor activity; discuss supplement review with the oncology pharmacist.",
    },
    "high_dose_antioxidants_radiotherapy": {
        "flag_code": "ANTIOXIDANT_RADIOTHERAPY_INTERFERENCE",
        "severity": "MODERATE",
        "requires_active_radiotherapy": True,
        "aliases": [
            "high-dose vitamin c",
            "high dose vitamin c",
            "iv vitamin c",
            "ascorbic acid megadose",
            "high-dose vitamin e",
            "high dose vitamin e",
            "n-acetylcysteine",
            "nac supplement",
            "glutathione",
            "beta-carotene",
            "beta carotene",
            "coenzyme q10",
            "coq10",
            "curcumin",
            "turmeric extract",
            "alpha-lipoic acid",
            "alpha lipoic acid",
            "resveratrol",
            "high-dose antioxidant",
            "antioxidant supplement",
        ],
        "mechanism": "High-dose exogenous antioxidants during active radiotherapy may scavenge reactive oxygen species that mediate radiation-induced tumor DNA damage.",
        "discussion_cue": "High-dose antioxidant supplements during active radiotherapy warrant collaborative review with the radiation oncology team and oncology pharmacist regarding potential free-radical scavenging interference.",
    },
    "high_dose_biotin": {
        "flag_code": "BIOTIN_IMMUNOASSAY_INTERFERENCE",
        "severity": "HIGH",
        "min_dose_mg": 5.0,
        "moderate_min_dose_mg": 1.0,
        "aliases": [
            "biotin",
            "vitamin b7",
            "vitamin h",
            "d-biotin",
            "hair skin nails",
            "hair, skin, and nails",
        ],
        "affected_immunoassays": [
            "TSH",
            "Free T4",
            "Free T3",
            "Troponin",
            "PSA",
            "CEA",
            "CA-125",
            "CA 19-9",
            "CA 15-3",
            "CA 27.29",
            "AFP",
            "beta-hCG",
            "Thyroglobulin",
            "Cortisol",
            "ACTH",
            "PTH",
        ],
        "mechanism": "Pharmacologic biotin (>=1-5 mg/day, especially with reduced renal clearance) interferes with streptavidin-biotin clinical immunoassays, causing falsely low TSH/Troponin or falsely elevated Free T4/T3 and distorting tumor markers (PSA, CEA, CA-125, CA 19-9, CA 15-3, AFP, Thyroglobulin).",
        "discussion_cue": "Pharmacologic biotin (>=1-5 mg/day) can distort streptavidin-biotin immunoassays (including TSH, Free T4, Troponin, PSA, CEA, CA-125, CA 19-9, CA 15-3, AFP, and Thyroglobulin); consider discussing biotin dose verification and pre-draw washout timing with the clinical team and laboratory.",
    },
    "cannabidiol_cbd": {
        "flag_code": "CANNABINOID_CYP3A4_CYP2C19_UGT_INHIBITION",
        "severity": "MODERATE",
        "aliases": [
            "cannabidiol",
            "cbd oil",
            "cbd tincture",
            "cbd gummy",
            "cbd gummies",
            "cbd capsule",
            "cbd supplement",
            "epidiolex",
            "medical cannabis extract",
        ],
        "mechanism": "Cannabidiol inhibits CYP3A4, CYP2C19, UGT1A9/2B7, and BCRP/P-gp, potentially increasing systemic exposure and hepatotoxicity risk of oral TKIs and chemotherapeutics.",
        "discussion_cue": "Cannabidiol (CBD) and concentrated cannabis extracts can inhibit CYP3A4/CYP2C19/UGT enzymes and efflux transporters, potentially altering oral anticancer drug exposure and liver enzyme profiles; consider reviewing supplement use with the oncology pharmacist.",
    },
    "nsaid_antifolate_clearance": {
        "flag_code": "NSAID_ANTIFOLATE_RENAL_CLEARANCE_INTERACTION",
        "severity": "HIGH",
        "interacting_oncology_drugs": ["pemetrexed", "alimta", "methotrexate", "trexall"],
        "aliases": [
            "ibuprofen",
            "advil",
            "motrin",
            "naproxen",
            "aleve",
            "ketorolac",
            "toradol",
            "meloxicam",
            "mobic",
            "diclofenac",
            "indomethacin",
            "celecoxib",
            "celebrex",
        ],
        "mechanism": "NSAIDs reduce renal tubular secretion (OAT3) and glomerular filtration of pemetrexed and methotrexate, markedly increasing myelosuppression, mucositis, and nephrotoxicity risk.",
        "discussion_cue": "Concurrent NSAIDs can impair renal tubular clearance of pemetrexed or methotrexate and elevate severe myelosuppression risk; consider reviewing peri-infusion NSAID hold timing with the oncology pharmacist.",
    },
}

DEFAULT_PRETREATMENT_SAFETY_SCREENINGS: dict[str, dict[str, Any]] = {
    "hbv_hcv_hiv_serology": {
        "guideline_authority": "ASCO/NCCN",
        "required_tests": ["HBsAg", "anti-HBc", "anti-HBs"],
        "optional_recommended_tests": ["HCV Ab", "HIV Ag/Ab"],
        "documentation_patterns": {
            "HBsAg": ["hbsag", "hepatitis b surface antigen", "hep b surface ag"],
            "anti-HBc": ["anti-hbc", "hbcab", "hepatitis b core antibody", "hep b core ab"],
            "anti-HBs": ["anti-hbs", "hbsab", "hepatitis b surface antibody", "hep b surface ab"],
            "HCV Ab": ["hcv ab", "anti-hcv", "hepatitis c antibody", "hep c ab", "hcv rna"],
            "HIV Ag/Ab": ["hiv ag/ab", "hiv-1/2", "hiv 1/2", "hiv screen", "hiv antibody"],
        },
        "trigger_drugs": [
            "rituximab",
            "obinutuzumab",
            "ofatumumab",
            "daratumumab",
            "isatuximab",
            "teclistamab",
            "elranatamab",
            "epcoritamab",
            "glofitamab",
            "mosunetuzumab",
            "talquetamab",
            "blinatumomab",
            "car-t",
            "axicabtagene",
            "tisagenlecleucel",
            "lisocabtagene",
            "brexucabtagene",
            "idecabtagene",
            "ciltacabtagene",
            "pembrolizumab",
            "nivolumab",
            "ipilimumab",
            "atezolizumab",
            "durvalumab",
            "cemiplimab",
            "dostarlimab",
            "avelumab",
            "relatlimab",
            "ibrutinib",
            "acalabrutinib",
            "zanubrutinib",
            "pirtobrutinib",
            "imatinib",
            "dasatinib",
            "nilotinib",
            "bosutinib",
            "ponatinib",
            "bortezomib",
            "carfilzomib",
            "venetoclax",
            "doxorubicin",
            "liposomal doxorubicin",
            "epirubicin",
            "daunorubicin",
            "idarubicin",
            "cyclophosphamide",
            "cisplatin",
            "carboplatin",
            "oxaliplatin",
            "paclitaxel",
            "nab-paclitaxel",
            "docetaxel",
            "gemcitabine",
            "etoposide",
            "irinotecan",
            "fluorouracil",
            "5-fu",
            "capecitabine",
            "temozolomide",
            "bendamustine",
            "fludarabine",
            "methotrexate",
            "pemetrexed",
            "ifosfamide",
            "melphalan",
        ],
        "discussion_cue": "ASCO/NCCN guidelines recommend universal baseline HBV serology (HBsAg, anti-HBc, anti-HBs; plus HCV/HIV screening as clinically indicated) prior to anti-CD20/anti-CD38, bispecific/CAR-T, immune checkpoint inhibitor, BTK/BCR-ABL TKI, anthracycline, or cytotoxic systemic therapy to prevent viral reactivation; confirm baseline results with the oncology care team.",
    },
    "cardiac_lvef_ecg": {
        "guideline_authority": "ASCO/NCCN/ESC Cardio-Oncology",
        "required_tests": ["LVEF (ECHO/MUGA)", "12-lead ECG"],
        "documentation_patterns": {
            "LVEF (ECHO/MUGA)": ["lvef", "echocardiogram", "transthoracic echo", "cardiac echo", "2d echo", "doppler echo", "tte", "muga", "ejection fraction"],
            "12-lead ECG": ["12-lead ecg", "ecg", "ekg", "electrocardiogram", "baseline qtc"],
        },
        "trigger_drugs": [
            "doxorubicin",
            "liposomal doxorubicin",
            "epirubicin",
            "daunorubicin",
            "idarubicin",
            "trastuzumab",
            "trastuzumab deruxtecan",
            "trastuzumab_deruxtecan",
            "t-dxd",
            "enhertu",
            "pertuzumab",
            "ado-trastuzumab emtansine",
            "ado_trastuzumab_emtansine",
            "t-dm1",
            "sunitinib",
            "pazopanib",
            "lenvatinib",
            "cabozantinib",
            "ibrutinib",
            "acalabrutinib",
            "zanubrutinib",
            "osimertinib",
            "ribociclib",
            "nilotinib",
            "vandetanib",
            "quizartinib",
        ],
        "discussion_cue": "Cardio-oncology and NCCN/ASCO guidelines recommend baseline cardiac LVEF assessment (ECHO/MUGA) and 12-lead ECG prior to anthracyclines, HER2-directed agents, VEGF TKIs, BTK inhibitors, osimertinib, ribociclib, or high-QTc-risk TKIs; verify baseline cardiac workup with the oncology care team.",
    },
    "pulmonary_ild_screening": {
        "guideline_authority": "NCCN/FDA Label",
        "required_tests": ["Baseline HRCT/Chest CT", "Baseline PFTs/DLCO or ILD symptom counseling"],
        "documentation_patterns": {
            "Baseline HRCT/Chest CT": ["hrct", "chest ct", "ct chest", "high-resolution ct", "baseline pulmonary imaging"],
            "Baseline PFTs/DLCO or ILD symptom counseling": [
                "pfts",
                "pulmonary function",
                "dlco",
                "ild symptom",
                "pneumonitis counseling",
                "interstitial lung disease",
            ],
        },
        "trigger_drugs": [
            "trastuzumab deruxtecan",
            "trastuzumab_deruxtecan",
            "t-dxd",
            "enhertu",
            "datopotamab deruxtecan",
            "datopotamab_deruxtecan",
            "dato-dxd",
            "nivolumab",
            "pembrolizumab",
            "atezolizumab",
            "durvalumab",
            "ipilimumab",
            "relatlimab",
            "cemiplimab",
            "dostarlimab",
            "avelumab",
            "osimertinib",
            "brigatinib",
            "lorlatinib",
            "bleomycin",
        ],
        "discussion_cue": "ADCs (T-DXd, Dato-DXd), immune checkpoint inhibitors, bleomycin, and EGFR/ALK TKIs carry clinically significant ILD/pneumonitis risk; confirm baseline chest CT/HRCT, PFTs/DLCO where indicated, and proactive pulmonary symptom reporting plan with the oncology care team.",
    },
    "endocrine_glucose_baseline": {
        "guideline_authority": "ASCO/NCCN",
        "required_tests": ["TSH", "Free T4", "AM Cortisol", "Fasting Glucose/HbA1c"],
        "documentation_patterns": {
            "TSH": ["tsh", "thyroid stimulating hormone"],
            "Free T4": ["free t4", "ft4", "free thyroxine"],
            "AM Cortisol": ["am cortisol", "morning cortisol", "cortisol"],
            "Fasting Glucose/HbA1c": ["fasting glucose", "glucose", "hba1c", "hemoglobin a1c", "a1c"],
        },
        "trigger_drugs": [
            "nivolumab",
            "pembrolizumab",
            "atezolizumab",
            "durvalumab",
            "ipilimumab",
            "relatlimab",
            "cemiplimab",
            "dostarlimab",
            "avelumab",
            "alpelisib",
            "capivasertib",
            "inavolisib",
        ],
        "discussion_cue": "ASCO/NCCN guidelines recommend baseline endocrine and glycemic monitoring (TSH, Free T4, AM Cortisol, fasting glucose/HbA1c) prior to immune checkpoint inhibitors and PI3K/AKT inhibitors; verify baseline values with the oncology team.",
    },
    "cpic_level_a_pgx": {
        "guideline_authority": "CPIC Level A / FDA",
        "gene_rules": {
            "DPYD": {
                "required_tests": ["DPYD genotyping"],
                "documentation_patterns": {"DPYD genotyping": ["dpyd", "dihydropyrimidine dehydrogenase"]},
                "trigger_drugs": ["fluorouracil", "5-fu", "5-fluorouracil", "capecitabine", "xeloda", "tegafur"],
                "discussion_cue": "CPIC Level A guidance supports pre-treatment DPYD pharmacogenomic testing prior to fluoropyrimidines (5-FU/capecitabine/tegafur) to identify deficiency linked to severe or fatal toxicity; discuss DPYD status with the oncology team and pharmacist.",
            },
            "UGT1A1": {
                "required_tests": ["UGT1A1 genotyping"],
                "documentation_patterns": {"UGT1A1 genotyping": ["ugt1a1", "ugt1a1*28", "ugt1a1*6"]},
                "trigger_drugs": ["irinotecan", "camptosar", "liposomal irinotecan", "liposomal_irinotecan", "nal-iri", "onivyde", "sacituzumab govitecan", "sacituzumab_govitecan", "trodelvy"],
                "discussion_cue": "CPIC/FDA labeling highlights UGT1A1 (*28/*6) pharmacogenomic status prior to irinotecan, liposomal irinotecan, or sacituzumab govitecan due to elevated severe neutropenia and diarrhea risk; discuss UGT1A1 testing with the oncology team.",
            },
            "TPMT_NUDT15": {
                "required_tests": ["TPMT genotyping", "NUDT15 genotyping"],
                "documentation_patterns": {
                    "TPMT genotyping": ["tpmt", "thiopurine methyltransferase"],
                    "NUDT15 genotyping": ["nudt15"],
                },
                "trigger_drugs": ["mercaptopurine", "6-mp", "6-mercaptopurine", "thioguanine", "6-tg", "azathioprine"],
                "discussion_cue": "CPIC Level A guidance recommends TPMT and NUDT15 genotyping prior to thiopurines (mercaptopurine, thioguanine, azathioprine) to mitigate life-threatening myelosuppression; discuss PGx status with the oncology team.",
            },
            "G6PD": {
                "required_tests": ["G6PD screening"],
                "documentation_patterns": {"G6PD screening": ["g6pd", "glucose-6-phosphate dehydrogenase"]},
                "trigger_drugs": ["rasburicase", "elitek", "dapsone"],
                "discussion_cue": "FDA boxed warning and CPIC Level A guidance recommend G6PD deficiency screening prior to rasburicase or dapsone due to risk of severe acute hemolysis and methemoglobinemia; confirm G6PD status with the care team.",
            },
        },
    },
}

_SYSTEMIC_STEROID_ALIASES: dict[str, tuple[str, ...]] = {
    "dexamethasone": ("dexamethasone", "decadron"),
    "prednisone": ("prednisone", "deltasone", "rayos"),
    "prednisolone": ("prednisolone", "orapred", "prelone"),
    "methylprednisolone": ("methylprednisolone", "solu-medrol", "solumedrol", "medrol"),
    "hydrocortisone": ("hydrocortisone", "solu-cortef", "cortef"),
}

_CYP3A4_PGP_SENSITIVE_ONCOLOGY_DRUGS: tuple[str, ...] = (
    "dasatinib",
    "erlotinib",
    "gefitinib",
    "osimertinib",
    "pazopanib",
    "sunitinib",
    "sotorasib",
    "ribociclib",
    "palbociclib",
    "abemaciclib",
    "venetoclax",
    "ibrutinib",
    "acalabrutinib",
    "zanubrutinib",
    "nilotinib",
    "imatinib",
    "bosutinib",
    "neratinib",
    "encorafenib",
    "dabrafenib",
    "cabozantinib",
    "lenvatinib",
    "lorlatinib",
    "crizotinib",
    "olaparib",
    "irinotecan",
    "paclitaxel",
    "docetaxel",
    "vincristine",
    "everolimus",
    "enzalutamide",
    "abiraterone",
)

_BIOTIN_DOSE_RE = re.compile(
    r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?P<unit>mg|mcg|ug|µg|μg)\b",
    re.IGNORECASE,
)

_SCREENING_NEGATION_RE = re.compile(
    r"(?:\bno\b|\bnot\s+(?:done|performed|tested|checked|obtained|documented|available|completed|ordered)\b|"
    r"\bmissing\b|\bwithout\b|\bpending\b|\bneeds?\b|\border(?:ed|ing)?\b|\bunavailable\b|\bunknown\b)",
    re.IGNORECASE,
)

_SCREENING_POST_NEGATION_RE = re.compile(
    r"^\s*(?:[:,=-]?\s*)?(?:[a-z0-9/_-]+,?\s+){0,6}?"
    r"(?:not\s+(?:done|performed|tested|checked|obtained|documented|available|completed|ordered)|"
    r"pending|missing|unknown|unavailable|needed|to\s+be\s+(?:ordered|done)|order(?:ed|ing)?)\b",
    re.IGNORECASE,
)


def _deep_copy_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _deep_copy_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy_jsonable(v) for v in obj]
    return obj


def _deep_merge_dict(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = _deep_copy_jsonable(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = _deep_copy_jsonable(v)
    return out


def load_pharmacy_safety_config(
    config_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Load Wave 1 oncology pharmacy & pre-treatment screening tables merged over built-in fallbacks."""
    cfg: dict[str, Any] = {
        "gastric_ph_dependent_anticancer_drugs": _deep_copy_jsonable(DEFAULT_GASTRIC_PH_DEPENDENT_DRUGS),
        "acid_reducing_agents": _deep_copy_jsonable(DEFAULT_ACID_REDUCING_AGENTS),
        "qtc_prolonging_drugs": _deep_copy_jsonable(DEFAULT_QTC_PROLONGING_DRUGS),
        "herbal_otc_interferences": _deep_copy_jsonable(DEFAULT_HERBAL_OTC_INTERFERENCES),
        "pretreatment_safety_screenings": _deep_copy_jsonable(DEFAULT_PRETREATMENT_SAFETY_SCREENINGS),
    }
    path = Path(config_path) if config_path is not None else _default_config_path()
    if path is not None and path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            for section in list(cfg.keys()):
                if isinstance(loaded.get(section), Mapping):
                    cfg[section] = _deep_merge_dict(cfg[section], loaded[section])
    return cfg


def _term_boundary_match(text_lower: str, alias: str) -> bool:
    tok = (alias or "").strip().lower()
    if not tok:
        return False
    pat = rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])"
    return bool(re.search(pat, text_lower))


def _normalize_med_entries(
    medications: Sequence[MedicationTimelineEntry | Mapping[str, Any] | str],
    *,
    include_completed: bool = False,
    include_redacted: bool = False,
) -> list[dict[str, Any]]:
    """Normalize heterogeneous medication records (MedicationTimelineEntry, dict, or str)."""
    out: list[dict[str, Any]] = []
    for item in medications:
        if isinstance(item, MedicationTimelineEntry):
            status = (item.status or "ACTIVE").upper()
            if status == "COMPLETED" and not include_completed:
                continue
            if status == "REDACTED_PRIOR" and not include_redacted:
                continue
            combined = " ".join(
                part
                for part in (
                    item.canonical_name,
                    *item.raw_aliases_merged,
                    item.dose_and_schedule,
                    item.source_note or "",
                )
                if part
            )
            out.append(
                {
                    "display_name": item.canonical_name,
                    "search_text": combined.lower(),
                    "dose_text": item.dose_and_schedule or "",
                    "status": status,
                    "start_date": item.start_date,
                    "end_date": item.end_date,
                }
            )
        elif isinstance(item, Mapping):
            status = str(item.get("status") or "ACTIVE").strip().upper()
            if status == "COMPLETED" and not include_completed:
                continue
            if status == "REDACTED_PRIOR" and not include_redacted:
                continue
            name = str(
                item.get("canonical_name")
                or item.get("name")
                or item.get("drug")
                or item.get("medication")
                or ""
            ).strip()
            if not name:
                continue
            aliases = item.get("raw_aliases_merged") or item.get("aliases") or []
            dose = str(item.get("dose_and_schedule") or item.get("dose") or "").strip()
            note = str(item.get("source_note") or item.get("note") or item.get("formulation") or "").strip()
            combined = " ".join(
                [name, *[str(a) for a in aliases if a], dose, note]
            )
            start_dt = None
            if item.get("start_date"):
                try:
                    start_dt = parse_lab_date(item["start_date"])
                except (TypeError, ValueError):
                    start_dt = None
            end_dt = None
            if item.get("end_date"):
                try:
                    end_dt = parse_lab_date(item["end_date"])
                except (TypeError, ValueError):
                    end_dt = None
            out.append(
                {
                    "display_name": name,
                    "search_text": combined.lower(),
                    "dose_text": dose,
                    "status": status,
                    "start_date": start_dt,
                    "end_date": end_dt,
                }
            )
        elif isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            out.append(
                {
                    "display_name": text,
                    "search_text": text.lower(),
                    "dose_text": text,
                    "status": "ACTIVE",
                    "start_date": None,
                    "end_date": None,
                }
            )
    return out


# -----------------------------------------------------------------------------
# Pydantic Models for CTCAE, Clinical Calculators, and Pharmacy Forensics
# -----------------------------------------------------------------------------


class CtcaeLabGradeRecord(BaseModel):
    """Single deterministic CTCAE v5.0/v6.0 lab draw grade record."""

    model_config = ConfigDict(allow_inf_nan=False)

    analyte: str
    draw_date: Optional[date] = None
    measured_value: float
    effective_value: float
    comparator: Optional[str] = None
    unit_canonical: str
    direction: Literal["NORMAL", "HIGH", "LOW"]
    ctcae_term: str
    grade: int = Field(ge=0, le=4)
    ctcae_version: str = "v5.0/v6.0"
    ref_low_used: Optional[float] = None
    ref_high_used: Optional[float] = None
    ref_source: Literal["per_draw", "default"]
    used_albumin_correction: bool = False
    paired_albumin_g_dl: Optional[float] = None
    biochemical_screen_only: bool = False
    official_ctcae_v5_biochemical_grade: Optional[int] = Field(default=None, ge=0, le=4)
    pre_analytical_artifact_suspected: bool = False
    threshold_rule: str
    clinical_note: str = ""
    source_id: Optional[str] = None


class CtcaeSeriesSummary(BaseModel):
    """Summary of CTCAE v5.0/v6.0 grades across serial draws of one analyte."""

    model_config = ConfigDict(allow_inf_nan=False)

    analyte: str
    unit_canonical: str
    total_graded_draws: int = Field(ge=0)
    max_grade: int = Field(ge=0, le=4)
    max_grade_date: Optional[date] = None
    max_grade_direction: Literal["NORMAL", "HIGH", "LOW"] = "NORMAL"
    max_grade_term: str = "Within normal limits"
    latest_grade: Optional[int] = Field(default=None, ge=0, le=4)
    latest_date: Optional[date] = None
    grade_counts: dict[int, int] = Field(default_factory=dict)
    draw_grades: list[CtcaeLabGradeRecord] = Field(default_factory=list)


class CorrectedCalciumResult(BaseModel):
    """Albumin-corrected Calcium result with exact inputs & formula metadata for Stage 6B."""

    model_config = ConfigDict(allow_inf_nan=False)

    calculator_type: Literal["albumin_corrected_calcium"] = "albumin_corrected_calcium"
    formula: str = "Ca_corr = Ca + 0.8 * (4.0 - Albumin) when Albumin < 4.0 g/dL else Ca"
    measured_calcium_mg_dl: float = Field(gt=0.0)
    albumin_g_dl: float = Field(gt=0.0)
    corrected_calcium_mg_dl: float = Field(gt=0.0)
    correction_applied: bool
    calcium_lln_mg_dl: float = 8.5
    calcium_uln_mg_dl: float = 10.5
    pseudohypocalcemia_likely: bool = False
    flags: list[str] = Field(default_factory=list)
    draw_date: Optional[date] = None
    discussion_cue: str


class CockcroftGaultResult(BaseModel):
    """Cockcroft-Gault CrCl result with exact inputs & formula metadata for Stage 6B."""

    model_config = ConfigDict(allow_inf_nan=False)

    calculator_type: Literal["cockcroft_gault_crcl"] = "cockcroft_gault_crcl"
    formula: str = "((140 - age_years) * weight_kg) / (72 * serum_cr_mg_dl) * sex_factor"
    age_years: float = Field(gt=0.0, lt=140.0)
    weight_kg: float = Field(gt=0.0)
    sex: Literal["female", "male"]
    sex_factor: float
    serum_cr_mg_dl: float = Field(gt=0.0)
    crcl_ml_min: float = Field(gt=0.0)
    renal_band: Literal["NORMAL_OR_G1", "MILD_G2", "MODERATE_G3", "SEVERE_G4", "KIDNEY_FAILURE_G5"]
    height_cm: Optional[float] = Field(default=None, gt=0.0)
    bmi_kg_m2: Optional[float] = Field(default=None, gt=0.0)
    ibw_kg: Optional[float] = Field(default=None, gt=0.0)
    adjbw_0_4_kg: Optional[float] = Field(default=None, gt=0.0)
    crcl_tbw_ml_min: Optional[float] = Field(default=None, gt=0.0)
    crcl_ibw_ml_min: Optional[float] = Field(default=None, gt=0.0)
    crcl_adjbw_0_4_ml_min: Optional[float] = Field(default=None, gt=0.0)
    recommended_weight_basis: Literal["TBW", "IBW", "ADJBW_0_4"] = "TBW"
    recommended_dosing_weight_kg: Optional[float] = Field(default=None, gt=0.0)
    recommended_dosing_crcl_ml_min: Optional[float] = Field(default=None, gt=0.0)
    ckd_epi_2021_egfr_ml_min_173m2: Optional[float] = Field(default=None, gt=0.0)
    ckd_epi_2021_deindexed_ml_min: Optional[float] = Field(default=None, gt=0.0)
    flags: list[str] = Field(default_factory=list)
    discussion_cue: str


class MostellerBsaResult(BaseModel):
    """Mosteller BSA result with exact inputs & formula metadata for Stage 6B."""

    model_config = ConfigDict(allow_inf_nan=False)

    calculator_type: Literal["mosteller_bsa"] = "mosteller_bsa"
    formula: str = "sqrt((height_cm * weight_kg) / 3600.0)"
    height_cm: float = Field(gt=0.0)
    weight_kg: float = Field(gt=0.0)
    bsa_m2: float = Field(gt=0.0)
    flags: list[str] = Field(default_factory=list)
    discussion_cue: str


class CarboplatinCalvertResult(BaseModel):
    """Carboplatin Calvert AUC dose sanity check with exact inputs & formula metadata for Stage 6B."""

    model_config = ConfigDict(allow_inf_nan=False)

    calculator_type: Literal["carboplatin_calvert_auc"] = "carboplatin_calvert_auc"
    formula: str = "dose_mg = target_auc * (min(gfr_ml_min, 125.0) + 25.0)"
    target_auc: float = Field(gt=0.0)
    gfr_ml_min: float = Field(gt=0.0)
    gfr_cap_ml_min: float = Field(default=125.0, gt=0.0)
    effective_gfr_ml_min: float = Field(gt=0.0)
    gfr_capped: bool
    expected_dose_mg: float = Field(gt=0.0)
    prescribed_dose_mg: Optional[float] = Field(default=None, gt=0.0)
    dose_deviation_pct: Optional[float] = None
    dose_deviation_exceeds_15pct: bool = False
    flags: list[str] = Field(default_factory=list)
    discussion_cue: str


class NciOdwgHepaticResult(BaseModel):
    """NCI-ODWG hepatic dysfunction classification with exact inputs & formula metadata for Stage 6B."""

    model_config = ConfigDict(allow_inf_nan=False)

    calculator_type: Literal["nci_odwg_hepatic"] = "nci_odwg_hepatic"
    formula: str = (
        "Normal (TBIL<=ULN & AST<=ULN); Mild (TBIL<=ULN & AST>ULN or 1.0<TBIL/ULN<=1.5); "
        "Moderate (1.5<TBIL/ULN<=3.0); Severe (TBIL/ULN>3.0)"
    )
    total_bilirubin_mg_dl: float = Field(ge=0.0)
    tbil_uln_mg_dl: float = Field(gt=0.0)
    tbil_uln_ratio: float = Field(ge=0.0)
    ast_u_l: float = Field(ge=0.0)
    ast_uln_u_l: float = Field(gt=0.0)
    ast_uln_ratio: float = Field(ge=0.0)
    odwg_group: Literal["NORMAL", "MILD", "MODERATE", "SEVERE"]
    flags: list[str] = Field(default_factory=list)
    discussion_cue: str


class ChildPughResult(BaseModel):
    """Child-Pugh hepatic dysfunction score helper with exact inputs & point breakdown."""

    model_config = ConfigDict(allow_inf_nan=False)

    calculator_type: Literal["child_pugh"] = "child_pugh"
    total_bilirubin_mg_dl: float = Field(ge=0.0)
    albumin_g_dl: float = Field(gt=0.0)
    inr: float = Field(gt=0.0)
    ascites: Literal["none", "mild_moderate", "severe"]
    encephalopathy: Literal["none", "grade_1_2", "grade_3_4"]
    component_points: dict[str, int]
    total_score: int = Field(ge=5, le=15)
    child_pugh_class: Literal["A", "B", "C"]
    subjective_components_unverified: bool = False
    min_possible_score: Optional[int] = Field(default=None, ge=5, le=15)
    max_possible_score: Optional[int] = Field(default=None, ge=5, le=15)
    min_possible_class: Optional[Literal["A", "B", "C"]] = None
    max_possible_class: Optional[Literal["A", "B", "C"]] = None
    flags: list[str] = Field(default_factory=list)
    discussion_cue: str


class AlpFractionationHint(BaseModel):
    """ALP bone-vs-hepatic fractionation hint to prevent false DILI attribution."""

    model_config = ConfigDict(allow_inf_nan=False)

    flag_code: Literal["ALP_LIKELY_NON_HEPATIC_BONE_ORIGIN", "ALP_HEPATIC_OR_CHOLESTATIC_ORIGIN"]
    draw_date: Optional[date] = None
    alp_u_l: float
    alp_uln_u_l: float
    paired_ggt_u_l: Optional[float] = None
    paired_tbil_mg_dl: Optional[float] = None
    paired_alt_u_l: Optional[float] = None
    bone_metastasis_context: bool = False
    discussion_cue: str


class SteroidLabEffectFinding(BaseModel):
    """Flag for concurrent systemic corticosteroid therapy with WBC/ANC or glucose spikes."""

    model_config = ConfigDict(allow_inf_nan=False)

    flag_code: Literal[
        "STEROID_INDUCED_LEUKOCYTOSIS_POSSIBLE",
        "STEROID_INDUCED_HYPERGLYCEMIA_POSSIBLE",
    ]
    steroid_agents: list[str]
    analyte: str
    peak_value: float
    unit_canonical: str
    peak_date: Optional[date] = None
    discussion_cue: str


class GastricPhInteractionFinding(BaseModel):
    """Gastric-pH-dependent oral anticancer drug + acid-reducing agent interaction finding."""

    model_config = ConfigDict(allow_inf_nan=False)

    flag_code: Literal["GASTRIC_PH_TKI_INTERACTION"] = "GASTRIC_PH_TKI_INTERACTION"
    anticancer_drug: str
    acid_reducing_agent: str
    acid_reducing_class: Literal["ppi", "h2ra", "antacid"]
    severity: Literal["HIGH", "MODERATE", "LOW"]
    formulation_specific_caveat: bool = False
    mechanism: str
    spacing_guidance: str
    discussion_cue: str


class QtcBurdenAssessment(BaseModel):
    """Cumulative QTc-prolongation burden assessment across oncology/supportive drugs & electrolytes."""

    model_config = ConfigDict(allow_inf_nan=False)

    matched_known_drugs: list[str] = Field(default_factory=list)
    matched_conditional_drugs: list[str] = Field(default_factory=list)
    oncology_qtc_drugs: list[str] = Field(default_factory=list)
    supportive_qtc_drugs: list[str] = Field(default_factory=list)
    total_qtc_agents: int = Field(default=0, ge=0)
    potassium_meq_l: Optional[float] = None
    magnesium_mg_dl: Optional[float] = None
    corrected_calcium_mg_dl: Optional[float] = None
    baseline_qtc_ms: Optional[float] = None
    electrolyte_amplifiers: list[str] = Field(default_factory=list)
    risk_level: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"] = "LOW"
    flags: list[str] = Field(default_factory=list)
    discussion_cue: str


class HerbalOtcInterferenceFinding(BaseModel):
    """Herbal, dietary, or OTC supplement interference finding."""

    model_config = ConfigDict(allow_inf_nan=False)

    flag_code: str
    category: str
    matched_agent: str
    severity: Literal["HIGH", "MODERATE", "LOW"]
    parsed_dose_mg: Optional[float] = None
    paired_oncology_agents: list[str] = Field(default_factory=list)
    affected_lab_analytes: list[str] = Field(default_factory=list)
    mechanism: str
    discussion_cue: str


class PretreatmentScreeningAuditItem(BaseModel):
    """ASCO/NCCN/CPIC pre-treatment mandatory baseline safety screening audit item."""

    model_config = ConfigDict(allow_inf_nan=False)

    category: str
    guideline_authority: str
    triggered_by_drugs: list[str]
    required_tests: list[str]
    documented_tests: list[str] = Field(default_factory=list)
    missing_tests: list[str] = Field(default_factory=list)
    optional_recommended_tests: list[str] = Field(default_factory=list)
    optional_missing_tests: list[str] = Field(default_factory=list)
    status: Literal["DOCUMENTED", "PARTIALLY_DOCUMENTED", "MISSING_BASELINE_SCREENING"]
    severity: Literal["HIGH", "MODERATE", "INFO"]
    discussion_cue: str


class OncologyPharmacyCalculatorReport(BaseModel):
    """Top-level Wave 1 Stage 2A CTCAE, clinical calculator, pharmacy & screening forensics report."""

    model_config = ConfigDict(allow_inf_nan=False)

    ctcae_series: dict[str, CtcaeSeriesSummary] = Field(default_factory=dict)
    ctcae_high_grade_events: list[CtcaeLabGradeRecord] = Field(default_factory=list)
    corrected_calcium: Optional[CorrectedCalciumResult] = None
    corrected_calcium_series: list[CorrectedCalciumResult] = Field(default_factory=list)
    cockcroft_gault_crcl: Optional[CockcroftGaultResult] = None
    mosteller_bsa: Optional[MostellerBsaResult] = None
    carboplatin_calvert_checks: list[CarboplatinCalvertResult] = Field(default_factory=list)
    nci_odwg_hepatic: Optional[NciOdwgHepaticResult] = None
    child_pugh: Optional[ChildPughResult] = None
    alp_fractionation_hint: Optional[AlpFractionationHint] = None
    steroid_lab_effects: list[SteroidLabEffectFinding] = Field(default_factory=list)
    gastric_ph_interactions: list[GastricPhInteractionFinding] = Field(default_factory=list)
    qtc_burden: QtcBurdenAssessment
    herbal_otc_interferences: list[HerbalOtcInterferenceFinding] = Field(default_factory=list)
    pretreatment_screenings: list[PretreatmentScreeningAuditItem] = Field(default_factory=list)
    summary_flags: list[str] = Field(default_factory=list)
    discussion_cues: list[str] = Field(default_factory=list)


# -----------------------------------------------------------------------------
# 1. CTCAE v5.0/v6.0 Lab Auto-Grading (14 Core Analytes)
# -----------------------------------------------------------------------------


def _resolve_ctcae_analyte(name: str) -> Optional[str]:
    low = re.sub(r"\s+", " ", (name or "").strip()).lower()
    if not low:
        return None
    if low in _CTCAE_ANALYTE_ALIASES:
        return _CTCAE_ANALYTE_ALIASES[low]
    stripped = _strip_raw_series_noise(name).strip().lower()
    return _CTCAE_ANALYTE_ALIASES.get(stripped)


def _normalize_ctcae_value(
    canonical_analyte: str,
    value_num: Optional[float],
    raw_unit: Optional[str],
) -> Optional[float]:
    """Convert numeric draw value to the canonical CTCAE unit (fail-closed on unknown units)."""
    if value_num is None or isinstance(value_num, bool) or not math.isfinite(float(value_num)):
        return None
    val = float(value_num)
    spec = CTCAE_DEFAULT_BOUNDS.get(canonical_analyte)
    if spec is None:
        return None
    target_unit = spec[2]
    u_low = _norm_unit_token(raw_unit)
    t_low = _norm_unit_token(target_unit)
    if not u_low or u_low == t_low:
        return val

    if canonical_analyte in {"ANC", "Platelets"}:
        if u_low in _THOUSAND_COUNT_UNITS:
            return round(val * 1000.0, 4)
        if u_low in {"/ul", "cells/ul", "cells/mm3", "/mm3", "/mm^3", "/cmm", "1/ul", "10^6/l", "10*6/l", "x10^6/l", "x10e6/l"}:
            return val
        return None

    if canonical_analyte == "Hemoglobin":
        if u_low in {"g/dl", "gm/dl", "g/100ml"}:
            return val
        if u_low in {"g/l", "gm/l"}:
            return round(val / 10.0, 4)
        return None

    if canonical_analyte in {"ALT", "AST", "ALP"}:
        if u_low in {"u/l", "iu/l", "units/l"}:
            return val
        return None

    if canonical_analyte == "Total_Bilirubin":
        if u_low in {"mg/dl", "mg/100ml"}:
            return val
        if u_low in {"umol/l", "mcmol/l", "micromol/l", "micromoles/l"}:
            return round(val / 17.104, 4)
        return None

    if canonical_analyte == "Creatinine":
        if u_low in {"mg/dl", "mg/100ml"}:
            return val
        if u_low in {"umol/l", "mcmol/l", "micromol/l", "micromoles/l"}:
            return round(val / 88.4, 4)
        return None

    if canonical_analyte in {"Potassium", "Sodium"}:
        if u_low in {"mmol/l", "meq/l"}:
            return val
        return None

    if canonical_analyte == "Calcium":
        if u_low in {"mg/dl", "mg/100ml"}:
            return val
        if u_low in {"mmol/l", "mmol/liter"}:
            return round(val * 4.008, 4)
        if u_low in {"meq/l"}:
            return round(val * 2.004, 4)
        return None

    if canonical_analyte == "Magnesium":
        if u_low in {"mg/dl", "mg/100ml"}:
            return val
        if u_low in {"mmol/l", "mmol/liter"}:
            return round(val * 2.4305, 4)
        if u_low in {"meq/l"}:
            return round(val * 1.2153, 4)
        return None

    if canonical_analyte == "Glucose":
        if u_low in {"mg/dl", "mg/100ml"}:
            return val
        if u_low in {"mmol/l", "mmol/liter"}:
            return round(val * 18.0182, 4)
        return None

    if canonical_analyte == "TSH":
        if u_low in {"miu/l", "uiu/ml", "mu/l", "uu/ml", "mciu/ml"}:
            return val
        return None

    if canonical_analyte == "Albumin":
        if u_low in {"g/dl", "gm/dl", "g/100ml"}:
            return val
        if u_low in {"g/l", "gm/l"}:
            return round(val / 10.0, 4)
        return None

    if canonical_analyte in {"WBC", "ALC"}:
        if u_low in _THOUSAND_COUNT_UNITS:
            return val
        if u_low in {"/ul", "cells/ul", "cells/mm3", "/mm3", "/mm^3", "/cmm", "1/ul", "10^6/l"}:
            return round(val / 1000.0, 4)
        return None

    if canonical_analyte == "Lipase":
        if u_low in {"u/l", "iu/l", "units/l"}:
            return val
        return None

    if canonical_analyte == "Phosphate":
        if u_low in {"mg/dl", "mg/100ml"}:
            return val
        if u_low in {"mmol/l", "mmol/liter"}:
            return round(val * 3.097, 4)
        return None

    return _normalize_value_to_unit(canonical_analyte, val, raw_unit, target_unit)


def _normalize_ctcae_bound(
    canonical_analyte: str,
    bound_val: Optional[float],
    raw_unit: Optional[str],
) -> Optional[float]:
    if bound_val is None or isinstance(bound_val, bool) or not math.isfinite(float(bound_val)):
        return None
    val = float(bound_val)
    u_low = _norm_unit_token(raw_unit)
    # Guard against already-converted /uL bounds passed alongside K/uL draw units
    if canonical_analyte == "ANC" and u_low in _THOUSAND_COUNT_UNITS and val >= 100.0:
        return val
    if canonical_analyte == "Platelets" and u_low in _THOUSAND_COUNT_UNITS and val >= 1000.0:
        return val
    return _normalize_ctcae_value(canonical_analyte, val, raw_unit)


def _extract_leading_comparator(raw_str: str) -> tuple[Optional[str], Optional[float]]:
    m = re.match(r"^\s*([<>]=?|≤|≥)\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\b", raw_str or "")
    if not m:
        return None, None
    comp = m.group(1)
    if comp == "≤":
        comp = "<="
    elif comp == "≥":
        comp = ">="
    return comp, _coerce_optional_float(m.group(2).replace(",", ""))


def grade_ctcae_lab_draw(
    analyte: str,
    draw_or_value: LabDraw | Mapping[str, Any] | float | int | str,
    *,
    unit: Optional[str] = None,
    draw_date: Optional[date] = None,
    ref_low: Optional[float] = None,
    ref_high: Optional[float] = None,
    albumin_g_dl: Optional[float] = None,
    baseline_value: Optional[float] = None,
    comparator: Optional[str] = None,
    cap_biochemical_tsh_grade: bool = False,
    source_id: Optional[str] = None,
) -> Optional[CtcaeLabGradeRecord]:
    """Deterministically grade a single lab draw under CTCAE v5.0/v6.0 across 19 analytes.

    Honors per-draw reference ULN/LLN first when present; uses clean clinical defaults otherwise.
    For Calcium, automatically computes and grades albumin-corrected calcium when paired
    ``albumin_g_dl < 4.0 g/dL`` is supplied. Honors ``>`` / ``<`` comparators at CTCAE cutoffs.
    """
    canon = _resolve_ctcae_analyte(analyte)
    if canon is None:
        return None

    raw_val: Any
    inferred_unit = unit
    inferred_date = draw_date
    inferred_low = ref_low
    inferred_high = ref_high
    inferred_alb = albumin_g_dl
    inferred_src = source_id
    inferred_comp = comparator
    pre_analytical_suspected = False

    if isinstance(draw_or_value, LabDraw):
        raw_val = draw_or_value.value_num
        if inferred_comp is None:
            inferred_comp = getattr(draw_or_value, "comparator", None)
        if inferred_comp is None and draw_or_value.value_raw:
            c_parsed, n_parsed = _extract_leading_comparator(draw_or_value.value_raw)
            if c_parsed:
                inferred_comp = c_parsed
                if raw_val is None:
                    raw_val = n_parsed
        if canon == "Potassium" and re.search(r"\bhemoly", f"{draw_or_value.value_raw} {draw_or_value.abnormal_flag or ''}", re.IGNORECASE):
            pre_analytical_suspected = True
        if inferred_unit is None:
            inferred_unit = draw_or_value.unit_canonical
        if inferred_date is None:
            inferred_date = draw_or_value.draw_date
        if inferred_src is None:
            inferred_src = draw_or_value.raw_series_id
        d_lo, d_hi = _lookup_draw_ref_bounds(draw_or_value)
        if inferred_low is None:
            inferred_low = d_lo
        if inferred_high is None:
            inferred_high = d_hi
    elif isinstance(draw_or_value, Mapping):
        raw_val = (
            draw_or_value.get("value_num")
            if draw_or_value.get("value_num") is not None
            else (
                draw_or_value.get("number")
                if draw_or_value.get("number") is not None
                else draw_or_value.get("value")
            )
        )
        if inferred_comp is None and draw_or_value.get("comparator"):
            inferred_comp = str(draw_or_value["comparator"]).strip()
        if isinstance(raw_val, str) and any(raw_val.lstrip().startswith(p) for p in ("<", ">", "≤", "≥")):
            c_parsed, n_parsed = _extract_leading_comparator(raw_val)
            if c_parsed and n_parsed is not None:
                inferred_comp = inferred_comp or c_parsed
                raw_val = n_parsed
        if inferred_unit is None:
            inferred_unit = str(
                draw_or_value.get("unit_canonical") or draw_or_value.get("unit") or ""
            ).strip() or None
        if inferred_date is None:
            dt_raw = draw_or_value.get("draw_date") or draw_or_value.get("at") or draw_or_value.get("date")
            if dt_raw is not None:
                try:
                    inferred_date = parse_lab_date(dt_raw)
                except (TypeError, ValueError):
                    inferred_date = None
        if inferred_src is None and draw_or_value.get("raw_series_id"):
            inferred_src = str(draw_or_value["raw_series_id"])
        d_lo, d_hi = _lookup_draw_ref_bounds(draw_or_value)
        if inferred_low is None:
            inferred_low = d_lo
        if inferred_high is None:
            inferred_high = d_hi
        if inferred_alb is None and draw_or_value.get("albumin_g_dl") is not None:
            inferred_alb = _coerce_optional_float(draw_or_value.get("albumin_g_dl"))
    elif isinstance(draw_or_value, str):
        c_parsed, n_parsed = _extract_leading_comparator(draw_or_value)
        if c_parsed and n_parsed is not None:
            inferred_comp = inferred_comp or c_parsed
            raw_val = n_parsed
        else:
            raw_val = draw_or_value
    else:
        raw_val = draw_or_value

    if inferred_comp not in {"<", "<=", ">", ">="}:
        inferred_comp = None

    val_num = _coerce_optional_float(raw_val)
    if val_num is None or val_num < 0.0:
        return None

    measured = _normalize_ctcae_value(canon, val_num, inferred_unit)
    if measured is None or measured < 0.0:
        return None

    def_lln, def_uln, target_unit = CTCAE_DEFAULT_BOUNDS[canon]
    # Distinguish random / non-fasting glucose ULN (140 mg/dL) from fasting glucose (100 mg/dL)
    if canon == "Glucose" and re.search(r"\b(?:random|non[- ]?fasting)\b", analyte or "", re.IGNORECASE):
        def_uln = 140.0
    conv_low = _normalize_ctcae_bound(canon, _coerce_optional_float(inferred_low), inferred_unit)
    conv_high = _normalize_ctcae_bound(canon, _coerce_optional_float(inferred_high), inferred_unit)

    has_valid_high = conv_high is not None and conv_high > 0.0
    has_valid_low = conv_low is not None and conv_low > 0.0
    has_per_draw_bound = has_valid_low or has_valid_high
    lln = conv_low if has_valid_low else def_lln
    uln = conv_high if has_valid_high else def_uln
    ref_source: Literal["per_draw", "default"] = "per_draw" if has_per_draw_bound else "default"

    eff_val = measured
    used_alb_corr = False
    paired_alb_clean: Optional[float] = None
    clinical_note = ""

    if canon == "Calcium" and inferred_alb is not None:
        alb_clean = _coerce_optional_float(inferred_alb)
        if alb_clean is not None and alb_clean > 0.0:
            paired_alb_clean = alb_clean
            if alb_clean < 4.0:
                eff_val = round(measured + 0.8 * (4.0 - alb_clean), 4)
                used_alb_corr = True
                if lln is not None and measured < lln <= eff_val and (uln is None or eff_val <= uln):
                    clinical_note = (
                        f"PSEUDOHYPOCALCEMIA_LIKELY: measured Ca {measured:g} mg/dL < LLN ({lln:g}), "
                        f"but albumin-corrected Ca is {eff_val:g} mg/dL (albumin {alb_clean:g} g/dL)."
                    )
                elif uln is not None and measured <= uln < eff_val:
                    clinical_note = (
                        f"Albumin correction unmasked hypercalcemia: measured Ca {measured:g} mg/dL, "
                        f"corrected Ca {eff_val:g} mg/dL (albumin {alb_clean:g} g/dL)."
                    )

    # Apply tiny epsilon shift ONLY for strict inequality comparators (e.g. ">7.0" -> > 7.0 Grade 4; "<500" -> < 500 Grade 4)
    cmp_val = eff_val
    if inferred_comp == ">":
        cmp_val = eff_val + 1e-4 * max(1.0, eff_val)
    elif inferred_comp == "<":
        cmp_val = max(0.0, eff_val - 1e-4 * max(1.0, eff_val))

    base_val_norm: Optional[float] = None
    if baseline_value is not None:
        base_val_norm = _normalize_ctcae_value(canon, _coerce_optional_float(baseline_value), inferred_unit)

    grade = 0
    direction: Literal["NORMAL", "HIGH", "LOW"] = "NORMAL"
    ctcae_term = f"{canon}: within reference limits"
    threshold_rule = "Within reference limits (Grade 0)"
    biochemical_screen_only = False
    official_v5_biochem_grade: Optional[int] = None

    if canon == "ANC":
        assert lln is not None
        if cmp_val < 500.0:
            grade, direction = 4, "LOW"
            ctcae_term = "Neutrophil count decreased"
            threshold_rule = "ANC < 500 /uL (CTCAE Grade 4)"
        elif cmp_val < 1000.0:
            grade, direction = 3, "LOW"
            ctcae_term = "Neutrophil count decreased"
            threshold_rule = "500 <= ANC < 1000 /uL (CTCAE Grade 3)"
        elif cmp_val < 1500.0:
            grade, direction = 2, "LOW"
            ctcae_term = "Neutrophil count decreased"
            threshold_rule = "1000 <= ANC < 1500 /uL (CTCAE Grade 2)"
        elif cmp_val < lln:
            grade, direction = 1, "LOW"
            ctcae_term = "Neutrophil count decreased"
            threshold_rule = f"1500 <= ANC < LLN ({lln:g} /uL) (CTCAE Grade 1)"

    elif canon == "Platelets":
        assert lln is not None
        if cmp_val < 25000.0:
            grade, direction = 4, "LOW"
            ctcae_term = "Platelet count decreased"
            threshold_rule = "Platelets < 25,000 /uL (CTCAE Grade 4)"
        elif cmp_val < 50000.0:
            grade, direction = 3, "LOW"
            ctcae_term = "Platelet count decreased"
            threshold_rule = "25,000 <= Platelets < 50,000 /uL (CTCAE Grade 3)"
        elif cmp_val < 75000.0:
            grade, direction = 2, "LOW"
            ctcae_term = "Platelet count decreased"
            threshold_rule = "50,000 <= Platelets < 75,000 /uL (CTCAE Grade 2)"
        elif cmp_val < lln:
            grade, direction = 1, "LOW"
            ctcae_term = "Platelet count decreased"
            threshold_rule = f"75,000 <= Platelets < LLN ({lln:g} /uL) (CTCAE Grade 1)"

    elif canon == "Hemoglobin":
        assert lln is not None
        if cmp_val < 8.0:
            grade, direction = 3, "LOW"
            ctcae_term = "Anemia"
            threshold_rule = "Hgb < 8.0 g/dL (CTCAE Grade 3; Grade 4 is clinical life-threatening status)"
            if cmp_val < 6.5:
                clinical_note = (
                    "Severe anemia (<6.5 g/dL); CTCAE Grade 4 depends on life-threatening hemodynamic status."
                )
        elif cmp_val < 10.0:
            grade, direction = 2, "LOW"
            ctcae_term = "Anemia"
            threshold_rule = "8.0 <= Hgb < 10.0 g/dL (CTCAE Grade 2)"
        elif cmp_val < lln:
            grade, direction = 1, "LOW"
            ctcae_term = "Anemia"
            threshold_rule = f"10.0 <= Hgb < LLN ({lln:g} g/dL) (CTCAE Grade 1)"

    elif canon in {"ALT", "AST"}:
        assert uln is not None and uln > 0.0
        term = "Alanine aminotransferase increased" if canon == "ALT" else "Aspartate aminotransferase increased"
        if base_val_norm is not None and base_val_norm > uln:
            ratio = cmp_val / base_val_norm
            if ratio > 20.0:
                grade, direction, ctcae_term = 4, "HIGH", term
                threshold_rule = f"{canon} > 20.0x abnormal baseline ({base_val_norm:g} U/L) (CTCAE Grade 4)"
            elif ratio > 5.0:
                grade, direction, ctcae_term = 3, "HIGH", term
                threshold_rule = f"{canon} > 5.0-20.0x abnormal baseline ({base_val_norm:g} U/L) (CTCAE Grade 3)"
            elif ratio > 3.0:
                grade, direction, ctcae_term = 2, "HIGH", term
                threshold_rule = f"{canon} > 3.0-5.0x abnormal baseline ({base_val_norm:g} U/L) (CTCAE Grade 2)"
            elif ratio >= 1.5:
                grade, direction, ctcae_term = 1, "HIGH", term
                threshold_rule = f"{canon} 1.5-3.0x abnormal baseline ({base_val_norm:g} U/L) (CTCAE Grade 1)"
        elif cmp_val > uln:
            ratio = cmp_val / uln
            if ratio > 20.0:
                grade, direction, ctcae_term = 4, "HIGH", term
                threshold_rule = f"{canon} > 20.0x ULN ({uln:g} U/L) (CTCAE Grade 4)"
            elif ratio > 5.0:
                grade, direction, ctcae_term = 3, "HIGH", term
                threshold_rule = f"{canon} > 5.0-20.0x ULN ({uln:g} U/L) (CTCAE Grade 3)"
            elif ratio > 3.0:
                grade, direction, ctcae_term = 2, "HIGH", term
                threshold_rule = f"{canon} > 3.0-5.0x ULN ({uln:g} U/L) (CTCAE Grade 2)"
            else:
                grade, direction, ctcae_term = 1, "HIGH", term
                threshold_rule = f"{canon} > ULN ({uln:g} U/L) to 3.0x ULN (CTCAE Grade 1)"

    elif canon == "ALP":
        assert uln is not None and uln > 0.0
        term = "Alkaline phosphatase increased"
        if base_val_norm is not None and base_val_norm > uln:
            ratio = cmp_val / base_val_norm
            if ratio > 20.0:
                grade, direction, ctcae_term = 4, "HIGH", term
                threshold_rule = f"ALP > 20.0x abnormal baseline ({base_val_norm:g} U/L) (CTCAE Grade 4)"
            elif ratio > 5.0:
                grade, direction, ctcae_term = 3, "HIGH", term
                threshold_rule = f"ALP > 5.0-20.0x abnormal baseline ({base_val_norm:g} U/L) (CTCAE Grade 3)"
            elif ratio > 2.5:
                grade, direction, ctcae_term = 2, "HIGH", term
                threshold_rule = f"ALP > 2.5-5.0x abnormal baseline ({base_val_norm:g} U/L) (CTCAE Grade 2)"
            elif ratio >= 2.0:
                grade, direction, ctcae_term = 1, "HIGH", term
                threshold_rule = f"ALP 2.0-2.5x abnormal baseline ({base_val_norm:g} U/L) (CTCAE Grade 1)"
        elif cmp_val > uln:
            ratio = cmp_val / uln
            ctcae_term = term
            direction = "HIGH"
            if ratio > 20.0:
                grade = 4
                threshold_rule = f"ALP > 20.0x ULN ({uln:g} U/L) (CTCAE Grade 4)"
            elif ratio > 5.0:
                grade = 3
                threshold_rule = f"ALP > 5.0-20.0x ULN ({uln:g} U/L) (CTCAE Grade 3)"
            elif ratio > 2.5:
                grade = 2
                threshold_rule = f"ALP > 2.5-5.0x ULN ({uln:g} U/L) (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"ALP > ULN ({uln:g} U/L) to 2.5x ULN (CTCAE Grade 1)"

    elif canon == "Total_Bilirubin":
        assert uln is not None and uln > 0.0
        term = "Blood bilirubin increased"
        if base_val_norm is not None and base_val_norm > uln:
            ratio = cmp_val / base_val_norm
            if ratio > 10.0:
                grade, direction, ctcae_term = 4, "HIGH", term
                threshold_rule = f"TBIL > 10.0x abnormal baseline ({base_val_norm:g} mg/dL) (CTCAE Grade 4)"
            elif ratio > 3.0:
                grade, direction, ctcae_term = 3, "HIGH", term
                threshold_rule = f"TBIL > 3.0-10.0x abnormal baseline ({base_val_norm:g} mg/dL) (CTCAE Grade 3)"
            elif ratio > 1.5:
                grade, direction, ctcae_term = 2, "HIGH", term
                threshold_rule = f"TBIL > 1.5-3.0x abnormal baseline ({base_val_norm:g} mg/dL) (CTCAE Grade 2)"
            elif ratio > 1.0:
                grade, direction, ctcae_term = 1, "HIGH", term
                threshold_rule = f"TBIL > 1.0-1.5x abnormal baseline ({base_val_norm:g} mg/dL) (CTCAE Grade 1)"
        elif cmp_val > uln:
            ratio = cmp_val / uln
            ctcae_term = term
            direction = "HIGH"
            if ratio > 10.0:
                grade = 4
                threshold_rule = f"TBIL > 10.0x ULN ({uln:g} mg/dL) (CTCAE Grade 4)"
            elif ratio > 3.0:
                grade = 3
                threshold_rule = f"TBIL > 3.0-10.0x ULN ({uln:g} mg/dL) (CTCAE Grade 3)"
            elif ratio > 1.5:
                grade = 2
                threshold_rule = f"TBIL > 1.5-3.0x ULN ({uln:g} mg/dL) (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"TBIL > ULN ({uln:g} mg/dL) to 1.5x ULN (CTCAE Grade 1)"

    elif canon == "Creatinine":
        assert uln is not None and uln > 0.0
        uln_grade = 0
        uln_rule = ""
        if cmp_val > uln:
            ratio = cmp_val / uln
            if ratio > 6.0:
                uln_grade = 4
                uln_rule = f"Creatinine > 6.0x ULN ({uln:g} mg/dL) (CTCAE Grade 4)"
            elif ratio > 3.0:
                uln_grade = 3
                uln_rule = f"Creatinine > 3.0-6.0x ULN ({uln:g} mg/dL) (CTCAE Grade 3)"
            elif ratio > 1.5:
                uln_grade = 2
                uln_rule = f"Creatinine > 1.5-3.0x ULN ({uln:g} mg/dL) (CTCAE Grade 2)"
            else:
                uln_grade = 1
                uln_rule = f"Creatinine > ULN ({uln:g} mg/dL) to 1.5x ULN (CTCAE Grade 1)"

        base_grade = 0
        base_rule = ""
        if base_val_norm is not None and base_val_norm > 0.0:
            b_ratio = cmp_val / base_val_norm
            if b_ratio > 3.0:
                base_grade = 3
                base_rule = f"Creatinine > 3.0x baseline ({base_val_norm:g} mg/dL) (CTCAE Grade 3)"
            elif b_ratio > 1.5:
                base_grade = 2
                base_rule = f"Creatinine > 1.5-3.0x baseline ({base_val_norm:g} mg/dL) (CTCAE Grade 2)"

        if max(uln_grade, base_grade) > 0:
            direction = "HIGH"
            ctcae_term = "Creatinine increased"
            if base_grade > uln_grade:
                grade, threshold_rule = base_grade, base_rule
            else:
                grade, threshold_rule = uln_grade, uln_rule

    elif canon == "Potassium":
        assert lln is not None and uln is not None
        if cmp_val > uln:
            direction = "HIGH"
            ctcae_term = "Hyperkalemia"
            if cmp_val > 7.0:
                grade = 4
                threshold_rule = "K+ > 7.0 mmol/L (CTCAE Grade 4)"
            elif cmp_val > 6.0:
                grade = 3
                threshold_rule = "6.0 < K+ <= 7.0 mmol/L (CTCAE Grade 3)"
            elif cmp_val > 5.5:
                grade = 2
                threshold_rule = "5.5 < K+ <= 6.0 mmol/L (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"ULN ({uln:g}) < K+ <= 5.5 mmol/L (CTCAE Grade 1)"
        elif cmp_val < lln:
            direction = "LOW"
            ctcae_term = "Hypokalemia"
            if cmp_val < 2.5:
                grade = 4
                threshold_rule = "K+ < 2.5 mmol/L (CTCAE Grade 4)"
            elif cmp_val < 3.0:
                grade = 3
                threshold_rule = "2.5 <= K+ < 3.0 mmol/L (CTCAE Grade 3)"
            else:
                grade = 1
                threshold_rule = f"3.0 <= K+ < LLN ({lln:g} mmol/L) (CTCAE Grade 1 asymptomatic; Grade 2 if symptomatic/intervention indicated)"

    elif canon == "Sodium":
        assert lln is not None and uln is not None
        if cmp_val > uln:
            direction = "HIGH"
            ctcae_term = "Hypernatremia"
            if cmp_val > 160.0:
                grade = 4
                threshold_rule = "Na+ > 160 mmol/L (CTCAE Grade 4)"
            elif cmp_val > 155.0:
                grade = 3
                threshold_rule = "155 < Na+ <= 160 mmol/L (CTCAE Grade 3)"
            elif cmp_val > 150.0:
                grade = 2
                threshold_rule = "150 < Na+ <= 155 mmol/L (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"ULN ({uln:g}) < Na+ <= 150 mmol/L (CTCAE Grade 1)"
        elif cmp_val < lln:
            direction = "LOW"
            ctcae_term = "Hyponatremia"
            if cmp_val < 120.0:
                grade = 4
                threshold_rule = "Na+ < 120 mmol/L (CTCAE Grade 4)"
            elif cmp_val < 125.0:
                grade = 3
                threshold_rule = "120 <= Na+ < 125 mmol/L (CTCAE Grade 3)"
            elif cmp_val < 130.0:
                grade = 2
                threshold_rule = "125 <= Na+ < 130 mmol/L (CTCAE Grade 2 asymptomatic; Grade 3 if symptomatic)"
            else:
                grade = 1
                threshold_rule = f"130 <= Na+ < LLN ({lln:g} mmol/L) (CTCAE Grade 1)"

    elif canon == "Calcium":
        assert lln is not None and uln is not None
        ca_label = "Corrected Ca" if used_alb_corr else "Serum Ca"
        if cmp_val > uln:
            direction = "HIGH"
            ctcae_term = "Hypercalcemia"
            if cmp_val > 13.5:
                grade = 4
                threshold_rule = f"{ca_label} > 13.5 mg/dL (CTCAE Grade 4)"
            elif cmp_val > 12.5:
                grade = 3
                threshold_rule = f"12.5 < {ca_label} <= 13.5 mg/dL (CTCAE Grade 3)"
            elif cmp_val > 11.5:
                grade = 2
                threshold_rule = f"11.5 < {ca_label} <= 12.5 mg/dL (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"ULN ({uln:g}) < {ca_label} <= 11.5 mg/dL (CTCAE Grade 1)"
        elif cmp_val < lln:
            direction = "LOW"
            ctcae_term = "Hypocalcemia"
            if cmp_val < 6.0:
                grade = 4
                threshold_rule = f"{ca_label} < 6.0 mg/dL (CTCAE Grade 4)"
            elif cmp_val < 7.0:
                grade = 3
                threshold_rule = f"6.0 <= {ca_label} < 7.0 mg/dL (CTCAE Grade 3)"
            elif cmp_val < 8.0:
                grade = 2
                threshold_rule = f"7.0 <= {ca_label} < 8.0 mg/dL (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"8.0 <= {ca_label} < LLN ({lln:g} mg/dL) (CTCAE Grade 1)"

    elif canon == "Magnesium":
        assert lln is not None and uln is not None
        if cmp_val > uln:
            direction = "HIGH"
            ctcae_term = "Hypermagnesemia"
            if cmp_val > 8.0:
                grade = 4
                threshold_rule = "Mg > 8.0 mg/dL (CTCAE Grade 4)"
            elif cmp_val > 3.0:
                grade = 3
                threshold_rule = "3.0 < Mg <= 8.0 mg/dL (CTCAE Grade 3; CTCAE has no Grade 2 hypermagnesemia)"
            else:
                grade = 1
                threshold_rule = f"ULN ({uln:g}) < Mg <= 3.0 mg/dL (CTCAE Grade 1)"
        elif cmp_val < lln:
            direction = "LOW"
            ctcae_term = "Hypomagnesemia"
            if cmp_val < 0.7:
                grade = 4
                threshold_rule = "Mg < 0.7 mg/dL (CTCAE Grade 4)"
            elif cmp_val < 0.9:
                grade = 3
                threshold_rule = "0.7 <= Mg < 0.9 mg/dL (CTCAE Grade 3)"
            elif cmp_val < 1.2:
                grade = 2
                threshold_rule = "0.9 <= Mg < 1.2 mg/dL (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"1.2 <= Mg < LLN ({lln:g} mg/dL) (CTCAE Grade 1)"

    elif canon == "Glucose":
        assert lln is not None and uln is not None
        if cmp_val > uln:
            direction = "HIGH"
            ctcae_term = "Hyperglycemia"
            if cmp_val > 500.0:
                grade = 4
                threshold_rule = "Glucose > 500 mg/dL (CTCAE lab Grade 4)"
            elif cmp_val > 250.0:
                grade = 3
                threshold_rule = "250 < Glucose <= 500 mg/dL (CTCAE lab Grade 3)"
            elif cmp_val > 160.0:
                grade = 2
                threshold_rule = "160 < Glucose <= 250 mg/dL (CTCAE lab Grade 2)"
            else:
                grade = 1
                threshold_rule = f"ULN ({uln:g}) < Glucose <= 160 mg/dL (CTCAE lab Grade 1)"
            clinical_note = (
                "Lab-threshold hyperglycemia screen (CTCAE/SOLAR-1); final clinical CTCAE grade also "
                "incorporates fasting status, ketoacidosis, and clinical intervention."
            )
        elif cmp_val < lln:
            direction = "LOW"
            ctcae_term = "Hypoglycemia"
            if cmp_val < 30.0:
                grade = 4
                threshold_rule = "Glucose < 30 mg/dL (CTCAE Grade 4)"
            elif cmp_val < 40.0:
                grade = 3
                threshold_rule = "30 <= Glucose < 40 mg/dL (CTCAE Grade 3)"
            elif cmp_val < 55.0:
                grade = 2
                threshold_rule = "40 <= Glucose < 55 mg/dL (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"55 <= Glucose < LLN ({lln:g} mg/dL) (CTCAE Grade 1)"

    elif canon == "TSH":
        assert lln is not None and uln is not None
        biochemical_screen_only = True
        official_v5_biochem_grade = 0
        if cmp_val > uln:
            direction = "HIGH"
            official_v5_biochem_grade = 1
            if cap_biochemical_tsh_grade:
                ctcae_term = "Blood TSH increased"
                grade = 2 if cmp_val > 10.0 else 1
                threshold_rule = (
                    f"TSH > 10.0 mIU/L (official CTCAE v5.0 biochemical-only cap Grade <=2; ULN {uln:g})"
                    if cmp_val > 10.0
                    else f"ULN ({uln:g}) < TSH <= 10.0 mIU/L (CTCAE v5.0 Grade 1 Blood TSH increased)"
                )
            else:
                ctcae_term = "TSH elevated (hypothyroidism screen)"
                if cmp_val > 20.0:
                    grade = 3
                    threshold_rule = f"TSH > 20.0 mIU/L (marked biochemical elevation; ULN {uln:g})"
                elif cmp_val > 10.0:
                    grade = 2
                    threshold_rule = f"10.0 < TSH <= 20.0 mIU/L (overt biochemical elevation; ULN {uln:g})"
                else:
                    grade = 1
                    threshold_rule = f"ULN ({uln:g}) < TSH <= 10.0 mIU/L (mild/subclinical biochemical elevation)"
            clinical_note = (
                "Biochemical TSH screen (official CTCAE v5.0 'Blood TSH increased' is Grade 1 biochemical; "
                "Grades 2-4 'Hypothyroidism' require clinical symptom/ADL assessment alongside Free T4)."
            )
        elif cmp_val < lln:
            direction = "LOW"
            ctcae_term = "TSH suppressed (hyperthyroidism / thyroiditis screen)"
            if cmp_val < 0.1:
                grade = 2
                official_v5_biochem_grade = 2
                threshold_rule = f"TSH < 0.1 mIU/L (markedly suppressed; LLN {lln:g})"
            else:
                grade = 1
                official_v5_biochem_grade = 1
                threshold_rule = f"0.1 <= TSH < LLN ({lln:g} mIU/L) (mildly suppressed)"
            clinical_note = (
                "Biochemical suppressed TSH screen; correlate with Free T4/T3, ICI biphasic thyroiditis, "
                "and potential high-dose biotin immunoassay interference."
            )

    elif canon == "Albumin":
        assert lln is not None
        if cmp_val < lln:
            direction = "LOW"
            ctcae_term = "Hypoalbuminemia"
            if cmp_val < 2.0:
                grade = 3
                threshold_rule = "Albumin < 2.0 g/dL (CTCAE Grade 3; Grade 4 requires life-threatening consequences)"
            elif cmp_val < 3.0:
                grade = 2
                threshold_rule = "2.0 <= Albumin < 3.0 g/dL (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"3.0 <= Albumin < LLN ({lln:g} g/dL) (CTCAE Grade 1)"

    elif canon == "WBC":
        assert lln is not None
        if cmp_val < lln:
            direction = "LOW"
            ctcae_term = "White blood cell decreased"
            if cmp_val < 1.0:
                grade = 4
                threshold_rule = "WBC < 1.0 K/uL (CTCAE Grade 4)"
            elif cmp_val < 2.0:
                grade = 3
                threshold_rule = "1.0 <= WBC < 2.0 K/uL (CTCAE Grade 3)"
            elif cmp_val < 3.0:
                grade = 2
                threshold_rule = "2.0 <= WBC < 3.0 K/uL (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"3.0 <= WBC < LLN ({lln:g} K/uL) (CTCAE Grade 1)"
        elif cmp_val > 100.0:
            direction = "HIGH"
            ctcae_term = "Leukocytosis"
            grade = 3
            threshold_rule = "WBC > 100.0 K/uL (CTCAE v5.0 Grade 3 leukocytosis)"

    elif canon == "ALC":
        assert lln is not None
        if cmp_val < lln:
            direction = "LOW"
            ctcae_term = "Lymphocyte count decreased"
            if cmp_val < 0.2:
                grade = 4
                threshold_rule = "ALC < 0.2 K/uL (<200 /uL) (CTCAE Grade 4)"
            elif cmp_val < 0.5:
                grade = 3
                threshold_rule = "0.2 <= ALC < 0.5 K/uL (200-499 /uL) (CTCAE Grade 3)"
            elif cmp_val < 0.8:
                grade = 2
                threshold_rule = "0.5 <= ALC < 0.8 K/uL (500-799 /uL) (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"0.8 <= ALC < LLN ({lln:g} K/uL) (CTCAE Grade 1)"

    elif canon == "Lipase":
        assert uln is not None and uln > 0.0
        if cmp_val > uln:
            ratio = cmp_val / uln
            direction = "HIGH"
            ctcae_term = "Lipase increased"
            if ratio > 5.0:
                grade = 4
                threshold_rule = f"Lipase > 5.0x ULN ({uln:g} U/L) (CTCAE Grade 4)"
            elif ratio > 2.0:
                grade = 3
                threshold_rule = f"Lipase > 2.0-5.0x ULN ({uln:g} U/L) (CTCAE Grade 3; Grade 2 if asymptomatic without pancreatitis)"
            elif ratio > 1.5:
                grade = 2
                threshold_rule = f"Lipase > 1.5-2.0x ULN ({uln:g} U/L) (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"Lipase > ULN ({uln:g} U/L) to 1.5x ULN (CTCAE Grade 1)"

    elif canon == "Phosphate":
        assert lln is not None
        if cmp_val < lln:
            direction = "LOW"
            ctcae_term = "Hypophosphatemia"
            if cmp_val < 1.0:
                grade = 4
                threshold_rule = "Phosphate < 1.0 mg/dL (<0.3 mmol/L) (CTCAE Grade 4)"
            elif cmp_val < 2.0:
                grade = 3
                threshold_rule = "1.0 <= Phosphate < 2.0 mg/dL (0.3-<0.6 mmol/L) (CTCAE Grade 3)"
            elif cmp_val < 2.5:
                grade = 2
                threshold_rule = "2.0 <= Phosphate < 2.5 mg/dL (0.6-<0.8 mmol/L) (CTCAE Grade 2)"
            else:
                grade = 1
                threshold_rule = f"2.5 <= Phosphate < LLN ({lln:g} mg/dL) (CTCAE Grade 1)"

    return CtcaeLabGradeRecord(
        analyte=canon,
        draw_date=inferred_date,
        measured_value=round(measured, 4),
        effective_value=round(eff_val, 4),
        comparator=inferred_comp,
        unit_canonical=target_unit,
        direction=direction,
        ctcae_term=ctcae_term,
        grade=grade,
        ref_low_used=lln,
        ref_high_used=uln,
        ref_source=ref_source,
        used_albumin_correction=used_alb_corr,
        paired_albumin_g_dl=paired_alb_clean,
        biochemical_screen_only=biochemical_screen_only,
        official_ctcae_v5_biochemical_grade=official_v5_biochem_grade,
        pre_analytical_artifact_suspected=pre_analytical_suspected,
        threshold_rule=threshold_rule,
        clinical_note=clinical_note,
        source_id=inferred_src,
    )


def _find_paired_albumin_g_dl(
    target_date: Optional[date],
    target_lab: Optional[str],
    albumin_draws: Sequence[LabDraw | Mapping[str, Any]],
    *,
    window_days: int = 3,
) -> Optional[float]:
    if target_date is None or not albumin_draws:
        return None
    best: Optional[tuple[int, int, float]] = None
    t_lab = (target_lab or "").strip().lower()
    for d in albumin_draws:
        if isinstance(d, LabDraw):
            dt = d.draw_date
            val = _normalize_albumin_g_dl(d)
            d_lab = (d.performing_lab or "").strip().lower()
        else:
            dt_raw = d.get("draw_date") or d.get("at") or d.get("date")
            if dt_raw is None:
                continue
            try:
                dt = parse_lab_date(dt_raw)
            except (TypeError, ValueError):
                continue
            raw_v = _coerce_optional_float(d.get("value_num") if d.get("value_num") is not None else d.get("number"))
            if raw_v is None:
                continue
            u = str(d.get("unit_canonical") or d.get("unit") or "g/dL")
            val = _normalize_value_to_unit("Albumin", raw_v, u, "g/dL")
            d_lab = str(d.get("performing_lab") or "").strip().lower()
        if val is None or val <= 0.0:
            continue
        gap = abs((dt - target_date).days)
        if gap > window_days:
            continue
        lab_penalty = 0 if (t_lab and d_lab and t_lab == d_lab) else 1
        cand = (gap, lab_penalty, val)
        if best is None or cand[:2] < best[:2]:
            best = cand
    return best[2] if best is not None else None


def grade_ctcae_lab_series(
    series: LabSeriesAudit | Sequence[LabDraw | Mapping[str, Any]],
    *,
    analyte: Optional[str] = None,
    unit: Optional[str] = None,
    albumin_draws: Optional[Sequence[LabDraw | Mapping[str, Any]]] = None,
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
    albumin_pairing_window_days: int = 3,
    baseline_value: Optional[float] = None,
    cap_biochemical_tsh_grade: bool = False,
) -> Optional[CtcaeSeriesSummary]:
    """Deterministically CTCAE-grade every numeric draw in a serial lab series."""
    if isinstance(series, LabSeriesAudit):
        raw_analyte = analyte or series.canonical_name
        default_unit = unit or series.unit_canonical
        draws: Sequence[LabDraw | Mapping[str, Any]] = series.all_draws
    else:
        raw_analyte = analyte or ""
        default_unit = unit
        draws = series

    canon = _resolve_ctcae_analyte(raw_analyte)
    if canon is None:
        return None
    target_unit = CTCAE_DEFAULT_BOUNDS[canon][2]

    graded: list[CtcaeLabGradeRecord] = []
    for d in draws:
        lo, hi = _lookup_draw_ref_bounds(d, draw_ref_bounds)
        d_date: Optional[date] = None
        d_lab: Optional[str] = None
        if isinstance(d, LabDraw):
            d_date = d.draw_date
            d_lab = d.performing_lab
            d_unit = d.unit_canonical or default_unit
        elif isinstance(d, Mapping):
            dt_raw = d.get("draw_date") or d.get("at") or d.get("date")
            if dt_raw is not None:
                try:
                    d_date = parse_lab_date(dt_raw)
                except (TypeError, ValueError):
                    d_date = None
            d_lab = str(d.get("performing_lab") or "") or None
            d_unit = str(d.get("unit_canonical") or d.get("unit") or default_unit or "") or None
        else:
            continue

        paired_alb: Optional[float] = None
        if canon == "Calcium" and albumin_draws:
            paired_alb = _find_paired_albumin_g_dl(
                d_date,
                d_lab,
                albumin_draws,
                window_days=albumin_pairing_window_days,
            )

        rec = grade_ctcae_lab_draw(
            raw_analyte if canon == "Glucose" else canon,
            d,
            unit=d_unit,
            draw_date=d_date,
            ref_low=lo,
            ref_high=hi,
            albumin_g_dl=paired_alb,
            baseline_value=baseline_value,
            cap_biochemical_tsh_grade=cap_biochemical_tsh_grade,
        )
        if rec is not None:
            graded.append(rec)

    graded.sort(key=lambda r: (r.draw_date or date.min, r.grade, r.effective_value))
    counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    for r in graded:
        counts[r.grade] = counts.get(r.grade, 0) + 1

    if not graded:
        return CtcaeSeriesSummary(
            analyte=canon,
            unit_canonical=target_unit,
            total_graded_draws=0,
            max_grade=0,
            grade_counts=counts,
            draw_grades=[],
        )

    def _ctcae_extremity(rec: CtcaeLabGradeRecord) -> float:
        if rec.direction == "HIGH":
            return float(rec.effective_value)
        if rec.direction == "LOW":
            return -float(rec.effective_value)
        return 0.0

    worst = max(graded, key=lambda r: (r.grade, _ctcae_extremity(r), r.draw_date or date.min))
    latest = graded[-1]
    return CtcaeSeriesSummary(
        analyte=canon,
        unit_canonical=target_unit,
        total_graded_draws=len(graded),
        max_grade=worst.grade,
        max_grade_date=worst.draw_date,
        max_grade_direction=worst.direction,
        max_grade_term=worst.ctcae_term,
        latest_grade=latest.grade,
        latest_date=latest.draw_date,
        grade_counts=counts,
        draw_grades=graded,
    )


def grade_ctcae_all_series(
    lab_audits: Mapping[str, LabSeriesAudit] | Sequence[LabSeriesAudit],
    *,
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
    albumin_pairing_window_days: int = 3,
    baseline_values: Optional[Mapping[str, float]] = None,
    cap_biochemical_tsh_grade: bool = False,
) -> dict[str, CtcaeSeriesSummary]:
    """CTCAE-grade all supported analytes in a lab audit panel, auto-pairing Albumin for Calcium."""
    audit_list = list(lab_audits.values()) if isinstance(lab_audits, Mapping) else list(lab_audits)
    albumin_draws: list[LabDraw] = []
    hemo_draws: list[LabDraw] = []
    for audit in audit_list:
        cname_low = audit.canonical_name.strip().lower()
        if cname_low in {"albumin", "alb"}:
            albumin_draws.extend(audit.all_draws)
        elif "hemolysis" in cname_low:
            hemo_draws.extend(audit.all_draws)
    hemo_by_dt: dict[date, list[LabDraw]] = {}
    for hd in hemo_draws:
        hemo_by_dt.setdefault(hd.draw_date, []).append(hd)

    summaries: dict[str, CtcaeSeriesSummary] = {}
    for audit in audit_list:
        canon = _resolve_ctcae_analyte(audit.canonical_name)
        if canon is None:
            continue
        base_val = None
        if baseline_values:
            base_val = baseline_values.get(canon)
            if base_val is None:
                base_val = baseline_values.get(audit.canonical_name)
        summary = grade_ctcae_lab_series(
            audit,
            albumin_draws=albumin_draws if canon == "Calcium" else None,
            draw_ref_bounds=draw_ref_bounds,
            albumin_pairing_window_days=albumin_pairing_window_days,
            baseline_value=base_val,
            cap_biochemical_tsh_grade=cap_biochemical_tsh_grade,
        )
        if summary is not None:
            if canon == "Potassium" and hemo_by_dt:
                for rec in summary.draw_grades:
                    if rec.draw_date is not None and any(_is_hemolyzed_draw(h) for h in hemo_by_dt.get(rec.draw_date, ())):
                        rec.pre_analytical_artifact_suspected = True
                        if "HEMOLYSIS_ARTIFACT_SUSPECTED" not in rec.clinical_note:
                            rec.clinical_note = (
                                f"{rec.clinical_note} HEMOLYSIS_ARTIFACT_SUSPECTED: paired hemolysis index abnormal on {rec.draw_date.isoformat()}."
                            ).strip()
            summaries[canon] = summary
    return summaries


# -----------------------------------------------------------------------------
# 2. Deterministic Clinical Calculators & Diagnostic Confounder Flags
# -----------------------------------------------------------------------------


def _require_positive_finite(name: str, value: Any) -> float:
    fval = _coerce_optional_float(value)
    if fval is None or fval <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return fval


def _require_non_negative_finite(name: str, value: Any) -> float:
    fval = _coerce_optional_float(value)
    if fval is None or fval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return fval


def compute_albumin_corrected_calcium(
    calcium_mg_dl: float,
    albumin_g_dl: float,
    *,
    calcium_lln_mg_dl: float = 8.5,
    calcium_uln_mg_dl: float = 10.5,
    calcium_unit: str = "mg/dL",
    albumin_unit: str = "g/dL",
    draw_date: Optional[date] = None,
    bcp_offset_active: bool = False,
) -> CorrectedCalciumResult:
    """Compute Payne albumin-corrected calcium: Ca_corr = Ca + 0.8 * (4.0 - Albumin) when Albumin < 4.0 g/dL."""
    ca_raw = _require_positive_finite("calcium_mg_dl", calcium_mg_dl)
    alb_raw = _require_positive_finite("albumin_g_dl", albumin_g_dl)
    lln = _require_positive_finite("calcium_lln_mg_dl", calcium_lln_mg_dl)
    uln = _require_positive_finite("calcium_uln_mg_dl", calcium_uln_mg_dl)
    if lln >= uln:
        raise ValueError(f"calcium_lln_mg_dl ({lln}) must be < calcium_uln_mg_dl ({uln})")

    ca_norm = _normalize_ctcae_value("Calcium", ca_raw, calcium_unit)
    if ca_norm is None or ca_norm <= 0.0:
        raise ValueError(f"Unsupported calcium unit {calcium_unit!r}")
    alb_norm = _normalize_value_to_unit("Albumin", alb_raw, albumin_unit, "g/dL")
    if alb_norm is None or alb_norm <= 0.0:
        raise ValueError(f"Unsupported albumin unit {albumin_unit!r}")

    correction_applied = alb_norm < 4.0
    ca_corr = ca_norm + 0.8 * (4.0 - alb_norm) if correction_applied else ca_norm
    ca_corr_r = round(ca_corr, 4)

    flags: list[str] = []
    pseudo = False
    if ca_norm < lln and lln <= ca_corr <= uln:
        pseudo = True
        flags.append("PSEUDOHYPOCALCEMIA_LIKELY")
        cue = (
            f"Measured total calcium ({ca_norm:.2f} mg/dL) is below LLN ({lln:.1f} mg/dL), but "
            f"albumin-corrected calcium is normal ({ca_corr_r:.2f} mg/dL at albumin {alb_norm:.2f} g/dL); "
            "discuss ionized calcium verification with the oncology care team before attributing hypocalcemia."
        )
    elif ca_norm <= uln and ca_corr > uln:
        flags.append("OCCULT_HYPERCALCEMIA_UNMASKED")
        cue = (
            f"Albumin correction unmasks elevated corrected calcium ({ca_corr_r:.2f} mg/dL vs measured "
            f"{ca_norm:.2f} mg/dL at albumin {alb_norm:.2f} g/dL); consider reviewing ionized calcium and "
            "hypercalcemia evaluation with the oncology care team."
        )
    elif ca_corr > uln:
        flags.append("CORRECTED_HYPERCALCEMIA")
        cue = (
            f"Corrected calcium is elevated ({ca_corr_r:.2f} mg/dL; measured {ca_norm:.2f} mg/dL, "
            f"albumin {alb_norm:.2f} g/dL); discuss malignancy-associated hypercalcemia evaluation with the care team."
        )
    elif ca_corr < lln:
        flags.append("TRUE_HYPOCALCEMIA_SUSPECTED")
        cue = (
            f"Corrected calcium remains below LLN ({ca_corr_r:.2f} mg/dL; measured {ca_norm:.2f} mg/dL, "
            f"albumin {alb_norm:.2f} g/dL); discuss ionized calcium, magnesium, and PTH/vitamin D review with the care team."
        )
    else:
        cue = (
            f"Albumin-corrected calcium is within reference range ({ca_corr_r:.2f} mg/dL; measured "
            f"{ca_norm:.2f} mg/dL, albumin {alb_norm:.2f} g/dL)."
        )

    if alb_norm < 2.5 or bcp_offset_active:
        flags.append("IONIZED_CALCIUM_CONFIRMATION_RECOMMENDED")
        cue += (
            " Note: linear Payne albumin correction can over-correct in severe hypoalbuminemia (<2.5 g/dL) "
            "or cross-lab BCP/BCG albumin assay shifts; direct ionized calcium confirmation is recommended."
        )

    return CorrectedCalciumResult(
        measured_calcium_mg_dl=round(ca_norm, 4),
        albumin_g_dl=round(alb_norm, 4),
        corrected_calcium_mg_dl=ca_corr_r,
        correction_applied=correction_applied,
        calcium_lln_mg_dl=lln,
        calcium_uln_mg_dl=uln,
        pseudohypocalcemia_likely=pseudo,
        flags=flags,
        draw_date=draw_date,
        discussion_cue=cue,
    )


def _compute_ckd_epi_2021_egfr(age_years: float, serum_cr_mg_dl: float, sex_norm: Literal["female", "male"]) -> float:
    """Compute race-free 2021 CKD-EPI Creatinine eGFR (mL/min/1.73m^2; Inker et al., NEJM 2021)."""
    if sex_norm == "female":
        kappa, alpha, sex_mult = 0.7, -0.241, 1.012
    else:
        kappa, alpha, sex_mult = 0.9, -0.302, 1.0
    ratio = serum_cr_mg_dl / kappa
    return (
        142.0
        * (min(ratio, 1.0) ** alpha)
        * (max(ratio, 1.0) ** -1.200)
        * (0.9938 ** age_years)
        * sex_mult
    )


def compute_cockcroft_gault_crcl(
    age_years: float,
    weight_kg: float,
    serum_cr_mg_dl: float,
    sex: str,
    *,
    serum_cr_unit: str = "mg/dL",
    height_cm: Optional[float] = None,
) -> CockcroftGaultResult:
    """Compute Cockcroft-Gault Creatinine Clearance (mL/min) plus Devine IBW/AdjBW_0.4 and 2021 CKD-EPI eGFR."""
    age = _require_positive_finite("age_years", age_years)
    if age >= 140.0:
        raise ValueError(f"age_years must be < 140 for Cockcroft-Gault, got {age_years!r}")
    wt = _require_positive_finite("weight_kg", weight_kg)
    cr_raw = _require_positive_finite("serum_cr_mg_dl", serum_cr_mg_dl)
    cr = _normalize_ctcae_value("Creatinine", cr_raw, serum_cr_unit)
    if cr is None or cr <= 0.0:
        raise ValueError(f"Unsupported serum creatinine unit {serum_cr_unit!r}")

    sex_low = str(sex or "").strip().lower()
    if sex_low in {"f", "female", "woman"}:
        sex_norm: Literal["female", "male"] = "female"
        sex_factor = 0.85
    elif sex_low in {"m", "male", "man"}:
        sex_norm = "male"
        sex_factor = 1.0
    else:
        raise ValueError(f"sex must be 'female'/'F' or 'male'/'M', got {sex!r}")

    crcl = ((140.0 - age) * wt) / (72.0 * cr) * sex_factor
    crcl_r = round(crcl, 4)

    ht_clean: Optional[float] = None
    bmi_r: Optional[float] = None
    ibw_r: Optional[float] = None
    adjbw_r: Optional[float] = None
    crcl_ibw_r: Optional[float] = None
    crcl_adjbw_r: Optional[float] = None
    rec_basis: Literal["TBW", "IBW", "ADJBW_0_4"] = "TBW"
    rec_wt_r: float = round(wt, 4)
    rec_crcl_r: float = crcl_r
    ckd_epi_r: Optional[float] = None
    ckd_epi_deidx_r: Optional[float] = None

    if age >= 18.0:
        ckd_epi_r = round(_compute_ckd_epi_2021_egfr(age, cr, sex_norm), 4)

    if height_cm is not None:
        ht_cand = _coerce_optional_float(height_cm)
        if ht_cand is not None and 30.0 <= ht_cand <= 260.0:
            ht_clean = round(ht_cand, 2)
            bmi_val = wt / ((ht_cand / 100.0) ** 2)
            bmi_r = round(bmi_val, 2)
            ht_in = ht_cand / 2.54
            base_ibw = 50.0 if sex_norm == "male" else 45.5
            ibw_val = max(20.0, base_ibw + 2.3 * (ht_in - 60.0))
            adjbw_val = ibw_val + 0.4 * (wt - ibw_val) if wt > ibw_val else wt
            ibw_r = round(ibw_val, 4)
            adjbw_r = round(adjbw_val, 4)
            crcl_ibw_r = round(((140.0 - age) * ibw_val) / (72.0 * cr) * sex_factor, 4)
            crcl_adjbw_r = round(((140.0 - age) * adjbw_val) / (72.0 * cr) * sex_factor, 4)
            if wt < ibw_val:
                rec_basis = "TBW"
                rec_wt_r = round(wt, 4)
                rec_crcl_r = crcl_r
            elif wt >= 1.20 * ibw_val:
                rec_basis = "ADJBW_0_4"
                rec_wt_r = adjbw_r
                rec_crcl_r = crcl_adjbw_r
            else:
                rec_basis = "IBW"
                rec_wt_r = ibw_r
                rec_crcl_r = crcl_ibw_r
            if ckd_epi_r is not None:
                bsa_val = math.sqrt((ht_cand * wt) / 3600.0)
                ckd_epi_deidx_r = round(ckd_epi_r * (bsa_val / 1.73), 4)

    eff_for_band = rec_crcl_r if ht_clean is not None else crcl
    if eff_for_band >= 90.0:
        band: Literal["NORMAL_OR_G1", "MILD_G2", "MODERATE_G3", "SEVERE_G4", "KIDNEY_FAILURE_G5"] = "NORMAL_OR_G1"
    elif eff_for_band >= 60.0:
        band = "MILD_G2"
    elif eff_for_band >= 30.0:
        band = "MODERATE_G3"
    elif eff_for_band >= 15.0:
        band = "SEVERE_G4"
    else:
        band = "KIDNEY_FAILURE_G5"

    flags: list[str] = []
    if min(crcl, eff_for_band) < 60.0:
        flags.append("RENAL_DOSE_ADJUSTMENT_REVIEW")
    if age >= 65.0 and cr < 0.7:
        flags.append("LOW_SCR_ELDERLY_CAUTION")
    if age >= 18.0 and cr < 0.6:
        flags.append("LOW_SCR_SARCOPENIA_CAUTION")
    if rec_basis == "ADJBW_0_4":
        flags.append("OBESITY_ADJBW_0_4_RECOMMENDED")

    wt_detail = ""
    if ht_clean is not None and ibw_r is not None and crcl_ibw_r is not None and crcl_adjbw_r is not None:
        wt_detail = (
            f"; TBW CrCl {crcl_r:.1f} mL/min, IBW CrCl {crcl_ibw_r:.1f} mL/min, AdjBW_0.4 CrCl {crcl_adjbw_r:.1f} mL/min "
            f"[recommended {rec_basis}: {rec_crcl_r:.1f} mL/min]"
        )
        if ckd_epi_r is not None and ckd_epi_deidx_r is not None:
            wt_detail += f"; 2021 CKD-EPI eGFR {ckd_epi_r:.1f} mL/min/1.73m^2 (BSA-deindexed {ckd_epi_deidx_r:.1f} mL/min)"

    cue = (
        f"Estimated Cockcroft-Gault CrCl is {rec_crcl_r:.1f} mL/min ({band}; age {age:g}y, {sex_norm}, "
        f"weight {wt:g} kg, SCr {cr:g} mg/dL{wt_detail}); consider reviewing renally cleared anticancer and supportive "
        "dosing (and ideal vs. adjusted body weight conventions) with the oncology pharmacist."
    )
    return CockcroftGaultResult(
        age_years=age,
        weight_kg=wt,
        sex=sex_norm,
        sex_factor=sex_factor,
        serum_cr_mg_dl=round(cr, 4),
        crcl_ml_min=rec_crcl_r,
        renal_band=band,
        height_cm=ht_clean,
        bmi_kg_m2=bmi_r,
        ibw_kg=ibw_r,
        adjbw_0_4_kg=adjbw_r,
        crcl_tbw_ml_min=crcl_r,
        crcl_ibw_ml_min=crcl_ibw_r,
        crcl_adjbw_0_4_ml_min=crcl_adjbw_r,
        recommended_weight_basis=rec_basis,
        recommended_dosing_weight_kg=rec_wt_r,
        recommended_dosing_crcl_ml_min=rec_crcl_r,
        ckd_epi_2021_egfr_ml_min_173m2=ckd_epi_r,
        ckd_epi_2021_deindexed_ml_min=ckd_epi_deidx_r,
        flags=flags,
        discussion_cue=cue,
    )


def compute_mosteller_bsa(height_cm: float, weight_kg: float) -> MostellerBsaResult:
    """Compute Mosteller Body Surface Area (m^2): sqrt((height_cm * weight_kg) / 3600.0)."""
    ht = _require_positive_finite("height_cm", height_cm)
    wt = _require_positive_finite("weight_kg", weight_kg)
    if ht < 30.0 or ht > 260.0:
        raise ValueError(
            f"height_cm={ht!r} is outside plausible human centimeter range [30, 260] (check for meters-as-cm unit error)"
        )
    if wt < 1.0 or wt > 500.0:
        raise ValueError(f"weight_kg={wt!r} is outside plausible human kilogram range [1, 500]")
    bsa = math.sqrt((ht * wt) / 3600.0)
    bsa_r = round(bsa, 4)

    bmi = wt / ((ht / 100.0) ** 2)
    flags: list[str] = []
    if bmi >= 30.0:
        flags.append("OBESITY_BSA_ASCO_FULL_WEIGHT_NOTE")
        cue = (
            f"Mosteller BSA is {bsa_r:.3f} m^2 (BMI {bmi:.1f} kg/m^2); note ASCO guidance generally supports "
            "full actual body weight BSA dosing for systemic cytotoxic chemotherapy unless drug-specific caps "
            "apply—confirm dosing conventions with the oncology pharmacist."
        )
    else:
        cue = f"Mosteller BSA is {bsa_r:.3f} m^2 (height {ht:g} cm, weight {wt:g} kg)."

    return MostellerBsaResult(
        height_cm=ht,
        weight_kg=wt,
        bsa_m2=bsa_r,
        flags=flags,
        discussion_cue=cue,
    )


def compute_carboplatin_calvert_dose(
    target_auc: float,
    gfr_ml_min: float,
    *,
    prescribed_dose_mg: Optional[float] = None,
    gfr_cap_ml_min: float = 125.0,
) -> CarboplatinCalvertResult:
    """Compute Carboplatin Calvert AUC dose sanity check with standard FDA/GOG 125 mL/min GFR cap."""
    auc = _require_positive_finite("target_auc", target_auc)
    gfr = _require_positive_finite("gfr_ml_min", gfr_ml_min)
    cap = _require_positive_finite("gfr_cap_ml_min", gfr_cap_ml_min)
    prescribed: Optional[float] = None
    if prescribed_dose_mg is not None:
        prescribed = _require_positive_finite("prescribed_dose_mg", prescribed_dose_mg)

    effective_gfr = min(gfr, cap)
    gfr_capped = gfr > cap
    expected_dose = auc * (effective_gfr + 25.0)
    expected_dose_r = round(expected_dose, 4)

    flags: list[str] = []
    if gfr_capped:
        flags.append(
            "GFR_CAPPED_AT_125_ML_MIN" if abs(cap - 125.0) < 1e-6 else f"GFR_CAPPED_AT_{cap:g}_ML_MIN"
        )

    dev_pct: Optional[float] = None
    exceeds_15 = False
    if prescribed is not None:
        rel_dev = (prescribed - expected_dose) / expected_dose
        dev_pct = round(rel_dev * 100.0, 2)
        if abs(rel_dev) > 0.15:
            exceeds_15 = True
            flags.append("CARBOPLATIN_CALVERT_DOSE_DEVIATION_GT_15PCT")

    cap_note = (
        f" (raw GFR {gfr:g} mL/min capped at {cap:g} mL/min per FDA/GOG convention)"
        if gfr_capped
        else f" (GFR {gfr:g} mL/min)"
    )
    if prescribed is not None and exceeds_15:
        cue = (
            f"Prescribed carboplatin dose ({prescribed:g} mg) deviates by {dev_pct:+.1f}% (>15% threshold) "
            f"from Calvert AUC {auc:g} expected dose ({expected_dose_r:.1f} mg){cap_note}; "
            "discuss GFR estimation method, intentional dose reduction/capping, and dose verification "
            "with the oncology pharmacist and treating oncologist."
        )
    elif prescribed is not None:
        cue = (
            f"Prescribed carboplatin dose ({prescribed:g} mg) is within 15% ({dev_pct:+.1f}%) of "
            f"Calvert AUC {auc:g} expected dose ({expected_dose_r:.1f} mg){cap_note}."
        )
    else:
        cue = (
            f"Calvert AUC {auc:g} reference dose is {expected_dose_r:.1f} mg{cap_note}; "
            "confirm final GFR method and dosing protocol with the oncology pharmacist."
        )

    return CarboplatinCalvertResult(
        target_auc=auc,
        gfr_ml_min=gfr,
        gfr_cap_ml_min=cap,
        effective_gfr_ml_min=effective_gfr,
        gfr_capped=gfr_capped,
        expected_dose_mg=expected_dose_r,
        prescribed_dose_mg=prescribed,
        dose_deviation_pct=dev_pct,
        dose_deviation_exceeds_15pct=exceeds_15,
        flags=flags,
        discussion_cue=cue,
    )


def compute_nci_odwg_hepatic_group(
    total_bilirubin_mg_dl: float,
    ast_u_l: float,
    *,
    tbil_uln_mg_dl: float = 1.2,
    ast_uln_u_l: float = 40.0,
    tbil_unit: str = "mg/dL",
    alt_u_l: Optional[float] = None,
    alt_uln_u_l: float = 55.0,
    alp_u_l: Optional[float] = None,
    alp_uln_u_l: float = 120.0,
) -> NciOdwgHepaticResult:
    """Classify hepatic dysfunction using exact NCI Organ Dysfunction Working Group (NCI-ODWG) criteria."""
    tbil_raw = _require_non_negative_finite("total_bilirubin_mg_dl", total_bilirubin_mg_dl)
    ast = _require_non_negative_finite("ast_u_l", ast_u_l)
    tbil_uln = _require_positive_finite("tbil_uln_mg_dl", tbil_uln_mg_dl)
    ast_uln = _require_positive_finite("ast_uln_u_l", ast_uln_u_l)

    tbil = _normalize_ctcae_value("Total_Bilirubin", tbil_raw, tbil_unit)
    if tbil is None or tbil < 0.0:
        raise ValueError(f"Unsupported Total Bilirubin unit {tbil_unit!r}")

    tbil_ratio = tbil / tbil_uln
    ast_ratio = ast / ast_uln

    if tbil_ratio > 3.0:
        group: Literal["NORMAL", "MILD", "MODERATE", "SEVERE"] = "SEVERE"
    elif tbil_ratio > 1.5:
        group = "MODERATE"
    elif tbil_ratio > 1.0 or ast_ratio > 1.0:
        group = "MILD"
    else:
        group = "NORMAL"

    flags = [] if group == "NORMAL" else [f"NCI_ODWG_HEPATIC_{group}"]
    isolated_tbil = (
        1.0 < tbil_ratio <= 3.5
        and ast_ratio <= 1.0
        and (alt_u_l is None or alt_u_l <= alt_uln_u_l)
        and (alp_u_l is None or alp_u_l <= alp_uln_u_l)
    )
    if isolated_tbil:
        flags.append("GILBERT_SYNDROME_UNCONJUGATED_BILIRUBIN_CHECK")
    cue = (
        f"NCI-ODWG hepatic dysfunction category is {group} "
        f"(TBIL {tbil:g} mg/dL = {tbil_ratio:.2f}x ULN, AST {ast:g} U/L = {ast_ratio:.2f}x ULN); "
        "consider reviewing hepatic dose modification tables for hepatically cleared oncology agents "
        "with the oncology pharmacist and care team."
        if group != "NORMAL"
        else f"NCI-ODWG hepatic function is NORMAL (TBIL {tbil:g} mg/dL <= ULN {tbil_uln:g}, AST {ast:g} U/L <= ULN {ast_uln:g})."
    )
    if isolated_tbil:
        cue += (
            " Note: isolated hyperbilirubinemia with normal transaminases/ALP may reflect unconjugated "
            "hyperbilirubinemia (e.g., Gilbert syndrome / UGT1A1*28); consider direct vs. indirect bilirubin fractionation."
        )
    return NciOdwgHepaticResult(
        total_bilirubin_mg_dl=round(tbil, 4),
        tbil_uln_mg_dl=tbil_uln,
        tbil_uln_ratio=round(tbil_ratio, 4),
        ast_u_l=round(ast, 4),
        ast_uln_u_l=ast_uln,
        ast_uln_ratio=round(ast_ratio, 4),
        odwg_group=group,
        flags=flags,
        discussion_cue=cue,
    )


def _child_pugh_class_for_score(score: int) -> Literal["A", "B", "C"]:
    return "A" if score <= 6 else ("B" if score <= 9 else "C")


def compute_child_pugh_score(
    total_bilirubin_mg_dl: float,
    albumin_g_dl: float,
    inr: float,
    *,
    ascites: Literal["none", "mild_moderate", "severe"] = "none",
    encephalopathy: Literal["none", "grade_1_2", "grade_3_4"] = "none",
    ascites_documented: bool = True,
    encephalopathy_documented: bool = True,
    tbil_unit: str = "mg/dL",
    albumin_unit: str = "g/dL",
) -> ChildPughResult:
    """Compute Child-Pugh hepatic impairment score (5-15) and Class (A/B/C), flagging unverified subjective components."""
    tbil_raw = _require_non_negative_finite("total_bilirubin_mg_dl", total_bilirubin_mg_dl)
    alb_raw = _require_positive_finite("albumin_g_dl", albumin_g_dl)
    inr_val = _require_positive_finite("inr", inr)

    tbil = _normalize_ctcae_value("Total_Bilirubin", tbil_raw, tbil_unit)
    if tbil is None:
        raise ValueError(f"Unsupported Total Bilirubin unit {tbil_unit!r}")
    alb = _normalize_value_to_unit("Albumin", alb_raw, albumin_unit, "g/dL")
    if alb is None or alb <= 0.0:
        raise ValueError(f"Unsupported Albumin unit {albumin_unit!r}")

    asc_map = {"none": 1, "mild_moderate": 2, "severe": 3}
    enc_map = {"none": 1, "grade_1_2": 2, "grade_3_4": 3}
    if ascites not in asc_map:
        raise ValueError(f"Invalid ascites value {ascites!r}; expected one of {tuple(asc_map)}")
    if encephalopathy not in enc_map:
        raise ValueError(f"Invalid encephalopathy value {encephalopathy!r}; expected one of {tuple(enc_map)}")

    bili_pts = 1 if tbil < 2.0 else (2 if tbil <= 3.0 else 3)
    alb_pts = 1 if alb > 3.5 else (2 if alb >= 2.8 else 3)
    inr_pts = 1 if inr_val < 1.7 else (2 if inr_val <= 2.3 else 3)
    asc_pts = asc_map[ascites]
    enc_pts = enc_map[encephalopathy]

    total = bili_pts + alb_pts + inr_pts + asc_pts + enc_pts
    cp_class = _child_pugh_class_for_score(total)

    unverified = (not ascites_documented) or (not encephalopathy_documented)
    min_asc = asc_pts if ascites_documented else 1
    max_asc = asc_pts if ascites_documented else 3
    min_enc = enc_pts if encephalopathy_documented else 1
    max_enc = enc_pts if encephalopathy_documented else 3
    min_score = bili_pts + alb_pts + inr_pts + min_asc + min_enc
    max_score = bili_pts + alb_pts + inr_pts + max_asc + max_enc
    min_cls = _child_pugh_class_for_score(min_score)
    max_cls = _child_pugh_class_for_score(max_score)
    flags: list[str] = []
    if unverified:
        flags.append("SUBJECTIVE_COMPONENTS_UNVERIFIED")
        cue = (
            f"Objective Child-Pugh floor score is {total} (Class {cp_class}; possible range {min_score}-{max_score}, "
            f"Class {min_cls}-{max_cls} pending clinical verification of undocumented subjective ascites/encephalopathy; "
            f"TBIL {tbil:g} mg/dL, Albumin {alb:g} g/dL, INR {inr_val:g}); confirm cirrhosis status and clinical "
            "ascites/encephalopathy grading with the oncology care team."
        )
    else:
        cue = (
            f"Child-Pugh score is {total} (Class {cp_class}; TBIL {tbil:g} mg/dL, Albumin {alb:g} g/dL, "
            f"INR {inr_val:g}, ascites={ascites}, encephalopathy={encephalopathy}); confirm hepatic dosing "
            "criteria and whether underlying cirrhosis is present with the oncology care team."
        )
    return ChildPughResult(
        total_bilirubin_mg_dl=round(tbil, 4),
        albumin_g_dl=round(alb, 4),
        inr=round(inr_val, 4),
        ascites=ascites,
        encephalopathy=encephalopathy,
        component_points={
            "bilirubin": bili_pts,
            "albumin": alb_pts,
            "inr": inr_pts,
            "ascites": asc_pts,
            "encephalopathy": enc_pts,
        },
        total_score=total,
        child_pugh_class=cp_class,
        subjective_components_unverified=unverified,
        min_possible_score=min_score,
        max_possible_score=max_score,
        min_possible_class=min_cls,
        max_possible_class=max_cls,
        flags=flags,
        discussion_cue=cue,
    )


def _lookup_audit_case_insensitive(
    lab_audits: Mapping[str, LabSeriesAudit],
    candidates: Sequence[str],
) -> Optional[LabSeriesAudit]:
    by_low = {k.strip().lower(): v for k, v in lab_audits.items()}
    for cand in candidates:
        c_low = cand.strip().lower()
        if c_low in by_low:
            return by_low[c_low]
    for audit in lab_audits.values():
        if audit.canonical_name.strip().lower() in {c.strip().lower() for c in candidates}:
            return audit
    return None


def _closest_numeric_draw_value(
    audit: Optional[LabSeriesAudit],
    target_date: date,
    analyte_name: str,
    target_unit: str,
    *,
    window_days: int = 7,
) -> Optional[float]:
    if audit is None:
        return None
    best: Optional[tuple[int, float]] = None
    for d in audit.all_draws:
        gap = abs((d.draw_date - target_date).days)
        if gap > window_days:
            continue
        val = _normalize_ctcae_value(analyte_name, d.value_num, d.unit_canonical)
        if val is None and analyte_name == "GGT":
            u_low = _norm_unit_token(d.unit_canonical)
            if d.value_num is not None and math.isfinite(float(d.value_num)) and u_low in {"", "u/l", "iu/l", "units/l"}:
                val = float(d.value_num)
            else:
                val = _normalize_value_to_unit("GGT", d.value_num, d.unit_canonical, target_unit)
        if val is None:
            continue
        if best is None or gap < best[0]:
            best = (gap, val)
    return best[1] if best is not None else None


def _has_unnegated_bone_met_context(text: str) -> bool:
    if not text:
        return False
    for kw in (
        "bone metastasis",
        "bone metastases",
        "osseous metastasis",
        "osseous metastases",
        "skeletal metastasis",
        "skeletal metastases",
        "bone mets",
        "osseous lesion",
        "osteoblastic",
        "sclerotic bone",
    ):
        pat = re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)
        for m in pat.finditer(text):
            if not _keyword_is_negated(text, m.start()):
                return True
    return False


def detect_alp_bone_vs_hepatic_hint(
    lab_audits: Mapping[str, LabSeriesAudit],
    *,
    has_bone_metastases: bool = False,
    clinical_notes_text: str = "",
    alp_uln_u_l: float = 120.0,
    ggt_uln_u_l: float = 60.0,
    tbil_uln_mg_dl: float = 1.2,
    alt_uln_u_l: float = 55.0,
    pairing_window_days: int = 7,
) -> Optional[AlpFractionationHint]:
    """Flag elevated ALP paired with normal GGT/TBIL/ALT (or bone mets) to prevent false DILI attribution."""
    alp_audit = _lookup_audit_case_insensitive(lab_audits, ("ALP", "Alkaline Phosphatase", "Alk Phos"))
    if alp_audit is None:
        return None

    elevated_alps: list[tuple[LabDraw, float]] = []
    for d in alp_audit.all_draws:
        val = _normalize_ctcae_value("ALP", d.value_num, d.unit_canonical)
        if val is not None and val > alp_uln_u_l:
            elevated_alps.append((d, val))
    if not elevated_alps:
        return None

    # Use peak elevated ALP draw (most clinically salient for DILI differential)
    peak_draw, peak_alp = max(elevated_alps, key=lambda pair: (pair[1], pair[0].draw_date))
    ggt_audit = _lookup_audit_case_insensitive(lab_audits, ("GGT", "Gamma-Glutamyl Transferase", "GGTP"))
    tbil_audit = _lookup_audit_case_insensitive(lab_audits, ("Total_Bilirubin", "Total Bilirubin", "TBIL"))
    alt_audit = _lookup_audit_case_insensitive(lab_audits, ("ALT", "ALT (SGPT)"))

    ggt_val = _closest_numeric_draw_value(ggt_audit, peak_draw.draw_date, "GGT", "U/L", window_days=pairing_window_days)
    tbil_val = _closest_numeric_draw_value(
        tbil_audit, peak_draw.draw_date, "Total_Bilirubin", "mg/dL", window_days=pairing_window_days
    )
    alt_val = _closest_numeric_draw_value(alt_audit, peak_draw.draw_date, "ALT", "U/L", window_days=pairing_window_days)

    bone_ctx = bool(has_bone_metastases) or _has_unnegated_bone_met_context(clinical_notes_text)
    tbil_normal = tbil_val is not None and tbil_val <= tbil_uln_mg_dl
    alt_normal = alt_val is not None and alt_val <= alt_uln_u_l

    if ggt_val is not None and ggt_val <= ggt_uln_u_l:
        cue = (
            f"Elevated ALP ({peak_alp:g} U/L vs ULN {alp_uln_u_l:g}) paired with normal GGT ({ggt_val:g} U/L)"
            + (" and osseous disease context" if bone_ctx else "")
            + " points toward non-hepatic (bone) ALP origin rather than cholestatic DILI; "
            "consider discussing bone-specific ALP / isoenzyme fractionation with the oncology care team."
        )
        return AlpFractionationHint(
            flag_code="ALP_LIKELY_NON_HEPATIC_BONE_ORIGIN",
            draw_date=peak_draw.draw_date,
            alp_u_l=round(peak_alp, 4),
            alp_uln_u_l=alp_uln_u_l,
            paired_ggt_u_l=round(ggt_val, 4),
            paired_tbil_mg_dl=round(tbil_val, 4) if tbil_val is not None else None,
            paired_alt_u_l=round(alt_val, 4) if alt_val is not None else None,
            bone_metastasis_context=bone_ctx,
            discussion_cue=cue,
        )

    if ggt_val is None and (
        (tbil_normal and alt_normal)
        or (bone_ctx and (tbil_val is None or tbil_normal) and (alt_val is None or alt_normal))
    ):
        if tbil_normal and alt_normal:
            hep_phrase = "normal bilirubin/transaminases"
        elif tbil_normal and alt_val is None:
            hep_phrase = "normal bilirubin (ALT not provided)"
        elif alt_normal and tbil_val is None:
            hep_phrase = "normal ALT (total bilirubin not provided)"
        else:
            hep_phrase = "no documented bilirubin/transaminase elevation (missing paired values)"
        cue = (
            f"Isolated ALP elevation ({peak_alp:g} U/L vs ULN {alp_uln_u_l:g}) with {hep_phrase}"
            + (" in a bone-metastasis clinical context" if bone_ctx else "")
            + " may reflect osseous turnover rather than drug-induced liver injury (DILI); "
            "discuss GGT or ALP isoenzyme fractionation with the oncology care team before attributing hepatotoxicity."
        )
        return AlpFractionationHint(
            flag_code="ALP_LIKELY_NON_HEPATIC_BONE_ORIGIN",
            draw_date=peak_draw.draw_date,
            alp_u_l=round(peak_alp, 4),
            alp_uln_u_l=alp_uln_u_l,
            paired_ggt_u_l=None,
            paired_tbil_mg_dl=round(tbil_val, 4) if tbil_val is not None else None,
            paired_alt_u_l=round(alt_val, 4) if alt_val is not None else None,
            bone_metastasis_context=bone_ctx,
            discussion_cue=cue,
        )

    if ggt_val is not None and ggt_val > ggt_uln_u_l:
        cue = (
            f"Elevated ALP ({peak_alp:g} U/L) with concurrently elevated GGT ({ggt_val:g} U/L > ULN {ggt_uln_u_l:g}) "
            "supports hepatobiliary/cholestatic ALP origin; discuss biliary imaging and hepatobiliary review "
            "with the oncology care team."
        )
        return AlpFractionationHint(
            flag_code="ALP_HEPATIC_OR_CHOLESTATIC_ORIGIN",
            draw_date=peak_draw.draw_date,
            alp_u_l=round(peak_alp, 4),
            alp_uln_u_l=alp_uln_u_l,
            paired_ggt_u_l=round(ggt_val, 4),
            paired_tbil_mg_dl=round(tbil_val, 4) if tbil_val is not None else None,
            paired_alt_u_l=round(alt_val, 4) if alt_val is not None else None,
            bone_metastasis_context=bone_ctx,
            discussion_cue=cue,
        )

    return None


def detect_steroid_induced_lab_effects(
    medications: Sequence[MedicationTimelineEntry | Mapping[str, Any] | str],
    lab_audits: Mapping[str, LabSeriesAudit],
    *,
    wbc_uln_k_ul: float = 10.8,
    anc_uln_per_ul: float = 7800.0,
    glucose_hyperglycemia_mg_dl: float = 140.0,
) -> list[SteroidLabEffectFinding]:
    """Flag systemic corticosteroids concurrent with WBC/ANC leukocytosis or glucose spikes."""
    norm_meds = _normalize_med_entries(medications)
    steroid_windows: list[tuple[str, Optional[date], Optional[date]]] = []
    matched_steroids: list[str] = []

    _NON_SYSTEMIC_STEROID_ROUTE_RE = re.compile(
        r"\b(?:topical|cream|ointment|lotion|foam|shampoo|ophthalmic|eye\s+drops?|otic|ear\s+drops?|"
        r"inhaled|inhaler|nebuliz\w*|intranasal|nasal\s+spray|suppository|enema|rectal)\b",
        re.IGNORECASE,
    )
    _EXPLICIT_SYSTEMIC_ROUTE_RE = re.compile(
        r"\b(?:po|oral|tablet|capsule|iv|intravenous|im|intramuscular|subcutaneous|sc|sq)\b",
        re.IGNORECASE,
    )

    for m in norm_meds:
        st = m["search_text"]
        if _NON_SYSTEMIC_STEROID_ROUTE_RE.search(st) and not _EXPLICIT_SYSTEMIC_ROUTE_RE.search(st):
            continue
        for canon_steroid, aliases in _SYSTEMIC_STEROID_ALIASES.items():
            if any(_term_boundary_match(st, a) for a in aliases):
                steroid_windows.append((canon_steroid, m["start_date"], m["end_date"]))
                if canon_steroid not in matched_steroids:
                    matched_steroids.append(canon_steroid)
                break

    if not matched_steroids:
        return []

    def _overlaps_steroid(draw_dt: date) -> bool:
        for _, start_d, end_d in steroid_windows:
            if start_d is None and end_d is None:
                return True
            if start_d is not None and draw_dt < start_d:
                continue
            if end_d is not None and (draw_dt - end_d).days > 7:
                continue
            return True
        return False

    findings: list[SteroidLabEffectFinding] = []
    steroid_str = ", ".join(matched_steroids)

    # Check WBC / ANC spikes
    wbc_audit = _lookup_audit_case_insensitive(lab_audits, ("WBC", "White Blood Cell Count", "Leukocytes"))
    anc_audit = _lookup_audit_case_insensitive(lab_audits, ("ANC", "Absolute Neutrophils", "Absolute Neutrophil Count"))

    leuk_candidates: list[tuple[str, float, str, date]] = []
    if wbc_audit is not None:
        for d in wbc_audit.all_draws:
            if not _overlaps_steroid(d.draw_date):
                continue
            wbc_k = _normalize_value_to_unit("WBC", d.value_num, d.unit_canonical, "K/uL")
            if wbc_k is not None and wbc_k > wbc_uln_k_ul:
                leuk_candidates.append(("WBC", wbc_k, "K/uL", d.draw_date))
    if anc_audit is not None:
        for d in anc_audit.all_draws:
            if not _overlaps_steroid(d.draw_date):
                continue
            anc_ul = _normalize_ctcae_value("ANC", d.value_num, d.unit_canonical)
            if anc_ul is not None and anc_ul > anc_uln_per_ul:
                leuk_candidates.append(("ANC", anc_ul, "/uL", d.draw_date))

    if leuk_candidates:
        # Prefer WBC if elevated, otherwise ANC (highest value)
        wbc_hits = [c for c in leuk_candidates if c[0] == "WBC"]
        chosen = max(wbc_hits, key=lambda x: (x[1], x[3])) if wbc_hits else max(leuk_candidates, key=lambda x: (x[1], x[3]))
        findings.append(
            SteroidLabEffectFinding(
                flag_code="STEROID_INDUCED_LEUKOCYTOSIS_POSSIBLE",
                steroid_agents=matched_steroids,
                analyte=chosen[0],
                peak_value=round(chosen[1], 4),
                unit_canonical=chosen[2],
                peak_date=chosen[3],
                discussion_cue=(
                    f"Elevated {chosen[0]} ({chosen[1]:g} {chosen[2]} on {chosen[3].isoformat()}) occurred "
                    f"concurrently with systemic corticosteroid therapy ({steroid_str}); corticosteroid-induced "
                    "neutrophil demargination can mimic infection—discuss clinical correlation (fever, differential, "
                    "bands) with the oncology care team."
                ),
            )
        )

    # Check Glucose spikes
    glu_audit = _lookup_audit_case_insensitive(lab_audits, ("Glucose", "Fasting Glucose", "Blood Glucose"))
    if glu_audit is not None:
        glu_hits: list[tuple[float, date]] = []
        for d in glu_audit.all_draws:
            if not _overlaps_steroid(d.draw_date):
                continue
            glu_val = _normalize_ctcae_value("Glucose", d.value_num, d.unit_canonical)
            if glu_val is not None and glu_val > glucose_hyperglycemia_mg_dl:
                glu_hits.append((glu_val, d.draw_date))
        if glu_hits:
            peak_glu, peak_dt = max(glu_hits, key=lambda x: (x[0], x[1]))
            findings.append(
                SteroidLabEffectFinding(
                    flag_code="STEROID_INDUCED_HYPERGLYCEMIA_POSSIBLE",
                    steroid_agents=matched_steroids,
                    analyte="Glucose",
                    peak_value=round(peak_glu, 4),
                    unit_canonical="mg/dL",
                    peak_date=peak_dt,
                    discussion_cue=(
                        f"Hyperglycemia ({peak_glu:g} mg/dL on {peak_dt.isoformat()}) occurred concurrently "
                        f"with systemic corticosteroid therapy ({steroid_str}); discuss steroid-induced "
                        "hyperglycemia monitoring and glycemic management options with the oncology care team."
                    ),
                )
            )

    return findings


# -----------------------------------------------------------------------------
# 3. Oncology Clinical Pharmacy Safety & Pre-Treatment Screening Detectors
# -----------------------------------------------------------------------------


def detect_gastric_ph_tki_interactions(
    medications: Sequence[MedicationTimelineEntry | Mapping[str, Any] | str],
    *,
    config_path: Optional[Path | str] = None,
) -> list[GastricPhInteractionFinding]:
    """Detect co-administration of gastric-pH-dependent oral anticancer drugs with PPIs/H2RAs/antacids."""
    cfg = load_pharmacy_safety_config(config_path)
    ph_drugs: Mapping[str, Mapping[str, Any]] = cfg["gastric_ph_dependent_anticancer_drugs"]
    acid_agents: Mapping[str, Mapping[str, Any]] = cfg["acid_reducing_agents"]
    norm_meds = _normalize_med_entries(medications)

    matched_tkis: list[tuple[str, Mapping[str, Any], str, Optional[date], Optional[date]]] = []
    seen_tkis: set[str] = set()
    for m in norm_meds:
        st = m["search_text"]
        # Explicit acalabrutinib maleate tablet formulation is pH-independent -> skip false positive!
        is_acalabrutinib_tablet = (
            (_term_boundary_match(st, "acalabrutinib") or _term_boundary_match(st, "calquence"))
            and ("tablet" in st or "maleate" in st)
            and "capsule" not in st
        )
        # Prefer specific acalabrutinib_capsule match over generic acalabrutinib when both could match
        ordered_keys = sorted(
            ph_drugs.keys(),
            key=lambda k: (0 if "capsule" in k else 1, k),
        )
        for drug_key in ordered_keys:
            spec = ph_drugs[drug_key]
            aliases = spec.get("aliases") or [drug_key]
            if any(_term_boundary_match(st, str(a)) for a in aliases):
                if drug_key in {"acalabrutinib", "acalabrutinib_capsule"}:
                    if is_acalabrutinib_tablet:
                        break
                    if "acalabrutinib_capsule" in seen_tkis or "acalabrutinib" in seen_tkis:
                        break
                if drug_key not in seen_tkis:
                    seen_tkis.add(drug_key)
                    matched_tkis.append((drug_key, spec, m["display_name"], m["start_date"], m["end_date"]))
                if drug_key == "acalabrutinib_capsule":
                    break

    if not matched_tkis:
        return []

    class_map: dict[str, Literal["ppi", "h2ra", "antacid"]] = {
        "ppis": "ppi",
        "h2ras": "h2ra",
        "antacids": "antacid",
    }
    matched_aras: list[tuple[str, Literal["ppi", "h2ra", "antacid"], Optional[date], Optional[date]]] = []
    seen_aras: set[tuple[str, str]] = set()

    for m in norm_meds:
        st = m["search_text"]
        for group_key, ara_class in class_map.items():
            group_dict = acid_agents.get(group_key) or {}
            if not isinstance(group_dict, Mapping):
                continue
            for ara_name, ara_aliases in group_dict.items():
                alias_list = ara_aliases if isinstance(ara_aliases, list) else [ara_name]
                if any(_term_boundary_match(st, str(a)) for a in alias_list):
                    dedup_key = (ara_name, ara_class)
                    if dedup_key not in seen_aras:
                        seen_aras.add(dedup_key)
                        matched_aras.append((ara_name, ara_class, m["start_date"], m["end_date"]))
                    # Avoid double-counting tums under both calcium_carbonate and tums
                    if ara_class == "antacid":
                        break

    if not matched_aras:
        return []

    findings: list[GastricPhInteractionFinding] = []
    for drug_key, spec, _, tki_start, tki_end in matched_tkis:
        mechanism = str(spec.get("mechanism") or "Gastric-pH-dependent solubility reduction.")
        spacing = str(spec.get("spacing_guidance") or "Discuss acid-suppressant spacing or alternatives with the oncology pharmacist.")
        form_caveat = bool(spec.get("formulation_specific", False))
        for ara_name, ara_class, ara_start, ara_end in matched_aras:
            # Skip strictly non-overlapping intervals (e.g. PPI stopped/held before TKI started)
            if tki_start is not None and ara_end is not None and ara_end < tki_start:
                continue
            if ara_start is not None and tki_end is not None and tki_end < ara_start:
                continue
            sev_key = f"{ara_class}_severity"
            raw_sev = str(spec.get(sev_key) or ("HIGH" if ara_class == "ppi" else "MODERATE")).upper()
            sev: Literal["HIGH", "MODERATE", "LOW"] = (
                raw_sev if raw_sev in {"HIGH", "MODERATE", "LOW"} else "MODERATE"
            )
            form_note = (
                " Note: verify whether capsule (pH-dependent) vs. maleate tablet (pH-independent) is used."
                if form_caveat
                else ""
            )
            cue = (
                f"Potential gastric-pH absorption interaction between {drug_key} and {ara_name} ({ara_class.upper()}): "
                f"{mechanism} {spacing}{form_note}"
            )
            findings.append(
                GastricPhInteractionFinding(
                    anticancer_drug=drug_key,
                    acid_reducing_agent=ara_name,
                    acid_reducing_class=ara_class,
                    severity=sev,
                    formulation_specific_caveat=form_caveat,
                    mechanism=mechanism,
                    spacing_guidance=spacing,
                    discussion_cue=cue,
                )
            )
    return findings


def detect_cumulative_qtc_burden(
    medications: Sequence[MedicationTimelineEntry | Mapping[str, Any] | str],
    potassium_meq_l: Optional[float] = None,
    magnesium_mg_dl: Optional[float] = None,
    qtc_ms: Optional[float] = None,
    *,
    corrected_calcium_mg_dl: Optional[float] = None,
    config_path: Optional[Path | str] = None,
) -> QtcBurdenAssessment:
    """Assess cumulative QTc-prolongation burden across oncology/supportive drugs, electrolytes, CYP3A4 PK+PD, and ECG."""
    cfg = load_pharmacy_safety_config(config_path)
    qtc_cfg: Mapping[str, Mapping[str, Mapping[str, Any]]] = cfg["qtc_prolonging_drugs"]
    norm_meds = _normalize_med_entries(medications)

    known_drugs: list[str] = []
    cond_drugs: list[str] = []
    onco_drugs: list[str] = []
    supp_drugs: list[str] = []

    for tier_name, bucket in (("known", known_drugs), ("conditional", cond_drugs)):
        tier_map = qtc_cfg.get(tier_name) or {}
        for drug_key, spec in tier_map.items():
            if not isinstance(spec, Mapping):
                continue
            aliases = spec.get("aliases") or [drug_key]
            role = str(spec.get("role") or "supportive").strip().lower()
            for m in norm_meds:
                if any(_term_boundary_match(m["search_text"], str(a)) for a in aliases):
                    if drug_key not in bucket and drug_key not in known_drugs and drug_key not in cond_drugs:
                        bucket.append(drug_key)
                        if role == "oncology":
                            onco_drugs.append(drug_key)
                        else:
                            supp_drugs.append(drug_key)
                    break

    k_val = _coerce_optional_float(potassium_meq_l)
    mg_val = _coerce_optional_float(magnesium_mg_dl)
    ca_val = _coerce_optional_float(corrected_calcium_mg_dl)
    qtc_val = _coerce_optional_float(qtc_ms)

    amplifiers: list[str] = []
    flags: list[str] = []
    total_agents = len(known_drugs) + len(cond_drugs)

    if k_val is not None and k_val < 3.5:
        amplifiers.append(f"HYPOKALEMIA (K+ {k_val:g} mEq/L < 3.5)")
        flags.append("QTC_AMPLIFIER_HYPOKALEMIA")
    elif k_val is not None and k_val < 4.0 and total_agents >= 1:
        amplifiers.append(f"BORDERLINE_LOW_K (K+ {k_val:g} mEq/L < 4.0 cardio-oncology target)")

    if mg_val is not None and mg_val < 1.7:
        amplifiers.append(f"HYPOMAGNESEMIA (Mg {mg_val:g} mg/dL < 1.7)")
        flags.append("QTC_AMPLIFIER_HYPOMAGNESEMIA")
    elif mg_val is not None and mg_val < 2.0 and total_agents >= 1:
        amplifiers.append(f"BORDERLINE_LOW_MG (Mg {mg_val:g} mg/dL < 2.0 cardio-oncology target)")

    if ca_val is not None and ca_val < 8.5:
        amplifiers.append(f"HYPOCALCEMIA (Ca {ca_val:g} mg/dL < 8.5)")
        flags.append("QTC_AMPLIFIER_HYPOCALCEMIA")

    if qtc_val is not None:
        if qtc_val >= 500.0:
            flags.append("QTC_GE_500_MS")
        elif qtc_val >= 470.0:
            flags.append("QTC_PROLONGED_470_499_MS")
        elif qtc_val >= 450.0:
            flags.append("QTC_BORDERLINE_450_469_MS")

    if total_agents >= 2:
        flags.append("CUMULATIVE_QTC_POLYPHARMACY")

    _STRONG_CYP3A4_INHIBITOR_QTC_DRUGS = {
        "voriconazole", "posaconazole", "itraconazole", "clarithromycin", "erythromycin",
    }
    _CYP3A4_SUBSTRATE_ONCO_QTC_DRUGS = {
        "ribociclib", "nilotinib", "ivosidenib", "quizartinib", "vandetanib",
        "ceritinib", "osimertinib", "encorafenib", "sunitinib", "crizotinib",
        "gilteritinib", "adagrasib", "selpercatinib", "pazopanib", "cabozantinib", "lapatinib",
    }
    all_matched_qtc = set(known_drugs) | set(cond_drugs)
    has_pk_pd_cyp3a4_dual = bool(all_matched_qtc & _STRONG_CYP3A4_INHIBITOR_QTC_DRUGS) and bool(
        all_matched_qtc & _CYP3A4_SUBSTRATE_ONCO_QTC_DRUGS
    )
    if has_pk_pd_cyp3a4_dual:
        flags.append("QTC_PK_CYP3A4_DUAL_AMPLIFICATION")

    has_severe_elec = (
        (k_val is not None and k_val < 3.5)
        or (mg_val is not None and mg_val < 1.7)
        or (ca_val is not None and ca_val < 8.0)
    )
    if (
        (qtc_val is not None and qtc_val >= 500.0)
        or (len(known_drugs) >= 2 and has_severe_elec)
        or (len(known_drugs) >= 1 and qtc_val is not None and qtc_val >= 480.0)
        or has_pk_pd_cyp3a4_dual
    ):
        risk: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"] = "CRITICAL"
    elif (
        (total_agents >= 2 and len(known_drugs) >= 1)
        or (total_agents >= 1 and has_severe_elec)
        or (total_agents >= 1 and qtc_val is not None and qtc_val >= 470.0)
    ):
        risk = "HIGH"
    elif len(known_drugs) == 1 or len(cond_drugs) >= 2:
        risk = "MODERATE"
    else:
        risk = "LOW"

    if risk in {"CRITICAL", "HIGH"}:
        all_list = ", ".join([*known_drugs, *cond_drugs]) or "none"
        amp_note = f"; electrolyte amplifiers: {', '.join(amplifiers)}" if amplifiers else ""
        qtc_note = f"; documented QTc {qtc_val:g} ms" if qtc_val is not None else ""
        cue = (
            f"{risk} cumulative QTc-prolongation risk ({total_agents} QTc-active agent(s): {all_list}"
            f"{amp_note}{qtc_note}); consider reviewing serial 12-lead ECG QTc monitoring, K+/Mg2+ "
            "optimization targets, and lower-QTc supportive care alternatives with the oncology care team and pharmacist."
        )
    elif risk == "MODERATE":
        all_list = ", ".join([*known_drugs, *cond_drugs])
        cue = (
            f"MODERATE QTc surveillance cue ({total_agents} QTc-active agent(s): {all_list}); "
            "discuss baseline/periodic ECG QTc and electrolyte monitoring with the oncology care team."
        )
    elif (qtc_val is not None and qtc_val >= 450.0) or amplifiers:
        parts: list[str] = []
        if qtc_val is not None and qtc_val >= 450.0:
            parts.append(f"documented QTc {qtc_val:g} ms")
        if amplifiers:
            parts.append(f"electrolyte amplifiers: {', '.join(amplifiers)}")
        cue = (
            f"No cumulative multi-agent QTc-prolongation medication burden identified, but note "
            f"{'; '.join(parts)}; review baseline ECG and electrolyte optimization with the oncology care team."
        )
    else:
        cue = "No cumulative multi-agent QTc-prolongation burden identified from documented medications."

    return QtcBurdenAssessment(
        matched_known_drugs=known_drugs,
        matched_conditional_drugs=cond_drugs,
        oncology_qtc_drugs=onco_drugs,
        supportive_qtc_drugs=supp_drugs,
        total_qtc_agents=total_agents,
        potassium_meq_l=k_val,
        magnesium_mg_dl=mg_val,
        corrected_calcium_mg_dl=ca_val,
        baseline_qtc_ms=qtc_val,
        electrolyte_amplifiers=amplifiers,
        risk_level=risk,
        flags=flags,
        discussion_cue=cue,
    )


def _parse_biotin_dose_mg(text: str, *, anchor_terms: Sequence[str] = ("biotin", "vitamin b7", "vitamin h")) -> Optional[float]:
    src = text or ""
    matches = list(_BIOTIN_DOSE_RE.finditer(src))
    if not matches:
        return None
    anchor_positions = [
        am.start()
        for term in anchor_terms
        for am in re.finditer(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", src, re.IGNORECASE)
    ]
    # Prefer doses closest to a biotin alias token (avoid picking up e.g. "Vitamin C 60 mg" or "gabapentin 300 mg")
    candidates: list[tuple[int, float]] = []
    for m in matches:
        num = _coerce_optional_float(m.group("num").replace(",", ""))
        if num is None or num < 0.0:
            continue
        unit = m.group("unit").lower().replace("µ", "u").replace("μ", "u")
        dose_mg = num if unit == "mg" else (num / 1000.0 if unit in {"mcg", "ug"} else None)
        if dose_mg is None:
            continue
        if anchor_positions:
            dist = min(
                min(abs(m.start() - ap), abs(m.end() - ap))
                for ap in anchor_positions
            )
            # Only bind doses within a local window around the biotin mention when multiple doses appear
            if len(matches) > 1 and dist > 35:
                continue
            candidates.append((dist, dose_mg))
        else:
            candidates.append((0, dose_mg))
    if not candidates:
        return None
    min_dist = min(c[0] for c in candidates)
    return max(dose for dist, dose in candidates if dist == min_dist)


def detect_herbal_otc_interferences(
    medications_and_supplements: Sequence[MedicationTimelineEntry | Mapping[str, Any] | str],
    active_radiotherapy: bool = False,
    lab_analytes_present: Optional[Sequence[str]] = None,
    *,
    crcl_ml_min: Optional[float] = None,
    config_path: Optional[Path | str] = None,
) -> list[HerbalOtcInterferenceFinding]:
    """Detect St. John's Wort, grapefruit, EGCG/bortezomib, RT antioxidants, CBD, NSAIDs+antifolates, and biotin interferences."""
    cfg = load_pharmacy_safety_config(config_path)
    herbal_cfg: Mapping[str, Mapping[str, Any]] = cfg["herbal_otc_interferences"]
    norm_items = _normalize_med_entries(medications_and_supplements)

    # Identify co-administered oncology agents for richer context
    present_cyp3a4_onco: list[str] = []
    for item in norm_items:
        for drug in _CYP3A4_PGP_SENSITIVE_ONCOLOGY_DRUGS:
            if _term_boundary_match(item["search_text"], drug) and drug not in present_cyp3a4_onco:
                present_cyp3a4_onco.append(drug)

    labs_present = [str(a).strip() for a in (lab_analytes_present or ()) if str(a).strip()]
    labs_present_low = {a.lower(): a for a in labs_present}

    findings: list[HerbalOtcInterferenceFinding] = []
    seen_categories: set[str] = set()

    for cat_key, spec in herbal_cfg.items():
        if not isinstance(spec, Mapping):
            continue
        if bool(spec.get("requires_active_radiotherapy")) and not active_radiotherapy:
            continue

        aliases = [str(a) for a in (spec.get("aliases") or []) if str(a).strip()]
        matching_entries = [
            item
            for item in norm_items
            if any(_term_boundary_match(item["search_text"], alias) for alias in aliases)
        ]
        if not matching_entries or cat_key in seen_categories:
            continue

        matched_entry: Optional[dict[str, Any]] = matching_entries[0]
        flag_code = str(spec.get("flag_code") or f"HERBAL_OTC_{cat_key.upper()}")
        severity_raw = str(spec.get("severity") or "MODERATE").upper()
        severity: Literal["HIGH", "MODERATE", "LOW"] = (
            severity_raw if severity_raw in {"HIGH", "MODERATE", "LOW"} else "MODERATE"
        )
        mechanism = str(spec.get("mechanism") or "")
        cue = str(spec.get("discussion_cue") or "")
        paired_onco: list[str] = []
        affected_labs: list[str] = []
        parsed_dose_mg: Optional[float] = None

        if cat_key == "high_dose_biotin":
            min_mg = float(spec.get("min_dose_mg", 5.0))
            mod_min_mg = float(spec.get("moderate_min_dose_mg", 1.0))
            best_entry: Optional[dict[str, Any]] = None
            best_dose: Optional[float] = None
            best_is_high = False
            for cand_item in matching_entries:
                cand_dose = _parse_biotin_dose_mg(cand_item["search_text"], anchor_terms=aliases)
                cand_is_high = bool(
                    re.search(r"\b(?:high[-\s]?dose|megadose|hair[\s,]+skin)\b", cand_item["search_text"])
                )
                if cand_dose is not None and cand_dose < mod_min_mg and not cand_is_high:
                    continue
                if cand_dose is not None and cand_dose >= mod_min_mg:
                    if best_dose is None or cand_dose > best_dose:
                        best_entry, best_dose, best_is_high = (
                            cand_item,
                            cand_dose,
                            cand_is_high or (cand_dose >= min_mg),
                        )
                elif best_entry is None:
                    best_entry, best_dose, best_is_high = cand_item, cand_dose, cand_is_high
            if best_entry is None:
                # All matching entries were explicitly low-dose nutritional biotin (e.g. 30 mcg multivitamin)
                continue
            matched_entry = best_entry
            parsed_dose_mg = best_dose
            is_explicit_high = best_is_high
            renal_accum = crcl_ml_min is not None and crcl_ml_min < 60.0
            if parsed_dose_mg is None and not is_explicit_high:
                severity = "MODERATE"
                cue = (
                    f"Biotin supplement noted ({matched_entry['display_name']}) without documented daily dose; "
                    f"confirm whether dose is >={mod_min_mg:g}-{min_mg:g} mg/day (which can distort streptavidin-biotin "
                    "immunoassays including TSH, Free T4, Troponin, PSA, CEA, CA-125, CA 19-9, CA 15-3, AFP, and Thyroglobulin) "
                    "with the oncology pharmacist."
                )
            elif parsed_dose_mg is not None and parsed_dose_mg < min_mg and not is_explicit_high:
                severity = "HIGH" if renal_accum else "MODERATE"
                cue = (
                    f"Moderate-dose biotin ({parsed_dose_mg:g} mg/day"
                    + (f" with reduced CrCl {crcl_ml_min:.1f} mL/min increasing plasma biotin retention" if renal_accum else "")
                    + ") can distort sensitive streptavidin-biotin immunoassays (notably high-sensitivity Troponin, TSH, and Free T4); "
                    "consider pre-draw biotin washout review with the clinical team and laboratory."
                )
            target_assays = [str(a) for a in (spec.get("affected_immunoassays") or [])]
            _assay_alias_map: dict[str, tuple[str, ...]] = {
                "tsh": ("tsh", "thyroid stimulating hormone", "thyrotropin"),
                "free t4": ("free t4", "free_t4", "ft4", "free thyroxine"),
                "free t3": ("free t3", "free_t3", "ft3", "free triiodothyronine"),
                "troponin": ("troponin", "troponin i", "troponin t", "hs-troponin", "hs-tni", "hs-tnt", "hs-ctni", "hs-ctnt", "ctni", "ctnt"),
                "psa": ("psa", "prostate specific antigen", "prostate-specific antigen"),
                "cea": ("cea", "carcinoembryonic antigen"),
                "ca-125": ("ca-125", "ca 125", "ca125", "ca_125"),
                "ca 19-9": ("ca 19-9", "ca19-9", "ca_19_9"),
                "ca 15-3": ("ca 15-3", "ca15-3", "ca_15_3"),
                "ca 27.29": ("ca 27.29", "ca27.29", "ca 27-29"),
                "afp": ("afp", "alpha-fetoprotein", "alpha fetoprotein"),
                "beta-hcg": ("beta-hcg", "bhcg", "hcg"),
                "thyroglobulin": ("thyroglobulin",),
                "cortisol": ("cortisol", "am cortisol", "morning cortisol"),
                "acth": ("acth", "adrenocorticotropic hormone"),
                "pth": ("pth", "parathyroid hormone"),
            }
            if labs_present:
                for assay in target_assays:
                    assay_low = assay.lower()
                    assay_aliases = _assay_alias_map.get(assay_low, (assay_low,))
                    for lp_low, lp_orig in labs_present_low.items():
                        if any(_term_boundary_match(lp_low, aa) for aa in assay_aliases):
                            if lp_orig not in affected_labs:
                                affected_labs.append(lp_orig)
                if affected_labs:
                    cue += f" At-risk immunoassays present in record: {', '.join(affected_labs)}."
            else:
                affected_labs = target_assays

        elif cat_key == "nsaid_antifolate_clearance":
            interacting_list = [str(d).lower() for d in (spec.get("interacting_oncology_drugs") or ["pemetrexed", "methotrexate"])]
            for item in norm_items:
                for af_drug in interacting_list:
                    if _term_boundary_match(item["search_text"], af_drug):
                        canon_af = "pemetrexed" if af_drug in {"pemetrexed", "alimta"} else (
                            "methotrexate" if af_drug in {"methotrexate", "trexall"} else af_drug
                        )
                        if canon_af not in paired_onco:
                            paired_onco.append(canon_af)
            if not paired_onco:
                # Only emit NSAID renal-clearance interaction when pemetrexed or methotrexate is co-administered
                continue
            severity = "HIGH"
            cue = (
                f"Concurrent {matched_entry['display_name']} with {', '.join(paired_onco)}: {mechanism} "
                "Consider reviewing peri-infusion NSAID hold windows with the oncology pharmacist."
            )

        elif cat_key == "egcg_green_tea_extract":
            interacting_list = [str(d).lower() for d in (spec.get("interacting_oncology_drugs") or ["bortezomib"])]
            for item in norm_items:
                for bor_drug in interacting_list:
                    if _term_boundary_match(item["search_text"], bor_drug):
                        canon_bor = "bortezomib" if bor_drug in {"bortezomib", "velcade"} else (
                            "ixazomib" if bor_drug in {"ixazomib", "ninlaro"} else bor_drug
                        )
                        if canon_bor not in paired_onco:
                            paired_onco.append(canon_bor)
            if not paired_onco:
                severity = "MODERATE"
            else:
                severity = "HIGH"
                cue = (
                    f"Concurrent {matched_entry['display_name']} with boronic-acid proteasome inhibitor "
                    f"({', '.join(paired_onco)}): {mechanism} Discuss supplement reconciliation with the "
                    "oncology pharmacist and care team."
                )

        elif cat_key in {"st_johns_wort", "grapefruit_seville_orange", "cannabidiol_cbd"}:
            paired_onco = list(present_cyp3a4_onco)
            if paired_onco:
                cue += f" Potentially affected co-administered oncology agents: {', '.join(paired_onco)}."

        seen_categories.add(cat_key)
        findings.append(
            HerbalOtcInterferenceFinding(
                flag_code=flag_code,
                category=cat_key,
                matched_agent=matched_entry["display_name"],
                severity=severity,
                parsed_dose_mg=round(parsed_dose_mg, 4) if parsed_dose_mg is not None else None,
                paired_oncology_agents=paired_onco,
                affected_lab_analytes=affected_labs,
                mechanism=mechanism,
                discussion_cue=cue,
            )
        )

    return findings


def _is_test_documented(
    test_label: str,
    patterns: Sequence[str],
    documented_screenings: Optional[Sequence[str] | Mapping[str, Any]],
    lab_analytes_present: Optional[Sequence[str]],
    clinical_notes_text: str,
) -> bool:
    """Fail-closed check determining whether a baseline screening test is documented (negation-aware)."""
    pat_list = list(dict.fromkeys([test_label.lower(), *(p.lower() for p in patterns if p)]))

    # 1. Explicit documented_screenings list or mapping
    if isinstance(documented_screenings, Mapping):
        for k, v in documented_screenings.items():
            k_low = str(k).strip().lower()
            v_str = "" if v is None else str(v).strip().lower()
            if (
                v is False
                or v is None
                or v_str in {"", "missing", "not done", "not tested", "pending", "unknown", "none"}
                or _SCREENING_NEGATION_RE.search(v_str)
            ):
                continue
            combined = f"{k_low} {v_str}"
            if any(_term_boundary_match(combined, p) for p in pat_list):
                return True
    elif documented_screenings is not None:
        for entry in documented_screenings:
            e_low = str(entry).strip().lower()
            if not e_low:
                continue
            if _SCREENING_NEGATION_RE.search(e_low):
                continue
            if any(_term_boundary_match(e_low, p) for p in pat_list):
                return True

    # 2. Lab analytes present in lab panel
    if lab_analytes_present:
        for lab in lab_analytes_present:
            l_low = str(lab).strip().lower()
            if any(_term_boundary_match(l_low, p) for p in pat_list):
                return True

    # 3. Clinical notes text (strictly negation- and pending-aware)
    if clinical_notes_text:
        notes_low = clinical_notes_text.lower()
        for p in pat_list:
            regex = re.compile(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", re.IGNORECASE)
            for m in regex.finditer(notes_low):
                clause_start = max(
                    notes_low.rfind(".", 0, m.start()),
                    notes_low.rfind(";", 0, m.start()),
                    notes_low.rfind("\n", 0, m.start()),
                )
                prefix = notes_low[clause_start + 1 : m.start()][-50:]
                clause_ends = [
                    pos
                    for ch in (".", ";", "\n")
                    for pos in (notes_low.find(ch, m.end()),)
                    if pos != -1
                ]
                clause_end = min(clause_ends) if clause_ends else len(notes_low)
                suffix = notes_low[m.end() : min(clause_end, m.end() + 80)]
                if _SCREENING_NEGATION_RE.search(prefix) or _SCREENING_POST_NEGATION_RE.search(suffix):
                    continue
                # Guard against MRI pulse-sequence terms ("gradient echo", "spin echo", "echo planar") matching cardiac ECHO
                if p == "echo":
                    if re.search(r"\b(?:gradient|spin|planar|field|recall|multi[- ]?)\s*$", prefix) or re.match(
                        r"^\s*(?:planar|time|train|sequence)\b", suffix
                    ):
                        continue
                # Guard against bare "qtc" in DDI risk prose ("monitor for QTc prolongation") without an ECG or numeric ms measurement
                if p == "qtc":
                    clause_full = f"{prefix}qtc{suffix}"
                    if not re.search(r"\b(?:\d{3}\s*ms|ecg|ekg|electrocardiogram|baseline\s+qtc)\b", clause_full):
                        continue
                return True

    return False


def audit_pretreatment_safety_screenings(
    medications: Sequence[MedicationTimelineEntry | Mapping[str, Any] | str],
    documented_screenings: Optional[Sequence[str] | Mapping[str, Any]] = None,
    lab_analytes_present: Optional[Sequence[str]] = None,
    clinical_notes_text: str = "",
    *,
    config_path: Optional[Path | str] = None,
) -> list[PretreatmentScreeningAuditItem]:
    """Audit ASCO/NCCN/CPIC mandatory pre-treatment safety screenings for active/planned oncology regimens."""
    cfg = load_pharmacy_safety_config(config_path)
    rules: Mapping[str, Mapping[str, Any]] = cfg["pretreatment_safety_screenings"]
    norm_meds = _normalize_med_entries(medications)
    if not norm_meds:
        return []

    audit_items: list[PretreatmentScreeningAuditItem] = []

    def _evaluate_rule(
        category_id: str,
        authority: str,
        trigger_drugs: Sequence[str],
        required_tests: Sequence[str],
        doc_patterns: Mapping[str, Sequence[str]],
        base_cue: str,
        optional_tests: Sequence[str] = (),
    ) -> None:
        triggered_by: list[str] = []
        for m in norm_meds:
            for trig in trigger_drugs:
                if _term_boundary_match(m["search_text"], str(trig)):
                    if m["display_name"] not in triggered_by:
                        triggered_by.append(m["display_name"])
                    break
        if not triggered_by:
            return

        documented: list[str] = []
        missing: list[str] = []
        for req in required_tests:
            pats = doc_patterns.get(req) or [req]
            if _is_test_documented(req, pats, documented_screenings, lab_analytes_present, clinical_notes_text):
                documented.append(req)
            else:
                missing.append(req)

        opt_missing: list[str] = []
        for opt_t in optional_tests:
            opt_pats = doc_patterns.get(opt_t) or [opt_t]
            if not _is_test_documented(opt_t, opt_pats, documented_screenings, lab_analytes_present, clinical_notes_text):
                opt_missing.append(opt_t)

        if not missing:
            status: Literal["DOCUMENTED", "PARTIALLY_DOCUMENTED", "MISSING_BASELINE_SCREENING"] = "DOCUMENTED"
            sev: Literal["HIGH", "MODERATE", "INFO"] = "INFO"
            cue = (
                f"Baseline {category_id} screening ({', '.join(documented)}) documented for "
                f"{', '.join(triggered_by)}."
            )
            if opt_missing:
                cue += f" Optional recommended viral screening to confirm if clinically indicated: {', '.join(opt_missing)}."
        elif documented:
            status = "PARTIALLY_DOCUMENTED"
            sev = "MODERATE"
            cue = (
                f"Partially documented baseline {category_id} screening for {', '.join(triggered_by)} "
                f"(documented: {', '.join(documented)}; missing: {', '.join(missing)}). {base_cue}"
            )
        else:
            status = "MISSING_BASELINE_SCREENING"
            sev = "HIGH"
            cue = (
                f"No baseline {category_id} screening documented for {', '.join(triggered_by)} "
                f"(missing: {', '.join(missing)}). {base_cue}"
            )

        audit_items.append(
            PretreatmentScreeningAuditItem(
                category=category_id,
                guideline_authority=authority,
                triggered_by_drugs=triggered_by,
                required_tests=list(required_tests),
                documented_tests=documented,
                missing_tests=missing,
                optional_recommended_tests=list(optional_tests),
                optional_missing_tests=opt_missing,
                status=status,
                severity=sev,
                discussion_cue=cue,
            )
        )

    for cat_key in (
        "hbv_hcv_hiv_serology",
        "cardiac_lvef_ecg",
        "pulmonary_ild_screening",
        "endocrine_glucose_baseline",
    ):
        rule = rules.get(cat_key)
        if not isinstance(rule, Mapping):
            continue
        _evaluate_rule(
            category_id=cat_key,
            authority=str(rule.get("guideline_authority") or "ASCO/NCCN"),
            trigger_drugs=list(rule.get("trigger_drugs") or []),
            required_tests=list(rule.get("required_tests") or []),
            doc_patterns=rule.get("documentation_patterns") or {},
            base_cue=str(rule.get("discussion_cue") or ""),
            optional_tests=list(rule.get("optional_recommended_tests") or []),
        )

    cpic_rule = rules.get("cpic_level_a_pgx")
    if isinstance(cpic_rule, Mapping) and isinstance(cpic_rule.get("gene_rules"), Mapping):
        cpic_auth = str(cpic_rule.get("guideline_authority") or "CPIC Level A / FDA")
        for gene_key, g_rule in cpic_rule["gene_rules"].items():
            if not isinstance(g_rule, Mapping):
                continue
            _evaluate_rule(
                category_id=f"cpic_level_a_pgx:{gene_key}",
                authority=cpic_auth,
                trigger_drugs=list(g_rule.get("trigger_drugs") or []),
                required_tests=list(g_rule.get("required_tests") or []),
                doc_patterns=g_rule.get("documentation_patterns") or {},
                base_cue=str(g_rule.get("discussion_cue") or ""),
            )

    return audit_items


def _latest_normalized_lab(
    lab_audits: Mapping[str, LabSeriesAudit],
    candidates: Sequence[str],
    ctcae_analyte: str,
) -> Optional[tuple[date, float]]:
    audit = _lookup_audit_case_insensitive(lab_audits, candidates)
    if audit is None:
        return None
    dated: list[tuple[date, float]] = []
    for d in audit.all_draws:
        val = _normalize_ctcae_value(ctcae_analyte, d.value_num, d.unit_canonical)
        if val is not None:
            dated.append((d.draw_date, val))
    if not dated:
        return None
    dated.sort(key=lambda pair: pair[0])
    return dated[-1]


def run_oncology_pharmacy_and_calculator_forensics(
    *,
    lab_audits: Optional[Mapping[str, LabSeriesAudit] | Sequence[LabSeriesAudit]] = None,
    medications: Sequence[MedicationTimelineEntry | Mapping[str, Any] | str] = (),
    supplements: Sequence[Mapping[str, Any] | str] = (),
    patient_demographics: Optional[Mapping[str, Any]] = None,
    carboplatin_orders: Sequence[Mapping[str, Any]] = (),
    documented_screenings: Optional[Sequence[str] | Mapping[str, Any]] = None,
    clinical_notes_text: str = "",
    active_radiotherapy: bool = False,
    has_bone_metastases: bool = False,
    baseline_qtc_ms: Optional[float] = None,
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
    config_path: Optional[Path | str] = None,
) -> OncologyPharmacyCalculatorReport:
    """Top-level Wave 1 Stage 2A aggregator for CTCAE grading, clinical calculators, pharmacy & screenings."""
    audits_map: dict[str, LabSeriesAudit] = {}
    if isinstance(lab_audits, Mapping):
        audits_map = dict(lab_audits)
    elif lab_audits is not None:
        audits_map = {a.canonical_name: a for a in lab_audits}

    demo = dict(patient_demographics or {})

    # Auto-derive pre-treatment baseline values for relative-to-baseline CTCAE rules (ALT, AST, ALP, TBIL, Creatinine)
    med_timeline_objs = [m for m in medications if isinstance(m, MedicationTimelineEntry)]
    tx_anchor_dt = _infer_oncology_treatment_start_date(med_timeline_objs)
    if tx_anchor_dt is None:
        norm_for_tx = _normalize_med_entries(medications, include_completed=True)
        cand_starts = [m["start_date"] for m in norm_for_tx if m["start_date"] is not None]
        tx_anchor_dt = min(cand_starts) if cand_starts else None

    auto_baseline_values: dict[str, float] = {}
    if isinstance(demo.get("baseline_values"), Mapping):
        for bk, bv in demo["baseline_values"].items():
            fv = _coerce_optional_float(bv)
            if fv is not None:
                auto_baseline_values[str(bk)] = fv
    if tx_anchor_dt is not None:
        for b_analyte in ("ALT", "AST", "ALP", "Total_Bilirubin", "Creatinine"):
            if b_analyte in auto_baseline_values:
                continue
            b_aud = _lookup_audit_case_insensitive(audits_map, (b_analyte, b_analyte.replace("_", " ")))
            if b_aud is None:
                continue
            pre_pts = [
                (d.draw_date, _normalize_ctcae_value(b_analyte, d.value_num, d.unit_canonical))
                for d in b_aud.all_draws
                if d.draw_date <= tx_anchor_dt
            ]
            pre_pts = [(dt, v) for dt, v in pre_pts if v is not None]
            if pre_pts:
                strict_pre = [(dt, v) for dt, v in pre_pts if dt < tx_anchor_dt]
                chosen_pool = strict_pre if strict_pre else pre_pts
                chosen_pool.sort(key=lambda pair: pair[0])
                auto_baseline_values[b_analyte] = chosen_pool[-1][1]

    # 1. CTCAE auto-grading across all supported & extended analytes (excluding hemolysis artifacts & biochemical-only TSH from high-grade SAE list)
    ctcae_series = grade_ctcae_all_series(
        audits_map,
        draw_ref_bounds=draw_ref_bounds,
        baseline_values=auto_baseline_values or None,
    )
    severe_hypothyroid_clinical = bool(
        re.search(r"\b(?:myxedema|severe\s+hypothyroidism|hypothyroid\s+coma)\b", clinical_notes_text or "", re.IGNORECASE)
    )
    ctcae_high_grade = [
        rec
        for summary in ctcae_series.values()
        for rec in summary.draw_grades
        if rec.grade >= 3
        and not rec.pre_analytical_artifact_suspected
        and (not rec.biochemical_screen_only or severe_hypothyroid_clinical)
    ]
    ctcae_high_grade.sort(key=lambda r: (r.draw_date or date.min, -r.grade, r.analyte))

    # 2. Albumin-corrected Calcium across paired Ca/Alb draws (or demographics override)
    corr_ca_series: list[CorrectedCalciumResult] = []
    ca_audit = _lookup_audit_case_insensitive(audits_map, ("Calcium", "Calcium, Serum"))
    alb_audit = _lookup_audit_case_insensitive(audits_map, ("Albumin", "Albumin, Serum"))
    bcp_active = bool(alb_audit is not None and alb_audit.suspected_analytical_lab_offset)
    if ca_audit is not None and alb_audit is not None:
        for d in sorted(ca_audit.all_draws, key=lambda x: x.draw_date):
            ca_mg = _normalize_ctcae_value("Calcium", d.value_num, d.unit_canonical)
            if ca_mg is None or ca_mg <= 0.0:
                continue
            alb_g = _find_paired_albumin_g_dl(d.draw_date, d.performing_lab, alb_audit.all_draws, window_days=3)
            if alb_g is None or alb_g <= 0.0:
                continue
            lo, hi = _lookup_draw_ref_bounds(d, draw_ref_bounds)
            lo_n = _normalize_ctcae_bound("Calcium", lo, d.unit_canonical) or 8.5
            hi_n = _normalize_ctcae_bound("Calcium", hi, d.unit_canonical) or 10.5
            if lo_n >= hi_n:
                lo_n, hi_n = 8.5, 10.5
            corr_ca_series.append(
                compute_albumin_corrected_calcium(
                    ca_mg,
                    alb_g,
                    calcium_lln_mg_dl=lo_n,
                    calcium_uln_mg_dl=hi_n,
                    draw_date=d.draw_date,
                    bcp_offset_active=bcp_active,
                )
            )
    corrected_ca = corr_ca_series[-1] if corr_ca_series else None

    # 3. Cockcroft-Gault CrCl (with Devine IBW/AdjBW_0.4 + 2021 CKD-EPI when height_cm is known) & Mosteller BSA
    crcl_res: Optional[CockcroftGaultResult] = None
    latest_cr = _latest_normalized_lab(audits_map, ("Creatinine", "Creatinine, Serum", "Cr"), "Creatinine")
    cr_for_cg = latest_cr[1] if latest_cr is not None else _coerce_optional_float(demo.get("serum_cr_mg_dl"))
    demo_age = _coerce_optional_float(demo.get("age_years"))
    demo_wt = _coerce_optional_float(demo.get("weight_kg"))
    demo_ht = _coerce_optional_float(demo.get("height_cm"))
    if (
        demo_age is not None
        and demo_wt is not None
        and demo.get("sex") is not None
        and cr_for_cg is not None
        and cr_for_cg > 0.0
    ):
        try:
            crcl_res = compute_cockcroft_gault_crcl(
                age_years=demo_age,
                weight_kg=demo_wt,
                serum_cr_mg_dl=float(cr_for_cg),
                sex=str(demo["sex"]),
                height_cm=demo_ht,
            )
        except ValueError:
            crcl_res = None

    bsa_res: Optional[MostellerBsaResult] = None
    if demo_ht is not None and demo_wt is not None:
        try:
            bsa_res = compute_mosteller_bsa(
                height_cm=demo_ht,
                weight_kg=demo_wt,
            )
        except ValueError:
            bsa_res = None

    # 4. Carboplatin Calvert AUC checks (uses recommended IBW/AdjBW_0.4 CrCl when explicit gfr_ml_min is omitted)
    calvert_checks: list[CarboplatinCalvertResult] = []
    for order in carboplatin_orders:
        if not isinstance(order, Mapping):
            continue
        t_auc = _coerce_optional_float(order.get("target_auc"))
        gfr = _coerce_optional_float(order.get("gfr_ml_min"))
        if gfr is None and crcl_res is not None:
            gfr = crcl_res.recommended_dosing_crcl_ml_min or crcl_res.crcl_ml_min
        if gfr is None:
            gfr = _coerce_optional_float(demo.get("gfr_ml_min"))
        if t_auc is None or gfr is None:
            continue
        presc = _coerce_optional_float(order.get("prescribed_dose_mg"))
        raw_cap = order.get("gfr_cap_ml_min")
        cap = 125.0 if raw_cap is None else _coerce_optional_float(raw_cap)
        if cap is None:
            continue
        try:
            calvert_checks.append(
                compute_carboplatin_calvert_dose(
                    target_auc=t_auc,
                    gfr_ml_min=gfr,
                    prescribed_dose_mg=presc,
                    gfr_cap_ml_min=cap,
                )
            )
        except ValueError:
            continue

    # 5. NCI-ODWG Hepatic Dysfunction & Child-Pugh (pulling per-draw ULNs, lab INR, and subjective verification status)
    odwg_res: Optional[NciOdwgHepaticResult] = None
    tbil_audit_for_hep = _lookup_audit_case_insensitive(
        audits_map, ("Total_Bilirubin", "Total Bilirubin", "TBIL")
    )
    ast_audit_for_hep = _lookup_audit_case_insensitive(audits_map, ("AST", "AST (SGOT)"))
    latest_tbil = _latest_normalized_lab(
        audits_map, ("Total_Bilirubin", "Total Bilirubin", "TBIL"), "Total_Bilirubin"
    )
    latest_ast = _latest_normalized_lab(audits_map, ("AST", "AST (SGOT)"), "AST")
    latest_alt_hep = _latest_normalized_lab(audits_map, ("ALT", "ALT (SGPT)"), "ALT")
    latest_alp_hep = _latest_normalized_lab(audits_map, ("ALP", "Alkaline Phosphatase"), "ALP")
    if latest_tbil is not None and latest_ast is not None:
        tbil_uln = _coerce_optional_float(demo.get("tbil_uln_mg_dl"))
        if tbil_uln is None and tbil_audit_for_hep is not None and tbil_audit_for_hep.all_draws:
            last_tb_d = max(tbil_audit_for_hep.all_draws, key=lambda d: d.draw_date)
            _, tb_hi = _lookup_draw_ref_bounds(last_tb_d, draw_ref_bounds)
            tbil_uln = _normalize_ctcae_bound("Total_Bilirubin", tb_hi, last_tb_d.unit_canonical)
        ast_uln = _coerce_optional_float(demo.get("ast_uln_u_l"))
        if ast_uln is None and ast_audit_for_hep is not None and ast_audit_for_hep.all_draws:
            last_ast_d = max(ast_audit_for_hep.all_draws, key=lambda d: d.draw_date)
            _, ast_hi = _lookup_draw_ref_bounds(last_ast_d, draw_ref_bounds)
            ast_uln = _normalize_ctcae_bound("AST", ast_hi, last_ast_d.unit_canonical)
        try:
            odwg_res = compute_nci_odwg_hepatic_group(
                total_bilirubin_mg_dl=latest_tbil[1],
                ast_u_l=latest_ast[1],
                tbil_uln_mg_dl=1.2 if (tbil_uln is None or tbil_uln <= 0.0) else tbil_uln,
                ast_uln_u_l=40.0 if (ast_uln is None or ast_uln <= 0.0) else ast_uln,
                alt_u_l=latest_alt_hep[1] if latest_alt_hep is not None else None,
                alp_u_l=latest_alp_hep[1] if latest_alp_hep is not None else None,
            )
        except ValueError:
            odwg_res = None

    cp_res: Optional[ChildPughResult] = None
    latest_alb = None
    if alb_audit is not None:
        alb_pts = [
            (d.draw_date, _normalize_albumin_g_dl(d))
            for d in alb_audit.all_draws
        ]
        alb_pts = [(dt, v) for dt, v in alb_pts if v is not None and v > 0.0]
        if alb_pts:
            alb_pts.sort(key=lambda pair: pair[0])
            latest_alb = alb_pts[-1][1]
    inr_val = _coerce_optional_float(demo.get("inr"))
    if inr_val is None:
        inr_audit = _lookup_audit_case_insensitive(audits_map, ("INR", "International Normalized Ratio", "PT-INR"))
        if inr_audit is not None:
            inr_pts = [
                (d.draw_date, float(d.value_num))
                for d in inr_audit.all_draws
                if d.value_num is not None and math.isfinite(float(d.value_num)) and float(d.value_num) > 0.0
            ]
            if inr_pts:
                inr_pts.sort(key=lambda pair: pair[0])
                inr_val = inr_pts[-1][1]
    if latest_tbil is not None and latest_alb is not None and inr_val is not None and inr_val > 0.0:
        asc_doc = "ascites" in demo and demo.get("ascites") is not None
        enc_doc = "encephalopathy" in demo and demo.get("encephalopathy") is not None
        try:
            cp_res = compute_child_pugh_score(
                total_bilirubin_mg_dl=latest_tbil[1],
                albumin_g_dl=latest_alb,
                inr=inr_val,
                ascites=demo.get("ascites") or "none",
                encephalopathy=demo.get("encephalopathy") or "none",
                ascites_documented=asc_doc,
                encephalopathy_documented=enc_doc,
            )
        except ValueError:
            cp_res = None

    # 6. ALP bone-vs-hepatic hint & Steroid-induced lab effects
    alp_hint = detect_alp_bone_vs_hepatic_hint(
        audits_map,
        has_bone_metastases=has_bone_metastases,
        clinical_notes_text=clinical_notes_text,
    )
    steroid_effects = detect_steroid_induced_lab_effects(medications, audits_map)

    # 7. Oncology Clinical Pharmacy Safety & Pre-Treatment Screenings
    gastric_ph = detect_gastric_ph_tki_interactions(medications, config_path=config_path)

    latest_k = _latest_normalized_lab(audits_map, ("Potassium", "Potassium, Serum", "K+"), "Potassium")
    latest_mg = _latest_normalized_lab(audits_map, ("Magnesium", "Magnesium, Serum", "Mg"), "Magnesium")
    eff_qtc_ms = baseline_qtc_ms if baseline_qtc_ms is not None else _coerce_optional_float(demo.get("baseline_qtc_ms"))
    eff_corr_ca = corrected_ca.corrected_calcium_mg_dl if corrected_ca is not None else (
        _latest_normalized_lab(audits_map, ("Calcium", "Calcium, Serum"), "Calcium")[1]
        if _latest_normalized_lab(audits_map, ("Calcium", "Calcium, Serum"), "Calcium") is not None
        else None
    )
    qtc_assessment = detect_cumulative_qtc_burden(
        medications,
        potassium_meq_l=latest_k[1] if latest_k is not None else None,
        magnesium_mg_dl=latest_mg[1] if latest_mg is not None else None,
        qtc_ms=eff_qtc_ms,
        corrected_calcium_mg_dl=eff_corr_ca,
        config_path=config_path,
    )

    lab_names_present = sorted({a.canonical_name for a in audits_map.values()})
    combined_meds_supps: list[Any] = [*medications, *supplements]
    herbal_findings = detect_herbal_otc_interferences(
        combined_meds_supps,
        active_radiotherapy=active_radiotherapy,
        lab_analytes_present=lab_names_present,
        crcl_ml_min=(crcl_res.recommended_dosing_crcl_ml_min or crcl_res.crcl_ml_min) if crcl_res is not None else None,
        config_path=config_path,
    )
    screening_audits = audit_pretreatment_safety_screenings(
        medications,
        documented_screenings=documented_screenings,
        lab_analytes_present=lab_names_present,
        clinical_notes_text=clinical_notes_text,
        config_path=config_path,
    )

    # Aggregate summary flags and collaborative discussion cues cleanly
    summary_flags: list[str] = []
    discussion_cues: list[str] = []

    def _add_flag(code: str) -> None:
        if code and code not in summary_flags:
            summary_flags.append(code)

    def _add_cue(text: str) -> None:
        if text and text not in discussion_cues:
            discussion_cues.append(text)

    for rec in ctcae_high_grade:
        _add_flag(f"CTCAE_GRADE_{rec.grade}_{rec.analyte.upper()}")
    if corrected_ca is not None:
        for f in corrected_ca.flags:
            _add_flag(f)
        if corrected_ca.flags:
            _add_cue(corrected_ca.discussion_cue)
    if crcl_res is not None:
        for f in crcl_res.flags:
            _add_flag(f)
        if crcl_res.flags:
            _add_cue(crcl_res.discussion_cue)
    if bsa_res is not None:
        for f in bsa_res.flags:
            _add_flag(f)
    for cal in calvert_checks:
        for f in cal.flags:
            _add_flag(f)
        if cal.dose_deviation_exceeds_15pct:
            _add_cue(cal.discussion_cue)
    if odwg_res is not None:
        for f in odwg_res.flags:
            _add_flag(f)
        if odwg_res.odwg_group != "NORMAL":
            _add_cue(odwg_res.discussion_cue)
    if cp_res is not None:
        for f in cp_res.flags:
            _add_flag(f)
        if cp_res.child_pugh_class in {"B", "C"} or cp_res.subjective_components_unverified:
            if cp_res.child_pugh_class in {"B", "C"}:
                _add_flag(f"CHILD_PUGH_CLASS_{cp_res.child_pugh_class}")
            _add_cue(cp_res.discussion_cue)
    if alp_hint is not None:
        _add_flag(alp_hint.flag_code)
        _add_cue(alp_hint.discussion_cue)
    for se in steroid_effects:
        _add_flag(se.flag_code)
        _add_cue(se.discussion_cue)
    for gp in gastric_ph:
        _add_flag(gp.flag_code)
        _add_cue(gp.discussion_cue)
    for qf in qtc_assessment.flags:
        _add_flag(qf)
    if qtc_assessment.risk_level in {"MODERATE", "HIGH", "CRITICAL"}:
        _add_cue(qtc_assessment.discussion_cue)
    for hf in herbal_findings:
        _add_flag(hf.flag_code)
        _add_cue(hf.discussion_cue)
    for sa in screening_audits:
        if sa.status != "DOCUMENTED":
            _add_flag(f"SCREENING_{sa.status}:{sa.category}")
            _add_cue(sa.discussion_cue)

    return OncologyPharmacyCalculatorReport(
        ctcae_series=ctcae_series,
        ctcae_high_grade_events=ctcae_high_grade,
        corrected_calcium=corrected_ca,
        corrected_calcium_series=corr_ca_series,
        cockcroft_gault_crcl=crcl_res,
        mosteller_bsa=bsa_res,
        carboplatin_calvert_checks=calvert_checks,
        nci_odwg_hepatic=odwg_res,
        child_pugh=cp_res,
        alp_fractionation_hint=alp_hint,
        steroid_lab_effects=steroid_effects,
        gastric_ph_interactions=gastric_ph,
        qtc_burden=qtc_assessment,
        herbal_otc_interferences=herbal_findings,
        pretreatment_screenings=screening_audits,
        summary_flags=summary_flags,
        discussion_cues=discussion_cues,
    )
