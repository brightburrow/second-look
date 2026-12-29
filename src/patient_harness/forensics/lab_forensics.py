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

from pydantic import BaseModel, Field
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
        "10^9/l",
        "10*9/l",
        "x10^9/l",
        "x10*9/l",
        "x10e9/l",
        "thousand/ul",
        "thou/ul",
        "k/mm3",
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
    "sodium_critical_low_mmol_l": 120.0,
    "sodium_critical_high_mmol_l": 160.0,
    "calcium_critical_high_mg_dl": 13.0,
    "hemoglobin_critical_low_g_dl": 7.0,
    "platelets_critical_low_per_ul": 50000.0,
    "anc_critical_low_per_ul": 500.0,
    "radiology_emergent_keywords": [
        "midline shift",
        "herniation",
        "uncal herniation",
        "tonsillar herniation",
        "acute hemorrhage",
        "intracranial hemorrhage",
        "acute mass effect",
        "acute hydrocephalus",
        "spinal cord compression",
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
        ),
    },
    "Anion Gap": {
        "unit_canonical": "mmol/L",
        "aliases": ("anion gap",),
    },
    "LDH": {
        "unit_canonical": "U/L",
        "aliases": ("ldh", "lactate dehydrogenase"),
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
        "CRITICAL_ELECTROLYTE",
        "CRITICAL_HEMATOLOGY",
        "EMERGENT_RADIOLOGY",
    ]
    severity: Literal["EMERGENT", "URGENT"] = "EMERGENT"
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
    u_low = unit_in.lower().replace("μ", "u").replace("µ", "u").replace(" ", "")
    t_low = target_unit.lower().replace("μ", "u").replace("µ", "u").replace(" ", "")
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

    converted, _ = normalize_unit_and_value(canonical_name, val, unit_in, target_unit)
    if converted is None or not math.isfinite(float(converted)):
        return None
    return float(converted)


def _lookup_draw_ref_bounds(
    draw: LabDraw | Mapping[str, Any],
    draw_ref_bounds: Optional[Mapping[Any, tuple[Optional[float], Optional[float]]]] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Extract per-draw `(low, high)` reference bounds from draw attributes, mapping keys, or lookup map."""
    if isinstance(draw, Mapping):
        lo = _coerce_optional_float(draw.get("ref_low") if "ref_low" in draw else draw.get("low"))
        hi = _coerce_optional_float(draw.get("ref_high") if "ref_high" in draw else draw.get("high"))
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
        raw_flag = draw.get("abnormal_flag") if draw.get("abnormal_flag") is not None else draw.get("flag")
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
        # Non-finite numeric values (NaN/Inf) are never normal
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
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
        if norm_val is not None:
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


def audit_medications_against_lab_peaks(
    medications: Sequence[MedicationTimelineEntry],
    lab_audits: Mapping[str, LabSeriesAudit],
    *,
    monitored_labs: Sequence[str] = ("ALT", "AST", "Total_Bilirubin"),
    hold_match_window_days: int = 14,
    ref_bounds: Mapping[str, tuple[Optional[float], Optional[float]]] = DEFAULT_REFERENCE_BOUNDS,
) -> list[MedicationPeakAudit]:
    """Verify medication hold and restart dates directly against raw lab peaks."""
    peak_audits: list[MedicationPeakAudit] = []

    for med in medications:
        for lab_name in monitored_labs:
            audit = lab_audits.get(lab_name)
            if audit is None:
                continue
            numeric_draws = [
                d for d in audit.all_draws if d.value_num is not None and math.isfinite(float(d.value_num))
            ]
            if not numeric_draws:
                continue

            # Restrict to draws on or after start_date if known (with 7-day buffer)
            if med.start_date is not None:
                relevant = [d for d in numeric_draws if d.draw_date >= med.start_date]
            else:
                relevant = list(numeric_draws)
            if not relevant:
                continue

            peak_draw = max(relevant, key=lambda d: (float(d.value_num or 0.0), d.draw_date))
            peak_val = float(peak_draw.value_num or 0.0)
            uln = (ref_bounds.get(lab_name) or (None, None))[1]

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

            # Find first restart date on/after matched hold or peak
            anchor_date = matched_hold or peak_draw.draw_date
            restarts_after = [rd for rd in sorted(med.restart_dates) if rd >= anchor_date]
            matched_restart = restarts_after[0] if restarts_after else None

            post_restart_max: Optional[float] = None
            resolved_after_hold: Optional[bool] = None
            if matched_restart is not None:
                post_draws = [d for d in numeric_draws if d.draw_date >= matched_restart]
                if post_draws:
                    post_restart_max = max(float(d.value_num or 0.0) for d in post_draws)
                    resolved_after_hold = post_restart_max < peak_val and (
                        uln is None or post_restart_max <= uln * 1.5
                    )

            discrepancies: list[str] = []
            if med.hold_dates and not hold_verified:
                discrepancies.append(
                    f"{med.canonical_name} hold date(s) {[d.isoformat() for d in med.hold_dates]} "
                    f"do not align within {hold_match_window_days}d of {lab_name} peak "
                    f"{peak_val:g} {audit.unit_canonical} on {peak_draw.draw_date.isoformat()}"
                )
            elif not med.hold_dates and uln is not None and peak_val >= 3.0 * uln:
                discrepancies.append(
                    f"Marked {lab_name} elevation ({peak_val:g} {audit.unit_canonical} on "
                    f"{peak_draw.draw_date.isoformat()}, >=3x ULN) occurred during {med.canonical_name} "
                    f"without a documented hold date"
                )
            if matched_hold is not None and med.start_date is not None and matched_hold < med.start_date:
                discrepancies.append(
                    f"Hold date {matched_hold.isoformat()} precedes start date {med.start_date.isoformat()}"
                )
            if med.restart_dates and med.hold_dates:
                earliest_hold = min(med.hold_dates)
                for rd in sorted(med.restart_dates):
                    if rd < earliest_hold:
                        discrepancies.append(
                            f"Restart date {rd.isoformat()} precedes hold date {earliest_hold.isoformat()}"
                        )

            # Record peak audit whenever there is a hold/restart to verify OR a clinically elevated peak (>=2x ULN)
            if med.hold_dates or med.restart_dates or (uln is not None and peak_val >= 2.0 * uln):
                peak_audits.append(
                    MedicationPeakAudit(
                        medication_name=med.canonical_name,
                        lab_name=lab_name,
                        peak_value=peak_val,
                        peak_unit=audit.unit_canonical,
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
    val, _ = normalize_unit_and_value(lab_name, float(draw.value_num), draw.unit_canonical, "g/dL")
    if val is None or not math.isfinite(float(val)):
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
    if draw.value_num is not None and math.isfinite(float(draw.value_num)) and float(draw.value_num) >= 1.0:
        return True
    flag_up = (draw.abnormal_flag or "").strip().upper()
    if flag_up in _ABNORMAL_FLAGS:
        return True
    raw_low = (draw.value_raw or "").strip().lower()
    if re.search(r"\b(?:[1-4]\+|moderate|marked|gross|severe|hemolyz)\b", raw_low):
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
        same_day = hemo_by_date.get(kd.draw_date, ())
        if any(_is_hemolyzed_draw(h) for h in same_day):
            if k_val >= 5.2 or (kd.abnormal_flag or "").strip().upper() in _ABNORMAL_FLAGS:
                h_match = next(h for h in same_day if _is_hemolyzed_draw(h))
                hemolyzed_k.append((kd, k_val, h_match))
        elif any(_is_hemolysis_free_draw(h) for h in same_day):
            if 3.5 <= k_val <= 5.1:
                h_match = next(h for h in same_day if _is_hemolysis_free_draw(h))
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
    hi_vals = [v for _, v, _ in hemolyzed_k]
    ok_vals = [v for _, v, _ in clean_k]
    evidence_dates = sorted({d.draw_date for d1, _, d2, _, _ in paired_deltas for d in (d1, d2)})
    labs_involved = sorted(
        {
            lab
            for d in (*(x[0] for x in hemolyzed_k), *(x[0] for x in clean_k))
            for lab in ((d.performing_lab or "").strip(),)
            if lab
        }
    )
    lab_note = f" across distinct labs ({', '.join(labs_involved)})" if labs_involved else ""
    rationale = (
        f"Pre-analytical hemolysis-associated pseudohyperkalemia offset detected{lab_note}: "
        f"{len(hemolyzed_k)} elevated Potassium draws ({min(hi_vals):.1f}-{max(hi_vals):.1f} mmol/L) "
        f"occurred with documented Hemolysis Index >=2+/abnormal, whereas {len(clean_k)} paired "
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
    u_low = (draw.unit_canonical or "").strip().lower().replace("μ", "u").replace("µ", "u").replace(" ", "")
    if u_low in _THOUSAND_COUNT_UNITS:
        return float(draw.value_num) * 1000.0
    if u_low in {"/ul", "cells/ul", "/mm3", "1/ul", "10^6/l", ""}:
        return float(draw.value_num)
    converted, _ = normalize_unit_and_value(lab_name, float(draw.value_num), draw.unit_canonical, "/uL")
    if converted is None or not math.isfinite(float(converted)):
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

    # Reset negation scope after the last contrastive/new-finding pivot inside local_prefix
    last_pivot = None
    for pm in _NEGATION_RESET_PIVOT_RE.finditer(local_prefix):
        last_pivot = pm
    if last_pivot is not None:
        local_prefix = local_prefix[last_pivot.end() :]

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

    return bool(_NEGATION_PREFIX_RE.search(local_prefix))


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
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="SEVERE_TRANSAMINITIS",
                        severity="EMERGENT",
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

    # 2. Hy's Law (ALT or AST >= 3x ULN + Total Bilirubin >= 2x ULN within <=7 days)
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
                    # Note ALP context if available (closest draw to tbil_d)
                    alp_note = ""
                    if alp_audit is not None:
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
                            if alp_v < alp_max_mult * alp_uln:
                                alp_note = f", ALP {alp_v:g} (<{alp_max_mult:g}x ULN hepatocellular)"
                            else:
                                alp_note = f", ALP {alp_v:g} (mixed/cholestatic pattern)"
                    hys_seen_dates.add(tbil_d.draw_date)
                    alerts.append(
                        UrgentClinicalTriageAlert(
                            category="HY_LAW_DILI",
                            severity="EMERGENT",
                            event_date=tbil_d.draw_date,
                            metric_or_keyword=f"Hy's Law ({enzyme} + Total_Bilirubin)",
                            observed_value=(
                                f"{enzyme} {peak_enz_val:g} U/L + "
                                f"TBIL {tbil_mg_dl:g} mg/dL{alp_note}"
                            ),
                            threshold_rule=(
                                f"{enzyme} >= {hys_alt_mult:g}x ULN ({hys_alt_mult * uln:g} U/L) AND "
                                f"Total Bilirubin >= {tbil_mult:g}x ULN ({tbil_mult * tbil_uln:g} mg/dL)"
                            ),
                            recommended_escalation=(
                                "Urgent physician evaluation for potential Hy's Law drug-induced liver injury (DILI)."
                            ),
                            source_id=f"{peak_enz.raw_series_id}+{tbil_d.raw_series_id}",
                        )
                    )

    # 3. Critical electrolytes: K+, Na+, Ca
    k_audit = lab_audits.get("Potassium")
    if k_audit is not None:
        k_hi = float(cfg["potassium_critical_high_mmol_l"])
        k_lo = float(cfg["potassium_critical_low_mmol_l"])
        hemo_audit = _find_hemolysis_audit(lab_audits)
        hemo_by_date: dict[date, list[LabDraw]] = {}
        if hemo_audit is not None:
            for hd in hemo_audit.all_draws:
                hemo_by_date.setdefault(hd.draw_date, []).append(hd)

        def _is_resolved_hemolyzed_k(draw: LabDraw) -> bool:
            """Return True ONLY when draw has concurrent documented hemolysis AND a subsequent <=7d hemolysis-free normal K+."""
            if not hemo_by_date:
                return False
            same_day_hemo = hemo_by_date.get(draw.draw_date, ())
            if not any(_is_hemolyzed_draw(h) for h in same_day_hemo):
                return False
            for other in k_audit.all_draws:
                delta_days = (other.draw_date - draw.draw_date).days
                if 0 <= delta_days <= 7 and other is not draw:
                    ov = _normalize_value_to_unit("Potassium", other.value_num, other.unit_canonical, "mmol/L")
                    if ov is not None and 3.5 <= ov <= 5.1:
                        other_hemo = hemo_by_date.get(other.draw_date, ())
                        if any(_is_hemolysis_free_draw(h) for h in other_hemo):
                            return True
            return False

        for d in k_audit.all_draws:
            k_val = _normalize_value_to_unit("Potassium", d.value_num, d.unit_canonical, "mmol/L")
            if k_val is None:
                continue
            if k_val >= k_hi:
                if _is_resolved_hemolyzed_k(d):
                    continue
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT",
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
                        event_date=d.draw_date,
                        metric_or_keyword="Potassium",
                        observed_value=f"{k_val:g} {d.unit_canonical or 'mmol/L'}",
                        threshold_rule=f"K+ <= {k_lo:g} mmol/L (severe hypokalemia)",
                        recommended_escalation="Urgent clinical evaluation for severe hypokalemia and arrhythmia risk.",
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
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT",
                        event_date=d.draw_date,
                        metric_or_keyword="Sodium",
                        observed_value=f"{na_val:g} {d.unit_canonical or 'mmol/L'}",
                        threshold_rule=f"Na+ <= {na_lo:g} or >= {na_hi:g} mmol/L",
                        recommended_escalation="Immediate physician evaluation for critical dysnatremia.",
                        source_id=d.raw_series_id,
                    )
                )

    ca_audit = lab_audits.get("Calcium")
    if ca_audit is not None:
        ca_hi = float(cfg["calcium_critical_high_mg_dl"])
        for d in ca_audit.all_draws:
            ca_mg_dl = _normalize_value_to_unit("Calcium", d.value_num, d.unit_canonical, "mg/dL")
            if ca_mg_dl is not None and ca_mg_dl >= ca_hi:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_ELECTROLYTE",
                        severity="EMERGENT",
                        event_date=d.draw_date,
                        metric_or_keyword="Calcium",
                        observed_value=f"{ca_mg_dl:g} mg/dL",
                        threshold_rule=f"Ca >= {ca_hi:g} mg/dL (critical hypercalcemia)",
                        recommended_escalation="Immediate clinical evaluation for severe hypercalcemia.",
                        source_id=d.raw_series_id,
                    )
                )

    # 4. Critical hematology: Hgb <= 7.0, Platelets <= 50 K/uL (50,000 /uL), ANC <= 0.5 K/uL (500 /uL)
    hgb_audit = lab_audits.get("Hemoglobin")
    if hgb_audit is not None:
        hgb_lo = float(cfg["hemoglobin_critical_low_g_dl"])
        for d in hgb_audit.all_draws:
            val_g_dl = _normalize_value_to_unit("Hemoglobin", d.value_num, d.unit_canonical, "g/dL")
            if val_g_dl is not None and val_g_dl <= hgb_lo:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_HEMATOLOGY",
                        severity="EMERGENT",
                        event_date=d.draw_date,
                        metric_or_keyword="Hemoglobin",
                        observed_value=f"{val_g_dl:g} g/dL",
                        threshold_rule=f"Hgb <= {hgb_lo:g} g/dL (severe anemia)",
                        recommended_escalation="Urgent clinical evaluation for severe anemia / transfusion assessment.",
                        source_id=d.raw_series_id,
                    )
                )

    plt_audit = lab_audits.get("Platelets")
    if plt_audit is not None:
        plt_lo = float(cfg["platelets_critical_low_per_ul"])
        for d in plt_audit.all_draws:
            val_ul = _normalize_count_per_ul(d, "Platelets")
            if val_ul is not None and val_ul <= plt_lo:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_HEMATOLOGY",
                        severity="EMERGENT" if val_ul <= 20000.0 else "URGENT",
                        event_date=d.draw_date,
                        metric_or_keyword="Platelets",
                        observed_value=f"{val_ul:g} /uL ({val_ul / 1000.0:g} K/uL)",
                        threshold_rule=f"Platelets <= {plt_lo / 1000.0:g} K/uL ({plt_lo:g} /uL)",
                        recommended_escalation="Urgent physician review for significant thrombocytopenia and bleeding precautions.",
                        source_id=d.raw_series_id,
                    )
                )

    anc_audit = lab_audits.get("ANC")
    if anc_audit is not None:
        anc_lo = float(cfg["anc_critical_low_per_ul"])
        for d in anc_audit.all_draws:
            val_ul = _normalize_count_per_ul(d, "ANC")
            if val_ul is not None and val_ul <= anc_lo:
                alerts.append(
                    UrgentClinicalTriageAlert(
                        category="CRITICAL_HEMATOLOGY",
                        severity="EMERGENT",
                        event_date=d.draw_date,
                        metric_or_keyword="ANC",
                        observed_value=f"{val_ul:g} /uL ({val_ul / 1000.0:g} K/uL)",
                        threshold_rule=f"ANC <= {anc_lo / 1000.0:g} K/uL ({anc_lo:g} /uL, severe neutropenia)",
                        recommended_escalation="Immediate oncology evaluation for severe neutropenia / febrile neutropenia precautions.",
                        source_id=d.raw_series_id,
                    )
                )

    # 5. Emergent radiology keywords (negation-aware)
    rad_items: list[tuple[str, Optional[date], str]] = list(radiology_texts)
    for finding in clinical_findings:
        if finding.category in {"IMAGING", "DONOR_UPDATE"}:
            rad_items.append((finding.finding_id, finding.event_date, finding.summary))

    keywords = [str(k).strip().lower() for k in cfg.get("radiology_emergent_keywords", []) if str(k).strip()]
    for src_id, ev_date, text in rad_items:
        matched_kws: set[str] = set()
        for kw in keywords:
            pat = re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)
            for m in pat.finditer(text):
                if _keyword_is_negated(text, m.start()):
                    continue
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
            sentence_ref = SentenceRef(
                doc_id=str(rec.get("doc_id") or f"immunomonitoring_{idx}"),
                sentence_ids=[int(rec.get("sentence_id", idx))],
                provenance="CLINICAL_RECORD",
                hydrated_verbatim=str(rec.get("verbatim") or f"{rec.get('target_peptide')} {subset} SI={rec.get('stimulation_index')}."),
            )

        indexed.append(
            ImmunomonitoringAssayRecord(
                assay_date=assay_date_val,
                assay_name=str(rec.get("assay_name") or "ELISPOT"),
                target_peptide=str(rec.get("target_peptide") or rec.get("peptide") or ""),
                t_cell_subset=subset,
                stimulation_index=float(rec["stimulation_index"]),
                normal_cutoff=float(rec["normal_cutoff"]) if rec.get("normal_cutoff") is not None else None,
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

    earliest_med_start: Optional[date] = None
    start_dates = [m.start_date for m in medications if m.start_date is not None]
    if start_dates:
        earliest_med_start = min(start_dates)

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
        if not isinstance(num, (int, float)) or isinstance(num, bool):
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
            and raw_unit.strip().lower() in {"g/l", "gm/l"}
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
            or (is_g_per_l_conv and bucket["unit"].strip().lower() in {"g/l", "gm/l"})
        ):
            bucket["unit"] = effective_series_unit
        pts = series.get("points") if isinstance(series.get("points"), list) else []
        for pt in pts:
            if not isinstance(pt, Mapping):
                continue
            at = str(pt.get("at") or "").strip()
            val_str = str(pt.get("value") if pt.get("value") is not None else pt.get("number") or "").strip()
            num_val = _coerce_optional_float(pt.get("number"))
            if num_val is None and val_str and any(ch.isdigit() for ch in val_str):
                num_val = _coerce_optional_float(val_str)
            pt_low = _coerce_optional_float(pt.get("low"))
            pt_high = _coerce_optional_float(pt.get("high"))
            # Normalize g/L -> g/dL for Hemoglobin/Albumin/Globulin/Total Protein (including per-draw bounds!)
            pt_unit = raw_unit or bucket["unit"]
            if canon in _G_PER_L_TO_DL_ANALYTES and pt_unit.strip().lower() in {"g/l", "gm/l"}:
                if num_val is not None:
                    num_val = round(num_val / 10.0, 4)
                    val_str = f"{num_val:g}"
                if pt_low is not None:
                    pt_low = round(pt_low / 10.0, 4)
                if pt_high is not None:
                    pt_high = round(pt_high / 10.0, 4)
                pt_unit = "g/dL"
                if bucket["unit"].strip().lower() in {"", "g/l", "gm/l"}:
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
            tag = f"{at}:{r['value']}" + (f"({r['flag']})" if r.get("flag") else "")
            if at >= "2025-01-01":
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
            if yr >= "2025" and yr.isdigit():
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
                if yr >= "2025":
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
            entry["draws_2025_2026"] = recent_draws
        elif latest_str:
            entry["latest"] = latest_str
        summarized.append(entry)

    return summarized
