"""Stage 1 deterministic lab series/unit normalization and EHR medication deduplication.

Loads synonym and canonical unit rules from `config/oncology_multiomic.yaml` (with
a built-in default table), collapses fragmented EHR series (`Hemoglobin series 1..8`,
`ALT` + `ALT (SGPT)`, `AST` + `AST (SGOT)`), normalizes clinical units, deduplicates
exact same-day duplicate lab draws (preserving distinct cross-lab draws!), and
deduplicates noisy EHR medication records into `MedicationTimelineEntry`.
"""

from __future__ import annotations

from datetime import date, datetime
import math
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence

from pydantic import BaseModel, Field
import yaml

from patient_harness.schemas.contracts import LabDraw, MedicationTimelineEntry

DEFAULT_LAB_SYNONYMS: dict[str, dict[str, Any]] = {
    "ALT": {
        "unit_canonical": "U/L",
        "aliases": [
            "ALT",
            "ALT (SGPT)",
            "Alanine Aminotransferase",
            "Alanine Transaminase",
            "SGPT",
        ],
    },
    "AST": {
        "unit_canonical": "U/L",
        "aliases": [
            "AST",
            "AST (SGOT)",
            "Aspartate Aminotransferase",
            "SGOT",
        ],
    },
    "ALP": {
        "unit_canonical": "U/L",
        "aliases": ["ALP", "Alkaline Phosphatase", "Alk Phos"],
    },
    "Total_Bilirubin": {
        "unit_canonical": "mg/dL",
        "aliases": [
            "Total Bilirubin",
            "Total Bili",
            "Bilirubin, Total",
            "TBIL",
            "Bilirubin Total",
            "Bilirubin",
            "Bilirubin, Serum",
        ],
    },
    "Albumin": {
        "unit_canonical": "g/dL",
        "aliases": [
            "Albumin",
            "Albumin, Serum",
            "Albumin (BCP)",
            "Albumin (BCG)",
            "ALB",
        ],
    },
    "Total_Protein": {
        "unit_canonical": "g/dL",
        "aliases": ["Total Protein", "Protein, Total", "TP"],
    },
    "Globulin": {
        "unit_canonical": "g/dL",
        "aliases": ["Globulin", "Globulin, Total", "Globulin, Calc"],
    },
    "AG_Ratio": {
        "unit_canonical": "ratio",
        "aliases": ["A/G Ratio", "Albumin/Globulin Ratio", "Alb/Glob Ratio"],
    },
    "Hemoglobin": {
        "unit_canonical": "g/dL",
        "aliases": ["Hemoglobin", "Hgb", "HGB", "Haemoglobin"],
    },
    "WBC": {
        "unit_canonical": "K/uL",
        "aliases": ["WBC", "White Blood Cell Count", "Leukocytes"],
    },
    "ANC": {
        "unit_canonical": "/uL",
        "aliases": ["ANC", "Absolute Neutrophil Count", "Neutrophils, Absolute"],
    },
    "Platelets": {
        "unit_canonical": "/uL",
        "aliases": ["Platelets", "Platelet Count", "PLT"],
    },
    "Creatinine": {
        "unit_canonical": "mg/dL",
        "aliases": ["Creatinine", "Creatinine, Serum", "Cr"],
    },
    "eGFR": {
        "unit_canonical": "mL/min/1.73m2",
        "aliases": ["eGFR", "EGFR", "Estimated GFR", "GFR, Estimated"],
    },
    "Potassium": {
        "unit_canonical": "mmol/L",
        "aliases": ["Potassium", "Potassium, Serum", "K+"],
    },
    "Sodium": {
        "unit_canonical": "mmol/L",
        "aliases": ["Sodium", "Sodium, Serum", "Na+"],
    },
    "Calcium": {
        "unit_canonical": "mg/dL",
        "aliases": ["Calcium", "Calcium, Serum", "Ca"],
    },
    "LDH": {
        "unit_canonical": "U/L",
        "aliases": ["LDH", "Lactate Dehydrogenase"],
    },
}

DEFAULT_MEDICATION_ALIASES: dict[str, tuple[str, ...]] = {
    "personalized_peptide_vaccine": (
        "personalized peptide vaccine",
        "peptide vaccine",
        "neoantigen peptide vaccine",
        "personalized cancer vaccine",
        "neoantigen vaccine",
    ),
    "vorasidenib": ("vorasidenib", "voranigo", "ag-881", "ag881"),
    "ivosidenib": ("ivosidenib", "tibsovo", "ag-120"),
    "olutasidenib": ("olutasidenib", "rezlidhia"),
    "capmatinib": ("capmatinib", "tabrecta", "inc280"),
    "tarlatamab": ("tarlatamab", "imdelltra", "amg 757", "amg757"),
    "temozolomide": ("temozolomide", "temodar", "tmz"),
    "lomustine": ("lomustine", "gleostine", "ccnu"),
    "bevacizumab": ("bevacizumab", "avastin"),
    "teriflunomide": ("teriflunomide", "aubagio"),
    "imatinib": ("imatinib", "gleevec", "glivec"),
    "osimertinib": ("osimertinib", "tagrisso", "azd9291"),
    "pembrolizumab": ("pembrolizumab", "keytruda", "mk-3475"),
    "nivolumab": ("nivolumab", "opdivo"),
    "ipilimumab": ("ipilimumab", "yervoy"),
    "trastuzumab": ("trastuzumab", "herceptin"),
    "olaparib": ("olaparib", "lynparza"),
    "dabrafenib": ("dabrafenib", "tafinlar"),
    "trametinib": ("trametinib", "mekinist"),
    "sotorasib": ("sotorasib", "lumakras", "amg 510"),
    "palbociclib": ("palbociclib", "ibrance"),
    "ribociclib": ("ribociclib", "kisqali"),
    "venetoclax": ("venetoclax", "venclexta"),
    "ibrutinib": ("ibrutinib", "imbruvica"),
    "levetiracetam": ("levetiracetam", "keppra"),
    "lamotrigine": ("lamotrigine", "lamictal"),
    "omeprazole": ("omeprazole", "prilosec"),
    "dexamethasone": ("dexamethasone", "decadron"),
    "diltiazem": ("diltiazem", "diltiazem er", "cardizem", "cardizem cd"),
    "hydroxyzine": ("hydroxyzine", "atarax", "vistaril"),
    "pancrelipase": ("pancrelipase", "creon", "zenpep"),
    "triamcinolone": ("triamcinolone", "kenalog"),
    "levothyroxine": ("levothyroxine", "synthroid"),
}

_SERIES_SUFFIX_RE = re.compile(
    r"(?:\s*[\(\[]?\s*(?:series|ser\.?|panel|lot|set)\s*#?\s*\d+\s*[\)\]]?|\s*#\s*\d+)\s*$",
    re.IGNORECASE,
)
_METHOD_SUFFIX_RE = re.compile(
    r"\s*\((?:BCP|BCG|enzymatic|colorimetric|automated|calc(?:ulated)?)\)\s*$",
    re.IGNORECASE,
)
_UNIT_SUFFIX_RE = re.compile(
    r"\s*\((?:g/dL|g/L|mg/dL|ug/dL|U/L|IU/L|U/mL|mmol/L|mEq/L|K/uL|10\^3/uL|mIU/L|ng/dL|ng/mL|pg/mL|fL|mL/min(?:/1\.73m2)?|%)\)\s*$",
    re.IGNORECASE,
)
_BRACKETED_LAB_RE = re.compile(r"\[([^\]]{3,90})\]")
_LAB_PROVENANCE_CUE_RE = re.compile(
    r"\b(?:lab|laboratory|hospital|outpatient|clinic|center|centre|quest|labcorp|arup|mayo|stat|courier|serum|plasma)\b",
    re.IGNORECASE,
)
_NUMERIC_EXTRACT_RE = re.compile(
    r"^\s*([<>]=?\s*|[~≈]\s*)?([+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+(?!\s*/\s*(?:uL|µL|μL|mm\^?3|cmm|L|liter)\b))?)"
    r"(?=$|\s|[()\[\]%,;/+]|(?:U/L|IU/L|Units/L|g/dL|gm/dL|g/L|gm/L|mg/dL|mg/L|mmol/L|umol/L|µmol/L|μmol/L|mcmol/L|mEq/L|K/uL|x?10[\^*ex(]|e\+?\d+\s*/\s*(?:uL|µL|μL|mm\^?3|cmm|L|liter)|/uL|mL/min|H|HH|L|LL)\b)",
    re.IGNORECASE,
)
_EMBEDDED_UNIT_RE = re.compile(
    r"(?<![A-Za-z_])("
    r"mL/min/1\.73m2|mL/min|"
    r"(?:micromoles|micromol|umol|µmol|μmol|mcmol)/(?:L|liter)|"
    r"(?:x?10(?:\^|\*|e|x|\()?\+?[369]\)?|e\+?[369])\s*/\s*(?:uL|µL|μL|mm\^?3|cmm|L|liter)|"
    r"(?:cells|thousand|thou|K|1)/(?:uL|µL|μL|mm\^?3|cmm)|"
    r"(?:Units|IU|U)/(?:L|liter)|"
    r"(?:mg|gm|g)/(?:100mL|dL|L|liter)|"
    r"(?:mmol|mEq)/(?:L|liter)|"
    r"/(?:uL|µL|μL|mm\^?3|cmm)"
    r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_SUBTYPE_QUALIFIER_RE = re.compile(
    r"\b(?:direct|indirect|conjugated|unconjugated|delta|free|ionized|ionised|"
    r"urine|urinalysis|ua|csf|fluid|stool|corrected|adjusted|"
    r"24hr|24h|24-hr|24-hour|random|spot|timed|micro|"
    r"a1c|fetal|fraction|percent|ratio|antibody|antigen|igg|igm|iga|ige)\b|%",
    re.IGNORECASE,
)
_GENERIC_SLASH_UNIT_RE = re.compile(
    r"(?<![A-Za-z_])(?:x?10(?:\^|\*|e|x|\()?\d+\)?|[A-Za-zµμ%]+)?/(?:liter|l|dl|ml|ul|µl|μl|mm\^?3|cmm|24hr?|min|hr)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_NEGATED_ABNORMAL_RE = re.compile(
    r"\b(?:not|no|without|non)[-\s]+(?:high|low|abnormal|crit(?:ical)?)\b",
    re.IGNORECASE,
)
_ABNORMAL_SUFFIX_RE = re.compile(r"\b(HH|LL|CRIT(?:ICAL)?|HIGH|LOW|ABNORMAL|H|L)\b", re.IGNORECASE)


def _default_config_path() -> Optional[Path]:
    candidate = Path(__file__).resolve().parents[3] / "config" / "oncology_multiomic.yaml"
    return candidate if candidate.is_file() else None


def load_lab_normalization_rules(
    config_path: Optional[Path | str] = None,
) -> dict[str, dict[str, Any]]:
    """Load `lab_synonyms` rules from `config/oncology_multiomic.yaml` merged with defaults."""
    rules: dict[str, dict[str, Any]] = {
        k: {"unit_canonical": v["unit_canonical"], "aliases": list(v["aliases"])}
        for k, v in DEFAULT_LAB_SYNONYMS.items()
    }
    path = Path(config_path) if config_path is not None else _default_config_path()
    if path is not None and path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("lab_synonyms"), dict):
            for canonical, spec in loaded["lab_synonyms"].items():
                if not isinstance(spec, dict):
                    continue
                unit = str(spec.get("unit_canonical") or rules.get(canonical, {}).get("unit_canonical") or "")
                existing_aliases = list(rules.get(canonical, {}).get("aliases", []))
                new_aliases = [str(a) for a in (spec.get("aliases") or [])]
                merged_aliases = list(dict.fromkeys([canonical, *existing_aliases, *new_aliases]))
                rules[str(canonical)] = {
                    "unit_canonical": unit,
                    "aliases": merged_aliases,
                }
    return rules


def load_medication_aliases(
    config_path: Optional[Path | str] = None,
) -> dict[str, tuple[str, ...]]:
    """Load pan-oncology `medication_aliases` from `config/oncology_multiomic.yaml` merged with defaults."""
    merged: dict[str, list[str]] = {k: list(v) for k, v in DEFAULT_MEDICATION_ALIASES.items()}
    path = Path(config_path) if config_path is not None else _default_config_path()
    if path is not None and path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            loaded = None
        if isinstance(loaded, dict) and isinstance(loaded.get("medication_aliases"), dict):
            for canonical, raw_aliases in loaded["medication_aliases"].items():
                canon = str(canonical).strip().lower()
                if not canon:
                    continue
                if isinstance(raw_aliases, (list, tuple)):
                    aliases_in = [str(a).strip().lower() for a in raw_aliases if str(a).strip()]
                elif isinstance(raw_aliases, str) and raw_aliases.strip():
                    aliases_in = [raw_aliases.strip().lower()]
                else:
                    aliases_in = []
                existing = merged.get(canon, [])
                merged[canon] = list(dict.fromkeys([canon, *existing, *aliases_in]))
    return {k: tuple(v) for k, v in merged.items()}


def _norm_key(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip()).lower()


def _strip_series_noise(label: str) -> str:
    cleaned = label.strip()
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _SERIES_SUFFIX_RE.sub("", cleaned).strip()
        cleaned = _METHOD_SUFFIX_RE.sub("", cleaned).strip()
        cleaned = _UNIT_SUFFIX_RE.sub("", cleaned).strip()
    return cleaned


def _extract_performing_lab_from_value(value_raw_str: str) -> Optional[str]:
    """Extract clean facility/lab provenance from bracketed annotations in raw EHR lab values."""
    if not value_raw_str or "[" not in value_raw_str:
        return None
    for m in _BRACKETED_LAB_RE.finditer(value_raw_str):
        inner = m.group(1).strip()
        if not inner or not _LAB_PROVENANCE_CUE_RE.search(inner):
            continue
        # Trim trailing specimen/method detail after comma/plus when a facility name precedes it
        head = re.split(r"[,;+]", inner, maxsplit=1)[0].strip()
        # Extract concise facility name (e.g. "Outpatient Lab A", "Hospital Lab B")
        fac_m = re.match(
            r"^((?:[A-Za-z0-9._-]+\s+){0,4}?Lab(?:oratory)?(?:\s+[A-Z0-9]{1,3})?)\b",
            head,
            re.IGNORECASE,
        ) or re.match(
            r"^((?:[A-Za-z0-9._-]+\s+){0,4}?(?:Hospital|Clinic|Center|Centre|Quest|LabCorp|ARUP|Mayo))\b",
            head,
            re.IGNORECASE,
        )
        if fac_m:
            return fac_m.group(1).strip()
        return head[:60]
    return None


def parse_lab_date(raw_date: date | datetime | str) -> date:
    """Parse ISO or common US clinical date strings into `datetime.date`."""
    if isinstance(raw_date, datetime):
        return raw_date.date()
    if isinstance(raw_date, date):
        return raw_date
    text = str(raw_date).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}[Tt]", text):
        text = text[:10]
    elif "T" in text:
        text = text.split("T", 1)[0]
    if " " in text and len(text.split(" ", 1)[0]) >= 8:
        text = text.split(" ", 1)[0]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return date.fromisoformat(text)


def parse_raw_lab_value(value_raw: Any) -> tuple[str, Optional[float], Optional[str]]:
    """Extract `(value_raw_str, value_num, embedded_abnormal_flag)` from a raw EHR lab value."""
    if isinstance(value_raw, (int, float)) and not isinstance(value_raw, bool):
        fval = float(value_raw)
        return str(value_raw), (fval if math.isfinite(fval) else None), None
    raw_str = "" if value_raw is None else str(value_raw).strip()
    if not raw_str:
        return "", None, None

    num_val: Optional[float] = None
    flag: Optional[str] = None
    m = _NUMERIC_EXTRACT_RE.match(raw_str)
    if m:
        try:
            parsed = float(m.group(2).replace(",", ""))
            num_val = parsed if math.isfinite(parsed) else None
        except ValueError:
            num_val = None

        # Check abnormal marker only outside bracketed lab notes, negated prose, and unit strings
        remainder = raw_str[m.end() :].strip()
        remainder_no_brackets = re.sub(r"\[[^\]]*\]", " ", remainder)
        remainder_no_units = _EMBEDDED_UNIT_RE.sub(" ", remainder_no_brackets)
        remainder_no_units = _GENERIC_SLASH_UNIT_RE.sub(" ", remainder_no_units)
        remainder_no_units = _NEGATED_ABNORMAL_RE.sub(" ", remainder_no_units)
        fm = _ABNORMAL_SUFFIX_RE.search(remainder_no_units)
        if fm:
            flag = fm.group(1).upper()
    elif raw_str.upper() in {"H", "HH", "L", "LL", "HIGH", "LOW", "CRIT", "CRITICAL", "ABNORMAL"}:
        flag = raw_str.upper()

    return raw_str, num_val, flag


def normalize_unit_and_value(
    canonical_name: str,
    value_num: Optional[float],
    raw_unit: Optional[str],
    canonical_unit: str,
) -> tuple[Optional[float], str]:
    """Normalize a clinical lab unit & numeric value to the canonical unit."""
    unit_in = (raw_unit or "").strip()
    if not canonical_unit:
        return value_num, unit_in
    if not unit_in:
        if (
            canonical_name == "Platelets"
            and canonical_unit.lower().replace(" ", "") == "/ul"
            and value_num is not None
            and 0.0 < value_num < 2000.0
        ):
            return round(value_num * 1000.0, 4), canonical_unit
        return value_num, canonical_unit

    u_low = (
        unit_in.lower()
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("×", "x")
        .replace(" ", "")
        .replace("/liter", "/l")
    )
    u_low = re.sub(r"e\+([369])(?=/|$)", r"e\1", u_low)
    c_low = canonical_unit.lower().replace(" ", "")

    if u_low == c_low:
        return value_num, canonical_unit

    # Enzyme activity U/L
    if c_low == "u/l" and u_low in {"iu/l", "units/l", "u/l", "iu/liter"}:
        return value_num, canonical_unit

    # Concentration g/dL <-> g/L
    if c_low == "g/dl":
        if u_low in {"g/l", "gm/l"}:
            return (round(value_num / 10.0, 4) if value_num is not None else None), canonical_unit
        if u_low in {"gm/dl", "g/100ml"}:
            return value_num, canonical_unit

    # Concentration mg/dL <-> mg/L, mg/100mL, umol/L (bilirubin / creatinine), or mmol/L (calcium)
    if c_low == "mg/dl":
        if u_low == "mg/100ml":
            return value_num, canonical_unit
        if u_low == "mg/l":
            return (round(value_num / 10.0, 4) if value_num is not None else None), canonical_unit
        if u_low in {"mmol/l", "mmol/liter"} and canonical_name == "Calcium":
            return (round(value_num * 4.008, 4) if value_num is not None else None), canonical_unit
        if u_low in {"umol/l", "micromol/l", "mcmol/l", "umol/liter", "micromoles/l"}:
            if canonical_name == "Total_Bilirubin":
                return (round(value_num / 17.104, 4) if value_num is not None else None), canonical_unit
            if canonical_name == "Creatinine":
                return (round(value_num / 88.4, 4) if value_num is not None else None), canonical_unit

    # Electrolytes mmol/L <-> mEq/L
    if c_low == "mmol/l" and u_low in {"meq/l", "mmol/liter"}:
        return value_num, canonical_unit

    # Cell counts: /uL <-> K/uL / 10^3/uL / 10^9/L
    thousand_units = {
        "k/ul",
        "10*3/ul",
        "10^3/ul",
        "x10*3/ul",
        "x10^3/ul",
        "x10e3/ul",
        "10e3/ul",
        "e3/ul",
        "e3/mm3",
        "e3/mm^3",
        "e3/cmm",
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
        "e9/l",
        "10x9/l",
        "x10(9)/l",
        "thousand/ul",
        "thou/ul",
        "thou/mm3",
        "k/mm3",
        "k/mm^3",
        "k/cmm",
    }
    per_ul_units = {
        "/ul",
        "cells/ul",
        "/mm3",
        "/mm^3",
        "cells/mm3",
        "/cmm",
        "1/ul",
        "10^6/l",
        "10*6/l",
        "x10^6/l",
        "x10e6/l",
        "e6/l",
    }

    if c_low == "/ul":
        if u_low in thousand_units:
            return (round(value_num * 1000.0, 4) if value_num is not None else None), canonical_unit
        if u_low in per_ul_units:
            return value_num, canonical_unit

    if c_low == "k/ul":
        if u_low in thousand_units:
            return value_num, canonical_unit
        if u_low in per_ul_units:
            return (round(value_num / 1000.0, 4) if value_num is not None else None), canonical_unit

    # Ratios & eGFR
    if c_low == "ratio" and u_low in {"ratio", "calc", "1", "none", "n/a"}:
        return value_num, canonical_unit
    if c_low == "ml/min/1.73m2" and "ml/min" in u_low:
        return value_num, canonical_unit

    # Fallback: retain raw unit if unrecognized conversion so no silent scale corruption occurs
    return value_num, unit_in


class NormalizedLabSeries(BaseModel):
    """Merged, unit-harmonized, deduplicated lab series ready for Stage 2A forensics."""

    canonical_name: str
    unit_canonical: str
    raw_series_ids: list[str] = Field(default_factory=list)
    merged_series_count: int = Field(ge=1)
    draws: list[LabDraw] = Field(default_factory=list)
    duplicates_removed: int = Field(default=0, ge=0)


class NormalizedLabBundle(BaseModel):
    """Complete Stage 1 normalized lab dataset."""

    series: dict[str, NormalizedLabSeries] = Field(default_factory=dict)
    total_raw_rows: int = Field(default=0, ge=0)
    total_canonical_draws: int = Field(default=0, ge=0)
    total_duplicates_removed: int = Field(default=0, ge=0)


class LabNormalizer:
    """Deterministic EHR lab series merger, unit normalizer, and same-day deduplicator."""

    def __init__(
        self,
        *,
        config_path: Optional[Path | str] = None,
        rules: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        self.rules: dict[str, dict[str, Any]] = (
            {
                k: {"unit_canonical": str(v.get("unit_canonical", "")), "aliases": list(v.get("aliases", []))}
                for k, v in rules.items()
            }
            if rules is not None
            else load_lab_normalization_rules(config_path)
        )
        self._alias_to_canonical: dict[str, str] = {}
        for canonical, spec in self.rules.items():
            self._alias_to_canonical[_norm_key(canonical)] = canonical
            self._alias_to_canonical[_norm_key(canonical.replace("_", " "))] = canonical
            for alias in spec.get("aliases", []):
                self._alias_to_canonical[_norm_key(str(alias))] = canonical

    def resolve_canonical_name(self, raw_name: str) -> tuple[str, str]:
        """Map a noisy EHR test name (`ALT (SGPT)`, `Hemoglobin series 4`) to `(canonical_name, unit_canonical)`."""
        raw_clean = _norm_key(raw_name)
        if raw_clean in self._alias_to_canonical:
            canon = self._alias_to_canonical[raw_clean]
            return canon, str(self.rules[canon]["unit_canonical"])

        stripped = _norm_key(_strip_series_noise(raw_name))
        if stripped in self._alias_to_canonical:
            canon = self._alias_to_canonical[stripped]
            return canon, str(self.rules[canon]["unit_canonical"])

        # Handle EHR descriptions like "ALT [Enzymatic activity] in Serum" or "Hemoglobin, Blood",
        # while NEVER collapsing distinct sub-fractions/specimens (e.g. "Bilirubin, Direct", "Albumin, Urine").
        split_parts = re.split(r"[\[,]", stripped, maxsplit=1)
        base_token = _norm_key(split_parts[0])
        suffix_part = split_parts[1] if len(split_parts) > 1 else ""
        if base_token in self._alias_to_canonical and not _SUBTYPE_QUALIFIER_RE.search(suffix_part):
            canon = self._alias_to_canonical[base_token]
            return canon, str(self.rules[canon]["unit_canonical"])

        # Fallback: preserve stripped title cleanly
        fallback_name = _strip_series_noise(raw_name) or raw_name.strip()
        return fallback_name, ""

    def normalize_records(
        self,
        raw_records: Sequence[Mapping[str, Any]],
    ) -> NormalizedLabBundle:
        """Merge fragmented EHR lab series, standardize units, and deduplicate exact same-day duplicates."""
        grouped_draws: dict[str, list[LabDraw]] = {}
        grouped_series_ids: dict[str, set[str]] = {}
        canonical_units: dict[str, str] = {}

        for idx, rec in enumerate(raw_records, start=1):
            raw_test = str(
                rec.get("test_name")
                or rec.get("name")
                or rec.get("test")
                or rec.get("label")
                or rec.get("canonical_name")
                or ""
            ).strip()
            if not raw_test:
                continue

            raw_series_id = str(
                rec.get("raw_series_id")
                or rec.get("series_id")
                or rec.get("series")
                or raw_test
            ).strip()
            raw_date_val = (
                rec.get("draw_date")
                or rec.get("date")
                or rec.get("collected_date")
                or rec.get("collectionDate")
            )
            if raw_date_val is None or (isinstance(raw_date_val, str) and not raw_date_val.strip()):
                continue
            try:
                draw_date = parse_lab_date(raw_date_val)
            except (ValueError, TypeError):
                continue

            raw_val_field = (
                rec.get("value_raw")
                if "value_raw" in rec and rec.get("value_raw") is not None
                else rec.get("value", rec.get("result", ""))
            )
            value_raw_str, parsed_num, embedded_flag = parse_raw_lab_value(raw_val_field)
            raw_val_num = rec.get("value_num")
            if raw_val_num is not None and not isinstance(raw_val_num, bool):
                if isinstance(raw_val_num, (int, float)):
                    cand_num = float(raw_val_num)
                    if math.isfinite(cand_num):
                        parsed_num = cand_num
                else:
                    val_num_str = str(raw_val_num).strip()
                    if val_num_str:
                        try:
                            cand_num = float(val_num_str.replace(",", ""))
                            if math.isfinite(cand_num):
                                parsed_num = cand_num
                        except ValueError:
                            pass

            raw_unit = str(rec.get("unit") or rec.get("unit_canonical") or rec.get("units") or "").strip()
            if not raw_unit and parsed_num is not None and value_raw_str:
                um = _EMBEDDED_UNIT_RE.search(value_raw_str)
                if um:
                    raw_unit = um.group(1)
            canonical_name, target_unit = self.resolve_canonical_name(raw_test)
            if not target_unit:
                target_unit = raw_unit

            norm_val, norm_unit = normalize_unit_and_value(
                canonical_name,
                parsed_num,
                raw_unit,
                target_unit,
            )

            abnormal_flag = rec.get("abnormal_flag") or rec.get("flag") or embedded_flag
            if abnormal_flag is not None:
                abnormal_flag = str(abnormal_flag).strip() or None

            performing_lab = (
                rec.get("performing_lab")
                or rec.get("lab")
                or rec.get("facility")
                or rec.get("lab_name")
            )
            if performing_lab is not None:
                performing_lab = str(performing_lab).strip() or None
            if performing_lab is None and value_raw_str:
                performing_lab = _extract_performing_lab_from_value(value_raw_str)

            draw = LabDraw(
                draw_date=draw_date,
                value_raw=value_raw_str or (str(norm_val) if norm_val is not None else ""),
                value_num=norm_val,
                unit_canonical=norm_unit,
                abnormal_flag=abnormal_flag,
                raw_series_id=raw_series_id or f"{raw_test}_{idx}",
                performing_lab=performing_lab,
            )

            grouped_draws.setdefault(canonical_name, []).append(draw)
            grouped_series_ids.setdefault(canonical_name, set()).add(draw.raw_series_id)
            if canonical_name not in canonical_units or not canonical_units[canonical_name]:
                canonical_units[canonical_name] = target_unit or norm_unit

        series_map: dict[str, NormalizedLabSeries] = {}
        total_draws = 0
        total_dupes = 0

        for canon_name in sorted(grouped_draws):
            draws_in = grouped_draws[canon_name]
            deduped, removed = _deduplicate_same_day_draws(draws_in)
            deduped.sort(key=lambda d: (d.draw_date, d.performing_lab or "", d.raw_series_id))
            raw_ids = sorted(grouped_series_ids[canon_name])
            series_map[canon_name] = NormalizedLabSeries(
                canonical_name=canon_name,
                unit_canonical=canonical_units.get(canon_name, ""),
                raw_series_ids=raw_ids,
                merged_series_count=max(1, len(raw_ids)),
                draws=deduped,
                duplicates_removed=removed,
            )
            total_draws += len(deduped)
            total_dupes += removed

        return NormalizedLabBundle(
            series=series_map,
            total_raw_rows=len(raw_records),
            total_canonical_draws=total_draws,
            total_duplicates_removed=total_dupes,
        )


def _deduplicate_same_day_draws(draws: Sequence[LabDraw]) -> tuple[list[LabDraw], int]:
    """Deduplicate exact same-day duplicate lab draws while preserving distinct cross-lab draws.

    Two draws on the same day with identical canonical numeric value (or identical raw value
    if non-numeric) are considered duplicates when:
      - both have the same `performing_lab` (case-insensitive), OR
      - at least one is missing `performing_lab` (in which case we keep the record carrying
        richer metadata such as `performing_lab` / `abnormal_flag`).
    Draws on the same day with *different* values or *two different named labs* are preserved!
    """
    kept: list[LabDraw] = []
    removed = 0

    for candidate in draws:
        matched_idx: Optional[int] = None
        for i, existing in enumerate(kept):
            if existing.draw_date != candidate.draw_date:
                continue
            if existing.unit_canonical.strip().lower() != candidate.unit_canonical.strip().lower():
                continue
            same_value = False
            if existing.value_num is not None and candidate.value_num is not None:
                same_value = abs(existing.value_num - candidate.value_num) <= 1e-6
            else:
                same_value = existing.value_raw.strip().lower() == candidate.value_raw.strip().lower()
            if not same_value:
                continue

            lab_a = (existing.performing_lab or "").strip().lower()
            lab_b = (candidate.performing_lab or "").strip().lower()
            if lab_a == lab_b or not lab_a or not lab_b:
                matched_idx = i
                break

        if matched_idx is None:
            kept.append(candidate)
        else:
            removed += 1
            existing = kept[matched_idx]
            # Prefer record with performing_lab and abnormal_flag populated
            existing_score = int(bool(existing.performing_lab)) * 2 + int(bool(existing.abnormal_flag))
            cand_score = int(bool(candidate.performing_lab)) * 2 + int(bool(candidate.abnormal_flag))
            if cand_score > existing_score:
                kept[matched_idx] = candidate

    return kept, removed


_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_EMBEDDED_MED_DOSE_RE = re.compile(
    r"(?P<dose>\b\d[\d,.]*(?:\s*[-–/]\s*\d[\d,.]*)?\s*"
    r"(?:mg|mcg|ug|µg|g|gm|units?|iu|mL|L|%|mEq)\b"
    r"(?:[^()]{0,70}?))"
    r"(?=\s*\(|\s*$|;)",
    re.IGNORECASE,
)
_EMBEDDED_START_MDY_RE = re.compile(
    r"\b(?:started|initiated|begun|since|from)\s+"
    r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+"
    r"(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<yr>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_EMBEDDED_START_MY_RE = re.compile(
    r"\b(?:started|initiated|begun|since|from)\s+"
    r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+"
    r"(?P<yr>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_EMBEDDED_START_ISO_RE = re.compile(
    r"\b(?:started|initiated|begun|since|from)\s+(?P<iso>(?:19|20)\d{2}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_EMBEDDED_START_YEAR_RE = re.compile(
    r"\b(?:started|initiated|begun|since)\s+(?P<yr>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_EMBEDDED_PAREN_NOTE_RE = re.compile(
    r"\(([^()]{4,140}?(?:started|since|initiated|primary\s+care|for\s+bp|for\s+|infusion|cycle|hold|stopped|prn)[^()]*)\)",
    re.IGNORECASE,
)


def _extract_embedded_med_fields(raw_name: str) -> tuple[Optional[str], Optional[date], Optional[str]]:
    """Extract embedded `(dose_and_schedule, start_date, paren_note)` from free-text EHR medication entries."""
    dose_out: Optional[str] = None
    start_out: Optional[date] = None
    note_out: Optional[str] = None

    # Extract clinical context parentheticals (e.g. "(started Oct 14, 2026 by primary care for BP 148/92 mmHg)")
    notes_found: list[str] = []
    for pm in _EMBEDDED_PAREN_NOTE_RE.finditer(raw_name):
        inner = pm.group(1).strip()
        if inner:
            notes_found.append(inner)
    if notes_found:
        note_out = "; ".join(notes_found)

    # Extract start date (exact ISO -> Month DD, YYYY -> Month YYYY -> Year)
    m_iso = _EMBEDDED_START_ISO_RE.search(raw_name)
    if m_iso:
        try:
            start_out = date.fromisoformat(m_iso.group("iso"))
        except ValueError:
            pass
    if start_out is None:
        m_mdy = _EMBEDDED_START_MDY_RE.search(raw_name)
        if m_mdy:
            mon = _MONTH_MAP.get(m_mdy.group("mon").lower().rstrip("."))
            if mon:
                try:
                    start_out = date(int(m_mdy.group("yr")), mon, int(m_mdy.group("day")))
                except ValueError:
                    pass
    if start_out is None:
        m_my = _EMBEDDED_START_MY_RE.search(raw_name)
        if m_my:
            mon = _MONTH_MAP.get(m_my.group("mon").lower().rstrip("."))
            if mon:
                try:
                    start_out = date(int(m_my.group("yr")), mon, 1)
                except ValueError:
                    pass
    if start_out is None:
        m_yr = _EMBEDDED_START_YEAR_RE.search(raw_name)
        if m_yr:
            try:
                start_out = date(int(m_yr.group("yr")), 1, 1)
            except ValueError:
                pass

    # Strip start/context parentheticals before extracting dosage so "BP 148/92 mmHg" isn't treated as dose
    dose_scan_str = _EMBEDDED_PAREN_NOTE_RE.sub("", raw_name).strip()
    dose_matches = [
        " ".join(dm.group("dose").split()).strip(" ,;-")
        for dm in _EMBEDDED_MED_DOSE_RE.finditer(dose_scan_str)
    ]
    # Remove trailing "since YYYY" / "started ..." attached outside parens
    cleaned_doses: list[str] = []
    for dm_txt in dose_matches:
        dm_clean = re.sub(
            r"\s*\b(?:started|since|initiated)\b.*$", "", dm_txt, flags=re.IGNORECASE
        ).strip(" ,;-")
        if dm_clean:
            cleaned_doses.append(dm_clean)
    if cleaned_doses:
        dose_out = "; ".join(dict.fromkeys(cleaned_doses))

    return dose_out, start_out, note_out


def _clean_unaliased_med_name(raw_name: str) -> str:
    """Trim trailing schedules and context parentheticals from verbose free-text medication entries."""
    # Only strip when the entry carries schedule/route/context phrases (preserve short strings like "Esomeprazole 40 mg")
    has_verbose_schedule_or_context = bool(
        _EMBEDDED_PAREN_NOTE_RE.search(raw_name)
        or " & " in raw_name
        or re.search(
            r"\b(?:PO|IV|SC|SQ|IM|BID|TID|QID|QD|PRN|daily|weekly|q\d+[wdh]|with\s+meals|once\s+daily|twice\s+daily)\b",
            raw_name,
            re.IGNORECASE,
        )
    )
    if not has_verbose_schedule_or_context:
        return raw_name.strip()
    text = _EMBEDDED_PAREN_NOTE_RE.sub("", raw_name).strip()
    # Handle compound supplement strings like "Vitamin B12 1,000 mcg PO daily & Folic acid 1 mg PO daily"
    if " & " in text:
        parts = [_clean_unaliased_med_name(p) for p in text.split(" & ")]
        parts = [p for p in parts if p]
        if parts:
            return " & ".join(parts)
    m_dose = _EMBEDDED_MED_DOSE_RE.search(text)
    if m_dose and m_dose.start() >= 3:
        prefix = text[: m_dose.start()].strip(" ,;-")
        if prefix:
            return prefix
    return text.strip(" ,;-") or raw_name.strip()


def normalize_medications(
    raw_medications: Sequence[Mapping[str, Any]],
    *,
    alias_table: Optional[Mapping[str, Sequence[str]]] = None,
    config_path: Optional[Path | str] = None,
) -> list[MedicationTimelineEntry]:
    """Collapse fragmented EHR medication aliases/doses while preserving start/hold/restart dates."""
    resolved_aliases = (
        alias_table if alias_table is not None else load_medication_aliases(config_path)
    )
    alias_lookup: dict[str, str] = {}
    for canonical, aliases in resolved_aliases.items():
        alias_lookup[canonical.lower()] = canonical
        for a in aliases:
            alias_lookup[a.lower()] = canonical
    ordered_aliases = sorted(alias_lookup.items(), key=lambda kv: len(kv[0]), reverse=True)

    grouped: dict[str, dict[str, Any]] = {}

    for rec in raw_medications:
        raw_name = str(rec.get("name") or rec.get("canonical_name") or rec.get("medication") or "").strip()
        if not raw_name:
            continue
        low = raw_name.lower()

        # Check redacted prior entries
        if "[not shared]" in low or "redacted" in low:
            canon = "[not shared]"
            is_redacted = True
        else:
            is_redacted = False
            matched_alias = False
            canon = raw_name
            for alias_key, target_canon in ordered_aliases:
                if re.search(rf"(?<![a-z0-9]){re.escape(alias_key)}(?![a-z0-9])", low):
                    canon = target_canon
                    matched_alias = True
                    break
            if not matched_alias:
                canon = _clean_unaliased_med_name(raw_name)

        bucket = grouped.setdefault(
            canon,
            {
                "aliases": set(),
                "doses": [],
                "start_dates": [],
                "hold_dates": set(),
                "restart_dates": set(),
                "end_dates": [],
                "statuses": set(),
                "notes": [],
                "is_redacted": is_redacted,
            },
        )
        bucket["aliases"].add(raw_name)
        emb_dose, emb_start, emb_note = _extract_embedded_med_fields(raw_name)
        dose = str(rec.get("dose_and_schedule") or rec.get("dose") or rec.get("dosage") or "").strip()
        if not dose and emb_dose:
            dose = emb_dose
        if dose and dose not in bucket["doses"]:
            bucket["doses"].append(dose)

        note = str(rec.get("source_note") or rec.get("notes") or rec.get("note") or "").strip()
        if note and note not in bucket["notes"]:
            bucket["notes"].append(note)
        if emb_note and emb_note not in bucket["notes"]:
            bucket["notes"].append(emb_note)

        def _try_med_date(val: Any) -> Optional[date]:
            if val is None or (isinstance(val, str) and not val.strip()):
                return None
            try:
                return parse_lab_date(val)
            except (ValueError, TypeError):
                return None

        start_dt = _try_med_date(rec.get("start_date") or rec.get("startDate"))
        if start_dt is None and emb_start is not None:
            start_dt = emb_start
        if start_dt is not None:
            bucket["start_dates"].append(start_dt)
        end_dt = _try_med_date(rec.get("end_date") or rec.get("endDate"))
        if end_dt is not None:
            bucket["end_dates"].append(end_dt)

        raw_holds = rec.get("hold_dates") or rec.get("holdDates") or []
        if isinstance(raw_holds, (str, date, datetime)):
            raw_holds = [raw_holds]
        if isinstance(raw_holds, (list, tuple, set)):
            for hd in raw_holds:
                parsed_hd = _try_med_date(hd)
                if parsed_hd is not None:
                    bucket["hold_dates"].add(parsed_hd)

        raw_restarts = rec.get("restart_dates") or rec.get("restartDates") or []
        if isinstance(raw_restarts, (str, date, datetime)):
            raw_restarts = [raw_restarts]
        if isinstance(raw_restarts, (list, tuple, set)):
            for rd in raw_restarts:
                parsed_rd = _try_med_date(rd)
                if parsed_rd is not None:
                    bucket["restart_dates"].add(parsed_rd)

        status_raw = str(rec.get("status") or "").strip().upper()
        if status_raw in {"ACTIVE", "HELD", "COMPLETED", "REDACTED_PRIOR", "OFF_EHR_ACTIVE"}:
            bucket["statuses"].add(status_raw)
        elif "not in the notes" in note.lower():
            bucket["statuses"].add("OFF_EHR_ACTIVE")

    entries: list[MedicationTimelineEntry] = []
    for canon in sorted(grouped):
        b = grouped[canon]
        if b["is_redacted"] or "REDACTED_PRIOR" in b["statuses"]:
            resolved_status: Any = "REDACTED_PRIOR"
        elif "OFF_EHR_ACTIVE" in b["statuses"]:
            resolved_status = "OFF_EHR_ACTIVE"
        elif "ACTIVE" in b["statuses"]:
            resolved_status = "ACTIVE"
        elif "HELD" in b["statuses"]:
            resolved_status = "HELD"
        elif "COMPLETED" in b["statuses"] or b["end_dates"]:
            resolved_status = "COMPLETED"
        else:
            resolved_status = "ACTIVE"

        entries.append(
            MedicationTimelineEntry(
                canonical_name=canon,
                raw_aliases_merged=sorted(b["aliases"]),
                dose_and_schedule="; ".join(b["doses"]) if b["doses"] else "unspecified",
                start_date=min(b["start_dates"]) if b["start_dates"] else None,
                hold_dates=sorted(b["hold_dates"]),
                restart_dates=sorted(b["restart_dates"]),
                end_date=max(b["end_dates"]) if b["end_dates"] else None,
                status=resolved_status,
                source_note="; ".join(b["notes"]) if b["notes"] else None,
            )
        )
    return entries
