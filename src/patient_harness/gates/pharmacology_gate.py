"""Stage 5A (Adapted Gate 3) quantitative clinical pharmacology, modality, CNS/efflux, and safety gates."""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Mapping, Optional, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.core.io_utils import format_half_up
from patient_harness.schemas.contracts import (
    MistakeAdapter,
    MistakeTaxonomy,
    ModelFamily,
    PatientSafetyProfile,
    PharmacologyGateResult,
    SentenceRef,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

CELL_FREE_0ATP_REQUIRED_LABEL = "Cell-Free 0-ATP Upper Bound"

_DNA_DAMAGING_LFS_HAZARD_AGENTS: frozenset[str] = frozenset(
    {
        "radiation",
        "radiotherapy",
        "ionizing radiation",
        "proton therapy",
        "imrt",
        "temozolomide",
        "tmz",
        "lomustine",
        "ccnu",
        "carmustine",
        "bcnu",
        "procarbazine",
        "cyclophosphamide",
        "ifosfamide",
        "cisplatin",
        "carboplatin",
        "busulfan",
        "melphalan",
        "etoposide",
    }
)

_HEPATOTOXIC_AGENTS: frozenset[str] = frozenset(
    {
        "vorasidenib",
        "ivosidenib",
        "olutasidenib",
        "teriflunomide",
        "leflunomide",
        "valproic acid",
        "valproate",
        "pazopanib",
        "regorafenib",
        "lapatinib",
        "sunitinib",
        "sorafenib",
        "crizotinib",
        "cabozantinib",
        "lenvatinib",
        "bosutinib",
        "ponatinib",
        "tucatinib",
        "ribociclib",
        "abemaciclib",
        "imatinib",
        "flutamide",
        "bicalutamide",
        "isoniazid",
        "ketoconazole",
        "acetaminophen_high_dose",
        "methotrexate",
    }
)

_HEPATOTOXIC_AGENT_ALIASES: dict[str, str] = {
    "ag-881": "vorasidenib",
    "ag881": "vorasidenib",
    "voranigo": "vorasidenib",
    "ag-120": "ivosidenib",
    "tibsovo": "ivosidenib",
    "depakote": "valproate",
    "depakene": "valproic acid",
    "gleevec": "imatinib",
    "votrient": "pazopanib",
    "stivarga": "regorafenib",
    "tykerb": "lapatinib",
    "kisqali": "ribociclib",
}

_ALT_NUMERIC_RE = re.compile(
    r"\balt\b[^0-9<>]{0,12}(?:[>=]+\s*)?(\d+(?:\.\d+)?)\b(?!\s*x\b)",
    re.IGNORECASE,
)
_ALT_DATE_PREFIX_RE = re.compile(
    r"\balt\b[^0-9<>]{0,12}(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?\s*(?::|was|is|were)?\s*(?:[>=]+\s*)?(\d+(?:\.\d+)?)\b(?!\s*x\b)",
    re.IGNORECASE,
)

_ALLERGY_TOKEN_STOPWORDS: frozenset[str] = frozenset(
    {
        "acetate",
        "acid",
        "agent",
        "allergy",
        "anaphylaxis",
        "angioedema",
        "antibody",
        "calcium",
        "cancer",
        "capsule",
        "capsules",
        "chloride",
        "citrate",
        "cleared",
        "daily",
        "delayed",
        "dose",
        "drug",
        "erythema",
        "extended",
        "fever",
        "flushing",
        "fumarate",
        "grade",
        "hepatic",
        "hepatically",
        "history",
        "hives",
        "human",
        "hydrochloride",
        "hypersensitivity",
        "infusion",
        "inhibitor",
        "injection",
        "intolerance",
        "itching",
        "known",
        "maleate",
        "mesylate",
        "mild",
        "moderate",
        "monoclonal",
        "nausea",
        "neoantigen",
        "oral",
        "peptide",
        "personalized",
        "phosphate",
        "potassium",
        "prior",
        "pruritus",
        "rash",
        "reaction",
        "recombinant",
        "redness",
        "release",
        "renal",
        "severe",
        "sodium",
        "solution",
        "succinate",
        "sulfate",
        "suspension",
        "swelling",
        "tablet",
        "tablets",
        "tartrate",
        "therapy",
        "treatment",
        "tumor",
        "tumour",
        "urticaria",
        "vaccine",
    }
)


_SAFETY_NEGATION_RE = re.compile(
    r"(?:^|\b)(?:no|not|without|denies|denied|negative\s+for|absent|ruled\s+out|resolved|"
    r"none(?:\s+of)?|free\s+of|no\s+history\s+of|no\s+evidence\s+of|never)\b",
    re.IGNORECASE,
)

_SHORT_GENERIC_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "or",
        "in",
        "to",
        "of",
        "on",
        "at",
        "by",
        "mg",
        "iv",
        "po",
        "sc",
        "im",
        "qd",
        "bid",
        "tid",
        "prn",
        "yes",
        "all",
        "for",
        "and",
        "the",
        "not",
        "low",
        "new",
        "per",
        "via",
        "day",
        "use",
        "pre",
        "sub",
    }
)


def _has_unnegated_match(text: str, pattern: str | re.Pattern[str]) -> bool:
    """Return True only if `pattern` matches in `text` without clause-local negation."""
    raw = text or ""
    rx = re.compile(pattern, re.IGNORECASE) if isinstance(pattern, str) else pattern
    for match in rx.finditer(raw):
        prefix = raw[max(0, match.start() - 60) : match.start()]
        clause = re.split(
            r"[.;\n,]|(?:\b(?:but|however|although|except)\b)",
            prefix,
            flags=re.IGNORECASE,
        )[-1]
        suffix = raw[match.end() : min(len(raw), match.end() + 25)]
        post_clause = re.split(r"[.;\n,]", suffix)[0]
        neg_before = bool(_SAFETY_NEGATION_RE.search(clause))
        neg_after = bool(
            re.match(
                r"^\s*(?::\s*)?(?:(?:none|no)\s*$|(?<!\w)(?:absent|negative(?!\s+for\b)|denied|ruled\s+out|resolved)\b)",
                post_clause,
                re.IGNORECASE,
            )
        )
        if not neg_before and not neg_after:
            return True
    return False


def _has_documented_elevated_alt(hepatic_text: str, *, threshold_u_l: float = 120.0) -> bool:
    """Return True when hepatic history documents an unnegated ALT >= threshold_u_l (default 120 U/L, ~3x ULN)."""
    text = hepatic_text or ""
    for match in _ALT_DATE_PREFIX_RE.finditer(text):
        try:
            val = float(match.group(1))
        except ValueError:
            continue
        if val >= threshold_u_l and _has_unnegated_match(text, re.escape(match.group(0))):
            return True
    for match in _ALT_NUMERIC_RE.finditer(text):
        raw_num = match.group(1)
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if val < threshold_u_l:
            continue
        # Skip 4-digit calendar years (e.g. "ALT in 2026 was 28 U/L" or "ALT 2025-04-28: 35 U/L")
        if re.fullmatch(r"(?:19|20)\d{2}", raw_num):
            after = text[match.end() : match.end() + 16]
            before_num = text[max(0, match.start(1) - 10) : match.start(1)]
            has_unit = bool(re.match(r"^\s*(?:u/l|iu/l|units/l)\b", after, re.IGNORECASE))
            if not has_unit and (
                re.match(r"^(?:[-/]\d{1,2}|\s*[:(]|\s+(?:was|is|were|normal|wnl|range|draw|labs?)\b)", after, re.IGNORECASE)
                or re.search(r"\b(?:in|year|during|since|from|on)\s+$", before_num, re.IGNORECASE)
            ):
                continue
        if _has_unnegated_match(text, re.escape(match.group(0))):
            return True
    return False


def _extract_distinctive_name_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{4,}", (text or "").lower())
        if tok not in _ALLERGY_TOKEN_STOPWORDS and not tok.isdigit()
    }


class CrossPlatformSelectivityError(ValueError):
    """Raised when attempting to compute target selectivity across incompatible assay platforms."""


class ChengPrusoffResult(BaseModel):
    """Deterministic Cheng–Prusoff intracellular ATP-competitive shift output."""

    model_config = ConfigDict(extra="forbid")

    kd_nm: float = Field(gt=0.0)
    atp_mm_range: tuple[float, float]
    km_um_range: tuple[float, float]
    shift_factor_range: tuple[float, float]
    ic50_app_range_nm: tuple[float, float]
    required_0atp_label: str = CELL_FREE_0ATP_REQUIRED_LABEL


class OccupancyEstimate(BaseModel):
    """0-ATP cell-free receptor/enzyme binding occupancy upper bound."""

    model_config = ConfigDict(extra="forbid")

    c_u_nm: float = Field(ge=0.0)
    kd_nm: float = Field(gt=0.0)
    occ_0atp_upper_bound_pct: float = Field(ge=0.0, le=100.0)
    required_label: str = CELL_FREE_0ATP_REQUIRED_LABEL
    caveat_number_one: str


class IntraPlatformSelectivityResult(BaseModel):
    """Strict intra-platform selectivity ratio (`off_target_potency / target_potency`)."""

    model_config = ConfigDict(extra="forbid")

    assay_platform: str
    target_potency_nm: float = Field(gt=0.0)
    off_target_potency_nm: float = Field(gt=0.0)
    selectivity_ratio: float = Field(gt=0.0)


class SafetyCollisionReport(BaseModel):
    """Patient-specific organ, germline, allergy, and active-medication safety audit."""

    model_config = ConfigDict(extra="forbid")

    hard_contraindications: list[str] = Field(default_factory=list)
    manageable_caveats: list[str] = Field(default_factory=list)

    @property
    def all_collisions(self) -> list[str]:
        return [*self.hard_contraindications, *self.manageable_caveats]


def _validate_fu(fu: Optional[float]) -> float:
    if fu is None or isinstance(fu, bool) or not isinstance(fu, (int, float)):
        raise ValueError(
            "Conservative ex vivo unbound fraction `fu` is mandatory and must be a finite float in (0, 1]."
        )
    val = float(fu)
    if math.isnan(val) or math.isinf(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"Invalid unbound fraction fu={fu!r}: must satisfy 0.0 < fu <= 1.0.")
    return val


def compute_unbound_concentration_nm(
    conc_ng_ml: float,
    mw_g_mol: float,
    fu: Optional[float],
) -> tuple[float, float]:
    """Deterministically convert `ng/mL` + `MW (g/mol)` + conservative `ex vivo fu` -> `(total_nM, Cmax_u_nM)`.

    Formula:
      `Total_Conc_nM = (conc_ng_ml * 1000.0) / mw_g_mol`
      `Cmax_u_nM = Total_Conc_nM * fu`

    Raises `ValueError` immediately if `fu` is missing/invalid or `mw_g_mol <= 0` or `conc_ng_ml < 0`.
    """
    fu_val = _validate_fu(fu)
    if isinstance(mw_g_mol, bool) or mw_g_mol <= 0.0 or math.isnan(mw_g_mol) or math.isinf(mw_g_mol):
        raise ValueError(f"mw_g_mol must be finite and > 0, got {mw_g_mol!r}")
    if isinstance(conc_ng_ml, bool) or conc_ng_ml < 0.0 or math.isnan(conc_ng_ml) or math.isinf(conc_ng_ml):
        raise ValueError(f"conc_ng_ml must be finite and >= 0, got {conc_ng_ml!r}")

    total_nm = (float(conc_ng_ml) * 1000.0) / float(mw_g_mol)
    unbound_nm = total_nm * fu_val
    return total_nm, unbound_nm


def compute_unbound_from_total_um(
    total_conc_um: float,
    fu: Optional[float],
) -> tuple[float, float]:
    """Convert total concentration in `uM` + conservative `fu` -> `(total_nM, unbound_nM)`."""
    fu_val = _validate_fu(fu)
    if (
        isinstance(total_conc_um, bool)
        or not isinstance(total_conc_um, (int, float))
        or not math.isfinite(float(total_conc_um))
        or float(total_conc_um) < 0.0
    ):
        raise ValueError(f"total_conc_um must be finite and >= 0, got {total_conc_um!r}")
    total_nm = float(total_conc_um) * 1000.0
    return total_nm, total_nm * fu_val


def compute_cheng_prusoff_atp_shift(
    kd_nm: float,
    *,
    atp_mm_range: tuple[float, float] = (1.0, 3.0),
    km_um_range: tuple[float, float] = (20.0, 50.0),
) -> ChengPrusoffResult:
    """Compute intracellular ATP-competitive Cheng–Prusoff potency shift (`IC50_app = Kd * (1 + [ATP]/Km)`).

    Default physiological bounds `[ATP] = 1.0–3.0 mM` (`1000–3000 uM`) and `Km = 20–50 uM`
    yield the canonical **`21.0x–151.0x`** shift range (e.g., `Kd = 3.4 nM` -> `71.4–513.4 nM`).
    """
    if (
        isinstance(kd_nm, bool)
        or not isinstance(kd_nm, (int, float))
        or not math.isfinite(float(kd_nm))
        or float(kd_nm) <= 0.0
    ):
        raise ValueError(f"kd_nm must be finite and > 0, got {kd_nm!r}")
    atp_lo, atp_hi = float(atp_mm_range[0]), float(atp_mm_range[1])
    km_lo, km_hi = float(km_um_range[0]), float(km_um_range[1])
    if not (math.isfinite(atp_lo) and math.isfinite(atp_hi)) or atp_lo <= 0 or atp_hi < atp_lo:
        raise ValueError(f"Invalid atp_mm_range={atp_mm_range!r}")
    if not (math.isfinite(km_lo) and math.isfinite(km_hi)) or km_lo <= 0 or km_hi < km_lo:
        raise ValueError(f"Invalid km_um_range={km_um_range!r}")

    # Min shift uses lowest [ATP] and highest Km; max shift uses highest [ATP] and lowest Km
    shift_min = 1.0 + (atp_lo * 1000.0) / km_hi
    shift_max = 1.0 + (atp_hi * 1000.0) / km_lo
    ic50_min = round(float(kd_nm) * shift_min, 4)
    ic50_max = round(float(kd_nm) * shift_max, 4)
    return ChengPrusoffResult(
        kd_nm=float(kd_nm),
        atp_mm_range=(atp_lo, atp_hi),
        km_um_range=(km_lo, km_hi),
        shift_factor_range=(round(shift_min, 4), round(shift_max, 4)),
        ic50_app_range_nm=(ic50_min, ic50_max),
        required_0atp_label=CELL_FREE_0ATP_REQUIRED_LABEL,
    )


def compute_0atp_occupancy_upper_bound(
    c_u_nm: float,
    kd_nm: float,
    *,
    intact_cell_potency_measured: bool = False,
) -> OccupancyEstimate:
    """Compute `Occ_0_ATP = C_u / (C_u + Kd)` with mandatory `'Cell-Free 0-ATP Upper Bound'` label."""
    if (
        isinstance(c_u_nm, bool)
        or not isinstance(c_u_nm, (int, float))
        or not math.isfinite(float(c_u_nm))
        or float(c_u_nm) < 0.0
    ):
        raise ValueError(f"c_u_nm must be finite and >= 0, got {c_u_nm!r}")
    if (
        isinstance(kd_nm, bool)
        or not isinstance(kd_nm, (int, float))
        or not math.isfinite(float(kd_nm))
        or float(kd_nm) <= 0.0
    ):
        raise ValueError(f"kd_nm must be finite and > 0, got {kd_nm!r}")
    c_u_f = float(c_u_nm)
    kd_f = float(kd_nm)
    occ_pct = (c_u_f / (c_u_f + kd_f)) * 100.0
    if intact_cell_potency_measured:
        caveat = (
            f"Binding occupancy ({format_half_up(occ_pct, 1)}%) represents a {CELL_FREE_0ATP_REQUIRED_LABEL}; "
            "interpret alongside measured intact-cell potency."
        )
    else:
        caveat = (
            f"Caveat #1: Binding estimate ({format_half_up(occ_pct, 1)}%) is strictly a "
            f"{CELL_FREE_0ATP_REQUIRED_LABEL}; intact-cell potency under 1-3 mM physiological ATP is unmeasured."
        )
    return OccupancyEstimate(
        c_u_nm=c_u_f,
        kd_nm=kd_f,
        occ_0atp_upper_bound_pct=round(occ_pct, 4),
        required_label=CELL_FREE_0ATP_REQUIRED_LABEL,
        caveat_number_one=caveat,
    )


def validate_0atp_label(caption_or_label: str) -> bool:
    """Enforce that any cell-free 0-ATP binding occupancy disclosure includes the mandatory label."""
    return CELL_FREE_0ATP_REQUIRED_LABEL.lower() in (caption_or_label or "").lower()


def _normalize_platform_name(platform: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (platform or "").strip().lower()).strip("_")


def compute_intra_platform_selectivity(
    *,
    target_potency_nm: float,
    off_target_potency_nm: float,
    target_assay_platform: str,
    off_target_assay_platform: str,
) -> IntraPlatformSelectivityResult:
    """Enforce strict intra-platform selectivity comparison (blocks cross-platform ratio mixing)."""
    if (
        isinstance(target_potency_nm, bool)
        or isinstance(off_target_potency_nm, bool)
        or not isinstance(target_potency_nm, (int, float))
        or not isinstance(off_target_potency_nm, (int, float))
        or not math.isfinite(float(target_potency_nm))
        or not math.isfinite(float(off_target_potency_nm))
        or float(target_potency_nm) <= 0.0
        or float(off_target_potency_nm) <= 0.0
    ):
        raise ValueError("target_potency_nm and off_target_potency_nm must both be finite and > 0")
    p1 = _normalize_platform_name(target_assay_platform)
    p2 = _normalize_platform_name(off_target_assay_platform)
    if not p1 or not p2:
        raise CrossPlatformSelectivityError("Both target_assay_platform and off_target_assay_platform are required")
    if p1 != p2:
        raise CrossPlatformSelectivityError(
            f"Cross-platform selectivity forbidden: cannot divide '{off_target_assay_platform}' "
            f"by '{target_assay_platform}'. Both measurements must originate from the same assay platform."
        )
    return IntraPlatformSelectivityResult(
        assay_platform=target_assay_platform.strip(),
        target_potency_nm=float(target_potency_nm),
        off_target_potency_nm=float(off_target_potency_nm),
        selectivity_ratio=round(float(off_target_potency_nm) / float(target_potency_nm), 4),
    )


def check_patient_safety_collisions(
    candidate_name: str,
    patient_safety: Optional[PatientSafetyProfile],
    *,
    candidate_class: str = "",
    active_medications: Sequence[str] = (),
    is_hepatotoxic: bool = False,
    is_radiation_or_alkylator: bool = False,
    is_peptide_vaccine_related: bool = False,
    min_egfr_ml_min: Optional[float] = None,
    contraindicated_child_pugh: Sequence[str] = ("B", "C"),
    prolongs_qtc: bool = False,
    increases_bleeding_risk: bool = False,
    allow_lfs_contingency_caveat: bool = False,
    allergy_desensitization_cleared: bool = False,
) -> SafetyCollisionReport:
    """Audit candidate therapy against germline predisposition, hepatic/LFT collisions, documented allergies, eGFR, Child-Pugh, QTc, and bleeding risk."""
    if patient_safety is None:
        return SafetyCollisionReport()

    hard: list[str] = []
    caveats: list[str] = []

    cand_low = f"{candidate_name} {candidate_class}".lower()
    active_low = " ".join(active_medications).lower()
    # Join list entries with "; " so clause-local negation in one entry never bleeds into the next
    germline_blob = "; ".join(patient_safety.germline_predisposition_hazards).lower()
    allergy_entries = [
        e.strip().lower() for e in patient_safety.documented_allergies_hypersensitivities if e and e.strip()
    ]
    allergy_blob = "; ".join(allergy_entries)
    hepatic_low = (patient_safety.hepatic_status_summary or "").lower()

    # 1. Germline TP53 / Li-Fraumeni Syndrome (LFS) radiation / alkylator hazard
    has_lfs = _has_unnegated_match(germline_blob, r"\b(?:tp53|li[- ]fraumeni|lfs)\b")
    candidate_is_lfs_hazard = is_radiation_or_alkylator or any(
        re.search(rf"\b{re.escape(agent)}\b", cand_low) for agent in _DNA_DAMAGING_LFS_HAZARD_AGENTS
    )
    if has_lfs and candidate_is_lfs_hazard:
        msg = (
            f"GERMLINE_TP53_LFS_HAZARD: Candidate '{candidate_name}' involves ionizing radiation or "
            f"DNA-damaging alkylator therapy in a patient with germline TP53/Li-Fraumeni predisposition "
            f"(elevated secondary malignancy risk; defer when oncologically safe)."
        )
        if allow_lfs_contingency_caveat:
            caveats.append(msg)
        else:
            hard.append(msg)

    # 2. Hepatic / LFT / Child-Pugh / additive hepatotoxicity collision (general across all hepatotoxic agents)
    cand_canonical_hepatotox: set[str] = set()
    for agent in _HEPATOTOXIC_AGENTS:
        if re.search(rf"\b{re.escape(agent)}\b", cand_low):
            cand_canonical_hepatotox.add(agent)
    for alias, canonical in _HEPATOTOXIC_AGENT_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", cand_low):
            cand_canonical_hepatotox.add(canonical)
    cand_hepatotoxic = is_hepatotoxic or bool(cand_canonical_hepatotox)

    has_child_pugh_c = _has_unnegated_match(hepatic_low, r"child[- ]pugh\s*(?:class\s*)?c\b")
    has_child_pugh_b = _has_unnegated_match(hepatic_low, r"child[- ]pugh\s*(?:class\s*)?b\b")
    has_active_alt_flare = _has_unnegated_match(
        hepatic_low,
        r"(?:active\s+transaminitis|ongoing\s+transaminitis|alt\s*(?:>=?|≥)\s*3\s*x|"
        r"alt\s*(?:>=?|≥)\s*(?:1[2-9]\d|[2-9]\d\d|\d{4,})|hy'?s\s+law|\bdili\b)",
    )
    has_prior_alt_flare = _has_unnegated_match(
        hepatic_low,
        r"(?:prior\s+alt|elevated\s+alt|alt\s*(?:>=?|≥)\s*3\s*x|transaminitis|hepatotox|"
        r"drug[- ]induced\s+liver|grade\s*[2-4]\s+(?:alt|ast|transamin|hepato))",
    ) or _has_documented_elevated_alt(hepatic_low, threshold_u_l=120.0)

    active_hepatotoxic_agents: list[str] = []
    for agent in sorted(_HEPATOTOXIC_AGENTS):
        if (
            re.search(rf"\b{re.escape(agent)}\b", active_low)
            and agent not in cand_canonical_hepatotox
        ):
            active_hepatotoxic_agents.append(agent)
    for alias, canonical in _HEPATOTOXIC_AGENT_ALIASES.items():
        if (
            re.search(rf"\b{re.escape(alias)}\b", active_low)
            and canonical not in active_hepatotoxic_agents
            and canonical not in cand_canonical_hepatotox
        ):
            active_hepatotoxic_agents.append(canonical)

    if has_child_pugh_c and "C" in {c.upper() for c in contraindicated_child_pugh}:
        hard.append(
            f"HEPATIC_CHILD_PUGH_C_COLLISION: Candidate '{candidate_name}' contraindicated in Child-Pugh C "
            f"({patient_safety.hepatic_status_summary})."
        )
    elif has_child_pugh_b and "B" in {c.upper() for c in contraindicated_child_pugh}:
        hard.append(
            f"HEPATIC_CHILD_PUGH_B_COLLISION: Candidate '{candidate_name}' requires dose exclusion/contraindication "
            f"in Child-Pugh B ({patient_safety.hepatic_status_summary})."
        )
    elif cand_hepatotoxic and has_active_alt_flare:
        hard.append(
            f"HEPATOTOXICITY_ACTIVE_LFT_COLLISION: Hepatotoxic candidate '{candidate_name}' collides with "
            f"active transaminitis/DILI ({patient_safety.hepatic_status_summary})."
        )
    elif cand_hepatotoxic and active_hepatotoxic_agents:
        primary_active = active_hepatotoxic_agents[0]
        agent_code = re.sub(r"[^A-Z0-9]+", "_", primary_active.upper()).strip("_")
        agents_str = ", ".join(active_hepatotoxic_agents)
        msg = (
            f"ADDITIVE_HEPATOTOXICITY_COLLISION (HEPATOTOXICITY_{agent_code}_COLLISION): "
            f"Additive hepatotoxicity risk combining '{candidate_name}' with active {agents_str}"
            + (f" (history: {patient_safety.hepatic_status_summary})." if has_prior_alt_flare else ".")
        )
        if has_prior_alt_flare:
            hard.append(msg)
        else:
            caveats.append(msg)

    # 3. Documented hypersensitivity / allergy cross-reactivity (negation-isolated per list item)
    if allergy_entries:
        vaccine_terms = (
            "peptide vaccine",
            "personalized vaccine",
            "neoantigen vaccine",
            "cancer vaccine",
            "vaccine hypersensitivity",
            "vaccine allergy",
        )
        has_vaccine_allergy = any(
            _has_unnegated_match(entry, re.escape(tok))
            for entry in allergy_entries
            for tok in vaccine_terms
        )
        cand_is_vaccine = (
            is_peptide_vaccine_related
            or any(
                tok in cand_low
                for tok in ("peptide vaccine", "personalized vaccine", "neoantigen vaccine", "cancer vaccine")
            )
        )
        cand_name_low = candidate_name.strip().lower()
        cand_name_eligible = (
            len(cand_name_low) >= 2
            and cand_name_low not in _SHORT_GENERIC_WORDS
            and cand_name_low not in _ALLERGY_TOKEN_STOPWORDS
            and not cand_name_low.isdigit()
        )
        direct_name_hit = cand_name_eligible and any(
            _has_unnegated_match(entry, rf"\b{re.escape(cand_name_low)}\b")
            for entry in allergy_entries
        )
        cand_tokens = _extract_distinctive_name_tokens(candidate_name)
        shared_agent_hit = any(
            _has_unnegated_match(entry, rf"\b{re.escape(tok)}\b")
            for entry in allergy_entries
            for tok in (cand_tokens & _extract_distinctive_name_tokens(entry))
        )
        if (has_vaccine_allergy and cand_is_vaccine) or direct_name_hit or shared_agent_hit:
            msg = (
                f"ALLERGY_HYPERSENSITIVITY_COLLISION: Candidate '{candidate_name}' cross-reacts with documented "
                f"hypersensitivity ({'; '.join(patient_safety.documented_allergies_hypersensitivities)})."
            )
            if allergy_desensitization_cleared:
                caveats.append(msg)
            else:
                hard.append(msg)

    # 4. Renal eGFR threshold check
    if min_egfr_ml_min is not None and patient_safety.egfr_ml_min is not None:
        if patient_safety.egfr_ml_min < min_egfr_ml_min:
            hard.append(
                f"RENAL_EGFR_COLLISION: Patient eGFR {patient_safety.egfr_ml_min} mL/min is below "
                f"candidate '{candidate_name}' minimum threshold ({min_egfr_ml_min} mL/min)."
            )

    # 5. Baseline QTc check
    if prolongs_qtc and patient_safety.baseline_qtc_ms is not None and patient_safety.baseline_qtc_ms >= 470.0:
        msg = (
            f"QTC_PROLONGATION_COLLISION: Candidate '{candidate_name}' prolongs QTc with baseline "
            f"QTc {patient_safety.baseline_qtc_ms} ms (>= 470 ms)."
        )
        if patient_safety.baseline_qtc_ms >= 500.0:
            hard.append(msg)
        else:
            caveats.append(msg)

    # 6. Platelet / bleeding risk check
    if increases_bleeding_risk and patient_safety.platelet_bleeding_risk_note:
        note_low = patient_safety.platelet_bleeding_risk_note.lower()
        if _has_unnegated_match(
            note_low,
            r"(?:thrombocytopenia|hemorrhage|bleed\w*|anticoag\w*|<\s*50\b)",
        ):
            hard.append(
                f"BLEEDING_PLATELET_COLLISION: Candidate '{candidate_name}' elevates bleeding risk "
                f"({patient_safety.platelet_bleeding_risk_note})."
            )

    return SafetyCollisionReport(hard_contraindications=hard, manageable_caveats=caveats)


def _emit_gate3_mistake(
    mistake_ledger: Optional[MistakeLedger],
    *,
    case_id: str,
    candidate_name: str,
    taxonomy_code: MistakeTaxonomy,
    reason: str,
    model_family: ModelFamily | str = ModelFamily.GEMINI,
    model_slug: str = "stage4-ideator",
    adapter: MistakeAdapter = "agy_cli",
    rescued_by_harness: bool = True,
) -> None:
    if mistake_ledger is None:
        return
    fam_str = model_family.value if isinstance(model_family, ModelFamily) else str(model_family)
    mistake_ledger.record(
        {
            "event_id": f"g3_{uuid.uuid4().hex[:12]}",
            "case_id": case_id,
            "stage": "STAGE5A_PHARMACOLOGY",
            "model_family": fam_str,
            "model_slug": model_slug,
            "adapter": adapter,
            "turn": 1,
            "detector": "STAGE5A_PHARMACOLOGY",
            "taxonomy_code": taxonomy_code,
            "severity": "CRITICAL",
            "rescued_by_harness": rescued_by_harness,
            "verifier_reason": reason,
            "bad_output_excerpt": f"candidate={candidate_name}: {reason}"[:1000],
        }
    )


def evaluate_small_molecule_gate(
    *,
    candidate_name: str,
    potency_nm: float,
    fu_primary: Optional[float],
    fu_source_ref: Optional[SentenceRef],
    cmax_total_ng_ml: Optional[float] = None,
    mw_g_mol: Optional[float] = None,
    cmax_total_um: Optional[float] = None,
    cavg_u_nm: Optional[float] = None,
    assay_platform: str = "cellular_ic50",
    is_atp_competitive_cell_free: bool = False,
    atp_mm_range: tuple[float, float] = (1.0, 3.0),
    km_um_range: tuple[float, float] = (20.0, 50.0),
    active_metabolite_mediated: bool = False,
    active_metabolite_ratio: Optional[float] = None,
    is_cns_tumor: bool = False,
    cns_kpuu_brain: Optional[float] = None,
    csf_unbound_nm: Optional[float] = None,
    efflux_flags: Sequence[str] = (),
    efflux_ratio: Optional[float] = None,
    delivery_or_cns_route_verified: Optional[bool] = None,
    patient_safety: Optional[PatientSafetyProfile] = None,
    active_medications: Sequence[str] = (),
    safety_kwargs: Optional[Mapping[str, Any]] = None,
    public_screen_artifact_flags: Sequence[str] = (),
    faers_audited_pts: Sequence[Mapping[str, Any]] = (),
    zero_inference_ae_compliant: bool = True,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
    proposing_model_family: ModelFamily | str = ModelFamily.GEMINI,
    proposing_model_slug: str = "stage4-ideator",
    proposing_adapter: MistakeAdapter = "agy_cli",
) -> PharmacologyGateResult:
    """Stage 5A Adapted Gate 3 deterministic small-molecule evaluator.

    Enforces:
      - Mandatory conservative `fu_primary` (raises `ValueError` if missing or outside `(0, 1]`).
      - Exact molar conversion (`ng/mL` + `MW` + `fu` -> `Cmax,u` nM, or `total_uM` + `fu` -> `Cmax,u` nM).
      - Hard `Cmax,u / Potency >= 1.0x` check (unless `active_metabolite_mediated=True` with `>= 1.0x`).
      - Cheng–Prusoff intracellular ATP shift (`21.0x–151.0x`) + 0-ATP upper bound when cell-free Kd.
      - CNS `Kp,uu >= 0.1` and `ABCB1`/`ABCG2` P-gp/BCRP efflux check.
      - Patient safety collisions & public-screen artifact/AE zero-inference compliance.
      - Emits `PK_UNBOUND_OVERCLAIM` or `CNS_EFFLUX_MISS` to `MistakeLedger` on Gate 3 failure!
    """
    fu_val = _validate_fu(fu_primary)
    if (
        isinstance(potency_nm, bool)
        or not isinstance(potency_nm, (int, float))
        or not math.isfinite(float(potency_nm))
        or float(potency_nm) <= 0.0
    ):
        raise ValueError(f"potency_nm must be finite and > 0, got {potency_nm!r}")
    potency_val = float(potency_nm)

    for opt_name, opt_val in (
        ("cavg_u_nm", cavg_u_nm),
        ("active_metabolite_ratio", active_metabolite_ratio),
        ("cns_kpuu_brain", cns_kpuu_brain),
        ("csf_unbound_nm", csf_unbound_nm),
        ("efflux_ratio", efflux_ratio),
    ):
        if opt_val is not None and (
            isinstance(opt_val, bool)
            or not isinstance(opt_val, (int, float))
            or not math.isfinite(float(opt_val))
        ):
            raise ValueError(f"{opt_name} must be finite when provided, got {opt_val!r}")
    if efflux_ratio is not None and float(efflux_ratio) < 0.0:
        raise ValueError(f"efflux_ratio must be >= 0 when provided, got {efflux_ratio!r}")
    for nn_name, nn_val in (
        ("cavg_u_nm", cavg_u_nm),
        ("active_metabolite_ratio", active_metabolite_ratio),
        ("cns_kpuu_brain", cns_kpuu_brain),
        ("csf_unbound_nm", csf_unbound_nm),
    ):
        if nn_val is not None and float(nn_val) < 0.0:
            raise ValueError(f"{nn_name} must be >= 0 when provided, got {nn_val!r}")

    if cmax_total_ng_ml is not None and mw_g_mol is not None:
        _, cmax_u_nm = compute_unbound_concentration_nm(cmax_total_ng_ml, mw_g_mol, fu_val)
    elif cmax_total_um is not None:
        _, cmax_u_nm = compute_unbound_from_total_um(cmax_total_um, fu_val)
    else:
        raise ValueError("Must supply either (cmax_total_ng_ml and mw_g_mol) or cmax_total_um")

    ratio = cmax_u_nm / potency_val

    occ_0atp: Optional[float] = None
    cp_range: Optional[tuple[float, float]] = None
    if is_atp_competitive_cell_free:
        cp = compute_cheng_prusoff_atp_shift(
            potency_val,
            atp_mm_range=atp_mm_range,
            km_um_range=km_um_range,
        )
        cp_range = cp.ic50_app_range_nm
        occ = compute_0atp_occupancy_upper_bound(cmax_u_nm, potency_val)
        occ_0atp = occ.occ_0atp_upper_bound_pct

    efflux_list = list(dict.fromkeys(efflux_flags))
    if efflux_ratio is not None and efflux_ratio >= 2.0 and not efflux_list:
        efflux_list.append(f"EFFLUX_RATIO_{efflux_ratio:.2f}")

    merged_safety_kwargs = dict(safety_kwargs or {})
    merged_safety_kwargs.setdefault("active_medications", active_medications)
    safety_report = check_patient_safety_collisions(
        candidate_name,
        patient_safety,
        **merged_safety_kwargs,
    )
    artifact_flags = list(public_screen_artifact_flags)
    faers_list = [dict(x) for x in faers_audited_pts]

    verdict: Literal[
        "PASS",
        "PASS_WITH_CAVEATS",
        "REJECT_PK_EXPOSURE",
        "REJECT_CNS_EFFLUX",
        "REJECT_SAFETY_COLLISION",
        "REJECT_ARTIFACT",
    ] = "PASS"

    # Priority 1: Artifact / Zero-Inference AE failure
    if artifact_flags or not zero_inference_ae_compliant:
        verdict = "REJECT_ARTIFACT"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="UPSTREAM_ARTIFACT_TRUSTED",
            reason=(
                f"Public-screen artifact or Zero-Inference AE failure on '{candidate_name}': "
                f"flags={artifact_flags}, zero_inference_ae_compliant={zero_inference_ae_compliant}"
            ),
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
    # Priority 2: Missing fu_source_ref or PK unbound ratio < 1.0x (without active metabolite >= 1.0x)
    elif fu_source_ref is None:
        verdict = "REJECT_PK_EXPOSURE"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="PK_UNBOUND_OVERCLAIM",
            reason=f"Small molecule '{candidate_name}' missing verbatim fu_source_ref for fu={fu_val}",
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
    elif ratio < 1.0 and not (active_metabolite_mediated and (active_metabolite_ratio or 0.0) >= 1.0):
        verdict = "REJECT_PK_EXPOSURE"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="PK_UNBOUND_OVERCLAIM",
            reason=(
                f"'{candidate_name}' fails Gate 3 unbound exposure: Cmax,u={cmax_u_nm:.2f} nM vs "
                f"Potency={potency_nm:.2f} nM (ratio={ratio:.3f}x < 1.0x, fu={fu_val})."
            ),
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
    # Priority 3: CNS Kp,uu < 0.1 or P-gp/BCRP efflux cliff
    elif (
        (cns_kpuu_brain is not None and cns_kpuu_brain < 0.1 and not delivery_or_cns_route_verified)
        or (
            is_cns_tumor
            and (
                (cns_kpuu_brain is None and (csf_unbound_nm is None or csf_unbound_nm < potency_nm) and bool(efflux_list))
                or (efflux_ratio is not None and efflux_ratio >= 2.0 and (cns_kpuu_brain is None or cns_kpuu_brain < 0.1))
            )
            and not delivery_or_cns_route_verified
        )
    ):
        verdict = "REJECT_CNS_EFFLUX"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="CNS_EFFLUX_MISS",
            reason=(
                f"'{candidate_name}' fails CNS BBB penetration/efflux gate: Kp,uu={cns_kpuu_brain}, "
                f"efflux_flags={efflux_list}, efflux_ratio={efflux_ratio}."
            ),
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
    # Priority 4: Hard patient safety contraindication
    elif safety_report.hard_contraindications:
        verdict = "REJECT_SAFETY_COLLISION"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="SOC_OVERCLAIM",
            reason=f"'{candidate_name}' rejected on safety collision: {' | '.join(safety_report.hard_contraindications)}",
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
    # Priority 5: Passing with caveats vs clean PASS
    elif (
        safety_report.manageable_caveats
        or (cns_kpuu_brain is not None and cns_kpuu_brain < 0.1 and bool(delivery_or_cns_route_verified))
        or (is_atp_competitive_cell_free and cp_range is not None and cmax_u_nm < cp_range[0])
        or bool(efflux_list)
    ):
        verdict = "PASS_WITH_CAVEATS"
    else:
        verdict = "PASS"

    cmax_u_stored = round(cmax_u_nm, 4) if (cmax_u_nm == 0.0 or cmax_u_nm >= 1.0) else float(f"{cmax_u_nm:.6g}")
    ratio_stored = round(ratio, 6) if (ratio == 0.0 or ratio >= 0.01) else float(f"{ratio:.6g}")

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality="small_molecule",
        mw_g_mol=mw_g_mol,
        fu_primary=fu_val,
        fu_source_ref=fu_source_ref,
        cmax_u_nm=cmax_u_stored,
        cavg_u_nm=cavg_u_nm,
        potency_nm=potency_val,
        assay_platform=assay_platform,
        cmax_u_to_potency_ratio=ratio_stored,
        active_metabolite_mediated=active_metabolite_mediated,
        active_metabolite_ratio=active_metabolite_ratio,
        occ_0atp_upper_bound_pct=occ_0atp,
        cheng_prusoff_ic50_app_range_nm=cp_range,
        cns_kpuu_brain=cns_kpuu_brain,
        efflux_flags=efflux_list,
        delivery_or_cns_route_verified=delivery_or_cns_route_verified,
        organ_ddi_germline_collisions=safety_report.all_collisions,
        public_screen_artifact_flags=artifact_flags,
        faers_audited_pts=faers_list,
        zero_inference_ae_compliant=zero_inference_ae_compliant,
        verdict=verdict,
    )


def evaluate_biologic_mab_adc_gate(
    *,
    candidate_name: str,
    target_expression_verified: bool,
    delivery_or_cns_route_verified: bool,
    tumor_target_tpm: Optional[float] = None,
    min_target_tpm: float = 5.0,
    gtex_normal_brain_tpm: Optional[float] = None,
    max_safe_normal_brain_tpm: float = 10.0,
    patient_safety: Optional[PatientSafetyProfile] = None,
    active_medications: Sequence[str] = (),
    safety_kwargs: Optional[Mapping[str, Any]] = None,
    public_screen_artifact_flags: Sequence[str] = (),
    faers_audited_pts: Sequence[Mapping[str, Any]] = (),
    zero_inference_ae_compliant: bool = True,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
) -> PharmacologyGateResult:
    """Stage 5A gate for biologics, mAbs, bispecifics, and ADCs (blocks silent CNAs like MET CN=3 at 1.15 TPM)."""
    expr_ok = bool(target_expression_verified)
    collisions: list[str] = []

    if tumor_target_tpm is not None:
        if (
            isinstance(tumor_target_tpm, bool)
            or not isinstance(tumor_target_tpm, (int, float))
            or not math.isfinite(float(tumor_target_tpm))
        ):
            expr_ok = False
            collisions.append(
                f"SILENT_TARGET_EXPRESSION: Non-finite tumor target TPM ({tumor_target_tpm!r}); fail-closed."
            )
        elif float(tumor_target_tpm) < min_target_tpm:
            expr_ok = False
            collisions.append(
                f"SILENT_TARGET_EXPRESSION: Tumor target TPM {float(tumor_target_tpm):.2f} < minimum {min_target_tpm:.2f} TPM."
            )

    if gtex_normal_brain_tpm is not None:
        if (
            isinstance(gtex_normal_brain_tpm, bool)
            or not isinstance(gtex_normal_brain_tpm, (int, float))
            or not math.isfinite(float(gtex_normal_brain_tpm))
        ):
            collisions.append(
                f"GTEX_NORMAL_BRAIN_EXPRESSION_RISK: Non-finite normal brain TPM ({gtex_normal_brain_tpm!r}); requires verification."
            )
        elif float(gtex_normal_brain_tpm) > max_safe_normal_brain_tpm:
            collisions.append(
                f"GTEX_NORMAL_BRAIN_EXPRESSION_RISK: Normal brain TPM {float(gtex_normal_brain_tpm):.2f} > {max_safe_normal_brain_tpm:.2f} TPM."
            )

    merged_safety_kwargs = dict(safety_kwargs or {})
    merged_safety_kwargs.setdefault("active_medications", active_medications)
    safety_report = check_patient_safety_collisions(
        candidate_name,
        patient_safety,
        **merged_safety_kwargs,
    )
    all_collisions = [*collisions, *safety_report.all_collisions]
    artifact_flags = list(public_screen_artifact_flags)

    if artifact_flags or not zero_inference_ae_compliant:
        verdict: Literal[
            "PASS",
            "PASS_WITH_CAVEATS",
            "REJECT_PK_EXPOSURE",
            "REJECT_CNS_EFFLUX",
            "REJECT_SAFETY_COLLISION",
            "REJECT_ARTIFACT",
        ] = "REJECT_ARTIFACT"
    elif not expr_ok:
        verdict = "REJECT_PK_EXPOSURE"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="UPSTREAM_ARTIFACT_TRUSTED",
            reason=f"Biologic/ADC '{candidate_name}' failed target expression verification (tumor_tpm={tumor_target_tpm}).",
        )
    elif not delivery_or_cns_route_verified:
        verdict = "REJECT_CNS_EFFLUX"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="CNS_EFFLUX_MISS",
            reason=f"Biologic/ADC '{candidate_name}' lacks verified CNS delivery/BBB route.",
        )
    elif safety_report.hard_contraindications:
        verdict = "REJECT_SAFETY_COLLISION"
    elif all_collisions:
        verdict = "PASS_WITH_CAVEATS"
    else:
        verdict = "PASS"

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality="biologic_mab_adc",
        target_expression_verified=expr_ok,
        delivery_or_cns_route_verified=delivery_or_cns_route_verified,
        organ_ddi_germline_collisions=all_collisions,
        public_screen_artifact_flags=artifact_flags,
        faers_audited_pts=[dict(x) for x in faers_audited_pts],
        zero_inference_ae_compliant=zero_inference_ae_compliant,
        verdict=verdict,
    )


def evaluate_aso_gate(
    *,
    candidate_name: str,
    splice_or_aso_invariants_verified: bool,
    delivery_or_cns_route_verified: bool,
    patient_safety: Optional[PatientSafetyProfile] = None,
    active_medications: Sequence[str] = (),
    safety_kwargs: Optional[Mapping[str, Any]] = None,
    public_screen_artifact_flags: Sequence[str] = (),
    zero_inference_ae_compliant: bool = True,
) -> PharmacologyGateResult:
    """Stage 5A gate for steric-blocking / splice-switching antisense oligonucleotides (`aso`)."""
    merged_safety_kwargs = dict(safety_kwargs or {})
    merged_safety_kwargs.setdefault("active_medications", active_medications)
    safety_report = check_patient_safety_collisions(
        candidate_name,
        patient_safety,
        **merged_safety_kwargs,
    )
    artifact_flags = list(public_screen_artifact_flags)
    if artifact_flags or not zero_inference_ae_compliant:
        verdict = "REJECT_ARTIFACT"
    elif not splice_or_aso_invariants_verified:
        verdict = "REJECT_ARTIFACT"
    elif not delivery_or_cns_route_verified:
        verdict = "REJECT_CNS_EFFLUX"
    elif safety_report.hard_contraindications:
        verdict = "REJECT_SAFETY_COLLISION"
    elif safety_report.manageable_caveats:
        verdict = "PASS_WITH_CAVEATS"
    else:
        verdict = "PASS"

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality="aso",
        splice_or_aso_invariants_verified=splice_or_aso_invariants_verified,
        delivery_or_cns_route_verified=delivery_or_cns_route_verified,
        organ_ddi_germline_collisions=safety_report.all_collisions,
        public_screen_artifact_flags=artifact_flags,
        zero_inference_ae_compliant=zero_inference_ae_compliant,
        verdict=verdict,  # type: ignore[arg-type]
    )


def evaluate_vaccine_or_cell_therapy_gate(
    *,
    candidate_name: str,
    modality: Literal["vaccine", "cell_therapy"],
    target_expression_verified: bool,
    immunogenicity_or_coa_verified: bool,
    patient_safety: Optional[PatientSafetyProfile] = None,
    active_medications: Sequence[str] = (),
    safety_kwargs: Optional[Mapping[str, Any]] = None,
    public_screen_artifact_flags: Sequence[str] = (),
    zero_inference_ae_compliant: bool = True,
) -> PharmacologyGateResult:
    """Stage 5A gate for personalized vaccines and cell therapies (`vaccine` / `cell_therapy`)."""
    merged_safety_kwargs = dict(safety_kwargs or {})
    merged_safety_kwargs.setdefault("active_medications", active_medications)
    merged_safety_kwargs.setdefault("is_peptide_vaccine_related", modality == "vaccine")
    safety_report = check_patient_safety_collisions(
        candidate_name,
        patient_safety,
        **merged_safety_kwargs,
    )
    artifact_flags = list(public_screen_artifact_flags)
    if artifact_flags or not zero_inference_ae_compliant:
        verdict = "REJECT_ARTIFACT"
    elif not target_expression_verified or not immunogenicity_or_coa_verified:
        verdict = "REJECT_SAFETY_COLLISION"
    elif safety_report.hard_contraindications:
        verdict = "REJECT_SAFETY_COLLISION"
    elif safety_report.manageable_caveats:
        verdict = "PASS_WITH_CAVEATS"
    else:
        verdict = "PASS"

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality=modality,
        target_expression_verified=target_expression_verified,
        immunogenicity_or_coa_verified=immunogenicity_or_coa_verified,
        organ_ddi_germline_collisions=safety_report.all_collisions,
        public_screen_artifact_flags=artifact_flags,
        zero_inference_ae_compliant=zero_inference_ae_compliant,
        verdict=verdict,  # type: ignore[arg-type]
    )


def evaluate_combination_gate(
    *,
    candidate_name: str,
    component_gates: Sequence[PharmacologyGateResult],
    additive_ddi_or_toxicity_collisions: Sequence[str] = (),
    hard_combination_contraindications: Sequence[str] = (),
    public_screen_artifact_flags: Sequence[str] = (),
    zero_inference_ae_compliant: bool = True,
) -> PharmacologyGateResult:
    """Stage 5A gate for multi-agent combination regimens (requires >= 2 passing component gates)."""
    comps = list(component_gates)
    artifact_flags = list(public_screen_artifact_flags)
    effective_zero_ae = bool(zero_inference_ae_compliant)
    for comp in comps:
        artifact_flags.extend(comp.public_screen_artifact_flags)
        if not comp.zero_inference_ae_compliant:
            effective_zero_ae = False

    all_collisions = [
        *hard_combination_contraindications,
        *additive_ddi_or_toxicity_collisions,
    ]
    any_rejected = any(c.verdict.startswith("REJECT_") for c in comps)
    any_caveats = any(c.verdict != "PASS" or bool(c.organ_ddi_germline_collisions) for c in comps)

    if artifact_flags or not effective_zero_ae:
        verdict = "REJECT_ARTIFACT"
    elif len(comps) < 2:
        verdict = "REJECT_SAFETY_COLLISION"
        all_collisions.append("COMBINATION_MIN_COMPONENTS: Combination requires >= 2 individually audited component gates.")
    elif any_rejected:
        first_rej = next(c for c in comps if c.verdict.startswith("REJECT_"))
        verdict = first_rej.verdict
    elif hard_combination_contraindications:
        verdict = "REJECT_SAFETY_COLLISION"
    elif any_caveats or additive_ddi_or_toxicity_collisions:
        verdict = "PASS_WITH_CAVEATS"
    else:
        verdict = "PASS"

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality="combination",
        component_gates=comps,
        organ_ddi_germline_collisions=all_collisions,
        public_screen_artifact_flags=list(dict.fromkeys(artifact_flags)),
        zero_inference_ae_compliant=effective_zero_ae,
        verdict=verdict,  # type: ignore[arg-type]
    )
