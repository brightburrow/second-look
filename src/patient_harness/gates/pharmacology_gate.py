"""Stage 5A (Adapted Gate 3) quantitative clinical pharmacology, modality, CNS/efflux, and safety gates."""

from __future__ import annotations

import math
import re
from typing import Any, Literal, Mapping, Optional, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.core.io_utils import format_half_up
from patient_harness.schemas.contracts import (
    AccessTier,
    EvidenceStratum,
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


_CPIC_LEVEL_A_PGX_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "DPYD",
        r"\b(?:dpyd|dihydropyrimidine\s+dehydrogenase)\b",
        ("fluorouracil", "5-fu", "5-fluorouracil", "capecitabine", "xeloda", "tegafur", "fluoropyrimidine"),
    ),
    (
        "UGT1A1",
        r"\bugt1a1\b",
        ("irinotecan", "camptosar", "onivyde", "sacituzumab govitecan", "sacituzumab", "trodelvy", "belinostat", "nilotinib"),
    ),
    (
        "TPMT_NUDT15",
        r"\b(?:tpmt|nudt15)\b",
        ("mercaptopurine", "6-mp", "thioguanine", "azathioprine", "thiopurine"),
    ),
    (
        "G6PD",
        r"\bg6pd\b|glucose[- ]6[- ]phosphate\s+dehydrogenase",
        ("rasburicase", "dapsone", "primaquine", "tafenoquine", "methylene blue", "pegloticase"),
    ),
    (
        "CYP2D6",
        r"\bcyp2d6\b",
        ("tamoxifen",),
    ),
)

_CARDIOTOXIC_LVEF_AGENTS: tuple[str, ...] = (
    "doxorubicin", "epirubicin", "daunorubicin", "idarubicin", "mitoxantrone",
    "trastuzumab", "deruxtecan", "t-dxd", "enhertu", "emtansine", "t-dm1", "kadcyla",
    "pertuzumab", "margetuximab", "trametinib", "cobimetinib", "binimetinib", "selumetinib",
    "sunitinib", "pazopanib", "sorafenib", "lenvatinib", "cabozantinib", "ponatinib",
    "carfilzomib", "osimertinib",
)

_HBV_REACTIVATION_HIGH_RISK_AGENTS: tuple[str, ...] = (
    "rituximab", "obinutuzumab", "ofatumumab", "anti-cd20", "daratumumab", "isatuximab",
    "teclistamab", "elranatamab", "doxorubicin", "epirubicin", "daunorubicin", "idarubicin",
    "idecabtagene", "ciltacabtagene", "tisagenlecleucel", "axicabtagene", "brexucabtagene",
    "lisocabtagene", "car-t", "ibrutinib", "acalabrutinib", "zanubrutinib", "cyclophosphamide",
)

_TERATOGENIC_OR_ANTINEOPLASTIC_CUES: tuple[str, ...] = (
    "lenalidomide", "pomalidomide", "thalidomide", "vismodegib", "sonidegib", "tretinoin",
    "isotretinoin", "methotrexate", "fluorouracil", "5-fu", "capecitabine", "temozolomide",
    "cisplatin", "carboplatin", "oxaliplatin", "paclitaxel", "docetaxel", "irinotecan",
    "doxorubicin", "cyclophosphamide", "vorasidenib", "ivosidenib", "osimertinib", "dabrafenib",
    "trametinib", "vemurafenib", "encorafenib", "sotorasib", "adagrasib", "olaparib",
    "niraparib", "rucaparib", "talazoparib", "palbociclib", "ribociclib", "abemaciclib",
    "venetoclax", "cabozantinib", "lenvatinib", "sunitinib", "sorafenib", "pazopanib",
    "bevacizumab", "ramucirumab", "trastuzumab", "deruxtecan", "t-dxd", "vedotin",
    "govitecan", "emtansine", "pembrolizumab", "nivolumab", "ipilimumab", "atezolizumab",
    "durvalumab", "radiation", "radiotherapy", "tamoxifen",
)

_ALLERGY_CHEMICAL_CLASSES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("PLATINUM", ("cisplatin", "carboplatin", "oxaliplatin", "nedaplatin")),
    ("TAXANE", ("paclitaxel", "nab-paclitaxel", "docetaxel", "cabazitaxel")),
    ("BETA_LACTAM", ("amoxicillin", "ampicillin", "penicillin", "piperacillin", "cephalexin", "ceftriaxone", "cefepime", "meropenem", "ertapenem", "imipenem")),
    ("SULFONAMIDE", ("sulfamethoxazole", "sulfasalazine", "sulfadiazine", "sulfa")),
)

_ICI_CHECKPOINT_AGENTS: tuple[str, ...] = (
    "pembrolizumab", "nivolumab", "atezolizumab", "durvalumab", "avelumab",
    "cemiplimab", "dostarlimab", "retifanlimab", "toripalimab", "tislelizumab",
    "ipilimumab", "tremelimumab", "relatlimab",
)

_QTC_PROLONGING_ONCO_AGENTS: tuple[str, ...] = (
    "ribociclib", "osimertinib", "vandetanib", "arsenic trioxide", "quizartinib",
    "gilteritinib", "ivosidenib", "selpercatinib", "capmatinib", "crizotinib",
    "ceritinib", "nilotinib", "dasatinib", "sunitinib", "pazopanib", "sorafenib",
    "lenvatinib", "cabozantinib", "lapatinib", "vemurafenib", "encorafenib",
    "adagrasib", "toremifene", "tamoxifen", "ondansetron", "voriconazole", "posaconazole",
)

_MYELOSUPPRESSIVE_ONCO_AGENTS: tuple[str, ...] = (
    "olaparib", "niraparib", "rucaparib", "talazoparib", "palbociclib", "ribociclib",
    "abemaciclib", "venetoclax", "carboplatin", "cisplatin", "oxaliplatin", "temozolomide",
    "lomustine", "carmustine", "irinotecan", "topotecan", "etoposide", "gemcitabine",
    "fluorouracil", "5-fu", "capecitabine", "paclitaxel", "nab-paclitaxel", "docetaxel",
    "cabazitaxel", "doxorubicin", "epirubicin", "cyclophosphamide", "ifosfamide",
    "sacituzumab", "trodelvy", "deruxtecan", "t-dxd", "dato-dxd", "azacitidine", "decitabine",
)

_CYP3A4_PGP_INHIBITOR_PERPETRATORS: tuple[str, ...] = (
    "ritonavir", "cobicistat", "ketoconazole", "itraconazole", "posaconazole", "voriconazole",
    "clarithromycin", "ribociclib", "adagrasib", "ceritinib", "idelalisib", "tucatinib",
    "lapatinib", "imatinib", "crizotinib", "palbociclib", "diltiazem", "verapamil", "fluconazole",
)

_CYP3A4_INDUCER_PERPETRATORS: tuple[str, ...] = (
    "rifampin", "rifampicin", "phenytoin", "carbamazepine", "phenobarbital", "enzalutamide",
    "apalutamide", "mitotane", "dabrafenib", "lorlatinib", "ivosidenib", "efavirenz",
)

_NARROW_TI_CYP3A4_PGP_VICTIMS: tuple[str, ...] = (
    "venetoclax", "everolimus", "sirolimus", "tacrolimus", "cyclosporine", "irinotecan",
    "vincristine", "vinblastine", "docetaxel", "paclitaxel", "ibrutinib", "acalabrutinib",
    "osimertinib", "alectinib", "lorlatinib", "midazolam", "fentanyl", "apixaban",
    "rivaroxaban", "digoxin", "colchicine", "olaparib", "palbociclib", "abemaciclib",
)


def _matches_any_drug_token(text_low: str, tokens: Sequence[str]) -> Optional[str]:
    for tok in tokens:
        if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text_low):
            return tok
    return None


def check_patient_safety_collisions(
    candidate_name: str,
    patient_safety: Optional[PatientSafetyProfile],
    *,
    candidate_class: str = "",
    active_medications: Sequence[str] = (),
    is_hepatotoxic: bool = False,
    is_cardiotoxic: bool = False,
    is_radiation_or_alkylator: bool = False,
    is_peptide_vaccine_related: bool = False,
    min_egfr_ml_min: Optional[float] = None,
    contraindicated_child_pugh: Sequence[str] = ("B", "C"),
    prolongs_qtc: bool = False,
    increases_bleeding_risk: bool = False,
    allow_lfs_contingency_caveat: bool = False,
    allergy_desensitization_cleared: bool = False,
    clinical_history_notes: str = "",
) -> SafetyCollisionReport:
    """Audit candidate therapy against germline predisposition & CPIC Level A PGx, hepatic/NCI-ODWG/Child-Pugh, ADC payload toxicities, chemical-class allergies, eGFR, LVEF, QTc, HBV, pregnancy, and bleeding risk."""
    if patient_safety is None:
        return SafetyCollisionReport()

    hard: list[str] = []
    caveats: list[str] = []

    cand_low = f"{candidate_name} {candidate_class}".lower()
    active_low = " ".join(active_medications).lower()
    germline_entries = [
        g.strip() for g in patient_safety.germline_predisposition_hazards if g and g.strip()
    ]
    # Join list entries with "; " so clause-local negation in one entry never bleeds into the next
    germline_blob = "; ".join(germline_entries).lower()
    allergy_entries = [
        e.strip().lower() for e in patient_safety.documented_allergies_hypersensitivities if e and e.strip()
    ]
    hepatic_low = (patient_safety.hepatic_status_summary or "").lower()
    red_flags_low = "; ".join(patient_safety.acute_red_flags).lower()
    history_blob_low = "; ".join(
        s for s in (hepatic_low, red_flags_low, (clinical_history_notes or "").lower(), allergy_entries and "; ".join(allergy_entries) or "") if s
    )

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

    # 1b. CPIC Level A Pharmacogenomic (PGx) Gene-Drug Collisions (DPYD, UGT1A1, TPMT/NUDT15, G6PD, CYP2D6)
    for pgx_code, gene_pat, trigger_drugs in _CPIC_LEVEL_A_PGX_RULES:
        matched_drug = _matches_any_drug_token(cand_low, trigger_drugs)
        if not matched_drug:
            continue
        matched_pgx_entry = next(
            (
                entry
                for entry in germline_entries
                if _has_unnegated_match(entry.lower(), gene_pat)
                and not re.search(r"\b(?:normal\s+metabolizer|\*1/\*1|wild[- ]?type|intact|no\s+deficien)\b", entry.lower())
            ),
            None,
        )
        if matched_pgx_entry is None:
            continue
        e_low = matched_pgx_entry.lower()
        is_heterozygous_im_only = (
            pgx_code in {"UGT1A1", "CYP2D6"}
            and bool(re.search(r"\b(?:heterozyg\w*|intermediate\s+metabolizer|\*1/\*28|\*1/\*6)\b", e_low))
            and not bool(re.search(r"\b(?:poor\s+metabolizer|homozyg\w*|\*28/\*28|\*6/\*6|\*4/\*4|\*5)\b", e_low))
        )
        pgx_msg = (
            f"CPIC_LEVEL_A_{pgx_code}_COLLISION: Candidate '{candidate_name}' ({matched_drug}) collides with "
            f"documented germline pharmacogenomic hazard ({matched_pgx_entry}); CPIC Level A guidance requires "
            f"contraindication avoidance or genotype-guided dose modification."
        )
        if is_heterozygous_im_only:
            caveats.append(pgx_msg)
        else:
            hard.append(pgx_msg)

    # 2. Hepatic / LFT / Child-Pugh / NCI-ODWG / additive hepatotoxicity collision
    cand_canonical_hepatotox: set[str] = set()
    for agent in _HEPATOTOXIC_AGENTS:
        if re.search(rf"\b{re.escape(agent)}\b", cand_low):
            cand_canonical_hepatotox.add(agent)
    for alias, canonical in _HEPATOTOXIC_AGENT_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", cand_low):
            cand_canonical_hepatotox.add(canonical)
    cand_hepatotoxic = is_hepatotoxic or bool(cand_canonical_hepatotox)
    cp_contra_set = {c.upper() for c in contraindicated_child_pugh}
    odwg_norm = (patient_safety.nci_odwg_hepatic_group or "").strip().upper()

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

    if has_child_pugh_c and "C" in cp_contra_set:
        hard.append(
            f"HEPATIC_CHILD_PUGH_C_COLLISION: Candidate '{candidate_name}' contraindicated in Child-Pugh C "
            f"({patient_safety.hepatic_status_summary})."
        )
    elif has_child_pugh_b and "B" in cp_contra_set:
        hard.append(
            f"HEPATIC_CHILD_PUGH_B_COLLISION: Candidate '{candidate_name}' requires dose exclusion/contraindication "
            f"in Child-Pugh B ({patient_safety.hepatic_status_summary})."
        )
    elif odwg_norm in {"SEVERE", "GROUP D", "ODWG_SEVERE"} and ("C" in cp_contra_set or cand_hepatotoxic):
        hard.append(
            f"HEPATIC_NCI_ODWG_SEVERE_COLLISION: Candidate '{candidate_name}' contraindicated in NCI-ODWG Severe "
            f"hepatic dysfunction (nci_odwg_hepatic_group={patient_safety.nci_odwg_hepatic_group})."
        )
    elif odwg_norm in {"MODERATE", "GROUP C", "ODWG_MODERATE"} and ("B" in cp_contra_set or cand_hepatotoxic):
        odwg_msg = (
            f"HEPATIC_NCI_ODWG_MODERATE_COLLISION: Candidate '{candidate_name}' requires hepatic dose modification "
            f"or avoidance in NCI-ODWG Moderate hepatic dysfunction ({patient_safety.nci_odwg_hepatic_group})."
        )
        if cand_hepatotoxic:
            hard.append(odwg_msg)
        else:
            caveats.append(odwg_msg)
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

    # 3. Documented hypersensitivity / allergy & INN chemical-class cross-reactivity (negation-isolated per list item)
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
        else:
            # Check whether candidate drug itself was explicitly cleared ("No history of cisplatin allergy")
            explicitly_cleared_candidate = any(
                any(re.search(rf"\b{re.escape(tok)}\b", entry) for tok in cand_tokens)
                and not any(_has_unnegated_match(entry, rf"\b{re.escape(tok)}\b") for tok in cand_tokens)
                for entry in allergy_entries
            ) if cand_tokens else False

            # Class-level severe Grade 4 ICI irAE contraindication (myocarditis, encephalitis, SJS/TEN, GBS)
            if _matches_any_drug_token(cand_low, _ICI_CHECKPOINT_AGENTS):
                severe_ici_entry = next(
                    (
                        entry
                        for entry in allergy_entries
                        if any(_has_unnegated_match(entry, rf"\b{re.escape(ici)}\b") for ici in _ICI_CHECKPOINT_AGENTS)
                        and _has_unnegated_match(
                            entry,
                            r"\b(?:grade\s*4|myocarditis|encephalitis|guillain[- ]barre|myasthenia|stevens[- ]johnson|\bsjs\b|\bten\b)\b",
                        )
                    ),
                    None,
                )
                if severe_ici_entry is not None:
                    hard.append(
                        f"ICI_SEVERE_IRAE_CLASS_CONTRAINDICATION: Candidate '{candidate_name}' is contraindicated "
                        f"after prior life-threatening immune checkpoint toxicity ({severe_ici_entry})."
                    )

            # INN chemical-class cross-reactivity (-platin, -taxel, beta-lactam, sulfa)
            if not explicitly_cleared_candidate:
                for class_label, members in _ALLERGY_CHEMICAL_CLASSES:
                    cand_member = _matches_any_drug_token(cand_low, members)
                    if not cand_member:
                        continue
                    other_allergy_entry = next(
                        (
                            entry
                            for entry in allergy_entries
                            for other_m in members
                            if other_m != cand_member and _has_unnegated_match(entry, rf"\b{re.escape(other_m)}\b")
                        ),
                        None,
                    )
                    if other_allergy_entry is not None:
                        cls_msg = (
                            f"ALLERGY_CLASS_CROSS_REACTIVITY_CAUTION[{class_label}]: Candidate '{candidate_name}' "
                            f"shares {class_label} chemical class with documented hypersensitivity ({other_allergy_entry}); "
                            f"requires allergy/immunology cross-reactivity or desensitization review."
                        )
                        if _has_unnegated_match(other_allergy_entry, r"\b(?:stevens[- ]johnson|\bsjs\b|\bten\b)\b"):
                            hard.append(cls_msg)
                        else:
                            caveats.append(cls_msg)

    # 3b. ADC Payload-Class Specific Organ Toxicity Collisions (DXd/ILD, MMAE/DM1 neuropathy, ocular keratitis, VOD/SOS)
    if re.search(r"\b(?:deruxtecan|t-dxd|dato-dxd|enhertu)\b", cand_low):
        if _has_unnegated_match(history_blob_low, r"\b(?:interstitial\s+lung\s+disease|\bild\b|pneumonitis)\b"):
            hard.append(
                f"ADC_DXD_ILD_PNEUMONITIS_COLLISION: DXd-payload ADC '{candidate_name}' carries an FDA Boxed Warning "
                f"for severe/fatal ILD/pneumonitis and collides with documented ILD/pneumonitis history."
            )
    if re.search(r"\b(?:vedotin|mmae|emtansine|t-dm1|kadcyla|soravtansine|mirvetuximab)\b", cand_low):
        if _has_unnegated_match(
            history_blob_low,
            r"\b(?:grade\s*[34]\s+(?:peripheral\s+)?neuropathy|severe\s+peripheral\s+neuropathy)\b",
        ):
            hard.append(
                f"ADC_PAYLOAD_NEUROPATHY_COLLISION: Microtubule-inhibitor ADC '{candidate_name}' collides with "
                f"documented Grade 3-4 peripheral neuropathy."
            )
        elif _has_unnegated_match(history_blob_low, r"\b(?:grade\s*2\s+(?:peripheral\s+)?neuropathy|peripheral\s+neuropathy)\b"):
            caveats.append(
                f"ADC_PAYLOAD_NEUROPATHY_COLLISION: Microtubule-inhibitor ADC '{candidate_name}' requires baseline "
                f"dose-modification/monitoring review due to pre-existing peripheral neuropathy."
            )
    if re.search(r"\b(?:mafodotin|belantamab|soravtansine|mirvetuximab|tisotumab)\b", cand_low):
        if _has_unnegated_match(history_blob_low, r"\b(?:keratitis|corneal\s+ulcer\w*|keratopathy)\b"):
            hard.append(
                f"ADC_OCULAR_KERATITIS_COLLISION: Ocular-toxic ADC '{candidate_name}' collides with active keratitis/corneal disease."
            )
    if re.search(r"\b(?:ozogamicin|gemtuzumab|inotuzumab|tesirine|loncastuximab)\b", cand_low):
        if _has_unnegated_match(
            history_blob_low,
            r"\b(?:sinusoidal\s+obstruction|veno[- ]occlusive\s+disease|\bvod\b|\bsos\b)\b",
        ):
            hard.append(
                f"ADC_VOD_SOS_HEPATIC_COLLISION: Calicheamicin/PBD ADC '{candidate_name}' collides with hepatic VOD/SOS risk."
            )

    # 4. Renal eGFR threshold check
    if min_egfr_ml_min is not None and patient_safety.egfr_ml_min is not None:
        if patient_safety.egfr_ml_min < min_egfr_ml_min:
            hard.append(
                f"RENAL_EGFR_COLLISION: Patient eGFR {patient_safety.egfr_ml_min} mL/min is below "
                f"candidate '{candidate_name}' minimum threshold ({min_egfr_ml_min} mL/min)."
            )

    # 5. Baseline QTc check
    eff_prolongs_qtc = prolongs_qtc or (_matches_any_drug_token(cand_low, _QTC_PROLONGING_ONCO_AGENTS) is not None)
    if eff_prolongs_qtc and patient_safety.baseline_qtc_ms is not None and patient_safety.baseline_qtc_ms >= 470.0:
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

    # 7. Baseline Cardiac LVEF (< 50%) check for cardiotoxic anthracyclines, HER2 agents, MEK/VEGF/EGFR TKIs
    cand_is_cardiotoxic = is_cardiotoxic or (_matches_any_drug_token(cand_low, _CARDIOTOXIC_LVEF_AGENTS) is not None)
    if cand_is_cardiotoxic and patient_safety.baseline_lvef_pct is not None and patient_safety.baseline_lvef_pct < 50.0:
        lvef_msg = (
            f"CARDIAC_LVEF_COLLISION: Cardiotoxic candidate '{candidate_name}' collides with reduced baseline "
            f"LVEF {patient_safety.baseline_lvef_pct}% (< 50%)."
        )
        if patient_safety.baseline_lvef_pct < 45.0 or re.search(
            r"\b(?:doxorubicin|epirubicin|daunorubicin|idarubicin|trastuzumab|deruxtecan|t-dxd|emtansine|t-dm1)\b",
            cand_low,
        ):
            hard.append(lvef_msg)
        else:
            caveats.append(lvef_msg)

    # 8. Pregnancy / Lactation embryo-fetal toxicity contraindication
    if patient_safety.pregnancy_or_lactation_status in {"pregnant", "lactating"}:
        if _matches_any_drug_token(cand_low, _TERATOGENIC_OR_ANTINEOPLASTIC_CUES) is not None or is_radiation_or_alkylator:
            hard.append(
                f"PREGNANCY_LACTATION_TERATOGENICITY_COLLISION: Candidate '{candidate_name}' poses embryo-fetal / "
                f"nursing toxicity risk with status='{patient_safety.pregnancy_or_lactation_status}'."
            )

    # 9. HBV Reactivation check (HBsAg+ or anti-HBc+ without antiviral prophylaxis on anti-CD20/anthracycline/CAR-T/BTKi)
    if patient_safety.hbv_serology_status and _matches_any_drug_token(cand_low, _HBV_REACTIVATION_HIGH_RISK_AGENTS):
        hbv_low = patient_safety.hbv_serology_status.lower()
        on_hbv_prophylaxis = any(av in active_low for av in ("entecavir", "tenofovir", "lamivudine"))
        hbsag_pos = bool(
            re.search(r"\b(?:hbsag|surface\s+antigen)\s*(?:is\s+|was\s+|=|:)?\s*(?:positive|reactive|\+)\b", hbv_low)
        )
        hbcab_pos = bool(
            re.search(r"\b(?:anti[- ]?hbc|hbcab|core\s+antibody)\s*(?:is\s+|was\s+|=|:)?\s*(?:positive|reactive|\+)\b", hbv_low)
        )
        if hbsag_pos and not on_hbv_prophylaxis:
            hard.append(
                f"HBV_REACTIVATION_COLLISION: Candidate '{candidate_name}' carries high fatal HBV reactivation risk "
                f"with HBsAg-positive serology ({patient_safety.hbv_serology_status}) and no active entecavir/tenofovir prophylaxis."
            )
        elif (hbsag_pos or hbcab_pos) and not on_hbv_prophylaxis:
            caveats.append(
                f"HBV_REACTIVATION_PROPHYLAXIS_REQUIRED: Candidate '{candidate_name}' requires antiviral prophylaxis "
                f"or serial HBV DNA monitoring for positive anti-HBc serology ({patient_safety.hbv_serology_status})."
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
    ctrough_u_nm: Optional[float] = None,
    assay_platform: str = "cellular_ic50",
    is_atp_competitive_cell_free: bool = False,
    inhibition_mechanism: Literal[
        "reversible_atp_competitive",
        "covalent_irreversible",
        "allosteric_non_atp",
        "substrate_competitive",
    ] = "reversible_atp_competitive",
    atp_mm_range: tuple[float, float] = (1.0, 3.0),
    km_um_range: tuple[float, float] = (20.0, 50.0),
    active_metabolite_mediated: bool = False,
    active_metabolite_ratio: Optional[float] = None,
    is_cns_tumor: bool = False,
    is_leptomeningeal_target: bool = False,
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
      - Cheng–Prusoff intracellular ATP shift (`21.0x–151.0x`) enforced on reversible ATP-competitive cell-free Kd
        (exempting `covalent_irreversible` and `allosteric_non_atp` inhibitors!), rejecting when `Cmax,u < cp_range[0]`.
      - Sustained `Ctrough,u` / `Cavg,u` coverage check for reversible inhibitors.
      - CNS parenchymal `Cmax,u * Kp,uu,brain >= effective_potency` check, unverified-BBB caveat when `Kp,uu` is unknown,
        and restriction of `csf_unbound_nm` P-gp/BCRP efflux rescue strictly to `is_leptomeningeal_target=True`.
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
        ("ctrough_u_nm", ctrough_u_nm),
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
        ("ctrough_u_nm", ctrough_u_nm),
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
    applies_cheng_prusoff = (
        is_atp_competitive_cell_free and inhibition_mechanism == "reversible_atp_competitive"
    )
    if is_atp_competitive_cell_free:
        occ = compute_0atp_occupancy_upper_bound(cmax_u_nm, potency_val)
        occ_0atp = occ.occ_0atp_upper_bound_pct
        if applies_cheng_prusoff:
            cp = compute_cheng_prusoff_atp_shift(
                potency_val,
                atp_mm_range=atp_mm_range,
                km_um_range=km_um_range,
            )
            cp_range = cp.ic50_app_range_nm

    effective_potency_nm = cp_range[0] if cp_range is not None else potency_val
    metabolite_rescued = bool(active_metabolite_mediated and (active_metabolite_ratio or 0.0) >= 1.0)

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
    extra_pk_caveats: list[str] = []
    artifact_flags = list(public_screen_artifact_flags)
    faers_list = [dict(x) for x in faers_audited_pts]

    # Evaluate CNS BBB / LMD exposure & P-gp/BCRP efflux rules
    cns_hard_fail = False
    cns_fail_reason = ""
    cns_unverified_caveat = False
    if cns_kpuu_brain is not None and cns_kpuu_brain < 0.1 and not delivery_or_cns_route_verified:
        cns_hard_fail = True
        cns_fail_reason = (
            f"'{candidate_name}' fails CNS BBB penetration gate: Kp,uu,brain={cns_kpuu_brain} < 0.1."
        )
    elif is_cns_tumor and not delivery_or_cns_route_verified:
        if is_leptomeningeal_target:
            if csf_unbound_nm is not None:
                if csf_unbound_nm < effective_potency_nm and not metabolite_rescued:
                    cns_hard_fail = True
                    cns_fail_reason = (
                        f"'{candidate_name}' fails leptomeningeal CSF unbound exposure: "
                        f"CSF_u={csf_unbound_nm:.2f} nM < potency={effective_potency_nm:.2f} nM."
                    )
            elif cns_kpuu_brain is not None:
                if (cmax_u_nm * cns_kpuu_brain) < effective_potency_nm and not metabolite_rescued:
                    cns_hard_fail = True
                    cns_fail_reason = (
                        f"'{candidate_name}' fails CNS unbound brain/LMD exposure: "
                        f"Cmax,u*Kp,uu={cmax_u_nm * cns_kpuu_brain:.2f} nM < potency={effective_potency_nm:.2f} nM."
                    )
            elif bool(efflux_list):
                cns_hard_fail = True
                cns_fail_reason = (
                    f"'{candidate_name}' fails LMD efflux gate without verified CSF exposure: efflux_flags={efflux_list}."
                )
            else:
                cns_unverified_caveat = True
                extra_pk_caveats.append(
                    f"CNS_PK_UNVERIFIED: '{candidate_name}' lacks measured CSF unbound concentration or Kp,uu,brain for leptomeningeal target."
                )
        else:
            # Parenchymal brain tumor / brain metastases: CSF does NOT rescue P-gp/BCRP efflux!
            if cns_kpuu_brain is not None:
                cmax_u_brain_nm = cmax_u_nm * cns_kpuu_brain
                if cmax_u_brain_nm < effective_potency_nm and not metabolite_rescued:
                    cns_hard_fail = True
                    cns_fail_reason = (
                        f"'{candidate_name}' fails parenchymal CNS unbound target coverage: "
                        f"Cmax,u,brain (Cmax,u*Kp,uu) = {cmax_u_brain_nm:.2f} nM < effective potency {effective_potency_nm:.2f} nM."
                    )
            elif bool(efflux_list) or (efflux_ratio is not None and efflux_ratio >= 2.0):
                cns_hard_fail = True
                cns_fail_reason = (
                    f"'{candidate_name}' fails parenchymal CNS BBB efflux gate (CSF cannot rescue ABCB1/ABCG2 efflux): "
                    f"efflux_flags={efflux_list}, efflux_ratio={efflux_ratio}."
                )
            else:
                cns_unverified_caveat = True
                extra_pk_caveats.append(
                    f"CNS_KPUU_UNVERIFIED: '{candidate_name}' lacks measured Kp,uu,brain for parenchymal CNS tumor; verify BBB penetration."
                )

    # Sustained trough/average coverage check for reversible inhibitors
    trough_or_avg_subtherapeutic = False
    if inhibition_mechanism != "covalent_irreversible" and not metabolite_rescued:
        if ctrough_u_nm is not None and ctrough_u_nm < effective_potency_nm:
            trough_or_avg_subtherapeutic = True
            extra_pk_caveats.append(
                f"PK_TROUGH_COVERAGE_CAVEAT: Ctrough,u ({ctrough_u_nm:.2f} nM) falls below effective potency "
                f"({effective_potency_nm:.2f} nM) for reversible inhibitor '{candidate_name}'."
            )
        elif ctrough_u_nm is None and cavg_u_nm is not None and cavg_u_nm < effective_potency_nm:
            trough_or_avg_subtherapeutic = True
            extra_pk_caveats.append(
                f"PK_CAVG_COVERAGE_CAVEAT: Cavg,u ({cavg_u_nm:.2f} nM) falls below effective potency "
                f"({effective_potency_nm:.2f} nM) for reversible inhibitor '{candidate_name}'."
            )

    verdict: Literal[
        "PASS",
        "PASS_WITH_CAVEATS",
        "REJECT_PK_EXPOSURE",
        "REJECT_UNGROUNDED_PK",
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
    # Priority 2: Missing fu_source_ref or unbound exposure below effective intracellular potency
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
    elif cmax_u_nm < potency_val and not metabolite_rescued:
        verdict = "REJECT_PK_EXPOSURE"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="PK_UNBOUND_OVERCLAIM",
            reason=(
                f"'{candidate_name}' fails Gate 3 unbound exposure: Cmax,u={cmax_u_nm:.2f} nM < "
                f"potency={potency_val:.2f} nM (fu={fu_val})."
            ),
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
    elif (
        cmax_u_nm < effective_potency_nm
        and not metabolite_rescued
        and not bool(delivery_or_cns_route_verified)
    ):
        verdict = "REJECT_PK_EXPOSURE"
        shift_note = (
            f" (Cheng-Prusoff shifted intracellular IC50_app>={cp_range[0]:.2f} nM from cell-free Kd={potency_val:.2f} nM)"
            if cp_range is not None
            else ""
        )
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="PK_UNBOUND_OVERCLAIM",
            reason=(
                f"'{candidate_name}' fails Gate 3 unbound exposure: Cmax,u={cmax_u_nm:.2f} nM < "
                f"effective potency={effective_potency_nm:.2f} nM{shift_note} (fu={fu_val})."
            ),
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
    # Priority 3: CNS Kp,uu < 0.1, brain unbound exposure < potency, or P-gp/BCRP efflux cliff
    elif cns_hard_fail:
        verdict = "REJECT_CNS_EFFLUX"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="CNS_EFFLUX_MISS",
            reason=cns_fail_reason,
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
        or extra_pk_caveats
        or cns_unverified_caveat
        or trough_or_avg_subtherapeutic
        or (cns_kpuu_brain is not None and cns_kpuu_brain < 0.1 and bool(delivery_or_cns_route_verified))
        or (cp_range is not None and cmax_u_nm < cp_range[1])
        or bool(efflux_list)
    ):
        verdict = "PASS_WITH_CAVEATS"
    else:
        verdict = "PASS"

    cmax_u_stored = round(cmax_u_nm, 4) if (cmax_u_nm == 0.0 or cmax_u_nm >= 1.0) else float(f"{cmax_u_nm:.6g}")
    ratio_stored = round(ratio, 6) if (ratio == 0.0 or ratio >= 0.01) else float(f"{ratio:.6g}")
    all_collisions = [*safety_report.all_collisions, *extra_pk_caveats]

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality="small_molecule",
        mw_g_mol=mw_g_mol,
        fu_primary=fu_val,
        fu_source_ref=fu_source_ref,
        cmax_total_ng_ml=cmax_total_ng_ml,
        cmax_total_um=cmax_total_um,
        cmax_u_nm=cmax_u_stored,
        cavg_u_nm=cavg_u_nm,
        ctrough_u_nm=ctrough_u_nm,
        potency_nm=potency_val,
        assay_platform=assay_platform,
        inhibition_mechanism=inhibition_mechanism,
        cmax_u_to_potency_ratio=ratio_stored,
        active_metabolite_mediated=active_metabolite_mediated,
        active_metabolite_ratio=active_metabolite_ratio,
        occ_0atp_upper_bound_pct=occ_0atp,
        cheng_prusoff_ic50_app_range_nm=cp_range,
        cns_kpuu_brain=cns_kpuu_brain,
        efflux_flags=efflux_list,
        delivery_or_cns_route_verified=delivery_or_cns_route_verified,
        organ_ddi_germline_collisions=all_collisions,
        public_screen_artifact_flags=artifact_flags,
        faers_audited_pts=faers_list,
        zero_inference_ae_compliant=zero_inference_ae_compliant,
        verdict=verdict,
    )


def evaluate_ungrounded_pk_candidate(
    *,
    candidate_name: str,
    modality: Literal["small_molecule", "biologic_mab_adc", "vaccine", "aso", "cell_therapy"] = "small_molecule",
    access_tier: Optional[AccessTier | str] = None,
    evidence_stratum: Optional[EvidenceStratum | str] = None,
    patient_safety: Optional[PatientSafetyProfile] = None,
    active_medications: Sequence[str] = (),
    safety_kwargs: Optional[Mapping[str, Any]] = None,
    public_screen_artifact_flags: Sequence[str] = (),
    faers_audited_pts: Sequence[Mapping[str, Any]] = (),
    zero_inference_ae_compliant: bool = True,
    target_expression_verified: Optional[bool] = None,
    delivery_or_cns_route_verified: Optional[bool] = None,
    splice_or_aso_invariants_verified: Optional[bool] = None,
    immunogenicity_or_coa_verified: Optional[bool] = None,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
    proposing_model_family: ModelFamily | str = ModelFamily.GEMINI,
    proposing_model_slug: str = "stage4-ideator",
    proposing_adapter: MistakeAdapter = "agy_cli",
) -> PharmacologyGateResult:
    """User-approved P0-1 Ungrounded-PK policy evaluator for live Stage 4 therapeutic proposals.

    1. ALWAYS executes `check_patient_safety_collisions` unconditionally first (hard-rejecting any organ,
       CPIC Level A PGx, allergy, pregnancy, cardiac, or DDI collision!).
    2. When human `fu_primary` or `Cmax` is ungrounded:
       - For preclinical / mechanistic N-of-1 compounds (`T4` / `E3`), hard-rejects (`REJECT_UNGROUNDED_PK`).
       - For FDA-approved / clinical-trial agents (`T1`-`T3`), returns `PASS_WITH_CAVEATS` with
         `pk_ungrounded_pharmacist_review=True` (quarantining off-label/repurposed agents to Channel B).
    """
    merged_safety_kwargs = dict(safety_kwargs or {})
    merged_safety_kwargs.setdefault("active_medications", active_medications)
    safety_report = check_patient_safety_collisions(
        candidate_name,
        patient_safety,
        **merged_safety_kwargs,
    )
    artifact_flags = list(public_screen_artifact_flags)
    faers_list = [dict(x) for x in faers_audited_pts]

    at_str = (access_tier.value if isinstance(access_tier, AccessTier) else str(access_tier or "")).strip().upper()
    es_str = (
        evidence_stratum.value if isinstance(evidence_stratum, EvidenceStratum) else str(evidence_stratum or "")
    ).strip().upper()
    is_preclinical_frontier = (
        at_str.startswith("T4")
        or "N_OF_1_FRONTIER" in at_str
        or es_str.startswith("E3")
        or "NOVEL_MECHANISTIC_FRONTIER" in es_str
    )

    if artifact_flags or not zero_inference_ae_compliant:
        verdict: Literal[
            "PASS_WITH_CAVEATS",
            "REJECT_UNGROUNDED_PK",
            "REJECT_SAFETY_COLLISION",
            "REJECT_ARTIFACT",
        ] = "REJECT_ARTIFACT"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="UPSTREAM_ARTIFACT_TRUSTED",
            reason=f"Artifact or Zero-Inference AE failure on ungrounded candidate '{candidate_name}'",
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
        pk_review_flag = False
        collisions = list(safety_report.all_collisions)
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
        pk_review_flag = False
        collisions = list(safety_report.all_collisions)
    elif is_preclinical_frontier:
        verdict = "REJECT_UNGROUNDED_PK"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="PK_UNBOUND_OVERCLAIM",
            reason=(
                f"Preclinical/N-of-1 candidate '{candidate_name}' ({at_str or es_str}) lacks grounded human "
                f"unbound PK (fu,p and Cmax); hard-rejected under P0-1 policy."
            ),
            model_family=proposing_model_family,
            model_slug=proposing_model_slug,
            adapter=proposing_adapter,
        )
        pk_review_flag = False
        collisions = [
            *safety_report.all_collisions,
            f"UNGROUNDED_FRONTIER_PK_REJECTED: '{candidate_name}' lacks verified human fu,p / Cmax exposure.",
        ]
    else:
        verdict = "PASS_WITH_CAVEATS"
        pk_review_flag = True
        collisions = [
            *safety_report.all_collisions,
            (
                f"UNGROUNDED_PK_PHARMACIST_REVIEW_REQUIRED: Quantitative human unbound PK (fu,p / Cmax,u) not "
                f"grounded in packet for '{candidate_name}'; quarantined for clinical oncology pharmacist PK verification."
            ),
        ]

    eff_expr_ok = True if (target_expression_verified is None and verdict == "PASS_WITH_CAVEATS") else target_expression_verified
    eff_deliv_ok = True if (delivery_or_cns_route_verified is None and verdict == "PASS_WITH_CAVEATS") else delivery_or_cns_route_verified
    eff_aso_ok = True if (splice_or_aso_invariants_verified is None and verdict == "PASS_WITH_CAVEATS") else splice_or_aso_invariants_verified
    eff_imm_ok = True if (immunogenicity_or_coa_verified is None and verdict == "PASS_WITH_CAVEATS") else immunogenicity_or_coa_verified

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality=modality,
        pk_ungrounded_pharmacist_review=pk_review_flag,
        target_expression_verified=eff_expr_ok if modality in {"biologic_mab_adc", "vaccine", "cell_therapy"} else None,
        delivery_or_cns_route_verified=eff_deliv_ok if modality in {"biologic_mab_adc", "aso"} else delivery_or_cns_route_verified,
        splice_or_aso_invariants_verified=eff_aso_ok if modality == "aso" else None,
        immunogenicity_or_coa_verified=eff_imm_ok if modality in {"vaccine", "cell_therapy"} else None,
        organ_ddi_germline_collisions=collisions,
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
    expression_unit: Literal["TPM", "log2_TPM", "log2_TPM_plus_1", "FPKM"] = "TPM",
    min_target_tpm: float = 5.0,
    ihc_status: Optional[str] = None,
    has_cleavable_bystander_payload: Optional[bool] = None,
    gtex_normal_brain_tpm: Optional[float] = None,
    max_safe_normal_brain_tpm: float = 10.0,
    gtex_normal_max_vital_organ_tpm: Optional[float] = None,
    max_safe_vital_organ_tpm: float = 25.0,
    patient_safety: Optional[PatientSafetyProfile] = None,
    active_medications: Sequence[str] = (),
    safety_kwargs: Optional[Mapping[str, Any]] = None,
    public_screen_artifact_flags: Sequence[str] = (),
    faers_audited_pts: Sequence[Mapping[str, Any]] = (),
    zero_inference_ae_compliant: bool = True,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
) -> PharmacologyGateResult:
    """Stage 5A gate for biologics, mAbs, bispecifics, and ADCs (handles log2_TPM conversion, IHC/HER2-low bystander biology, payload toxicities, and vital-organ GTEx)."""
    expr_ok = bool(target_expression_verified)
    collisions: list[str] = []
    cand_low = candidate_name.lower()

    if has_cleavable_bystander_payload is not None:
        bystander_adc = bool(has_cleavable_bystander_payload)
    elif re.search(r"\b(?:deruxtecan|t-dxd|dato-dxd|enhertu|govitecan|trodelvy|vedotin)\b", cand_low):
        bystander_adc = True
    elif re.search(r"\b(?:emtansine|t-dm1|kadcyla|mafodotin|belantamab)\b", cand_low):
        bystander_adc = False
    else:
        bystander_adc = False

    ihc_clean = (ihc_status or "").strip().lower()
    ihc_is_negative = bool(
        ihc_clean
        and re.search(r"\b(?:ihc\s*0\b(?!\s*/?\s*1\+)(?!.*ultralow)|negative\b(?!\s*(?:ish|fish)))", ihc_clean)
        and not re.search(r"\b(?:her2[- ]?(?:low|ultralow)|ihc\s*[123]\+)\b", ihc_clean)
    )
    ihc_is_low_or_ultralow = bool(
        ihc_clean
        and re.search(r"\b(?:her2[- ]?(?:low|ultralow)|ultralow|ihc\s*1\+|ihc\s*2\+\s*/?\s*(?:ish|fish)[- ]?(?:neg|negative|-))\b", ihc_clean)
    )
    ihc_is_strong_positive = bool(
        ihc_clean
        and not ihc_is_negative
        and not ihc_is_low_or_ultralow
        and re.search(r"\b(?:ihc\s*(?:2\+|3\+)|3\+|positive|amplified|tps\s*(?:>=|>|=)?\s*[1-9]\d|cps\s*(?:>=|>|=)?\s*[1-9])\b", ihc_clean)
    )

    linear_tpm: Optional[float] = None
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
        else:
            raw_v = float(tumor_target_tpm)
            if expression_unit == "log2_TPM":
                linear_tpm = 2.0 ** raw_v
            elif expression_unit == "log2_TPM_plus_1":
                linear_tpm = max(0.0, (2.0 ** raw_v) - 1.0)
            else:
                linear_tpm = raw_v

            if linear_tpm < min_target_tpm:
                if ihc_is_strong_positive or (ihc_is_low_or_ultralow and bystander_adc):
                    expr_ok = True
                    collisions.append(
                        f"IHC_OVERRIDES_LOW_BULK_RNA: Clinical IHC ('{ihc_status}') supports target expression "
                        f"despite low bulk RNA ({linear_tpm:.2f} TPM < {min_target_tpm:.2f} TPM; possible low biopsy purity or bystander-eligible expression)."
                    )
                else:
                    expr_ok = False
                    collisions.append(
                        f"SILENT_TARGET_EXPRESSION: Tumor target TPM {linear_tpm:.2f} < minimum {min_target_tpm:.2f} TPM."
                    )

    if ihc_is_negative:
        expr_ok = False
        collisions.append(
            f"IHC_NEGATIVE_SURFACE_TARGET: Clinical IHC ('{ihc_status}') shows absent surface protein for '{candidate_name}'."
        )
    elif ihc_is_low_or_ultralow and re.search(r"\b(?:emtansine|t-dm1|kadcyla)\b", cand_low):
        expr_ok = False
        collisions.append(
            f"NON_BYSTANDER_ADC_LOW_IHC_MISMATCH: Non-cleavable non-bystander ADC '{candidate_name}' lacks efficacy in '{ihc_status}'."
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

    if gtex_normal_max_vital_organ_tpm is not None:
        if (
            isinstance(gtex_normal_max_vital_organ_tpm, bool)
            or not isinstance(gtex_normal_max_vital_organ_tpm, (int, float))
            or not math.isfinite(float(gtex_normal_max_vital_organ_tpm))
        ):
            collisions.append(
                f"GTEX_VITAL_ORGAN_EXPRESSION_RISK: Non-finite normal vital-organ TPM ({gtex_normal_max_vital_organ_tpm!r}); requires verification."
            )
        elif float(gtex_normal_max_vital_organ_tpm) > max_safe_vital_organ_tpm:
            collisions.append(
                f"GTEX_VITAL_ORGAN_EXPRESSION_RISK: Normal vital-organ TPM {float(gtex_normal_max_vital_organ_tpm):.2f} > {max_safe_vital_organ_tpm:.2f} TPM (on-target/off-tumor toxicity risk)."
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
            reason=f"Biologic/ADC '{candidate_name}' failed target expression verification (tumor_tpm={tumor_target_tpm}, ihc={ihc_status}).",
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
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="SOC_OVERCLAIM",
            reason=f"Biologic/ADC '{candidate_name}' rejected on safety collision: {' | '.join(safety_report.hard_contraindications)}",
        )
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
    target_tissue: Optional[Literal["cns", "hepatocyte", "extrahepatic_solid_tumor", "eye", "other"]] = None,
    delivery_route: Optional[
        Literal["intrathecal_icv", "galnac_conjugate", "naked_systemic_iv", "intratumoral", "intravitreal"]
    ] = None,
    platelet_count_per_ul: Optional[float] = None,
    inr: Optional[float] = None,
    has_obstructive_mass_effect_or_herniation_risk: bool = False,
    patient_safety: Optional[PatientSafetyProfile] = None,
    active_medications: Sequence[str] = (),
    safety_kwargs: Optional[Mapping[str, Any]] = None,
    public_screen_artifact_flags: Sequence[str] = (),
    zero_inference_ae_compliant: bool = True,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
) -> PharmacologyGateResult:
    """Stage 5A gate for steric-blocking / splice-switching antisense oligonucleotides (`aso`) enforcing tissue-delivery tropism and LP safety."""
    merged_safety_kwargs = dict(safety_kwargs or {})
    merged_safety_kwargs.setdefault("active_medications", active_medications)
    safety_report = check_patient_safety_collisions(
        candidate_name,
        patient_safety,
        **merged_safety_kwargs,
    )
    artifact_flags = list(public_screen_artifact_flags)
    aso_hard_delivery_fail = False
    aso_delivery_reason = ""
    aso_lp_hard_safety_fail = False
    aso_lp_reason = ""
    eff_delivery_ok = bool(delivery_or_cns_route_verified)

    if target_tissue == "extrahepatic_solid_tumor" and delivery_route == "naked_systemic_iv":
        aso_hard_delivery_fail = True
        eff_delivery_ok = False
        aso_delivery_reason = (
            f"ASO_SOLID_TUMOR_DELIVERY_BARRIER: Naked systemic IV steric-blocking ASO '{candidate_name}' lacks "
            f"productive nuclear splice-switching delivery in extra-hepatic solid tumors."
        )
    elif target_tissue == "cns" and delivery_route in {"naked_systemic_iv", "galnac_conjugate"}:
        aso_hard_delivery_fail = True
        eff_delivery_ok = False
        aso_delivery_reason = (
            f"ASO_BBB_IMPERMEABILITY: Systemic/GalNAc ASO '{candidate_name}' cannot cross the intact blood-brain barrier for CNS target."
        )
    elif delivery_route == "galnac_conjugate" and target_tissue not in {None, "hepatocyte"}:
        aso_hard_delivery_fail = True
        eff_delivery_ok = False
        aso_delivery_reason = (
            f"ASO_GALNAC_TROPISM_MISMATCH: GalNAc-ASGPR1 conjugated ASO '{candidate_name}' targets hepatocytes, not '{target_tissue}'."
        )

    if delivery_route == "intrathecal_icv":
        red_flag_mass = bool(
            patient_safety
            and any(
                _has_unnegated_match(rf.lower(), r"\b(?:herniation|midline\s+shift|obstructive\s+hydrocephalus)\b")
                for rf in patient_safety.acute_red_flags
            )
        )
        bleed_note_low = (patient_safety.platelet_bleeding_risk_note or "").lower() if patient_safety else ""
        bleed_note_lp_fail = bool(
            bleed_note_low
            and _has_unnegated_match(bleed_note_low, r"(?:thrombocytopenia|<\s*50\b|coagulopath\w*|active\s+bleed\w*)")
        )
        if (
            has_obstructive_mass_effect_or_herniation_risk
            or red_flag_mass
            or (platelet_count_per_ul is not None and platelet_count_per_ul < 50_000.0)
            or (inr is not None and inr > 1.5)
            or bleed_note_lp_fail
        ):
            aso_lp_hard_safety_fail = True
            aso_lp_reason = (
                f"ASO_INTRATHECAL_LP_CONTRAINDICATION: Intrathecal/ICV ASO '{candidate_name}' contraindicated due to "
                f"lumbar puncture herniation/mass-effect or thrombocytopenia/coagulopathy hazard."
            )

    extra_collisions: list[str] = []
    if aso_hard_delivery_fail:
        extra_collisions.append(aso_delivery_reason)
    if aso_lp_hard_safety_fail:
        extra_collisions.append(aso_lp_reason)

    if artifact_flags or not zero_inference_ae_compliant:
        verdict = "REJECT_ARTIFACT"
    elif not splice_or_aso_invariants_verified:
        verdict = "REJECT_ARTIFACT"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="UPSTREAM_ARTIFACT_TRUSTED",
            reason=f"ASO '{candidate_name}' failed splice/chemistry invariants.",
        )
    elif aso_hard_delivery_fail or not eff_delivery_ok:
        verdict = "REJECT_CNS_EFFLUX"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="CNS_EFFLUX_MISS",
            reason=aso_delivery_reason or f"ASO '{candidate_name}' lacks verified tissue/CNS delivery route.",
        )
    elif aso_lp_hard_safety_fail or safety_report.hard_contraindications:
        verdict = "REJECT_SAFETY_COLLISION"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="SOC_OVERCLAIM",
            reason=aso_lp_reason or " | ".join(safety_report.hard_contraindications),
        )
    elif safety_report.manageable_caveats or extra_collisions:
        verdict = "PASS_WITH_CAVEATS"
    else:
        verdict = "PASS"

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality="aso",
        splice_or_aso_invariants_verified=splice_or_aso_invariants_verified,
        delivery_or_cns_route_verified=eff_delivery_ok,
        organ_ddi_germline_collisions=[*extra_collisions, *safety_report.all_collisions],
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
    submodality: Optional[
        Literal["mhc1_vaccine", "mhc2_vaccine", "mixed_vaccine", "tcr_t", "car_t", "til"]
    ] = None,
    restricting_hla_loh: bool = False,
    b2m_biallelic_loss: bool = False,
    jak1_jak2_lof: bool = False,
    requires_lymphodepletion: Optional[bool] = None,
    lvef_pct: Optional[float] = None,
    crcl_ml_min: Optional[float] = None,
    systemic_steroid_prednisone_eq_mg: Optional[float] = None,
    patient_safety: Optional[PatientSafetyProfile] = None,
    active_medications: Sequence[str] = (),
    safety_kwargs: Optional[Mapping[str, Any]] = None,
    public_screen_artifact_flags: Sequence[str] = (),
    zero_inference_ae_compliant: bool = True,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
) -> PharmacologyGateResult:
    """Stage 5A gate for personalized vaccines and adoptive cell therapies (`vaccine` / `cell_therapy`).

    Enforces:
      - Somatic `HLA-LOH` and biallelic `B2M` loss hard-reject MHC-I vaccines and `tcr_t`, while
        explicitly EXEMPTING MHC-independent `car_t`!
      - `JAK1`/`JAK2` LOF and active systemic corticosteroids (`>10 mg` prednisone eq / dexamethasone) flagged.
      - Fludarabine/Cyclophosphamide lymphodepletion organ fitness (`LVEF >= 45%`, `eGFR/CrCl >= 45 mL/min`)
        for `car_t`, `tcr_t`, and `til`.
    """
    merged_safety_kwargs = dict(safety_kwargs or {})
    merged_safety_kwargs.setdefault("active_medications", active_medications)
    merged_safety_kwargs.setdefault("is_peptide_vaccine_related", modality == "vaccine")
    safety_report = check_patient_safety_collisions(
        candidate_name,
        patient_safety,
        **merged_safety_kwargs,
    )
    cand_low = candidate_name.lower()
    is_car_t = (submodality == "car_t") or bool(
        re.search(r"\b(?:car[- ]?t|chimeric\s+antigen\s+receptor|idecabtagene|ciltacabtagene|tisagenlecleucel|axicabtagene|brexucabtagene|lisocabtagene)\b", cand_low)
    )
    is_mhc2_only = submodality == "mhc2_vaccine"
    is_mhc1_dependent = (not is_car_t) and (not is_mhc2_only)

    apm_hard: list[str] = []
    apm_caveats: list[str] = []

    if is_mhc1_dependent and restricting_hla_loh:
        if submodality == "mixed_vaccine":
            apm_caveats.append(
                f"HLA_LOH_CD8_ARM_LOSS_CAVEAT: Somatic loss of restricting HLA Class I allele impairs CD8+ epitopes in mixed vaccine '{candidate_name}' (CD4+ Class II epitopes unaffected)."
            )
        else:
            apm_hard.append(
                f"HLA_LOH_ANTIGEN_PRESENTATION_COLLISION: Somatic HLA-LOH of restricting allele abolishes MHC-I presentation for '{candidate_name}'."
            )
    if is_mhc1_dependent and b2m_biallelic_loss:
        if submodality == "mixed_vaccine":
            apm_caveats.append(
                f"B2M_LOSS_CD8_ARM_LOSS_CAVEAT: Biallelic B2M loss abolishes surface MHC Class I presentation for '{candidate_name}'."
            )
        else:
            apm_hard.append(
                f"B2M_BIALLELIC_MHC1_LOSS_COLLISION: Biallelic B2M inactivation abolishes cell-surface MHC Class I expression required by '{candidate_name}'."
            )
    if jak1_jak2_lof:
        apm_caveats.append(
            f"JAK1_JAK2_IFNG_SIGNALING_DEFECT_CAVEAT: Somatic JAK1/JAK2 loss-of-function blunts IFN-gamma-inducible antigen processing and T-cell sensitivity for '{candidate_name}'."
        )

    # Systemic corticosteroid immunosuppression (>10 mg prednisone eq or active dexamethasone/prednisone/methylprednisolone)
    active_low = " ".join(active_medications).lower()
    has_high_steroid = (
        systemic_steroid_prednisone_eq_mg is not None and float(systemic_steroid_prednisone_eq_mg) > 10.0
    ) or (
        systemic_steroid_prednisone_eq_mg is None
        and bool(re.search(r"\b(?:dexamethasone|prednisone|methylprednisolone|prednisolone)\b", active_low))
    )
    if has_high_steroid:
        apm_caveats.append(
            f"SYSTEMIC_STEROID_IMMUNOSUPPRESSION_CAVEAT: Concurrent systemic corticosteroid therapy may blunt T-cell priming/expansion for '{candidate_name}'."
        )

    # Flu/Cy lymphodepletion organ fitness for adoptive cell therapy (CAR-T / TCR-T / TIL)
    eff_lympho = (
        requires_lymphodepletion
        if requires_lymphodepletion is not None
        else (modality == "cell_therapy" or submodality in {"car_t", "tcr_t", "til"})
    )
    if eff_lympho:
        eff_lvef = lvef_pct if lvef_pct is not None else (patient_safety.baseline_lvef_pct if patient_safety else None)
        if eff_lvef is not None and eff_lvef < 45.0:
            apm_hard.append(
                f"LYMPHODEPLETION_CARDIAC_LVEF_COLLISION: Baseline LVEF {eff_lvef}% (< 45%) contraindicates lymphodepleting conditioning / CRS stress for '{candidate_name}'."
            )
        eff_renal = (
            crcl_ml_min
            if crcl_ml_min is not None
            else (
                patient_safety.cockcroft_gault_crcl_ml_min
                if (patient_safety and patient_safety.cockcroft_gault_crcl_ml_min is not None)
                else (patient_safety.egfr_ml_min if patient_safety else None)
            )
        )
        if eff_renal is not None and eff_renal < 45.0:
            apm_hard.append(
                f"LYMPHODEPLETION_FLUDARABINE_RENAL_COLLISION: Patient renal clearance {eff_renal} mL/min (< 45 mL/min) elevates severe fludarabine neurotoxicity risk for '{candidate_name}'."
            )

    artifact_flags = list(public_screen_artifact_flags)
    all_hard = [*apm_hard, *safety_report.hard_contraindications]
    all_caveats = [*apm_caveats, *safety_report.manageable_caveats]
    all_collisions = [*all_hard, *all_caveats]

    if artifact_flags or not zero_inference_ae_compliant:
        verdict = "REJECT_ARTIFACT"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="UPSTREAM_ARTIFACT_TRUSTED",
            reason=f"Artifact or Zero-Inference AE failure on '{candidate_name}'.",
        )
    elif not target_expression_verified or not immunogenicity_or_coa_verified:
        verdict = "REJECT_SAFETY_COLLISION"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="UPSTREAM_ARTIFACT_TRUSTED",
            reason=f"'{candidate_name}' failed target expression ({target_expression_verified}) or immunogenicity/CoA ({immunogenicity_or_coa_verified}) verification.",
        )
    elif all_hard:
        verdict = "REJECT_SAFETY_COLLISION"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="SOC_OVERCLAIM",
            reason=f"'{candidate_name}' rejected on immunological/organ collision: {' | '.join(all_hard)}",
        )
    elif all_caveats:
        verdict = "PASS_WITH_CAVEATS"
    else:
        verdict = "PASS"

    return PharmacologyGateResult(
        candidate_name=candidate_name,
        modality=modality,
        target_expression_verified=target_expression_verified,
        immunogenicity_or_coa_verified=immunogenicity_or_coa_verified,
        organ_ddi_germline_collisions=all_collisions,
        public_screen_artifact_flags=artifact_flags,
        zero_inference_ae_compliant=zero_inference_ae_compliant,
        verdict=verdict,  # type: ignore[arg-type]
    )


def _compute_pairwise_combination_dlts_and_ddis(
    component_gates: Sequence[PharmacologyGateResult],
) -> tuple[list[str], list[str]]:
    """Deterministically detect lethal synergistic toxicities, overlapping DLTs, and intra-regimen CYP/P-gp DDIs across combination components."""
    hard: list[str] = []
    additive: list[str] = []
    comp_lows = [c.candidate_name.lower() for c in component_gates]

    # 1. Hard-blocked synergistic severe toxicity combinations (e.g., TATTON osimertinib + anti-PD-(L)1 ILD; vemurafenib + ipilimumab hepatotoxicity)
    has_osimertinib = any(re.search(r"\bosimertinib\b", cl) for cl in comp_lows)
    ici_comps = [
        c.candidate_name
        for c, cl in zip(component_gates, comp_lows)
        if _matches_any_drug_token(cl, _ICI_CHECKPOINT_AGENTS) is not None
    ]
    if has_osimertinib and ici_comps:
        hard.append(
            f"COMBINATION_SYNERGISTIC_ILD_CONTRAINDICATION: Combining osimertinib with anti-PD-(L)1/checkpoint therapy "
            f"({', '.join(ici_comps)}) causes severe/fatal interstitial lung disease (~25-38% TATTON hazard)."
        )

    has_vemurafenib = any(re.search(r"\bvemurafenib\b", cl) for cl in comp_lows)
    has_ipilimumab = any(re.search(r"\bipilimumab\b", cl) for cl in comp_lows)
    if has_vemurafenib and has_ipilimumab:
        hard.append(
            "COMBINATION_SYNERGISTIC_HEPATOTOXICITY_CONTRAINDICATION: Concurrent vemurafenib + ipilimumab causes dose-limiting severe hepatotoxicity."
        )

    # 2. Additive ILD / pneumonitis (DXd ADC + ICI)
    dxd_comps = [
        c.candidate_name
        for c, cl in zip(component_gates, comp_lows)
        if re.search(r"\b(?:deruxtecan|t-dxd|dato-dxd|enhertu)\b", cl)
    ]
    if dxd_comps and ici_comps:
        additive.append(
            f"COMBINATION_OVERLAPPING_ILD_RISK: DXd ADC ({', '.join(dxd_comps)}) + immune checkpoint blockade "
            f"({', '.join(ici_comps)}) elevates overlapping ILD/pneumonitis risk."
        )

    # 3. Dual QTc-prolonging components
    qtc_comps = [
        c.candidate_name
        for c, cl in zip(component_gates, comp_lows)
        if _matches_any_drug_token(cl, _QTC_PROLONGING_ONCO_AGENTS) is not None
    ]
    if len(qtc_comps) >= 2:
        if any("ribociclib" in q.lower() for q in qtc_comps) and any("tamoxifen" in q.lower() for q in qtc_comps):
            hard.append(
                "COMBINATION_RIBOCICLIB_TAMOXIFEN_QTC_CONTRAINDICATION: Ribociclib + tamoxifen produces marked additive QTcF prolongation (MONALEESA-7 warning)."
            )
        else:
            additive.append(
                f"COMBINATION_ADDITIVE_QTC_DLT: Overlapping QTc-prolonging components ({', '.join(qtc_comps)}) require serial ECG and electrolyte monitoring."
            )

    # 4. Dual hepatotoxic components
    hep_comps: list[str] = []
    for c, cl in zip(component_gates, comp_lows):
        if any(re.search(rf"\b{re.escape(ag)}\b", cl) for ag in _HEPATOTOXIC_AGENTS) or any(
            re.search(rf"\b{re.escape(al)}\b", cl) for al in _HEPATOTOXIC_AGENT_ALIASES
        ):
            hep_comps.append(c.candidate_name)
    if len(hep_comps) >= 2:
        additive.append(
            f"COMBINATION_ADDITIVE_HEPATOTOXICITY_DLT: Multiple hepatotoxic components ({', '.join(hep_comps)}) elevate Grade >=3 transaminitis/DILI risk."
        )

    # 5. Overlapping severe myelosuppression
    myelo_comps = [
        c.candidate_name
        for c, cl in zip(component_gates, comp_lows)
        if _matches_any_drug_token(cl, _MYELOSUPPRESSIVE_ONCO_AGENTS) is not None
    ]
    if len(myelo_comps) >= 2:
        additive.append(
            f"COMBINATION_OVERLAPPING_MYELOSUPPRESSION_DLT: Overlapping myelosuppressive agents ({', '.join(myelo_comps)}) elevate severe neutropenia/thrombocytopenia DLT risk."
        )

    # 6. Intra-regimen CYP3A4 / P-gp perpetrator + narrow-TI victim DDI amplification or attenuation
    for i, (c_i, cl_i) in enumerate(zip(component_gates, comp_lows)):
        inhib = _matches_any_drug_token(cl_i, _CYP3A4_PGP_INHIBITOR_PERPETRATORS)
        induc = _matches_any_drug_token(cl_i, _CYP3A4_INDUCER_PERPETRATORS)
        if not inhib and not induc:
            continue
        for j, (c_j, cl_j) in enumerate(zip(component_gates, comp_lows)):
            if i == j:
                continue
            victim = _matches_any_drug_token(cl_j, _NARROW_TI_CYP3A4_PGP_VICTIMS)
            if not victim or victim == inhib or victim == induc:
                continue
            if inhib:
                additive.append(
                    f"COMBINATION_CYP_PGP_INHIBITION_AMPLIFICATION: '{c_i.candidate_name}' ({inhib}) inhibits CYP3A4/P-gp clearance of '{c_j.candidate_name}' ({victim}), amplifying exposure and toxicity."
                )
            if induc:
                additive.append(
                    f"COMBINATION_CYP_INDUCTION_EXPOSURE_LOSS: '{c_i.candidate_name}' ({induc}) induces CYP3A4 metabolism of '{c_j.candidate_name}' ({victim}), risking subtherapeutic exposure."
                )

    return list(dict.fromkeys(hard)), list(dict.fromkeys(additive))


def evaluate_combination_gate(
    *,
    candidate_name: str,
    component_gates: Sequence[PharmacologyGateResult],
    additive_ddi_or_toxicity_collisions: Sequence[str] = (),
    hard_combination_contraindications: Sequence[str] = (),
    public_screen_artifact_flags: Sequence[str] = (),
    zero_inference_ae_compliant: bool = True,
    mistake_ledger: Optional[MistakeLedger] = None,
    case_id: str = "unknown-case",
) -> PharmacologyGateResult:
    """Stage 5A gate for multi-agent combination regimens (requires >= 2 passing component gates + deterministic pairwise DLT/DDI check)."""
    comps = list(component_gates)
    artifact_flags = list(public_screen_artifact_flags)
    effective_zero_ae = bool(zero_inference_ae_compliant)
    for comp in comps:
        artifact_flags.extend(comp.public_screen_artifact_flags)
        if not comp.zero_inference_ae_compliant:
            effective_zero_ae = False

    computed_hard, computed_additive = (
        _compute_pairwise_combination_dlts_and_ddis(comps) if len(comps) >= 2 else ([], [])
    )
    merged_hard = list(dict.fromkeys([*hard_combination_contraindications, *computed_hard]))
    merged_additive = list(dict.fromkeys([*additive_ddi_or_toxicity_collisions, *computed_additive]))

    all_collisions = [
        *merged_hard,
        *merged_additive,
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
    elif merged_hard:
        verdict = "REJECT_SAFETY_COLLISION"
        _emit_gate3_mistake(
            mistake_ledger,
            case_id=case_id,
            candidate_name=candidate_name,
            taxonomy_code="SOC_OVERCLAIM",
            reason=f"Combination '{candidate_name}' rejected on synergistic toxicity: {' | '.join(merged_hard)}",
        )
    elif any_caveats or merged_additive:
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
