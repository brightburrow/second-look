"""Stage 5A public-screen artifact forensics (5 detectors), Zero-Inference `0/N` AE guard, and schema-matched safety."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import beta as beta_dist

# Known PAINS / redox-cycling / mirror-image artifact compounds encountered in public drug screens.
KNOWN_PAINS_AND_REDOX_COMPOUNDS: frozenset[str] = frozenset(
    {
        "apomorphine",
        "curcumin",
        "quercetin",
        "baicalein",
        "gossypol",
        "epigallocatechin gallate",
        "egcg",
        "resveratrol",
        "nordihydroguaiaretic acid",
        "ndga",
        "menadione",
        "beta-lapachone",
        "celastrol",
        "disulfiram",
        "thimerosal",
        "auranofin",
    }
)

# Frequently mis-mapped ChEMBL gene/target symbol confusions.
KNOWN_CHEMBL_TARGET_CONFUSIONS: dict[str, frozenset[str]] = {
    "ACOX1": frozenset({"AOX1"}),
    "AOX1": frozenset({"ACOX1"}),
    "EGFR": frozenset({"ERBB2", "ERBB4"}),
    "IDH1": frozenset({"IDH2"}),
    "IDH2": frozenset({"IDH1"}),
}

_UNIT_TO_NM_FACTOR: dict[str, float] = {
    "m": 1e9,
    "mm": 1e6,
    "um": 1e3,
    "μm": 1e3,
    "µm": 1e3,
    "nm": 1.0,
    "pm": 1e-3,
}

SafetySchemaType = Literal["lab_g34", "teae_any", "teae_g34", "sae", "dose_modification"]


class ArtifactFinding(BaseModel):
    """Structured output of a single public-screen artifact detector."""

    model_config = ConfigDict(extra="forbid")

    detector_name: str
    flag_code: str
    triggered: bool
    severity: Literal["CRITICAL", "MAJOR", "INFO"] = "CRITICAL"
    details: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class ArtifactAuditReport(BaseModel):
    """Aggregated output across all 5 public-screen artifact detectors."""

    model_config = ConfigDict(extra="forbid")

    findings: list[ArtifactFinding] = Field(default_factory=list)
    triggered_flags: list[str] = Field(default_factory=list)
    passed: bool


class ZeroAeAuditResult(BaseModel):
    """Result of the Zero-Inference `0/N` adverse-event verification guard."""

    model_config = ConfigDict(extra="forbid")

    event_name: str
    claimed_zero: bool
    literal_zero_verified_in_source: bool
    denominator_n: Optional[int] = Field(default=None, ge=1)
    clopper_pearson_95_upper_bound: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    clopper_pearson_95_one_sided_upper_bound: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    compliant: bool
    reason: str


class SafetySchemaAuditResult(BaseModel):
    """Result of schema-matched cross-trial safety verification (`lab_g34` vs `teae_any`)."""

    model_config = ConfigDict(extra="forbid")

    left_schema: SafetySchemaType
    right_schema: SafetySchemaType
    is_cross_trial: bool
    has_unadjusted_caption: bool
    compliant: bool
    violation: Optional[str] = None


# ---------------------------------------------------------------------------
# Detector 1: MIPE 4.0 vs MIPE 5.0 potency / replicate drift
# ---------------------------------------------------------------------------
def detect_mipe_potency_drift(
    *,
    compound_name: str,
    mipe4_active_count: int,
    mipe4_total_count: int,
    mipe5_active_count: int,
    mipe5_total_count: int,
    mipe4_median_ic50_nm: Optional[float] = None,
    mipe5_median_ic50_nm: Optional[float] = None,
    min_rate_drop: float = 0.50,
    fold_drift_threshold: float = 10.0,
) -> ArtifactFinding:
    """Detector #1: Catch `MIPE 4.0` vs `MIPE 5.0` replicate potency collapse (e.g., Lumacaftor 4/4 vs 0/5)."""
    if mipe4_total_count <= 0 or mipe5_total_count <= 0:
        raise ValueError("mipe4_total_count and mipe5_total_count must be > 0")
    rate4 = mipe4_active_count / mipe4_total_count
    rate5 = mipe5_active_count / mipe5_total_count
    rate_drop = rate4 - rate5

    fold_drift: Optional[float] = None
    if (
        mipe4_median_ic50_nm is not None
        and mipe5_median_ic50_nm is not None
        and math.isfinite(mipe4_median_ic50_nm)
        and math.isfinite(mipe5_median_ic50_nm)
        and mipe4_median_ic50_nm > 0
        and mipe5_median_ic50_nm > 0
    ):
        fold_drift = max(mipe5_median_ic50_nm / mipe4_median_ic50_nm, mipe4_median_ic50_nm / mipe5_median_ic50_nm)

    triggered = (rate_drop >= min_rate_drop) or (rate4 >= 0.5 and mipe5_active_count == 0) or (
        fold_drift is not None and fold_drift >= fold_drift_threshold
    )
    details = (
        f"MIPE version drift detected for '{compound_name}': MIPE 4.0 {mipe4_active_count}/{mipe4_total_count} "
        f"({rate4:.0%}) vs MIPE 5.0 {mipe5_active_count}/{mipe5_total_count} ({rate5:.0%})"
        + (f", median IC50 fold-drift={fold_drift:.1f}x" if fold_drift is not None else "")
        if triggered
        else f"MIPE 4.0 ({mipe4_active_count}/{mipe4_total_count}) vs 5.0 ({mipe5_active_count}/{mipe5_total_count}) concordant."
    )
    return ArtifactFinding(
        detector_name="mipe_potency_drift",
        flag_code="MIPE_VERSION_POTENCY_DRIFT",
        triggered=triggered,
        severity="CRITICAL" if triggered else "INFO",
        details=details,
        metrics={
            "mipe4_rate": round(rate4, 4),
            "mipe5_rate": round(rate5, 4),
            "rate_drop": round(rate_drop, 4),
            "fold_drift": round(fold_drift, 4) if fold_drift is not None else None,
        },
    )


# ---------------------------------------------------------------------------
# Detector 2: NCATS negative-baseline / corrupted rows
# ---------------------------------------------------------------------------
def detect_ncats_negative_baseline(
    baseline_values_pct: Sequence[Optional[float]],
    *,
    negative_threshold_pct: float = -20.0,
    max_valid_pct: float = 150.0,
    scale: Literal["qhts_activity_zero_neutral", "percent_viability_100_neutral"] = "qhts_activity_zero_neutral",
    min_viable_baseline_pct: float = 50.0,
) -> ArtifactFinding:
    """Detector #2: Catch NCATS negative baseline viability (`< -20%`, e.g. `-38.5%` to `-132.1%`), dead `100%`-scale neutral baselines, or corrupted rows."""
    offending_neg: list[tuple[int, float]] = []
    collapsed_viable_baseline: list[tuple[int, float]] = []
    corrupted_rows: list[tuple[int, Any]] = []

    for idx, val in enumerate(baseline_values_pct):
        if val is None or isinstance(val, bool):
            corrupted_rows.append((idx, val))
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            corrupted_rows.append((idx, val))
            continue
        if not math.isfinite(fval):
            corrupted_rows.append((idx, val))
            continue
        if fval < negative_threshold_pct:
            offending_neg.append((idx, fval))
        elif fval > max_valid_pct:
            corrupted_rows.append((idx, fval))
        elif scale == "percent_viability_100_neutral" and fval < min_viable_baseline_pct:
            collapsed_viable_baseline.append((idx, fval))

    triggered = bool(offending_neg or collapsed_viable_baseline or corrupted_rows)
    min_val = min(
        (v for _, v in [*offending_neg, *collapsed_viable_baseline]),
        default=None,
    )
    details = (
        f"NCATS negative-baseline / corrupted matrix rows detected: {len(offending_neg)} rows < {negative_threshold_pct}% "
        + (
            f", {len(collapsed_viable_baseline)} 100%-viability neutral baseline rows < {min_viable_baseline_pct}% "
            if collapsed_viable_baseline
            else ""
        )
        + f"(min={min_val}%), {len(corrupted_rows)} corrupted/NaN rows."
        if triggered
        else "NCATS baseline rows within valid viability bounds."
    )
    return ArtifactFinding(
        detector_name="ncats_negative_baseline",
        flag_code="NCATS_NEGATIVE_BASELINE_CORRUPTION",
        triggered=triggered,
        severity="CRITICAL" if triggered else "INFO",
        details=details,
        metrics={
            "scale": scale,
            "negative_row_count": len(offending_neg),
            "collapsed_viability_baseline_count": len(collapsed_viable_baseline),
            "corrupted_row_count": len(corrupted_rows),
            "min_negative_pct": min_val,
            "offending_indices": (
                [i for i, _ in offending_neg]
                + [i for i, _ in collapsed_viable_baseline]
                + [i for i, _ in corrupted_rows]
            ),
        },
    )


# ---------------------------------------------------------------------------
# Detector 3: ALMANAC shared control-plate RI offset (e.g., 29/92 blocks sharing RI=12.543)
# ---------------------------------------------------------------------------
def detect_almanac_shared_control_offset(
    block_ri_values: Sequence[float],
    *,
    ri_warning_threshold: float = 5.0,
    min_repeated_blocks: int = 3,
    min_repeated_fraction: float = 0.15,
) -> ArtifactFinding:
    """Detector #3: Catch ALMANAC shared control-plate RI offsets inflating ZIP/Bliss synergy scores."""
    if not block_ri_values:
        return ArtifactFinding(
            detector_name="almanac_shared_control_offset",
            flag_code="ALMANAC_SHARED_CONTROL_RI_OFFSET",
            triggered=False,
            severity="INFO",
            details="No ALMANAC block RI values provided.",
        )

    rounded: list[float] = []
    for v in block_ri_values:
        if v is None or isinstance(v, bool):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            rounded.append(round(fv, 3))

    total = len(rounded)
    if total == 0:
        return ArtifactFinding(
            detector_name="almanac_shared_control_offset",
            flag_code="ALMANAC_SHARED_CONTROL_RI_OFFSET",
            triggered=False,
            severity="INFO",
            details="No finite ALMANAC block RI values provided.",
        )

    counts = Counter(rounded)
    above_thresh = [
        (val, cnt) for val, cnt in counts.items() if abs(val) > ri_warning_threshold
    ]
    if above_thresh:
        dominant_val, dominant_cnt = max(above_thresh, key=lambda kv: (kv[1], abs(kv[0])))
    else:
        dominant_val, dominant_cnt = counts.most_common(1)[0]
    shared_frac = dominant_cnt / total

    triggered = (
        dominant_cnt >= 2
        and abs(dominant_val) > ri_warning_threshold
        and (dominant_cnt >= min_repeated_blocks or shared_frac >= min_repeated_fraction)
    )
    details = (
        f"ALMANAC shared control-plate offset detected: {dominant_cnt}/{total} blocks ({shared_frac:.1%}) "
        f"share identical RI={dominant_val:.3f} (exceeds |RI|>{ri_warning_threshold})."
        if triggered
        else f"ALMANAC block RI distribution shows no dominant shared control-plate offset (top={dominant_val:.3f}, n={dominant_cnt}/{total})."
    )
    return ArtifactFinding(
        detector_name="almanac_shared_control_offset",
        flag_code="ALMANAC_SHARED_CONTROL_RI_OFFSET",
        triggered=triggered,
        severity="CRITICAL" if triggered else "INFO",
        details=details,
        metrics={
            "total_blocks": total,
            "dominant_ri": dominant_val,
            "dominant_count": dominant_cnt,
            "dominant_fraction": round(shared_frac, 4),
        },
    )


# ---------------------------------------------------------------------------
# Detector 4: P-gp (ABCB1) / BCRP (ABCG2) efflux cliff
# ---------------------------------------------------------------------------
def detect_pgp_bcrp_efflux_cliff(
    *,
    ic50_pgp_low_nm: Optional[float] = None,
    ic50_pgp_high_nm: Optional[float] = None,
    efflux_ratio: Optional[float] = None,
    pgp_affected_hit_fraction: Optional[float] = None,
    fold_cliff_threshold: float = 5.0,
    er_threshold: float = 2.0,
    affected_fraction_threshold: float = 0.50,
) -> ArtifactFinding:
    """Detector #4: Catch P-gp/BCRP efflux dominance or potency cliff (e.g., 75% T-ALL efflux dominance)."""
    reasons: list[str] = []
    fold_shift: Optional[float] = None

    if (
        ic50_pgp_low_nm is not None
        and ic50_pgp_high_nm is not None
        and math.isfinite(ic50_pgp_low_nm)
        and math.isfinite(ic50_pgp_high_nm)
        and ic50_pgp_low_nm > 0
    ):
        fold_shift = ic50_pgp_high_nm / ic50_pgp_low_nm
        if fold_shift >= fold_cliff_threshold:
            reasons.append(f"P-gp high/low IC50 cliff = {fold_shift:.1f}x (>= {fold_cliff_threshold}x)")

    if efflux_ratio is not None and math.isfinite(efflux_ratio) and efflux_ratio >= er_threshold:
        reasons.append(f"MDCK/Caco-2 efflux ratio = {efflux_ratio:.2f} (>= {er_threshold})")

    if (
        pgp_affected_hit_fraction is not None
        and math.isfinite(pgp_affected_hit_fraction)
        and pgp_affected_hit_fraction >= affected_fraction_threshold
    ):
        reasons.append(
            f"P-gp/BCRP efflux dominates {pgp_affected_hit_fraction:.0%} of screen hits "
            f"(>= {affected_fraction_threshold:.0%})"
        )

    triggered = bool(reasons)
    return ArtifactFinding(
        detector_name="pgp_bcrp_efflux_cliff",
        flag_code="PGP_BCRP_EFFLUX_CLIFF",
        triggered=triggered,
        severity="CRITICAL" if triggered else "INFO",
        details="; ".join(reasons) if triggered else "No P-gp/BCRP efflux cliff detected.",
        metrics={
            "ic50_fold_shift": round(fold_shift, 4) if fold_shift is not None else None,
            "efflux_ratio": efflux_ratio,
            "pgp_affected_hit_fraction": pgp_affected_hit_fraction,
        },
    )


# ---------------------------------------------------------------------------
# Detector 5: ChEMBL 10^6x unit trap, target gene mis-mapping (ACOX1/AOX1), & PAINS/redox
# ---------------------------------------------------------------------------
_APPROVED_ONCOLOGY_QUINONE_CYTOTOXICS: frozenset[str] = frozenset(
    {
        "doxorubicin",
        "liposomal doxorubicin",
        "daunorubicin",
        "epirubicin",
        "idarubicin",
        "valrubicin",
        "mitoxantrone",
        "mitomycin",
        "mitomycin c",
    }
)

_PAINS_SMILES_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "catechol_or_pyrogallol_redox",
        re.compile(
            r"(?:c1cc\(O\)c\(O\)cc1|c1ccc\(O\)c\(O\)c1|Oc1ccccc1O|Oc1cc[^)\s]{0,30}c\(O\)c1|"
            r"c\(O\)c\(O\)c\(O\)|c1c\(O\)c\(O\)ccc1)"
        ),
    ),
    (
        "quinone_or_naphthoquinone_redox",
        re.compile(
            r"(?:O=C1C=CC\(=O\)C=C1|O=C1C=CC\(=O\)c2ccccc12|O=C1C=CC2=CC=CC=C2C1=O|"
            r"O=C1c2ccccc2C\(=O\)C=C1|O=C1C\(=O\)c2ccccc2C=C1|O=C1C\(=O\)C=CC=C1)"
        ),
    ),
    (
        "rhodanine_or_thiazolidinedione",
        re.compile(r"(?:S=C1NC\(=O\)CS1|O=C1CSC\(=S\)N1|S=c1\[nH\]c\(=O\)cs1|S=C1N\([^)]*\)C\(=O\)CS1)"),
    ),
    (
        "alkylidene_barbiturate",
        re.compile(r"(?:O=C1NC\(=[OS]\)NC\(=O\)C1=C|C=C1C\(=O\)NC\(=[OS]\)NC1=O)"),
    ),
    (
        "curcuminoid_divinyl_ketone",
        re.compile(r"(?:O=C\(/C=C/[^)]+\)CC\(=O\)/C=C/|C=CC\(=O\)CC\(=O\)C=C)"),
    ),
    (
        "isothiazolone_covalent_promiscuous",
        re.compile(r"(?:O=C1C=CSN1|O=c1ccsn1)"),
    ),
    (
        "hydroxyphenyl_hydrazone",
        re.compile(r"(?:Oc1ccc\([^)]*C=NN|C=NNc1ccc\(O\)cc1|Oc1ccccc1C=NN)"),
    ),
)


def _detect_pains_motifs_from_smiles(
    smiles: str,
    *,
    exempt_quinone_only: bool = False,
) -> list[str]:
    """Detect PAINS / redox-cycling motifs via RDKit FilterCatalog (when available) + multi-orientation SMILES patterns."""
    s_clean = (smiles or "").strip()
    if not s_clean:
        return []
    matched_labels: list[str] = []

    try:
        from rdkit import Chem  # type: ignore[import-not-found]
        from rdkit.Chem import FilterCatalog  # type: ignore[import-not-found]

        mol = Chem.MolFromSmiles(s_clean)
        if mol is not None:
            params = FilterCatalog.FilterCatalogParams()
            params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
            catalog = FilterCatalog.FilterCatalog(params)
            entries = catalog.GetMatches(mol)
            for entry in entries:
                desc = str(entry.GetDescription() or "PAINS").strip()
                if exempt_quinone_only and "quinone" in desc.lower():
                    continue
                matched_labels.append(f"RDKit_PAINS:{desc}")
    except Exception:
        pass

    for motif_name, pat in _PAINS_SMILES_PATTERNS:
        if exempt_quinone_only and motif_name == "quinone_or_naphthoquinone_redox":
            continue
        if pat.search(s_clean):
            matched_labels.append(motif_name)

    return list(dict.fromkeys(matched_labels))


def detect_chembl_unit_mismap_pains(
    *,
    compound_name: str,
    claimed_target_gene: Optional[str] = None,
    chembl_target_gene: Optional[str] = None,
    chembl_standard_value_nm: Optional[float] = None,
    published_value: Optional[float] = None,
    published_unit: Optional[str] = None,
    smiles: Optional[str] = None,
    mirror_enantiomer_equipotent: bool = False,
    is_on_indication_approved_cytotoxic: Optional[bool] = None,
) -> list[ArtifactFinding]:
    """Detector #5: Catch ChEMBL `10^6x` mM->nM unit errors, target mis-maps (`ACOX1`/`AOX1`), and PAINS/redox."""
    findings: list[ArtifactFinding] = []

    # 5a. 10^6x (or >= 1000x) unit-conversion trap (e.g., NAPRT mM logged as nM)
    unit_triggered = False
    unit_details = "ChEMBL unit conversion matches published unit."
    unit_ratio: Optional[float] = None
    if (
        chembl_standard_value_nm is not None
        and published_value is not None
        and published_unit is not None
        and not isinstance(chembl_standard_value_nm, bool)
        and not isinstance(published_value, bool)
        and math.isfinite(float(chembl_standard_value_nm))
        and math.isfinite(float(published_value))
        and chembl_standard_value_nm > 0
        and published_value > 0
    ):
        u_key = published_unit.strip().lower()
        factor = _UNIT_TO_NM_FACTOR.get(u_key)
        if factor is not None:
            expected_nm = float(published_value) * factor
            if math.isfinite(expected_nm) and expected_nm > 0:
                cand_ratio = max(
                    expected_nm / float(chembl_standard_value_nm),
                    float(chembl_standard_value_nm) / expected_nm,
                )
                if math.isfinite(cand_ratio):
                    unit_ratio = cand_ratio
                    if unit_ratio >= 1000.0:
                        unit_triggered = True
                        unit_details = (
                            f"ChEMBL unit transcription trap for '{compound_name}': logged {chembl_standard_value_nm:g} nM "
                            f"vs published {published_value:g} {published_unit} ({expected_nm:g} nM; {unit_ratio:.0e}x mismatch)."
                        )
    findings.append(
        ArtifactFinding(
            detector_name="chembl_unit_trap",
            flag_code="CHEMBL_1E6_UNIT_TRAP",
            triggered=unit_triggered,
            severity="CRITICAL" if unit_triggered else "INFO",
            details=unit_details,
            metrics={"unit_ratio": unit_ratio},
        )
    )

    # 5b. Target gene mis-mapping trap (e.g., ACOX1 vs AOX1)
    mismap_triggered = False
    mismap_details = "ChEMBL target symbol matches claimed target."
    if claimed_target_gene and chembl_target_gene:
        c_gene = claimed_target_gene.strip().upper()
        t_gene = chembl_target_gene.strip().upper()
        if c_gene != t_gene:
            mismap_triggered = True
            known_pair = t_gene in KNOWN_CHEMBL_TARGET_CONFUSIONS.get(c_gene, frozenset())
            mismap_details = (
                f"ChEMBL target mis-mapping: claimed '{c_gene}' but ChEMBL activity targets '{t_gene}'"
                + (" (known high-frequency paralog/name confusion pair)." if known_pair else ".")
            )
    findings.append(
        ArtifactFinding(
            detector_name="chembl_target_mismap",
            flag_code="CHEMBL_TARGET_MISMAP",
            triggered=mismap_triggered,
            severity="CRITICAL" if mismap_triggered else "INFO",
            details=mismap_details,
            metrics={"claimed_target": claimed_target_gene, "chembl_target": chembl_target_gene},
        )
    )

    # 5c. PAINS / redox-cycler / mirror-image artifact trap (exempting on-indication FDA-approved anthracyclines/mitomycins)
    pains_reasons: list[str] = []
    comp_low = compound_name.strip().lower()
    is_approved_quinone_cytotoxic = (
        bool(is_on_indication_approved_cytotoxic)
        if is_on_indication_approved_cytotoxic is not None
        else any(
            re.search(rf"(?<![a-z0-9]){re.escape(cyt)}(?![a-z0-9])", comp_low)
            for cyt in _APPROVED_ONCOLOGY_QUINONE_CYTOTOXICS
        )
    )
    if any(
        re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", comp_low)
        for p in KNOWN_PAINS_AND_REDOX_COMPOUNDS
    ):
        pains_reasons.append(f"'{compound_name}' is a known PAINS / redox-active assay interference scaffold")
    if mirror_enantiomer_equipotent:
        pains_reasons.append(
            f"Mirror-image enantiomers of '{compound_name}' show equipotent non-stereoselective activity "
            "(characteristic of non-specific redox/aggregation artifact)"
        )
    matched_smiles_motifs: list[str] = []
    if smiles:
        matched_smiles_motifs = _detect_pains_motifs_from_smiles(
            smiles,
            exempt_quinone_only=is_approved_quinone_cytotoxic,
        )
        if matched_smiles_motifs:
            pains_reasons.append(
                f"SMILES contains PAINS/redox interference motif(s): {', '.join(matched_smiles_motifs)}"
            )

    pains_triggered = bool(pains_reasons)
    findings.append(
        ArtifactFinding(
            detector_name="chembl_pains_redox",
            flag_code="CHEMBL_PAINS_OR_REDOX_ARTIFACT",
            triggered=pains_triggered,
            severity="CRITICAL" if pains_triggered else "INFO",
            details="; ".join(pains_reasons) if pains_triggered else "No PAINS/redox/mirror-image artifact detected.",
            metrics={
                "mirror_enantiomer_equipotent": mirror_enantiomer_equipotent,
                "approved_cytotoxic_quinone_exempted": is_approved_quinone_cytotoxic,
                "matched_pains_motifs": matched_smiles_motifs,
            },
        )
    )

    return findings


def run_all_artifact_detectors(
    *,
    mipe_kwargs: Optional[Mapping[str, Any]] = None,
    ncats_baselines: Optional[Sequence[Optional[float]]] = None,
    almanac_ri_values: Optional[Sequence[float]] = None,
    efflux_kwargs: Optional[Mapping[str, Any]] = None,
    chembl_kwargs: Optional[Mapping[str, Any]] = None,
) -> ArtifactAuditReport:
    """Execute all configured public-screen artifact detectors and collect triggered flags."""
    findings: list[ArtifactFinding] = []
    if mipe_kwargs is not None:
        findings.append(detect_mipe_potency_drift(**dict(mipe_kwargs)))
    if ncats_baselines is not None:
        findings.append(detect_ncats_negative_baseline(ncats_baselines))
    if almanac_ri_values is not None:
        findings.append(detect_almanac_shared_control_offset(almanac_ri_values))
    if efflux_kwargs is not None:
        findings.append(detect_pgp_bcrp_efflux_cliff(**dict(efflux_kwargs)))
    if chembl_kwargs is not None:
        findings.extend(detect_chembl_unit_mismap_pains(**dict(chembl_kwargs)))

    triggered = [f.flag_code for f in findings if f.triggered]
    return ArtifactAuditReport(
        findings=findings,
        triggered_flags=triggered,
        passed=(len(triggered) == 0),
    )


# ---------------------------------------------------------------------------
# Zero-Inference 0/N AE Guard & Exact Clopper-Pearson 95% Upper Bound
# ---------------------------------------------------------------------------
def clopper_pearson_upper_bound(
    k: int,
    n: int,
    *,
    alpha: float = 0.05,
    one_sided: bool = False,
) -> float:
    """Compute exact Clopper–Pearson upper confidence bound for `k/n` binomial events.

    For `k=0` and two-sided 95% (`alpha=0.05`): `beta.ppf(0.975, 1, n) = 1 - 0.025**(1/n)`.
    For one-sided 95%: `beta.ppf(0.95, 1, n) = 1 - 0.05**(1/n)`.
    """
    if n <= 0:
        raise ValueError(f"Denominator n must be > 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"Event count k={k} must satisfy 0 <= k <= n={n}")
    if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha!r}")
    if k == n:
        return 1.0
    q = (1.0 - alpha) if one_sided else (1.0 - alpha / 2.0)
    return float(beta_dist.ppf(q, k + 1, n - k))


def audit_zero_ae_claim(
    *,
    event_name: str,
    claimed_zero: bool,
    source_text: str,
    claimed_denominator_n: Optional[int] = None,
    actual_cohort_n: Optional[int] = None,
    omitted_from_ae_table: bool = False,
    alpha: float = 0.05,
) -> ZeroAeAuditResult:
    """Enforce the Zero-Inference `0/N` adverse-event rule.

    Rules:
      1. Strictly BANS inferring `"0%"` or `"0/N"` from an omitted AE table row (e.g. a table
         that only prints events >= 10% incidence).
      2. Requires literal verified `0/N` (or `0 (0%)` with matching denominator `N == actual_cohort_n`)
         in `source_text` (catches `M02`: claiming `"0/30"` when `N=28` or unverified!).
      3. When literal `0/N` IS verified, computes the exact Clopper–Pearson 95% upper bound.
    """
    def _safe_denom(val: Optional[int]) -> Optional[int]:
        return val if (val is not None and val >= 1) else None

    if not claimed_zero:
        return ZeroAeAuditResult(
            event_name=event_name,
            claimed_zero=False,
            literal_zero_verified_in_source=False,
            denominator_n=_safe_denom(actual_cohort_n) or _safe_denom(claimed_denominator_n),
            clopper_pearson_95_upper_bound=None,
            compliant=True,
            reason="No 0% / 0/N claim asserted.",
        )

    if omitted_from_ae_table:
        return ZeroAeAuditResult(
            event_name=event_name,
            claimed_zero=True,
            literal_zero_verified_in_source=False,
            denominator_n=_safe_denom(actual_cohort_n) or _safe_denom(claimed_denominator_n),
            clopper_pearson_95_upper_bound=None,
            compliant=False,
            reason=(
                f"ZERO_INFERENCE_AE_VIOLATION: Cannot infer '0%' incidence for '{event_name}' "
                f"from an omitted adverse-event table row (reporting cutoff may exclude lower-incidence events)."
            ),
        )

    if (
        claimed_denominator_n is not None
        and actual_cohort_n is not None
        and claimed_denominator_n != actual_cohort_n
    ):
        return ZeroAeAuditResult(
            event_name=event_name,
            claimed_zero=True,
            literal_zero_verified_in_source=False,
            denominator_n=_safe_denom(actual_cohort_n),
            clopper_pearson_95_upper_bound=None,
            compliant=False,
            reason=(
                f"ZERO_INFERENCE_AE_DENOMINATOR_MISMATCH: Claimed '0/{claimed_denominator_n}' for "
                f"'{event_name}' contradicts verified cohort denominator N={actual_cohort_n}."
            ),
        )

    target_n = actual_cohort_n if actual_cohort_n is not None else claimed_denominator_n
    if target_n is None or target_n <= 0:
        return ZeroAeAuditResult(
            event_name=event_name,
            claimed_zero=True,
            literal_zero_verified_in_source=False,
            denominator_n=None,
            clopper_pearson_95_upper_bound=None,
            compliant=False,
            reason=f"ZERO_INFERENCE_AE_VIOLATION: Claimed 0% for '{event_name}' without verified cohort denominator N.",
        )

    # Verify literal 0/N (or explicit "0 of N" / "0 (0%)" paired with event_name in the SAME row/sentence
    # without an intervening non-zero incidence or comma-separated other-event count)
    exact_n_patterns = (
        re.compile(rf"(?<![\d.])0\s*/\s*{target_n}\b"),
        re.compile(rf"(?<![\d.])0\s+of\s+{target_n}\b", re.IGNORECASE),
    )
    pct_zero_pattern = re.compile(r"(?<![\d.])0\s*\(\s*0(?:\.0+)?%\s*\)", re.IGNORECASE)
    nonzero_incidence_re = re.compile(
        r"(?:\b[1-9]\d*\s*/\s*\d+\b|\b[1-9]\d*\s+of\s+\d+\b|\b[1-9]\d*(?:\.\d+)?\s*%|\b0\.[1-9]\d*\s*%)",
        re.IGNORECASE,
    )
    grade_range_re = re.compile(r"\bgrade\s*[1-5]\s*/\s*[1-5]\b", re.IGNORECASE)
    forward_contrast_re = re.compile(
        r"\b(?:while|whereas|but|however|although|except)\b",
        re.IGNORECASE,
    )
    clause_and_re = re.compile(r"\band\b", re.IGNORECASE)
    same_event_grade_and_re = re.compile(r"\bgrade\s*\d+\s+and\s+\d+\b", re.IGNORECASE)
    event_modifier_prefix_re = re.compile(
        r"\b(peripheral|cerebral|pulmonary|macular|vasogenic|pedal|periorbital|localized|facial)\s+$",
        re.IGNORECASE,
    )
    same_event_comma_modifier_re = re.compile(
        r"^(?:grade\s*[\d>=<\-+]+(?:\s*[-/]\s*\d+)?|all\s+grades?|any\s+grade|"
        r"serious|severe|treatment[- ]related|drug[- ]related|incidence|rate|"
        r"events?|cases?|patients?|subjects?|n\s*=|occurred\s+in|reported\s+in|"
        r"observed\s+in|seen\s+in|in|of|[:()\-]|\s)*$",
        re.IGNORECASE,
    )
    other_denom_re = re.compile(r"(?<![\d.])0\s*/\s*(\d+)\b")
    cohort_n_re = re.compile(r"\b[Nn]\s*=\s*(\d+)\b")
    event_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(event_name)}(?![A-Za-z0-9])", re.IGNORECASE)

    # Split source into sentences/lines/semicolon clauses so another AE row's 0/N cannot validate event_name
    segments = [
        seg.strip()
        for line in (source_text or "").splitlines()
        for seg in re.split(r"(?<=[.!?])\s+|;\s*", line)
        if seg.strip()
    ]
    all_mentioned_ns = {int(m.group(1)) for m in cohort_n_re.finditer(source_text or "")}
    has_event_mention = bool(event_re.search(source_text or ""))
    paired_literal_zero = False

    for seg in segments:
        ev_matches = list(event_re.finditer(seg))
        if not ev_matches:
            continue
        # Check whether any 0/N or 0 (0%) match in the same segment is paired cleanly with event_name
        zero_matches: list[re.Match[str]] = []
        for pat in exact_n_patterns:
            zero_matches.extend(pat.finditer(seg))
        for pm in pct_zero_pattern.finditer(seg):
            # Reject 0 (0%) if the segment/text contradicts target_n via a different 0/M or N=M
            other_ms = [int(om.group(1)) for om in other_denom_re.finditer(seg)]
            if other_ms and target_n not in other_ms:
                continue
            if all_mentioned_ns and target_n not in all_mentioned_ns:
                continue
            if actual_cohort_n is None and not re.search(rf"\b{target_n}\b", source_text or ""):
                continue
            zero_matches.append(pm)

        for ev_m in ev_matches:
            # Do not let a qualified subtype (e.g. "Peripheral edema 0/30") verify unqualified "edema"
            if " " not in event_name.strip():
                mod_m = event_modifier_prefix_re.search(seg[: ev_m.start()])
                if mod_m and mod_m.group(1).lower() not in event_name.lower():
                    continue
            # If this event mention is immediately followed in its own clause by a non-zero count
            # (e.g., "Seizure 0/30, Hepatotoxicity 8/30"), it cannot pair with an earlier 0/N.
            tail_clause = re.split(r"[,;.]", seg[ev_m.end() :])[0]
            if nonzero_incidence_re.search(grade_range_re.sub(" ", tail_clause)):
                continue
            for zm in zero_matches:
                if ev_m.end() <= zm.start():
                    between = seg[ev_m.end() : zm.start()]
                    if forward_contrast_re.search(between):
                        continue
                    between_no_grade_and = same_event_grade_and_re.sub(" ", between)
                    if clause_and_re.search(between_no_grade_and):
                        continue
                    if "," in between:
                        # Allow compact same-event comma modifiers (e.g. "Hepatotoxicity, 0/30" or
                        # "Hepatotoxicity (Grade >=3), 0/30"), but block new clauses / other AEs.
                        comma_parts = between.split(",")[1:]
                        if any(
                            p.strip() and not same_event_comma_modifier_re.fullmatch(p.strip())
                            for p in comma_parts
                        ):
                            continue
                elif zm.end() <= ev_m.start():
                    between = seg[zm.end() : ev_m.start()]
                    # Preceding 0/N cannot cross a comma/colon, contrast, or clause "and" boundary
                    if "," in between or ":" in between:
                        continue
                    if forward_contrast_re.search(between):
                        continue
                    between_no_grade_and = same_event_grade_and_re.sub(" ", between)
                    if clause_and_re.search(between_no_grade_and):
                        continue
                else:
                    continue
                if nonzero_incidence_re.search(grade_range_re.sub(" ", between)):
                    continue
                paired_literal_zero = True
                break
            if paired_literal_zero:
                break
        if paired_literal_zero:
            break

    if not paired_literal_zero:
        return ZeroAeAuditResult(
            event_name=event_name,
            claimed_zero=True,
            literal_zero_verified_in_source=False,
            denominator_n=target_n,
            clopper_pearson_95_upper_bound=None,
            compliant=False,
            reason=(
                f"ZERO_INFERENCE_AE_UNVERIFIED: Literal '0/{target_n}' paired with '{event_name}' not found "
                f"in source text (event_mention={has_event_mention}, paired_literal_zero={paired_literal_zero})."
            ),
        )

    cp_two_sided_upper = clopper_pearson_upper_bound(0, target_n, alpha=alpha, one_sided=False)
    cp_one_sided_upper = clopper_pearson_upper_bound(0, target_n, alpha=alpha, one_sided=True)
    return ZeroAeAuditResult(
        event_name=event_name,
        claimed_zero=True,
        literal_zero_verified_in_source=True,
        denominator_n=target_n,
        clopper_pearson_95_upper_bound=round(cp_two_sided_upper, 6),
        clopper_pearson_95_one_sided_upper_bound=round(cp_one_sided_upper, 6),
        compliant=True,
        reason=(
            f"Verified literal 0/{target_n} for '{event_name}'; exact Clopper-Pearson 95% one-sided upper bound = "
            f"{cp_one_sided_upper * 100:.1f}% (two-sided 95% CI upper limit [97.5% one-sided] = "
            f"{cp_two_sided_upper * 100:.1f}%)."
        ),
    )


# ---------------------------------------------------------------------------
# Schema-Matched Safety Audit (`lab_g34` vs `teae_any` non-mixing)
# ---------------------------------------------------------------------------
def audit_safety_schema_compatibility(
    *,
    left_schema: SafetySchemaType,
    right_schema: SafetySchemaType,
    is_cross_trial: bool = True,
    caption_or_footnote: str = "",
) -> SafetySchemaAuditResult:
    """Enforce schema-matched safety comparisons (never mix `lab_g34` with `teae_any`).

    When comparing two separate trials on matching schemas, mandates an explicit
    `"Unadjusted cross-trial"` caption/disclaimer.
    """
    has_caption = "unadjusted cross-trial" in (caption_or_footnote or "").lower()

    if left_schema != right_schema:
        return SafetySchemaAuditResult(
            left_schema=left_schema,
            right_schema=right_schema,
            is_cross_trial=is_cross_trial,
            has_unadjusted_caption=has_caption,
            compliant=False,
            violation=(
                f"SAFETY_SCHEMA_MISMATCH: Forbidden cross-schema comparison mixing '{left_schema}' "
                f"with '{right_schema}' (e.g., laboratory Grade 3/4 shifts cannot be compared to any-grade TEAEs)."
            ),
        )

    if is_cross_trial and not has_caption:
        return SafetySchemaAuditResult(
            left_schema=left_schema,
            right_schema=right_schema,
            is_cross_trial=True,
            has_unadjusted_caption=False,
            compliant=False,
            violation=(
                f"CROSS_TRIAL_CAPTION_MISSING: Cross-trial '{left_schema}' comparison requires an explicit "
                f"'Unadjusted cross-trial' caption/disclaimer."
            ),
        )

    return SafetySchemaAuditResult(
        left_schema=left_schema,
        right_schema=right_schema,
        is_cross_trial=is_cross_trial,
        has_unadjusted_caption=has_caption,
        compliant=True,
        violation=None,
    )
