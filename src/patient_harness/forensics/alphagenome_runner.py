"""Phase 2 Full Automated AlphaGenome 2 Non-Coding & Splice VUS Funnel (100% case-agnostic).

Implements a 3-stage deterministic + optional-live screening pipeline:
  - Stage 1 (Validation & Suite 1C Guard):
      * 1-based GRCh38 SNV validation (`ref != alt`, rejects GRCh37/hg19 & indels)
      * All-ancestry rarity enforcement (`max_subpop_af < 1e-4`)
      * Unconditional ban on `imputed_exploratory` tracks
      * Strict strand matching (`track_strand == gene_strand`) on stranded tracks
        (`RNA_SEQ`, `CAGE`, `SPLICE_JUNCTIONS`, etc.)
      * Suite 1C conservation-confounding guard rejecting black-box aggregate-only
        scores on translational uORF / IRE negative controls when deconvolved
        mechanistic tracks (`RNA_SEQ`, `CAGE`, `SPLICE_JUNCTIONS`, `CHIP_TF`) show
        zero mechanistic effect
  - Stage 2 (Modality-Deconvolved Scoring & Blind-Spot Union Triage):
      * Evaluates deep-intronic, proximal promoter (joint `CAGE + CHIP_TF + DNASE + RNA_SEQ`,
        explicitly tracking `CAGE/RNA_SEQ` uncoupling), canonical PAS, and duplicated-paralog VUS
      * Strictly isolates `ag2_tissue_scores` (disease-relevant tissue) from `ag2_lcl_scores`
        (`EFO:0002784` / `EFO:0000572`)
  - Stage 3 (Assay Feasibility Routing, Pseudoexon/NMD/ASO Spec & Non-Commercial Terms):
      * Routes to `BLOOD_LCL_RT_PCR` when gene LCL TPM >= 5.0 (or `ag2_lcl_scores` expressed)
        vs. `MINIGENE_OR_DISEASE_TISSUE` when LCL-silent
      * Verifies canonical `AG..GT` cryptic splice boundaries, `|DeltaJ| >= 0.30`, and
        frameshift PTC `> 55 nt` upstream of the final exon-exon junction (NMD)
      * Generates 20-nt steric-blocking ASO reverse-complement candidates strictly filtering
        out `GGGG` poly-G tracts and out-of-range GC (`40-65%`)
      * Generates clickable AlphaGenome Atlas variant URL
        (`https://alphagenome.google/atlas/variant/chr...-ref-alt`) and ALWAYS attaches
        `alphagenome_terms_compliant=True` + `https://alphagenome.google/terms` non-commercial
        research disclaimer
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from patient_harness.bio_apis.openalex_and_alphagenome import (
    ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
    ALPHAGENOME_TERMS_URL,
    AlphaGenomeClient,
    AlphaGenomeVariantResult,
)

ALPHAGENOME_ATLAS_VARIANT_URL_PREFIX = "https://alphagenome.google/atlas/variant"
DEFAULT_CALIBRATION_PATH: Path = (
    Path(__file__).resolve().parents[3] / "config" / "calibration_thresholds.json"
)

DEFAULT_CALIBRATION_THRESHOLDS: dict[str, Any] = {
    "schema_version": "2.0.0",
    "fi_merged_splicing_1pct_fpr": 0.45,
    "fi_rna_seq_1pct_fpr": 0.35,
    "fi_cage_1pct_fpr": 0.35,
    "fi_chip_tf_1pct_fpr": 0.30,
    "fi_dnase_1pct_fpr": 0.30,
    "fi_polyadenylation_1pct_fpr": 0.35,
    "min_delta_junction": 0.30,
    "nmd_last_exon_boundary_nt": 55,
    "gnomad_rare_max_pop_af": 0.0001,
    "gnomad_rare_recessive_max_pop_af": 0.005,
    "lcl_expressed_min_tpm": 5.0,
    "lcl_expressed_min_abs_score": 0.20,
    "cage_rnaseq_uncoupling_min_cage": 0.35,
    "cage_rnaseq_uncoupling_max_rnaseq": 0.15,
    "suite1c_conservation_confounding_guard": {
        "enabled": True,
        "min_aggregate_score_for_flag": 0.50,
        "max_deconvolved_mechanistic_score": 0.05,
        "mechanistic_modalities": [
            "RNA_SEQ",
            "CAGE",
            "SPLICE_JUNCTIONS",
            "SPLICE_SITES",
            "SPLICE_SITE_USAGE",
            "MERGED_SPLICING",
            "CHIP_TF",
            "DNASE",
            "POLYADENYLATION",
        ],
        "conservation_only_features": [
            "CACTUS_241_WAY",
            "PHASTCONS_470_WAY",
            "PHYLOP_241_WAY",
            "PHYLOP_447_WAY",
            "PHYLOP_100_WAY",
            "PHYLOP",
        ],
        "negative_control_classes": [
            "uorf",
            "translational_uorf",
            "ire",
            "iron_responsive_element",
            "5utr_uorf",
            "5utr_ire",
            "5utr_translational",
        ],
    },
    "stranded_track_types": [
        "RNA_SEQ",
        "CAGE",
        "SPLICE_JUNCTIONS",
        "PROCAP",
        "SPLICE_SITES",
        "SPLICE_SITE_USAGE",
    ],
    "banned_imputation_modes": ["imputed_exploratory"],
    "lcl_ontology_ids": ["EFO:0002784", "EFO:0000572"],
    "additional_lcl_ontology_ids": ["EFO:0005292", "CLO:0009318"],
    "aso_oligo_length_nt": 20,
    "aso_gc_min": 0.40,
    "aso_gc_max": 0.65,
    "aso_ban_poly_g": "GGGG",
    "aso_max_candidates": 12,
}

_GRCH38_SNV_RE = re.compile(
    r"^(?:(?:grch38|hg38):)?(?:chr)?([1-9]|1[0-9]|2[0-2]|X|Y|M|MT)[:\-_](\d+)[:\-_]([ACGTacgt]+)(?:>|/|[:\-_])([ACGTacgt]+)$",
    re.IGNORECASE,
)
_NON_GRCH38_PREFIX_RE = re.compile(r"^(?:grch37|hg19)\b", re.IGNORECASE)
_DNA_COMPLEMENT = str.maketrans({"A": "T", "T": "A", "C": "G", "G": "C"})
_VALID_DNA_RE = re.compile(r"^[ACGT]+$")

_DEFAULT_LCL_TEXT_MARKERS: tuple[str, ...] = (
    "efo:0002784",
    "efo_0002784",
    "efo:0000572",
    "efo_0000572",
    "efo:0005292",
    "efo_0005292",
    "clo:0009318",
    "clo_0009318",
    "lymphoblastoid",
    "ebv-transformed",
    "gm12878",
)
_LCL_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])lcl(?:$|[^a-z0-9])")

_MODALITY_ALIASES: dict[str, str] = {
    "RNA_SEQ": "RNA_SEQ",
    "RNASEQ": "RNA_SEQ",
    "MAX_ABS_RNA_SEQ": "RNA_SEQ",
    "CAGE": "CAGE",
    "MAX_ABS_CAGE": "CAGE",
    "SPLICE_JUNCTIONS": "SPLICE_JUNCTIONS",
    "SPLICE_JUNCTION": "SPLICE_JUNCTIONS",
    "SPLICE_SITES": "SPLICE_SITES",
    "SPLICE_SITE_USAGE": "SPLICE_SITE_USAGE",
    "MERGED_SPLICING": "MERGED_SPLICING",
    "SPLICING": "MERGED_SPLICING",
    "CHIP_TF": "CHIP_TF",
    "MAX_ABS_CHIP_TF": "CHIP_TF",
    "DNASE": "DNASE",
    "DNASE_SEQ": "DNASE",
    "MAX_ABS_DNASE": "DNASE",
    "POLYADENYLATION": "POLYADENYLATION",
    "PAS": "POLYADENYLATION",
    "MAX_ABS_POLYADENYLATION": "POLYADENYLATION",
    "PROCAP": "PROCAP",
    "MAX_ABS_PROCAP": "PROCAP",
    "ATAC": "ATAC",
    "MAX_ABS_ATAC": "ATAC",
}


def load_calibration_thresholds(calibration_path: Optional[Path | str] = None) -> dict[str, Any]:
    """Load case-agnostic empirical AlphaGenome 2 calibration thresholds from JSON."""
    merged = json.loads(json.dumps(DEFAULT_CALIBRATION_THRESHOLDS))
    target = Path(calibration_path) if calibration_path is not None else DEFAULT_CALIBRATION_PATH
    if calibration_path is not None and not target.is_file():
        raise FileNotFoundError(f"Calibration thresholds JSON not found: {target}")
    if target.is_file():
        loaded = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Calibration thresholds file must contain a JSON object: {target}")
        for key, value in loaded.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key].update(value)
            else:
                merged[key] = value
    return merged


def validate_grch38_snv(
    variant_grch38: str,
    *,
    assembly: str = "GRCh38",
) -> tuple[str, int, str, str, str]:
    """Validate a strict 1-based GRCh38 SNV (`ref != alt`, single ACGT bases only)."""
    norm_asm = str(assembly).strip().lower()
    if norm_asm not in {"grch38", "hg38"}:
        raise ValueError(
            f"AlphaGenome 2 funnel requires GRCh38/hg38 coordinates; rejected assembly={assembly!r}"
        )
    cleaned = str(variant_grch38).strip()
    if not cleaned:
        raise ValueError("Empty variant coordinate string")
    if _NON_GRCH38_PREFIX_RE.match(cleaned):
        raise ValueError(
            f"AlphaGenome 2 funnel requires GRCh38/hg38 coordinates; rejected {variant_grch38!r}"
        )
    match = _GRCH38_SNV_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            f"Invalid GRCh38 SNV coordinate {variant_grch38!r}; expected 'chr<N>:<pos>:<REF>><ALT>'"
        )
    chrom_raw, pos_str, ref_raw, alt_raw = match.groups()
    chrom = f"chr{'M' if chrom_raw.upper() == 'MT' else chrom_raw.upper()}"
    pos = int(pos_str)
    if pos < 1:
        raise ValueError(f"GRCh38 position must be 1-based (>= 1), got {pos}")
    ref = ref_raw.upper()
    alt = alt_raw.upper()
    if len(ref) != 1 or len(alt) != 1:
        raise ValueError(
            f"Stage 1 strict SNV validation requires 1-nt ref and alt bases; got {ref}>{alt}"
        )
    if ref not in {"A", "C", "G", "T"} or alt not in {"A", "C", "G", "T"}:
        raise ValueError(f"SNV alleles must be unambiguous A/C/G/T; got {ref}>{alt}")
    if ref == alt:
        raise ValueError(f"SNV ref and alt alleles must differ ({ref} == {alt})")
    canonical = f"{chrom}:{pos}:{ref}>{alt}"
    return chrom, pos, ref, alt, canonical


def validate_grch38_variant_or_small_indel(
    variant_grch38: str,
    *,
    assembly: str = "GRCh38",
    allow_small_indels: bool = True,
    max_indel_nt: int = 50,
) -> tuple[str, int, str, str, str]:
    """Validate a 1-based GRCh38 SNV or small indel (`<= max_indel_nt` A/C/G/T bases, `ref != alt`)."""
    if not allow_small_indels:
        return validate_grch38_snv(variant_grch38, assembly=assembly)
    norm_asm = str(assembly).strip().lower()
    if norm_asm not in {"grch38", "hg38"}:
        raise ValueError(
            f"AlphaGenome 2 funnel requires GRCh38/hg38 coordinates; rejected assembly={assembly!r}"
        )
    cleaned = str(variant_grch38).strip()
    if not cleaned:
        raise ValueError("Empty variant coordinate string")
    if _NON_GRCH38_PREFIX_RE.match(cleaned):
        raise ValueError(
            f"AlphaGenome 2 funnel requires GRCh38/hg38 coordinates; rejected {variant_grch38!r}"
        )
    match = _GRCH38_SNV_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            f"Invalid GRCh38 variant coordinate {variant_grch38!r}; expected 'chr<N>:<pos>:<REF>><ALT>'"
        )
    chrom_raw, pos_str, ref_raw, alt_raw = match.groups()
    chrom = f"chr{'M' if chrom_raw.upper() == 'MT' else chrom_raw.upper()}"
    pos = int(pos_str)
    if pos < 1:
        raise ValueError(f"GRCh38 position must be 1-based (>= 1), got {pos}")
    ref = ref_raw.upper()
    alt = alt_raw.upper()
    if len(ref) > max_indel_nt or len(alt) > max_indel_nt:
        raise ValueError(
            f"Variant allele length exceeds {max_indel_nt}-nt small-indel limit: len(ref)={len(ref)}, len(alt)={len(alt)}"
        )
    if not _VALID_DNA_RE.fullmatch(ref) or not _VALID_DNA_RE.fullmatch(alt):
        raise ValueError(f"Variant alleles must contain unambiguous A/C/G/T bases; got {ref}>{alt}")
    if ref == alt:
        raise ValueError(f"Variant ref and alt alleles must differ ({ref} == {alt})")
    canonical = f"{chrom}:{pos}:{ref}>{alt}"
    return chrom, pos, ref, alt, canonical


def build_alphagenome_atlas_variant_url(
    variant_grch38: str,
    *,
    assembly: str = "GRCh38",
    allow_small_indels: bool = False,
) -> str:
    """Build clickable AlphaGenome Atlas variant URL (`https://alphagenome.google/atlas/variant/chr...-ref-alt`)."""
    chrom, pos, ref, alt, _ = validate_grch38_variant_or_small_indel(
        variant_grch38,
        assembly=assembly,
        allow_small_indels=allow_small_indels,
    )
    return f"{ALPHAGENOME_ATLAS_VARIANT_URL_PREFIX}/{chrom}-{pos}-{ref}-{alt}"


def reverse_complement_dna(seq: str) -> str:
    """Compute exact 5'->3' DNA reverse complement of a sense DNA/RNA sequence."""
    cleaned = seq.strip().upper().replace("U", "T")
    if not cleaned or not _VALID_DNA_RE.fullmatch(cleaned):
        raise ValueError(f"Sequence must contain only A/C/G/T/U bases; got {seq!r}")
    return cleaned.translate(_DNA_COMPLEMENT)[::-1]


def _normalize_modality(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(raw).strip().upper()).strip("_")
    return _MODALITY_ALIASES.get(cleaned, cleaned or "UNKNOWN")


def _extract_modality_from_label(label: str) -> str:
    if ":" in label:
        tail = label.rsplit(":", 1)[-1]
        norm = _normalize_modality(tail)
        if norm != "UNKNOWN":
            return norm
    return _normalize_modality(label)


def _is_lcl_identifier(text: str, lcl_ontology_ids: Sequence[str]) -> bool:
    low = text.strip().lower()
    if not low:
        return False
    for oid in lcl_ontology_ids:
        oid_low = oid.strip().lower()
        if oid_low and (oid_low in low or oid_low.replace(":", "_") in low):
            return True
    return any(marker in low for marker in _DEFAULT_LCL_TEXT_MARKERS) or bool(
        _LCL_TOKEN_RE.search(low)
    )


def _contains_banned_imputation(text: str, banned_modes: Sequence[str]) -> bool:
    low = str(text).strip().lower()
    return any(b.strip().lower() in low for b in banned_modes if b.strip())


def _safe_finite_float(val: Any) -> Optional[float]:
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


class AlphaGenomeTrackRecord(BaseModel):
    """Single deconvolved AlphaGenome 2 modality track score with strand and imputation metadata."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    track_type: str = Field(min_length=1)
    ontology_id: str = ""
    biosample_name: str = ""
    score: float
    track_strand: Optional[Literal["+", "-", "."]] = None
    imputation_mode: str = "observed"
    track_name: Optional[str] = None
    delta_junction: Optional[float] = None


def _max_homopolymer_run(seq: str) -> int:
    best = 1
    cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def _has_palindromic_self_dimer(seq: str, *, min_stem_nt: int = 6) -> bool:
    n = len(seq)
    for k in range(min_stem_nt, min(n, 10) + 1):
        for i in range(0, n - k + 1):
            sub = seq[i : i + k]
            if reverse_complement_dna(sub) in seq:
                return True
    return False


class AsoCandidateSpec(BaseModel):
    """20-nt steric-blocking ASO candidate verified against poly-G, GC-content, chemistry, and CpG constraints."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    oligo_id: str
    sequence_5to3: str
    target_sense_5to3: str
    offset_from_splice_site_nt: int
    length_nt: int = Field(ge=1)
    gc_fraction: float = Field(ge=0.0, le=1.0)
    contains_poly_g: bool = False
    target_feature: str = "pseudoexon_splice_window"
    chemistry_backbone: str = "uniform_2MOE_PS_or_PMO_steric_blocker_non_RNaseH"
    cpg_count: int = Field(default=0, ge=0)
    requires_5mc_cpg_modification: bool = False
    max_homopolymer_run: int = Field(default=1, ge=1)
    palindromic_self_dimer_risk: bool = False
    masks_putative_branchpoint: bool = False

    @model_validator(mode="after")
    def enforce_aso_invariants(self) -> "AsoCandidateSpec":
        if len(self.sequence_5to3) != self.length_nt:
            raise ValueError(
                f"ASO sequence length ({len(self.sequence_5to3)}) != length_nt ({self.length_nt})"
            )
        if reverse_complement_dna(self.target_sense_5to3) != self.sequence_5to3:
            raise ValueError("ASO sequence_5to3 must equal exact reverse complement of target_sense_5to3")
        if "gapmer" in self.chemistry_backbone.lower():
            raise ValueError("Steric-blocking splice-switching ASO cannot specify an RNase-H1 gapmer backbone")
        return self


class PseudoexonNmdSpec(BaseModel):
    """Stage 3 cryptic pseudoexon `AG..GT`, `|DeltaJ|`, NMD >55 nt, and steric-blocking ASO audit."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    canonical_ag_gt_verified: bool = False
    cryptic_acceptor_dinucleotide: Optional[str] = None
    cryptic_donor_dinucleotide: Optional[str] = None
    max_abs_delta_junction: float = Field(default=0.0, ge=0.0)
    delta_junction_passed: bool = False
    pseudoexon_length_nt: Optional[int] = Field(default=None, ge=0)
    frameshift_induced: Optional[bool] = None
    ptc_distance_upstream_last_junction_nt: Optional[int] = Field(default=None, ge=0)
    nmd_predicted: bool = False
    aso_clinical_feasibility: Literal[
        "ELIGIBLE_GERMLINE_SPLICE_RESCUE",
        "INFEASIBLE_SOMATIC_SOLID_TUMOR_DELIVERY",
        "INFEASIBLE_TUMOR_LOH_NO_RESCUE_SUBSTRATE",
        "NOT_APPLICABLE",
    ] = "ELIGIBLE_GERMLINE_SPLICE_RESCUE"
    aso_feasibility_rationale: str = ""
    aso_candidates: list[AsoCandidateSpec] = Field(default_factory=list)
    aso_rejected_poly_g_count: int = Field(default=0, ge=0)
    aso_rejected_gc_count: int = Field(default=0, ge=0)
    notes: list[str] = Field(default_factory=list)


class AlphaGenomeVusCandidate(BaseModel):
    """Input non-coding or splice VUS candidate for the 3-stage AlphaGenome 2 funnel."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    candidate_id: Optional[str] = None
    gene: str = Field(min_length=1)
    variant_grch38: str = Field(min_length=1)
    assembly: str = "GRCh38"
    gene_strand: Literal["+", "-"] = "+"
    origin: Literal["germline", "somatic", "unknown"] = "germline"
    inheritance_pattern: Literal[
        "autosomal_dominant",
        "autosomal_recessive",
        "x_linked",
        "somatic",
        "unknown",
    ] = "unknown"
    allow_small_indels: bool = True
    require_population_af: Optional[bool] = None
    tumor_loh_present: bool = False
    sequence_strand: Literal["transcript_sense", "genomic_plus"] = "transcript_sense"
    locus_category: Literal[
        "deep_intronic",
        "proximal_promoter",
        "canonical_pas",
        "duplicated_paralog",
        "splice_region",
        "utr_translational",
        "other",
    ] = "deep_intronic"
    hgvs_c: Optional[str] = None
    mane_transcript: Optional[str] = None
    disease_tissue_ontology: str = "UBERON:0000955"
    gnomad_dataset: Optional[str] = None
    max_subpop_af: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gnomad_max_pop_af: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gnomad_global_af: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    paralog_homology_flag: bool = False
    paralog_mappability_verified: bool = True
    regulatory_element_class: Optional[str] = None
    aggregate_score: Optional[float] = None
    conservation_feature_importances: dict[str, float] = Field(default_factory=dict)
    tracks: list[AlphaGenomeTrackRecord] = Field(default_factory=list)
    ag2_tissue_scores: dict[str, float] = Field(default_factory=dict)
    ag2_lcl_scores: dict[str, float] = Field(default_factory=dict)
    lcl_tpm: Optional[float] = Field(default=None, ge=0.0)
    splice_context_sequence: Optional[str] = None
    pseudoexon_sequence: Optional[str] = None
    cryptic_acceptor_seq: Optional[str] = None
    cryptic_donor_seq: Optional[str] = None
    pseudoexon_start_idx: Optional[int] = Field(default=None, ge=0)
    pseudoexon_end_idx: Optional[int] = Field(default=None, ge=0)
    delta_junction: Optional[float] = None
    pseudoexon_length_nt: Optional[int] = Field(default=None, ge=0)
    ptc_distance_upstream_last_junction_nt: Optional[int] = Field(default=None, ge=0)
    has_in_frame_stop: Optional[bool] = None
    non_commercial_ack: bool = True

    @model_validator(mode="after")
    def sync_af_aliases(self) -> "AlphaGenomeVusCandidate":
        if self.max_subpop_af is None and self.gnomad_max_pop_af is not None:
            self.max_subpop_af = self.gnomad_max_pop_af
        elif self.gnomad_max_pop_af is None and self.max_subpop_af is not None:
            self.gnomad_max_pop_af = self.max_subpop_af
        elif self.max_subpop_af is not None and self.gnomad_max_pop_af is not None:
            worst = max(self.max_subpop_af, self.gnomad_max_pop_af)
            self.max_subpop_af = worst
            self.gnomad_max_pop_af = worst
        return self


class AlphaGenomeVusScreenResult(BaseModel):
    """Per-variant structured result emitted by `run_alphagenome_vus_funnel`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    candidate_id: str
    gene: str
    variant_grch38: str
    gene_strand: Literal["+", "-"]
    origin: Literal["germline", "somatic", "unknown"] = "germline"
    locus_category: str
    atlas_url: str = ""
    status: Literal["PRIORITIZED", "MONITOR_OR_LOW_EFFECT", "REJECTED"]
    stage1_passed: bool
    af_verified: bool = True
    modality_classification: Optional[
        Literal[
            "MECHANISTIC_TRANSCRIPTIONAL_OR_SPLICE",
            "UNASSESSABLE_TRANSLATIONAL_MODALITY",
            "CONSERVATION_CONFOUNDED_NON_MECHANISTIC",
        ]
    ] = None
    exclude_from_benign_ruled_out: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    suite1c_conservation_confounded: bool = False
    suite1c_notes: list[str] = Field(default_factory=list)
    strand_mismatch_detected: bool = False
    imputed_exploratory_detected: bool = False
    ag2_tissue_scores: dict[str, float] = Field(default_factory=dict)
    ag2_lcl_scores: dict[str, float] = Field(default_factory=dict)
    modality_summary: dict[str, float] = Field(default_factory=dict)
    blind_spot_categories: list[str] = Field(default_factory=list)
    cage_rnaseq_uncoupled: bool = False
    calibrated_hits: list[str] = Field(default_factory=list)
    lcl_tpm: Optional[float] = Field(default=None, ge=0.0)
    assay_route: Optional[
        Literal[
            "BLOOD_LCL_RT_PCR",
            "MINIGENE_OR_DISEASE_TISSUE",
            "TUMOR_RNA_SEQ_OR_MINIGENE",
        ]
    ] = None
    assay_route_rationale: str = ""
    pseudoexon_nmd_spec: Optional[PseudoexonNmdSpec] = None
    alphagenome_terms_compliant: bool = True
    terms_url: str = ALPHAGENOME_TERMS_URL
    non_commercial_disclaimer: str = ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER

    @model_validator(mode="after")
    def enforce_screen_result_invariants(self) -> "AlphaGenomeVusScreenResult":
        for key in self.ag2_tissue_scores:
            if _contains_banned_imputation(key, ("imputed_exploratory",)):
                raise ValueError(
                    f"ag2_tissue_scores cannot contain imputed_exploratory track: {key!r}"
                )
            if _is_lcl_identifier(key, ("EFO:0002784", "EFO:0000572", "EFO:0005292", "CLO:0009318")):
                raise ValueError(
                    f"LCL track {key!r} must live strictly in ag2_lcl_scores, never ag2_tissue_scores"
                )
        for key in self.ag2_lcl_scores:
            if _contains_banned_imputation(key, ("imputed_exploratory",)):
                raise ValueError(
                    f"ag2_lcl_scores cannot contain imputed_exploratory track: {key!r}"
                )
        if not self.alphagenome_terms_compliant:
            raise ValueError("AlphaGenomeVusScreenResult requires alphagenome_terms_compliant=True")
        if ALPHAGENOME_TERMS_URL not in self.terms_url or ALPHAGENOME_TERMS_URL not in self.non_commercial_disclaimer:
            raise ValueError(
                f"AlphaGenomeVusScreenResult must include mandatory terms URL: {ALPHAGENOME_TERMS_URL}"
            )
        return self


class AlphaGenomeFunnelReport(BaseModel):
    """Aggregated 3-stage AlphaGenome 2 non-coding & splice VUS funnel report."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: str = "2.0.0"
    calibration_thresholds: dict[str, Any]
    total_candidates: int = Field(ge=0)
    stage1_passed_count: int = Field(ge=0)
    stage1_rejected_count: int = Field(ge=0)
    prioritized_count: int = Field(ge=0)
    suite1c_flagged_count: int = Field(ge=0)
    results: list[AlphaGenomeVusScreenResult] = Field(default_factory=list)
    prioritized_candidates: list[AlphaGenomeVusScreenResult] = Field(default_factory=list)
    rejected_candidates: list[AlphaGenomeVusScreenResult] = Field(default_factory=list)
    assay_routing_counts: dict[str, int] = Field(default_factory=dict)
    alphagenome_terms_compliant: bool = True
    terms_url: str = ALPHAGENOME_TERMS_URL
    non_commercial_disclaimer: str = ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER
    provenance_attribution: dict[str, str] = Field(
        default_factory=lambda: {
            "database_name": "Google DeepMind AlphaGenome 2",
            "version_or_snapshot_date": "AlphaGenome-v2",
            "license_or_terms_url": ALPHAGENOME_TERMS_URL,
            "disclaimer_text": ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
        }
    )

    @model_validator(mode="after")
    def enforce_terms_invariants(self) -> "AlphaGenomeFunnelReport":
        if not self.alphagenome_terms_compliant:
            raise ValueError("AlphaGenomeFunnelReport requires alphagenome_terms_compliant=True")
        if ALPHAGENOME_TERMS_URL not in self.terms_url or ALPHAGENOME_TERMS_URL not in self.non_commercial_disclaimer:
            raise ValueError(
                f"AlphaGenomeFunnelReport requires non-commercial terms URL {ALPHAGENOME_TERMS_URL}"
            )
        prov_url = str(self.provenance_attribution.get("license_or_terms_url") or "")
        if ALPHAGENOME_TERMS_URL not in prov_url:
            raise ValueError(
                f"AlphaGenomeFunnelReport provenance_attribution must reference {ALPHAGENOME_TERMS_URL}"
            )
        return self


def design_steric_blocking_asos(
    target_sense_seq: str,
    *,
    oligo_length_nt: int = 20,
    gc_min: float = 0.40,
    gc_max: float = 0.65,
    ban_poly_g: str = "GGGG",
    max_candidates: int = 12,
    anchor_offset: int = 0,
    target_feature: str = "pseudoexon_splice_window",
    gene_strand: Literal["+", "-"] = "+",
    sequence_strand: Literal["transcript_sense", "genomic_plus"] = "transcript_sense",
) -> tuple[list[AsoCandidateSpec], int, int]:
    """Tile steric-blocking 20-nt ASO reverse-complement candidates filtering out poly-G and extreme GC.

    When `sequence_strand == "genomic_plus"` and `gene_strand == "-"`, automatically reverse-complements
    the genomic `+` sequence into 5'->3' pre-mRNA sense orientation before tiling steric blockers.
    """
    cleaned = re.sub(r"[|\s\-]", "", target_sense_seq).upper().replace("U", "T")
    if len(cleaned) < oligo_length_nt or not _VALID_DNA_RE.fullmatch(cleaned):
        return [], 0, 0
    if sequence_strand == "genomic_plus" and gene_strand == "-":
        orig_len = len(cleaned)
        cleaned = reverse_complement_dna(cleaned)
        if anchor_offset > 0:
            anchor_offset = max(0, orig_len - anchor_offset)

    ban_upper = ban_poly_g.strip().upper()
    accepted: list[AsoCandidateSpec] = []
    rejected_poly_g = 0
    rejected_gc = 0
    seen_seqs: set[str] = set()

    for start in range(0, len(cleaned) - oligo_length_nt + 1):
        sense_window = cleaned[start : start + oligo_length_nt]
        aso_seq = reverse_complement_dna(sense_window)
        if aso_seq in seen_seqs:
            continue
        seen_seqs.add(aso_seq)

        if ban_upper and ban_upper in aso_seq:
            rejected_poly_g += 1
            continue

        gc_frac = (aso_seq.count("G") + aso_seq.count("C")) / float(oligo_length_nt)
        if gc_frac < (gc_min - 1e-9) or gc_frac > (gc_max + 1e-9):
            rejected_gc += 1
            continue

        cpg_n = aso_seq.count("CG")
        homo_max = _max_homopolymer_run(aso_seq)
        self_dimer = _has_palindromic_self_dimer(aso_seq)
        # Putative branchpoint window lies 18..35 nt upstream of cryptic AG acceptor (at `anchor_offset`)
        bp_lo = anchor_offset - 35
        bp_hi = anchor_offset - 18
        overlaps_bp = (
            anchor_offset >= 18
            and start <= bp_hi
            and (start + oligo_length_nt - 1) >= max(0, bp_lo)
            and "A" in cleaned[max(0, start, bp_lo) : min(len(cleaned), start + oligo_length_nt, bp_hi + 1)]
        )

        accepted.append(
            AsoCandidateSpec(
                oligo_id=f"ASO_{start - anchor_offset:+d}_{oligo_length_nt}nt",
                sequence_5to3=aso_seq,
                target_sense_5to3=sense_window,
                offset_from_splice_site_nt=start - anchor_offset,
                length_nt=oligo_length_nt,
                gc_fraction=round(gc_frac, 4),
                contains_poly_g=False,
                target_feature=target_feature,
                chemistry_backbone="uniform_2MOE_PS_or_PMO_steric_blocker_non_RNaseH",
                cpg_count=cpg_n,
                requires_5mc_cpg_modification=cpg_n > 0,
                max_homopolymer_run=homo_max,
                palindromic_self_dimer_risk=self_dimer,
                masks_putative_branchpoint=overlaps_bp,
            )
        )

    # Rank deterministically by avoiding self-dimers/long homopolymers, proximity to 50% GC, and splice-junction anchor
    accepted.sort(
        key=lambda spec: (
            1 if spec.palindromic_self_dimer_risk else 0,
            1 if spec.max_homopolymer_run >= 5 else 0,
            round(abs(spec.gc_fraction - 0.50), 4),
            abs(spec.offset_from_splice_site_nt),
            spec.sequence_5to3,
        )
    )
    return accepted[: max(1, int(max_candidates))], rejected_poly_g, rejected_gc


def _extract_ag_gt_and_target_seq(
    candidate: AlphaGenomeVusCandidate,
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[int], int]:
    """Parse canonical `AG` acceptor, `GT` donor, pseudoexon body length, and tiling sense sequence."""
    acceptor_di: Optional[str] = None
    donor_di: Optional[str] = None
    inferred_pe_len: Optional[int] = candidate.pseudoexon_length_nt
    anchor_offset = 0
    tiling_seq: Optional[str] = None

    raw_ctx = (candidate.splice_context_sequence or "").strip().upper().replace("U", "T")
    raw_pe = (candidate.pseudoexon_sequence or "").strip().upper().replace("U", "T")
    raw_acc = (candidate.cryptic_acceptor_seq or "").strip().upper().replace("U", "T")
    raw_don = (candidate.cryptic_donor_seq or "").strip().upper().replace("U", "T")
    if candidate.sequence_strand == "genomic_plus" and candidate.gene_strand == "-":
        if raw_ctx:
            if "|" in raw_ctx:
                ctx_parts = [p.strip() for p in raw_ctx.split("|")]
                raw_ctx = "|".join(reverse_complement_dna(p) if p else "" for p in reversed(ctx_parts))
            else:
                raw_ctx = reverse_complement_dna(raw_ctx)
        if raw_pe:
            raw_pe = reverse_complement_dna(raw_pe)
        if raw_acc or raw_don:
            orig_acc, orig_don = raw_acc, raw_don
            raw_acc = reverse_complement_dna(orig_don.replace("|", "")) if orig_don else ""
            raw_don = reverse_complement_dna(orig_acc.replace("|", "")) if orig_acc else ""

    if raw_ctx and "|" in raw_ctx:
        parts = [p.strip() for p in raw_ctx.split("|")]
        if len(parts) == 3:
            left, body, right = parts
            if len(left) >= 2:
                acceptor_di = left[-2:]
            if len(right) >= 2:
                donor_di = right[:2]
            if inferred_pe_len is None and body:
                inferred_pe_len = len(body)
            anchor_offset = len(left)
            tiling_seq = left + body + right
        else:
            tiling_seq = raw_ctx.replace("|", "")
    elif raw_ctx and candidate.pseudoexon_start_idx is not None and candidate.pseudoexon_end_idx is not None:
        s_idx = candidate.pseudoexon_start_idx
        e_idx = candidate.pseudoexon_end_idx
        if 2 <= s_idx < e_idx <= len(raw_ctx) - 2:
            acceptor_di = raw_ctx[s_idx - 2 : s_idx]
            donor_di = raw_ctx[e_idx : e_idx + 2]
            if inferred_pe_len is None:
                inferred_pe_len = e_idx - s_idx
            anchor_offset = s_idx
        tiling_seq = raw_ctx
    elif raw_ctx:
        tiling_seq = raw_ctx
        if raw_pe and raw_pe in raw_ctx:
            pos = raw_ctx.find(raw_pe)
            if pos >= 2:
                acceptor_di = raw_ctx[pos - 2 : pos]
            if pos + len(raw_pe) + 2 <= len(raw_ctx):
                donor_di = raw_ctx[pos + len(raw_pe) : pos + len(raw_pe) + 2]
            if inferred_pe_len is None:
                inferred_pe_len = len(raw_pe)
            anchor_offset = pos

    if raw_acc:
        acc_left = raw_acc.split("|", 1)[0] if "|" in raw_acc else raw_acc
        if len(acc_left) >= 2:
            acceptor_di = acc_left[-2:]
    if raw_don:
        don_right = raw_don.split("|", 1)[1] if "|" in raw_don else raw_don
        if len(don_right) >= 2:
            donor_di = don_right[:2]

    if tiling_seq is None:
        pieces = [
            re.sub(r"[|\s\-]", "", p)
            for p in (raw_acc, raw_pe, raw_don)
            if p
        ]
        if pieces:
            tiling_seq = "".join(pieces)
            if raw_acc:
                anchor_offset = len(re.sub(r"[|\s\-]", "", raw_acc.split("|", 1)[0]))
    if inferred_pe_len is None and raw_pe:
        inferred_pe_len = len(re.sub(r"[|\s\-]", "", raw_pe))

    return acceptor_di, donor_di, tiling_seq, inferred_pe_len, anchor_offset


def _invoke_optional_scorer(
    candidate: AlphaGenomeVusCandidate,
    canonical_variant: str,
    scorer: Any,
) -> tuple[
    list[AlphaGenomeTrackRecord],
    dict[str, float],
    dict[str, float],
    Optional[float],
    dict[str, float],
    list[str],
]:
    """Invoke an optional custom callable scorer or `AlphaGenomeClient` and normalize outputs."""
    extra_tracks: list[AlphaGenomeTrackRecord] = []
    extra_tissue: dict[str, float] = {}
    extra_lcl: dict[str, float] = {}
    extra_aggregate: Optional[float] = None
    extra_cons_fi: dict[str, float] = {}
    raw_imputation_flags: list[str] = []

    if scorer is None:
        return extra_tracks, extra_tissue, extra_lcl, extra_aggregate, extra_cons_fi, raw_imputation_flags

    if isinstance(scorer, AlphaGenomeClient) or (
        hasattr(scorer, "score_variant") and not callable(scorer)
    ):
        raw_out = scorer.score_variant(
            canonical_variant,
            ontology_terms=[candidate.disease_tissue_ontology],
            include_lcl_proxy=True,
        )
    elif callable(scorer):
        raw_out = scorer(candidate)
    else:
        raise TypeError("scorer must be callable or provide a score_variant() method")

    if raw_out is None:
        return extra_tracks, extra_tissue, extra_lcl, extra_aggregate, extra_cons_fi, raw_imputation_flags

    if isinstance(raw_out, AlphaGenomeVariantResult):
        extra_tissue.update(raw_out.ag2_tissue_scores)
        extra_lcl.update(raw_out.ag2_lcl_scores)
        for k, v in raw_out.splice_scores.items():
            extra_tracks.append(
                AlphaGenomeTrackRecord(
                    track_type=_extract_modality_from_label(k),
                    ontology_id=k.rsplit(":", 1)[0] if ":" in k else "consensus",
                    score=float(v),
                    track_strand=candidate.gene_strand,
                    imputation_mode="observed",
                    track_name=k,
                )
            )
        avi_raw = _safe_finite_float((raw_out.avi_scores or {}).get("avi_raw"))
        if avi_raw is not None:
            extra_aggregate = avi_raw
        fi_map = (raw_out.avi_scores or {}).get("feature_importances")
        if isinstance(fi_map, Mapping):
            for fk, fv in fi_map.items():
                fnum = _safe_finite_float(fv)
                if fnum is not None:
                    extra_cons_fi[str(fk)] = fnum
        return extra_tracks, extra_tissue, extra_lcl, extra_aggregate, extra_cons_fi, raw_imputation_flags

    if isinstance(raw_out, Mapping):
        if "aggregate_score" in raw_out:
            agg = _safe_finite_float(raw_out.get("aggregate_score"))
            if agg is not None:
                extra_aggregate = agg
        if isinstance(raw_out.get("conservation_feature_importances"), Mapping):
            for fk, fv in raw_out["conservation_feature_importances"].items():
                fnum = _safe_finite_float(fv)
                if fnum is not None:
                    extra_cons_fi[str(fk)] = fnum
        if isinstance(raw_out.get("ag2_tissue_scores"), Mapping):
            for k, v in raw_out["ag2_tissue_scores"].items():
                fnum = _safe_finite_float(v)
                if fnum is not None:
                    extra_tissue[str(k)] = fnum
        if isinstance(raw_out.get("ag2_lcl_scores"), Mapping):
            for k, v in raw_out["ag2_lcl_scores"].items():
                fnum = _safe_finite_float(v)
                if fnum is not None:
                    extra_lcl[str(k)] = fnum
        for raw_track in raw_out.get("tracks") or ():
            if isinstance(raw_track, AlphaGenomeTrackRecord):
                extra_tracks.append(raw_track)
            elif isinstance(raw_track, Mapping):
                extra_tracks.append(AlphaGenomeTrackRecord.model_validate(raw_track))
        if raw_out.get("imputation_mode"):
            raw_imputation_flags.append(str(raw_out["imputation_mode"]))
        return extra_tracks, extra_tissue, extra_lcl, extra_aggregate, extra_cons_fi, raw_imputation_flags

    if isinstance(raw_out, Sequence) and not isinstance(raw_out, (str, bytes)):
        for item in raw_out:
            if isinstance(item, AlphaGenomeTrackRecord):
                extra_tracks.append(item)
            elif isinstance(item, Mapping):
                extra_tracks.append(AlphaGenomeTrackRecord.model_validate(item))
        return extra_tracks, extra_tissue, extra_lcl, extra_aggregate, extra_cons_fi, raw_imputation_flags

    raise TypeError(f"Unsupported scorer return type: {type(raw_out).__name__}")


def _resolve_lcl_tpm(
    candidate: AlphaGenomeVusCandidate,
    lcl_tpm_by_gene: Optional[Mapping[str, float]],
) -> Optional[float]:
    if candidate.lcl_tpm is not None:
        return float(candidate.lcl_tpm)
    if not lcl_tpm_by_gene:
        return None
    if candidate.gene in lcl_tpm_by_gene:
        return _safe_finite_float(lcl_tpm_by_gene[candidate.gene])
    gene_up = candidate.gene.strip().upper()
    for g_key, g_val in lcl_tpm_by_gene.items():
        if str(g_key).strip().upper() == gene_up:
            return _safe_finite_float(g_val)
    return None


def _evaluate_candidate(
    candidate: AlphaGenomeVusCandidate,
    *,
    calibration: Mapping[str, Any],
    scorer: Any,
    lcl_tpm_by_gene: Optional[Mapping[str, float]],
    require_non_commercial_ack: bool,
    require_population_af: bool = False,
) -> AlphaGenomeVusScreenResult:
    if require_non_commercial_ack and not candidate.non_commercial_ack:
        raise PermissionError(
            "AlphaGenome 2 funnel requires non-commercial research terms acknowledgment "
            f"({ALPHAGENOME_TERMS_URL}); candidate {candidate.gene} had non_commercial_ack=False."
        )

    cand_id = candidate.candidate_id or f"{candidate.gene}:{candidate.variant_grch38}"
    rejection_reasons: list[str] = []
    suite1c_notes: list[str] = []
    suite1c_confounded = False
    strand_mismatch = False
    imputed_exploratory_found = False
    modality_classification: Optional[
        Literal[
            "MECHANISTIC_TRANSCRIPTIONAL_OR_SPLICE",
            "UNASSESSABLE_TRANSLATIONAL_MODALITY",
            "CONSERVATION_CONFOUNDED_NON_MECHANISTIC",
        ]
    ] = None
    exclude_from_benign_ruled_out = False

    # --- Stage 1A: 1-based GRCh38 SNV / small-indel validation ---
    canonical_variant = candidate.variant_grch38
    atlas_url = ""
    snv_valid = False
    try:
        chrom, pos, ref, alt, canonical_variant = validate_grch38_variant_or_small_indel(
            candidate.variant_grch38,
            assembly=candidate.assembly,
            allow_small_indels=candidate.allow_small_indels,
        )
        atlas_url = f"{ALPHAGENOME_ATLAS_VARIANT_URL_PREFIX}/{chrom}-{pos}-{ref}-{alt}"
        snv_valid = True
    except ValueError as exc:
        rejection_reasons.append(f"STAGE1_INVALID_GRCH38_SNV:{exc}")

    # Collect candidate + optional scorer tracks/scores
    all_tracks: list[AlphaGenomeTrackRecord] = list(candidate.tracks)
    raw_tissue_scores: dict[str, float] = dict(candidate.ag2_tissue_scores)
    raw_lcl_scores: dict[str, float] = dict(candidate.ag2_lcl_scores)
    aggregate_score = candidate.aggregate_score
    cons_fi: dict[str, float] = dict(candidate.conservation_feature_importances)
    extra_imp_flags: list[str] = []

    if snv_valid and scorer is not None:
        s_tracks, s_tissue, s_lcl, s_agg, s_cons, s_imp = _invoke_optional_scorer(
            candidate, canonical_variant, scorer
        )
        all_tracks.extend(s_tracks)
        raw_tissue_scores.update(s_tissue)
        raw_lcl_scores.update(s_lcl)
        if aggregate_score is None and s_agg is not None:
            aggregate_score = s_agg
        cons_fi.update(s_cons)
        extra_imp_flags.extend(s_imp)

    # --- Stage 1B: Inheritance-aware all-ancestry rarity enforcement & fail-closed AF check ---
    if candidate.origin == "somatic" or candidate.inheritance_pattern == "somatic":
        af_cutoff = 0.01  # Somatic non-coding drivers (e.g. TERT promoter) only reject common >=1% polymorphisms
    elif candidate.inheritance_pattern == "autosomal_recessive":
        af_cutoff = float(calibration.get("gnomad_rare_recessive_max_pop_af", 0.005))
    else:
        af_cutoff = float(calibration["gnomad_rare_max_pop_af"])

    effective_af = (
        candidate.max_subpop_af
        if candidate.max_subpop_af is not None
        else candidate.gnomad_global_af
    )
    eff_require_af = (
        bool(candidate.require_population_af)
        if candidate.require_population_af is not None
        else bool(require_population_af)
    )
    af_verified = effective_af is not None or candidate.origin == "somatic"
    if effective_af is None and eff_require_af and candidate.origin != "somatic":
        rejection_reasons.append("STAGE1_MISSING_POP_AF_FAIL_CLOSED:population_af_required")
    elif effective_af is not None and effective_af >= af_cutoff:
        rejection_reasons.append(
            f"STAGE1_COMMON_POP_AF:af={effective_af:.6g}>=cutoff({af_cutoff:.6g})"
        )

    # --- Stage 1C: Unconditional `imputed_exploratory` rejection ---
    banned_modes: Sequence[str] = calibration.get("banned_imputation_modes") or (
        "imputed_exploratory",
    )
    for flag in extra_imp_flags:
        if _contains_banned_imputation(flag, banned_modes):
            imputed_exploratory_found = True
            rejection_reasons.append(f"STAGE1_IMPUTED_EXPLORATORY_FORBIDDEN:{flag}")
    for track in all_tracks:
        for field_val in (
            track.imputation_mode,
            track.track_name or "",
            track.track_type,
            track.ontology_id,
            track.biosample_name,
        ):
            if _contains_banned_imputation(field_val, banned_modes):
                imputed_exploratory_found = True
                rejection_reasons.append(
                    f"STAGE1_IMPUTED_EXPLORATORY_FORBIDDEN:{track.track_type}:{field_val}"
                )
                break
    for score_map_name, score_map in (
        ("ag2_tissue_scores", raw_tissue_scores),
        ("ag2_lcl_scores", raw_lcl_scores),
    ):
        for k in score_map:
            if _contains_banned_imputation(k, banned_modes):
                imputed_exploratory_found = True
                rejection_reasons.append(
                    f"STAGE1_IMPUTED_EXPLORATORY_FORBIDDEN:{score_map_name}:{k}"
                )

    # --- Stage 1D: Strict strand matching on stranded tracks ---
    stranded_types = {
        _normalize_modality(t)
        for t in (
            calibration.get("stranded_track_types")
            or ("RNA_SEQ", "CAGE", "SPLICE_JUNCTIONS")
        )
    }
    for track in all_tracks:
        norm_mod = _normalize_modality(track.track_type)
        if norm_mod in stranded_types and track.track_strand is not None:
            if track.track_strand != candidate.gene_strand:
                strand_mismatch = True
                rejection_reasons.append(
                    f"STAGE1_STRAND_MISMATCH:{norm_mod}:track_strand={track.track_strand}!=gene_strand={candidate.gene_strand}"
                )

    # --- Stage 1E: Suite 1C conservation-confounding guard ---
    suite1c_cfg = calibration.get("suite1c_conservation_confounding_guard") or {}
    if suite1c_cfg.get("enabled", True):
        mech_modalities = {
            _normalize_modality(m)
            for m in (
                suite1c_cfg.get("mechanistic_modalities")
                or ("RNA_SEQ", "CAGE", "SPLICE_JUNCTIONS", "CHIP_TF")
            )
        }
        neg_ctrl_classes = {
            str(c).strip().lower()
            for c in (
                suite1c_cfg.get("negative_control_classes")
                or ("uorf", "translational_uorf", "ire", "iron_responsive_element")
            )
        }
        cons_features = {
            str(f).strip().upper()
            for f in (
                suite1c_cfg.get("conservation_only_features")
                or ("CACTUS_241_WAY", "PHASTCONS_470_WAY")
            )
        }
        min_agg = float(suite1c_cfg.get("min_aggregate_score_for_flag", 0.50))
        max_mech = float(suite1c_cfg.get("max_deconvolved_mechanistic_score", 0.05))

        mech_values: list[float] = []
        for track in all_tracks:
            if _normalize_modality(track.track_type) in mech_modalities:
                mech_values.append(abs(float(track.score)))
                if track.delta_junction is not None:
                    mech_values.append(abs(float(track.delta_junction)))
        for k, v in raw_tissue_scores.items():
            if _extract_modality_from_label(k) in mech_modalities:
                mech_values.append(abs(float(v)))
        for k, v in raw_lcl_scores.items():
            if _extract_modality_from_label(k) in mech_modalities:
                mech_values.append(abs(float(v)))
        if candidate.delta_junction is not None:
            mech_values.append(abs(float(candidate.delta_junction)))

        max_deconvolved_mech = max(mech_values, default=0.0)
        reg_class_low = (candidate.regulatory_element_class or "").strip().lower()
        is_uorf_or_ire = (
            reg_class_low in neg_ctrl_classes
            or candidate.locus_category == "utr_translational"
            or any(tok in reg_class_low for tok in ("uorf", "ire", "iron_responsive"))
        )
        has_high_conservation_fi = any(
            (
                str(fk).strip().upper() in cons_features
                or str(fk).strip().upper().startswith(("PHYLOP", "PHASTCONS", "CACTUS", "GERP"))
            )
            and abs(float(fv)) >= min_agg
            for fk, fv in cons_fi.items()
        )
        has_high_aggregate = (
            aggregate_score is not None and abs(float(aggregate_score)) >= min_agg
        )

        if is_uorf_or_ire and max_deconvolved_mech <= max_mech:
            suite1c_confounded = True
            modality_classification = "UNASSESSABLE_TRANSLATIONAL_MODALITY"
            exclude_from_benign_ruled_out = True
            label = candidate.regulatory_element_class or candidate.locus_category
            suite1c_notes.append(
                f"UNASSESSABLE_TRANSLATIONAL_MODALITY ({label}): AlphaGenome 2 scores transcription/splicing/chromatin "
                f"rather than ribosome scanning or 5'UTR translational initiation; deconvolved mechanistic max="
                f"{max_deconvolved_mech:.4f} <= {max_mech:.4f} with aggregate_score={aggregate_score} reflects "
                f"conservation confounding and cannot rule out a translational mechanism as benign."
            )
            rejection_reasons.append(
                f"STAGE1_SUITE1C_CONSERVATION_CONFOUNDED:UNASSESSABLE_TRANSLATIONAL_MODALITY:{label}"
            )
        elif (has_high_aggregate or has_high_conservation_fi) and max_deconvolved_mech <= max_mech:
            suite1c_confounded = True
            modality_classification = "CONSERVATION_CONFOUNDED_NON_MECHANISTIC"
            suite1c_notes.append(
                f"Suite 1C aggregate-only conservation confounding flagged: aggregate/conservation signal "
                f"(aggregate_score={aggregate_score}) lacks deconvolved RNA_SEQ/CAGE/SPLICE_JUNCTIONS/CHIP_TF "
                f"mechanistic support (max={max_deconvolved_mech:.4f} <= {max_mech:.4f})."
            )
            rejection_reasons.append(
                "STAGE1_SUITE1C_CONSERVATION_CONFOUNDED:aggregate_only_zero_mechanistic_effect"
            )

    if rejection_reasons:
        return AlphaGenomeVusScreenResult(
            candidate_id=cand_id,
            gene=candidate.gene,
            variant_grch38=canonical_variant,
            gene_strand=candidate.gene_strand,
            origin=candidate.origin,
            locus_category=candidate.locus_category,
            atlas_url=atlas_url,
            status="REJECTED",
            stage1_passed=False,
            af_verified=af_verified,
            modality_classification=modality_classification,
            exclude_from_benign_ruled_out=exclude_from_benign_ruled_out,
            rejection_reasons=rejection_reasons,
            suite1c_conservation_confounded=suite1c_confounded,
            suite1c_notes=suite1c_notes,
            strand_mismatch_detected=strand_mismatch,
            imputed_exploratory_detected=imputed_exploratory_found,
            ag2_tissue_scores={},
            ag2_lcl_scores={},
            lcl_tpm=_resolve_lcl_tpm(candidate, lcl_tpm_by_gene),
            alphagenome_terms_compliant=True,
            terms_url=ALPHAGENOME_TERMS_URL,
            non_commercial_disclaimer=ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
        )

    # --- Stage 2: Modality-Deconvolved Scoring, Tissue vs LCL Isolation & Blind-Spot Union Triage ---
    base_lcl_ids = list(calibration.get("lcl_ontology_ids") or ("EFO:0002784", "EFO:0000572"))
    extra_lcl_ids = list(calibration.get("additional_lcl_ontology_ids") or ("EFO:0005292", "CLO:0009318"))
    lcl_ontology_ids: Sequence[str] = tuple(dict.fromkeys([*base_lcl_ids, *extra_lcl_ids]))
    ag2_tissue_scores: dict[str, float] = {}
    ag2_lcl_scores: dict[str, float] = {}
    modality_tissue_max: dict[str, float] = {}
    modality_any_max: dict[str, float] = {}
    explicit_delta_j_candidates: list[float] = []
    tissue_delta_j_candidates: list[float] = []
    lcl_delta_j_candidates: list[float] = []
    if candidate.delta_junction is not None:
        explicit_delta_j_candidates.append(abs(float(candidate.delta_junction)))

    def _record_modality(mod: str, val: float, *, is_lcl: bool) -> None:
        abs_v = abs(float(val))
        modality_any_max[mod] = max(modality_any_max.get(mod, 0.0), abs_v)
        if not is_lcl:
            modality_tissue_max[mod] = max(modality_tissue_max.get(mod, 0.0), abs_v)

    for track in all_tracks:
        norm_mod = _normalize_modality(track.track_type)
        ont = track.ontology_id.strip() or candidate.disease_tissue_ontology
        label = f"{ont}:{norm_mod.lower()}"
        is_lcl = (
            _is_lcl_identifier(ont, lcl_ontology_ids)
            or _is_lcl_identifier(track.biosample_name, lcl_ontology_ids)
            or _is_lcl_identifier(label, lcl_ontology_ids)
        )
        if is_lcl:
            prev = ag2_lcl_scores.get(label)
            if prev is None or abs(track.score) > abs(prev):
                ag2_lcl_scores[label] = float(track.score)
        else:
            prev = ag2_tissue_scores.get(label)
            if prev is None or abs(track.score) > abs(prev):
                ag2_tissue_scores[label] = float(track.score)

        _record_modality(norm_mod, track.score, is_lcl=is_lcl)
        if norm_mod == "SPLICE_JUNCTIONS":
            dj = track.delta_junction if track.delta_junction is not None else track.score
            (lcl_delta_j_candidates if is_lcl else tissue_delta_j_candidates).append(abs(float(dj)))
        elif track.delta_junction is not None:
            (lcl_delta_j_candidates if is_lcl else tissue_delta_j_candidates).append(
                abs(float(track.delta_junction))
            )

    # Partition any pre-supplied score dicts strictly into ag2_tissue_scores vs ag2_lcl_scores
    for key, val in raw_tissue_scores.items():
        mod = _extract_modality_from_label(key)
        if _is_lcl_identifier(key, lcl_ontology_ids):
            ag2_lcl_scores.setdefault(key, float(val))
            _record_modality(mod, val, is_lcl=True)
            if mod == "SPLICE_JUNCTIONS":
                lcl_delta_j_candidates.append(abs(float(val)))
        else:
            ag2_tissue_scores.setdefault(key, float(val))
            _record_modality(mod, val, is_lcl=False)
            if mod == "SPLICE_JUNCTIONS":
                tissue_delta_j_candidates.append(abs(float(val)))

    for key, val in raw_lcl_scores.items():
        lcl_key = (
            key
            if _is_lcl_identifier(key, lcl_ontology_ids)
            else f"{lcl_ontology_ids[0]}:{key}"
        )
        ag2_lcl_scores.setdefault(lcl_key, float(val))
        mod = _extract_modality_from_label(key)
        _record_modality(mod, val, is_lcl=True)
        if mod == "SPLICE_JUNCTIONS":
            lcl_delta_j_candidates.append(abs(float(val)))

    # Strictly require disease-tissue (or explicit non-LCL) delta_junction and modality magnitudes
    # for PRIORITIZED triage — NEVER fall back to EBV-LCL (`modality_any_max`) when `modality_tissue_max` is empty!
    delta_j_candidates = explicit_delta_j_candidates + tissue_delta_j_candidates
    modality_summary: dict[str, float] = dict(modality_tissue_max)

    merged_splicing = max(
        modality_summary.get("MERGED_SPLICING", 0.0),
        modality_summary.get("SPLICE_JUNCTIONS", 0.0),
        modality_summary.get("SPLICE_SITES", 0.0),
        modality_summary.get("SPLICE_SITE_USAGE", 0.0),
    )
    if merged_splicing > 0.0:
        modality_summary["MERGED_SPLICING"] = round(merged_splicing, 6)

    rna_seq_score = modality_summary.get("RNA_SEQ", 0.0)
    cage_score = modality_summary.get("CAGE", 0.0)
    chip_tf_score = modality_summary.get("CHIP_TF", 0.0)
    dnase_score = modality_summary.get("DNASE", 0.0)
    pas_score = modality_summary.get("POLYADENYLATION", 0.0)
    max_abs_delta_j = max(delta_j_candidates, default=0.0)

    calibrated_hits: list[str] = []
    if merged_splicing >= float(calibration["fi_merged_splicing_1pct_fpr"]):
        calibrated_hits.append("fi_merged_splicing_1pct_fpr")
    if rna_seq_score >= float(calibration["fi_rna_seq_1pct_fpr"]):
        calibrated_hits.append("fi_rna_seq_1pct_fpr")
    if cage_score >= float(calibration["fi_cage_1pct_fpr"]):
        calibrated_hits.append("fi_cage_1pct_fpr")
    if chip_tf_score >= float(calibration.get("fi_chip_tf_1pct_fpr", 0.30)):
        calibrated_hits.append("fi_chip_tf_1pct_fpr")
    if dnase_score >= float(calibration.get("fi_dnase_1pct_fpr", 0.30)):
        calibrated_hits.append("fi_dnase_1pct_fpr")
    if pas_score >= float(calibration.get("fi_polyadenylation_1pct_fpr", 0.35)):
        calibrated_hits.append("fi_polyadenylation_1pct_fpr")
    if max_abs_delta_j >= float(calibration["min_delta_junction"]):
        calibrated_hits.append("min_delta_junction")

    # Blind-spot union triage
    blind_spot_categories: list[str] = []
    cage_rnaseq_uncoupled = (
        cage_score >= float(calibration.get("cage_rnaseq_uncoupling_min_cage", 0.35))
        and rna_seq_score <= float(calibration.get("cage_rnaseq_uncoupling_max_rnaseq", 0.15))
    )

    if candidate.locus_category in {"deep_intronic", "splice_region"} and (
        "fi_merged_splicing_1pct_fpr" in calibrated_hits
        or "min_delta_junction" in calibrated_hits
    ):
        blind_spot_categories.append("deep_intronic_splice")

    if candidate.locus_category == "proximal_promoter":
        promoter_co_signals = sum(
            [
                cage_score >= float(calibration["fi_cage_1pct_fpr"]),
                chip_tf_score >= float(calibration.get("fi_chip_tf_1pct_fpr", 0.30)),
                dnase_score >= float(calibration.get("fi_dnase_1pct_fpr", 0.30)),
                rna_seq_score >= float(calibration["fi_rna_seq_1pct_fpr"]),
            ]
        )
        if promoter_co_signals >= 2 or (cage_score >= float(calibration["fi_cage_1pct_fpr"])):
            blind_spot_categories.append("proximal_promoter_joint")
        if cage_rnaseq_uncoupled:
            blind_spot_categories.append("proximal_promoter_cage_rnaseq_uncoupled")

    if candidate.locus_category == "canonical_pas" and (
        "fi_polyadenylation_1pct_fpr" in calibrated_hits
        or "fi_rna_seq_1pct_fpr" in calibrated_hits
    ):
        blind_spot_categories.append("canonical_pas")

    if candidate.locus_category == "duplicated_paralog" or candidate.paralog_homology_flag:
        blind_spot_categories.append("duplicated_paralog")
        if not candidate.paralog_mappability_verified:
            blind_spot_categories.append("duplicated_paralog_requires_long_read_confirmation")

    lcl_only_without_tissue = (not modality_tissue_max) and bool(modality_any_max) and not explicit_delta_j_candidates
    if lcl_only_without_tissue:
        suite1c_notes.append(
            "LCL_ONLY_SIGNAL_NOT_PRIORITIZED: EBV-transformed lymphoblastoid tracks alone cannot promote a VUS to PRIORITIZED without disease-tissue signal."
        )
    if not af_verified:
        suite1c_notes.append(
            "STAGE1_AF_UNVERIFIED_CAPPED_AT_MONITOR: population allele frequency was not supplied; capping at MONITOR_OR_LOW_EFFECT until gnomAD rarity is verified."
        )

    status: Literal["PRIORITIZED", "MONITOR_OR_LOW_EFFECT", "REJECTED"] = (
        "PRIORITIZED"
        if ((calibrated_hits or blind_spot_categories) and af_verified and not lcl_only_without_tissue)
        else "MONITOR_OR_LOW_EFFECT"
    )

    # --- Stage 3A: Assay Feasibility Routing ---
    lcl_tpm = _resolve_lcl_tpm(candidate, lcl_tpm_by_gene)
    lcl_tpm_cutoff = float(calibration.get("lcl_expressed_min_tpm", 5.0))
    lcl_score_cutoff = float(calibration.get("lcl_expressed_min_abs_score", 0.20))
    lcl_ag2_expressed = any(
        _extract_modality_from_label(k) == "RNA_SEQ" and abs(v) >= lcl_score_cutoff
        for k, v in ag2_lcl_scores.items()
    )

    if candidate.origin == "somatic":
        assay_route: Literal[
            "BLOOD_LCL_RT_PCR",
            "MINIGENE_OR_DISEASE_TISSUE",
            "TUMOR_RNA_SEQ_OR_MINIGENE",
        ] = "TUMOR_RNA_SEQ_OR_MINIGENE"
        assay_rationale = (
            f"Variant in {candidate.gene} is somatic; peripheral blood/LCL does not carry tumor-specific "
            f"somatic alleles — route strictly to TUMOR_RNA_SEQ_OR_MINIGENE (tumor RNA-seq / RT-PCR or minigene reporter)."
        )
    elif lcl_tpm is not None:
        if lcl_tpm >= lcl_tpm_cutoff:
            assay_route = "BLOOD_LCL_RT_PCR"
            assay_rationale = (
                f"Gene {candidate.gene} is expressed in peripheral blood/LCL "
                f"(LCL TPM={lcl_tpm:.2f} >= {lcl_tpm_cutoff:.1f}); route to direct BLOOD_LCL_RT_PCR."
            )
        else:
            assay_route = "MINIGENE_OR_DISEASE_TISSUE"
            assay_rationale = (
                f"Gene {candidate.gene} is LCL-silent (LCL TPM={lcl_tpm:.2f} < {lcl_tpm_cutoff:.1f}); "
                "route to MINIGENE_OR_DISEASE_TISSUE assay."
            )
    elif lcl_ag2_expressed:
        assay_route = "BLOOD_LCL_RT_PCR"
        assay_rationale = (
            f"Observed AlphaGenome 2 LCL RNA_SEQ track signal (max |score| >= {lcl_score_cutoff:.2f}) "
            f"supports direct BLOOD_LCL_RT_PCR for {candidate.gene}."
        )
    else:
        assay_route = "MINIGENE_OR_DISEASE_TISSUE"
        assay_rationale = (
            f"No detectable LCL expression/signal for {candidate.gene}; "
            "route to MINIGENE_OR_DISEASE_TISSUE assay."
        )

    # --- Stage 3B: Pseudoexon AG..GT / |DeltaJ| / NMD >55 nt / 20-nt Steric-Blocking ASO Spec ---
    pseudoexon_nmd_spec: Optional[PseudoexonNmdSpec] = None
    has_splice_context = any(
        x is not None
        for x in (
            candidate.splice_context_sequence,
            candidate.pseudoexon_sequence,
            candidate.cryptic_acceptor_seq,
            candidate.cryptic_donor_seq,
            candidate.delta_junction,
            candidate.pseudoexon_length_nt,
            candidate.ptc_distance_upstream_last_junction_nt,
            candidate.has_in_frame_stop,
        )
    ) or (max_abs_delta_j > 0.0)

    if has_splice_context:
        acc_di, don_di, tiling_seq, pe_len, anchor_offset = _extract_ag_gt_and_target_seq(candidate)
        ag_gt_ok = acc_di == "AG" and don_di == "GT"
        dj_ok = max_abs_delta_j >= float(calibration["min_delta_junction"])

        frameshift: Optional[bool] = None
        if pe_len is not None:
            frameshift = (pe_len % 3 != 0) or bool(candidate.has_in_frame_stop)
        elif candidate.has_in_frame_stop is not None:
            frameshift = bool(candidate.has_in_frame_stop)

        nmd_cutoff = int(calibration["nmd_last_exon_boundary_nt"])
        ptc_dist = candidate.ptc_distance_upstream_last_junction_nt
        nmd_predicted = bool(frameshift) and (ptc_dist is not None and ptc_dist > nmd_cutoff)
        if nmd_predicted:
            assay_rationale = (
                f"{assay_rationale} NMD-predicted frameshift: include a cycloheximide (or puromycin) "
                "NMD-inhibition arm during cell-based RT-PCR / RNA-seq validation so rapidly degraded "
                "aberrant splice isoforms remain detectable."
            )

        if candidate.origin == "somatic":
            aso_feas: Literal[
                "ELIGIBLE_GERMLINE_SPLICE_RESCUE",
                "INFEASIBLE_SOMATIC_SOLID_TUMOR_DELIVERY",
                "INFEASIBLE_TUMOR_LOH_NO_RESCUE_SUBSTRATE",
                "NOT_APPLICABLE",
            ] = "INFEASIBLE_SOMATIC_SOLID_TUMOR_DELIVERY"
            aso_feas_note = (
                "Somatic alteration: steric-blocking splice-switching ASOs lack validated clonal systemic "
                "solid-tumor delivery for tumor-suppressor restoration (research minigene tool only)."
            )
        elif candidate.tumor_loh_present:
            aso_feas = "INFEASIBLE_TUMOR_LOH_NO_RESCUE_SUBSTRATE"
            aso_feas_note = (
                "Tumor LOH / wild-type allele loss documented: evaluate allele-specific copy state and "
                "systemic tumor bioavailability before considering N-of-1 germline splice-rescue ASO design."
            )
        else:
            aso_feas = "ELIGIBLE_GERMLINE_SPLICE_RESCUE"
            aso_feas_note = (
                "Germline splice-rescue candidate: require uniform 2'-MOE-PS or PMO non-RNase-H1 steric-blocking "
                "chemistry (never RNase-H1 gapmer) with 5-methylcytosine (5-mC) on all CpG dinucleotides."
            )

        aso_specs: list[AsoCandidateSpec] = []
        rej_polyg = 0
        rej_gc = 0
        if tiling_seq:
            # `tiling_seq` was already normalized to 5'->3' pre-mRNA sense in `_extract_ag_gt_and_target_seq`
            aso_specs, rej_polyg, rej_gc = design_steric_blocking_asos(
                tiling_seq,
                oligo_length_nt=int(calibration.get("aso_oligo_length_nt", 20)),
                gc_min=float(calibration.get("aso_gc_min", 0.40)),
                gc_max=float(calibration.get("aso_gc_max", 0.65)),
                ban_poly_g=str(calibration.get("aso_ban_poly_g", "GGGG")),
                max_candidates=int(calibration.get("aso_max_candidates", 12)),
                anchor_offset=anchor_offset,
                target_feature="cryptic_pseudoexon_ag_gt" if ag_gt_ok else "pseudoexon_splice_window",
                gene_strand=candidate.gene_strand,
                sequence_strand="transcript_sense",
            )

        spec_notes: list[str] = []
        if acc_di is not None or don_di is not None:
            spec_notes.append(
                f"Cryptic dinucleotides: acceptor={acc_di or 'UNKNOWN'}, donor={don_di or 'UNKNOWN'} "
                f"(canonical AG..GT={ag_gt_ok})."
            )
        if ptc_dist is not None:
            spec_notes.append(
                f"PTC distance upstream of final exon-exon junction: {ptc_dist} nt "
                f"(NMD threshold > {nmd_cutoff} nt -> nmd_predicted={nmd_predicted})."
            )
        if nmd_predicted:
            spec_notes.append(
                "Wet-lab NMD guard: include cycloheximide / puromycin NMD inhibition to prevent false-negative RT-PCR."
            )
        if tiling_seq:
            spec_notes.append(
                f"ASO steric-blocking tiling: {len(aso_specs)} passed, "
                f"{rej_polyg} rejected for poly-G ({calibration.get('aso_ban_poly_g', 'GGGG')}), "
                f"{rej_gc} rejected for GC outside "
                f"[{float(calibration.get('aso_gc_min', 0.40))*100:.0f}%, {float(calibration.get('aso_gc_max', 0.65))*100:.0f}%]."
            )

        pseudoexon_nmd_spec = PseudoexonNmdSpec(
            canonical_ag_gt_verified=ag_gt_ok,
            cryptic_acceptor_dinucleotide=acc_di,
            cryptic_donor_dinucleotide=don_di,
            max_abs_delta_junction=round(max_abs_delta_j, 6),
            delta_junction_passed=dj_ok,
            pseudoexon_length_nt=pe_len,
            frameshift_induced=frameshift,
            ptc_distance_upstream_last_junction_nt=ptc_dist,
            nmd_predicted=nmd_predicted,
            aso_clinical_feasibility=aso_feas,
            aso_feasibility_rationale=aso_feas_note,
            aso_candidates=aso_specs,
            aso_rejected_poly_g_count=rej_polyg,
            aso_rejected_gc_count=rej_gc,
            notes=spec_notes,
        )

    return AlphaGenomeVusScreenResult(
        candidate_id=cand_id,
        gene=candidate.gene,
        variant_grch38=canonical_variant,
        gene_strand=candidate.gene_strand,
        origin=candidate.origin,
        locus_category=candidate.locus_category,
        atlas_url=atlas_url,
        status=status,
        stage1_passed=True,
        af_verified=af_verified,
        modality_classification="MECHANISTIC_TRANSCRIPTIONAL_OR_SPLICE" if calibrated_hits else None,
        exclude_from_benign_ruled_out=False,
        rejection_reasons=suite1c_notes if False else [],
        suite1c_conservation_confounded=False,
        suite1c_notes=suite1c_notes,
        strand_mismatch_detected=False,
        imputed_exploratory_detected=False,
        ag2_tissue_scores=ag2_tissue_scores,
        ag2_lcl_scores=ag2_lcl_scores,
        modality_summary=modality_summary,
        blind_spot_categories=blind_spot_categories,
        cage_rnaseq_uncoupled=cage_rnaseq_uncoupled,
        calibrated_hits=calibrated_hits,
        lcl_tpm=lcl_tpm,
        assay_route=assay_route,
        assay_route_rationale=assay_rationale,
        pseudoexon_nmd_spec=pseudoexon_nmd_spec,
        alphagenome_terms_compliant=True,
        terms_url=ALPHAGENOME_TERMS_URL,
        non_commercial_disclaimer=ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
    )


def run_alphagenome_vus_funnel(
    candidates: Sequence[AlphaGenomeVusCandidate | Mapping[str, Any]],
    *,
    scorer: Optional[Callable[[AlphaGenomeVusCandidate], Any] | AlphaGenomeClient] = None,
    calibration_path: Optional[Path | str] = None,
    lcl_tpm_by_gene: Optional[Mapping[str, float]] = None,
    require_non_commercial_ack: bool = True,
    require_population_af: bool = False,
) -> AlphaGenomeFunnelReport:
    """Execute the full 3-stage Phase 2 AlphaGenome 2 Non-Coding & Splice VUS Funnel."""
    calibration = load_calibration_thresholds(calibration_path)

    results: list[AlphaGenomeVusScreenResult] = []
    routing_counts: dict[str, int] = {
        "BLOOD_LCL_RT_PCR": 0,
        "MINIGENE_OR_DISEASE_TISSUE": 0,
    }

    for raw_cand in candidates:
        cand = (
            raw_cand
            if isinstance(raw_cand, AlphaGenomeVusCandidate)
            else AlphaGenomeVusCandidate.model_validate(raw_cand)
        )
        res = _evaluate_candidate(
            cand,
            calibration=calibration,
            scorer=scorer,
            lcl_tpm_by_gene=lcl_tpm_by_gene,
            require_non_commercial_ack=require_non_commercial_ack,
            require_population_af=require_population_af,
        )
        results.append(res)
        if res.assay_route is not None:
            routing_counts[res.assay_route] = routing_counts.get(res.assay_route, 0) + 1

    prioritized = [r for r in results if r.status == "PRIORITIZED"]
    rejected = [r for r in results if r.status == "REJECTED"]
    stage1_passed = [r for r in results if r.stage1_passed]
    suite1c_flagged = [r for r in results if r.suite1c_conservation_confounded]

    return AlphaGenomeFunnelReport(
        calibration_thresholds=calibration,
        total_candidates=len(results),
        stage1_passed_count=len(stage1_passed),
        stage1_rejected_count=len(results) - len(stage1_passed),
        prioritized_count=len(prioritized),
        suite1c_flagged_count=len(suite1c_flagged),
        results=results,
        prioritized_candidates=prioritized,
        rejected_candidates=rejected,
        assay_routing_counts=routing_counts,
        alphagenome_terms_compliant=True,
        terms_url=ALPHAGENOME_TERMS_URL,
        non_commercial_disclaimer=ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
        provenance_attribution={
            "database_name": "Google DeepMind AlphaGenome 2",
            "version_or_snapshot_date": "AlphaGenome-v2",
            "license_or_terms_url": ALPHAGENOME_TERMS_URL,
            "disclaimer_text": ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
        },
    )


__all__ = [
    "ALPHAGENOME_ATLAS_VARIANT_URL_PREFIX",
    "ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER",
    "ALPHAGENOME_TERMS_URL",
    "DEFAULT_CALIBRATION_PATH",
    "DEFAULT_CALIBRATION_THRESHOLDS",
    "AlphaGenomeFunnelReport",
    "AlphaGenomeTrackRecord",
    "AlphaGenomeVusCandidate",
    "AlphaGenomeVusScreenResult",
    "AsoCandidateSpec",
    "PseudoexonNmdSpec",
    "build_alphagenome_atlas_variant_url",
    "design_steric_blocking_asos",
    "load_calibration_thresholds",
    "reverse_complement_dna",
    "run_alphagenome_vus_funnel",
    "validate_grch38_snv",
    "validate_grch38_variant_or_small_indel",
]
