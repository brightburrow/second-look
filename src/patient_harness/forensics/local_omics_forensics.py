"""Stage 2B deterministic local VCF, Mutect2, ClinGen, CNV-RNA & UniProt peptide forensics.

Emits typed `VerifiedVariant`, `TranscriptomeTargetRecord`, and `ruled_out[]` entries:
  - Quarantines non-PASS / artifact-token Mutect2 calls (`contamination`, `haplotype`,
    `weak_evidence`, `strand_bias`, `orientation`) and overrides upstream false pathway flags.
  - Enforces ClinGen Expert Panel Benign precedence (live ClinVar 3+ star / expert-panel
    adjudications take precedence; `CLINGEN_EXPERT_BENIGN_CLEARANCES` serves strictly as a
    minimal offline fallback cache overridable via `config/oncology_multiomic.yaml`).
  - Filters GRCh37 `0/N` ref-minor alleles (`AF > 0.80`) and retrocopy paralog PSVs
    (`AF > 0.05` & `hom == 0`).
  - Cross-checks CNV amplifications against RNA expression (`SILENT_NON_EXPRESSED` in
    `ruled_out[]`) while preserving strict pipeline/unit isolation (`TPM` vs `log2_TPM`).
  - Aligns printed personalized vaccine peptides against canonical UniProt sequences
    (live UniProt API / caller-provided sequences take precedence; `CANONICAL_UNIPROT_SEQUENCES`
    serves strictly as a minimal offline fallback cache overridable via config), emitting
    neutral GMP Certificate of Analysis (CoA) verification guidance.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import re
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, Field
import yaml

from patient_harness.ingest.genomics_archive_adapter import (
    VcfVariantRecord,
    liftover_coordinate,
)
from patient_harness.schemas.contracts import (
    EpistemicTier,
    TranscriptomeTargetRecord,
    VerifiedVariant,
)

logger = logging.getLogger(__name__)

# Mutect2 / somatic caller artifact tokens that MUST quarantine a variant
MUTECT2_ARTIFACT_TOKENS: tuple[str, ...] = (
    "contamination",
    "haplotype",
    "weak_evidence",
    "strand_bias",
    "orientation",
    "clustered_events",
    "slippage",
    "panel_of_normals",
    "artifact_in_normal",
    "germline_risk",
    "base_qual",
    "map_qual",
    "low_qual",
    "multiallelic",
    "strict_strand",
)

# High-penetrance germline predisposition genes mapped to VERIFIED_GERMLINE_HAZARD when P/LP
GERMLINE_HAZARD_GENES: frozenset[str] = frozenset(
    {
        "TP53",
        "BRCA1",
        "BRCA2",
        "PALB2",
        "ATM",
        "CHEK2",
        "MLH1",
        "MSH2",
        "MSH6",
        "PMS2",
        "EPCAM",
        "APC",
        "PTEN",
        "RB1",
        "VHL",
        "NF1",
        "NF2",
        "RET",
        "MEN1",
        "CDKN2A",
        "STK11",
        "SDHB",
        "SDHD",
        "RYR1",
        "CACNA1S",
    }
)

# Minimal OFFLINE FALLBACK CACHE for ClinGen Expert Panel Benign clearances.
# Precedence:
#   1. Live / direct ClinVar metadata (`clinvar_sig` + `clingen_expert_panel=True` or `clinvar_review_stars >= 3`)
#   2. Caller-supplied `clingen_benign_overrides`
#   3. Config overrides in `config/oncology_multiomic.yaml` -> `offline_fallback_caches.clingen_expert_benign_clearances`
#   4. This minimal built-in offline cache (used only when live ClinVar API review metadata is absent offline).
CLINGEN_EXPERT_BENIGN_CLEARANCES: dict[tuple[str, str], dict[str, Any]] = {
    ("RYR1", "93279"): {
        "hgvs_c": "c.6178G>T",
        "panel": "ClinGen Malignant Hyperthermia Susceptibility VCEP",
        "classification": "Benign",
        "review_stars": 3,
    },
    ("RYR1", "c.6178G>T"): {
        "clinvar_vid": "93279",
        "panel": "ClinGen Malignant Hyperthermia Susceptibility VCEP",
        "classification": "Benign",
        "review_stars": 3,
    },
}

# Minimal OFFLINE FALLBACK CACHE of canonical UniProt protein sequences for deterministic zero-network QA.
# Precedence:
#   1. Explicit `VaccinePeptideCandidate.canonical_protein_sequence`
#   2. Caller-supplied `uniprot_reference_map` (e.g., from live UniProt REST queries)
#   3. Optional live `uniprot_fetcher` callback / `LiveBioEvidenceFetcher`
#   4. Config overrides in `config/oncology_multiomic.yaml` -> `offline_fallback_caches.uniprot_sequences`
#   5. This minimal built-in offline cache (human IDH1 O75874, 414 aa).
CANONICAL_UNIPROT_SEQUENCES: dict[str, tuple[str, str]] = {
    "IDH1": (
        "O75874",
        (
            "MSKKISGGSVVEMQGDEMTRIIWELIKEKLIFPYVELDLHSYDLGIENRDATNDQVTKDAAEAIKKHNVGVKCATITPDEKRVEEFKLKQM"
            "WKSPNGTIRNILGGTVFREAIICKNIPRLVSGWVKPIIIGRHAYGDQYRATDFVVPGPGKVEITYTPSDGTQKVTYLVHNFEEGGGVAMG"
            "MYNQDKSIEDFAHSSFQMALSKGWPLYLSTKNTILKKYDGRFKDIFQEIYDKQYKSQFEAQKIWYEHRLIDDMVAQAMKSEGGFIWACKN"
            "YDGDVQSDSVAQGYGSLGMMTSVLVCPDGKTVEAEAAHGTVTRHYRMYQKGQETSTNPIASIFAWTRGLAHRAKLDNNKELAFFANALEE"
            "VSIETIEAGFMTKDLAACIKGLPNVQRSDYLNTFEFMDKLGENLKIKLAQAKL"
        ),
    ),
}


def _default_oncology_config_path() -> Optional[Path]:
    candidate = Path(__file__).resolve().parents[3] / "config" / "oncology_multiomic.yaml"
    return candidate if candidate.is_file() else None


def load_clingen_benign_clearances(
    config_path: Optional[Path | str] = None,
    *,
    overrides: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Merge built-in offline ClinGen benign fallback cache with YAML config and caller overrides."""
    merged: dict[tuple[str, str], dict[str, Any]] = {
        k: dict(v) for k, v in CLINGEN_EXPERT_BENIGN_CLEARANCES.items()
    }
    path = Path(config_path) if config_path is not None else _default_oncology_config_path()
    if path is not None and path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Failed to load ClinGen benign clearances from %s: %s", path, exc)
            loaded = None
        caches = loaded.get("offline_fallback_caches") if isinstance(loaded, Mapping) else None
        raw_clingen = (
            caches.get("clingen_expert_benign_clearances") if isinstance(caches, Mapping) else None
        )
        if isinstance(raw_clingen, Mapping):
            for key_str, entry in raw_clingen.items():
                if not isinstance(entry, Mapping):
                    continue
                if ":" in str(key_str):
                    gene_part, var_part = str(key_str).split(":", 1)
                    merged[(gene_part.strip().upper(), var_part.strip())] = dict(entry)
    if overrides:
        for (gene_k, var_k), entry in overrides.items():
            merged[(str(gene_k).strip().upper(), str(var_k).strip())] = dict(entry)
    return merged


def load_uniprot_sequence_cache(
    config_path: Optional[Path | str] = None,
    *,
    overrides: Optional[Mapping[str, tuple[str, str]]] = None,
) -> dict[str, tuple[str, str]]:
    """Merge built-in offline UniProt sequence fallback cache with YAML config and caller overrides."""
    merged: dict[str, tuple[str, str]] = dict(CANONICAL_UNIPROT_SEQUENCES)
    path = Path(config_path) if config_path is not None else _default_oncology_config_path()
    if path is not None and path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Failed to load UniProt sequence cache from %s: %s", path, exc)
            loaded = None
        caches = loaded.get("offline_fallback_caches") if isinstance(loaded, Mapping) else None
        raw_uniprot = caches.get("uniprot_sequences") if isinstance(caches, Mapping) else None
        if isinstance(raw_uniprot, Mapping):
            for gene_k, val in raw_uniprot.items():
                if isinstance(val, Mapping) and val.get("sequence"):
                    acc = str(val.get("accession") or "CONFIG_UNIPROT").strip()
                    seq = re.sub(r"\s+", "", str(val["sequence"]).strip().upper())
                    if seq:
                        merged[str(gene_k).strip().upper()] = (acc, seq)
                elif isinstance(val, (list, tuple)) and len(val) >= 2:
                    acc = str(val[0]).strip()
                    seq = re.sub(r"\s+", "", str(val[1]).strip().upper())
                    if seq:
                        merged[str(gene_k).strip().upper()] = (acc, seq)
    if overrides:
        for k, v in overrides.items():
            merged[str(k).strip().upper()] = (str(v[0]), re.sub(r"\s+", "", str(v[1]).strip().upper()))
    return merged

_AA1_MAP: dict[str, str] = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
_HGVS_P_SUB_RE = re.compile(r"^(?:p\.)?([A-Z][a-z]{2}|[A-Z])(\d+)([A-Z][a-z]{2}|[A-Z])$")


class VariantAuditCandidate(BaseModel):
    """Input representation for Stage 2B variant auditing (from VCF or annotated table)."""

    gene: str
    hgvs_c: str
    hgvs_p: Optional[str] = None
    mane_transcript: Optional[str] = None
    grch37_coord: Optional[str] = None
    grch38_coord: str
    ref_base_verified: bool = True
    origin: Literal["somatic", "germline", "unknown"] = "somatic"
    caller_filter: str = "PASS"
    genotype: Optional[str] = None
    bam_dna_n_alt_dp: Optional[tuple[int, int]] = None
    bam_dna_t_alt_dp: Optional[tuple[int, int]] = None
    bam_rna_t_alt_dp: Optional[tuple[int, int]] = None
    mapq_ge60_alt: Optional[int] = None
    strand_bias: Optional[str] = None
    unique_frags: Optional[int] = None
    clinvar_vid: Optional[str] = None
    clinvar_sig: Optional[str] = None
    clinvar_review_stars: Optional[int] = Field(default=None, ge=0, le=4)
    clingen_expert_panel: bool = False
    gnomad_dataset: Optional[str] = None
    gnomad_global_af: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gnomad_max_pop_af: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gnomad_hom_count: Optional[int] = Field(default=None, ge=0)
    upstream_warning_flag: Optional[str] = None
    upstream_pathway_flag: Optional[str] = None
    is_known_driver_or_pgx: bool = False


class PathwayFlagOverride(BaseModel):
    """Records when Stage 2B refutes a false upstream commercial pathway/APM summary flag."""

    pathway_or_flag: str
    upstream_claimed_value: str
    overridden_value: str
    triggering_variant: str
    caller_filter: str
    rationale: str


class CnvExpressionInput(BaseModel):
    """Input CNV + paired RNA expression record for Stage 2B cross-check."""

    gene: str
    copy_number: float
    call_type: Literal["AMP", "GAIN", "NEUTRAL", "LOSS", "HOMDEL"] = "AMP"
    rna_value: float
    rna_metric_unit: Literal["TPM", "log2_TPM", "log2_TPM_plus_1", "FPKM"] = "TPM"
    source_pipeline: str = "salmon_gencode_v44"
    gtex_normal_brain_tpm: Optional[float] = None
    pitched_drug_class: Optional[str] = None


class CnvExpressionAudit(BaseModel):
    """Cross-audit result of CNV amplification vs RNA expression."""

    gene: str
    copy_number: float
    rna_value: float
    rna_metric_unit: Literal["TPM", "log2_TPM", "log2_TPM_plus_1", "FPKM"]
    source_pipeline: str
    status: Literal["EXPRESSED_TARGET", "LOW_EXPRESSION_CAVEAT", "SILENT_NON_EXPRESSED"]
    blocks_targeted_therapy: bool
    transcriptome_record: TranscriptomeTargetRecord
    rationale: str


class VaccinePeptideCandidate(BaseModel):
    """Printed personalized vaccine peptide sequence to align against canonical UniProt."""

    peptide_id: str
    gene: str
    printed_sequence: str
    uniprot_accession: Optional[str] = None
    expected_mutation: Optional[str] = None  # e.g., "p.R132C" or "R132C"
    canonical_protein_sequence: Optional[str] = None


class PeptideAlignmentAudit(BaseModel):
    """Result of aligning a printed peptide-vaccine sequence against canonical UniProt."""

    peptide_id: str
    gene: str
    uniprot_accession: str
    printed_sequence: str
    canonical_matched_subsequence: Optional[str] = None
    start_residue_1b: Optional[int] = None
    end_residue_1b: Optional[int] = None
    edit_distance: int = Field(ge=0)
    status: Literal["EXACT_MATCH", "TYPO_OR_MISMATCH_DETECTED", "NO_REFERENCE_ALIGNMENT"]
    discrepancy_summary: Optional[str] = None
    recommended_action_type: Literal["NONE", "GMP_COA_VERIFICATION"]
    assumes_compounding_error: bool = False
    clinical_guidance: str


class DeterministicForensicFlag(BaseModel):
    """Generalizable deterministic Stage 2/3 forensic detector output (usable by pipeline & case-query)."""

    flag_code: Literal[
        "REF_MINOR_ALLELE_ARTIFACT",
        "SUSPECTED_RETROCOPY_PSV",
        "ISOFORM_EXON_SILENCING_SPLIT",
        "PARALOG_MAPQ_CROSSMAPPING",
        "CLINGEN_EXPERT_BENIGN_OVERRIDE",
    ]
    gene: str
    locus_or_variant: str = ""
    severity: Literal["HIGH", "MEDIUM", "INFO"] = "HIGH"
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    recommended_action: str


class LocalOmicsForensicsReport(BaseModel):
    """Combined Stage 2B local multi-omic forensics report."""

    verified_variants: list[VerifiedVariant] = Field(default_factory=list)
    transcriptome_targets: list[TranscriptomeTargetRecord] = Field(default_factory=list)
    ruled_out: list[dict[str, str]] = Field(default_factory=list)
    pathway_flag_overrides: list[PathwayFlagOverride] = Field(default_factory=list)
    cnv_audits: list[CnvExpressionAudit] = Field(default_factory=list)
    peptide_audits: list[PeptideAlignmentAudit] = Field(default_factory=list)
    deterministic_forensic_flags: list[DeterministicForensicFlag] = Field(default_factory=list)


def has_artifact_filter_token(caller_filter: str) -> list[str]:
    """Return any Mutect2/somatic artifact tokens present in `caller_filter`."""
    flt_low = (caller_filter or "").strip().lower()
    if not flt_low or flt_low == "pass":
        return []
    tokens = [t.strip() for t in re.split(r"[;,\s]+", flt_low) if t.strip()]
    matched: list[str] = []
    for bad in MUTECT2_ARTIFACT_TOKENS:
        if any(bad in tok for tok in tokens) or bad in flt_low:
            matched.append(bad)
    return matched


def _clean_vid(vid: Optional[str]) -> str:
    if not vid:
        return ""
    return re.sub(r"^(?:VID|VCV|ClinVar)[:\s#]*", "", vid.strip(), flags=re.IGNORECASE).lstrip("0") or "0"


def _is_clinvar_benign_sig(clinvar_sig: Optional[str]) -> bool:
    """Return True strictly for Benign / Likely benign ClinVar significance (never Conflicting/VUS/Pathogenic)."""
    sig_low = (clinvar_sig or "").strip().lower()
    if not sig_low:
        return False
    if any(tok in sig_low for tok in ("conflicting", "uncertain", "vus", "pathogenic")):
        return False
    return sig_low in {"benign", "likely benign", "benign/likely benign"} or bool(
        re.search(r"\b(?:likely\s+)?benign\b", sig_low)
    )


def _is_clinvar_pathogenic_sig(clinvar_sig: Optional[str]) -> bool:
    """Return True strictly for Pathogenic / Likely pathogenic ClinVar significance (never Conflicting/VUS/Benign)."""
    sig_low = (clinvar_sig or "").strip().lower()
    if not sig_low:
        return False
    if any(
        tok in sig_low
        for tok in (
            "conflicting",
            "uncertain",
            "vus",
            "benign",
            "not pathogenic",
            "non-pathogenic",
            "nonpathogenic",
        )
    ):
        return False
    return bool(re.search(r"\b(?:likely\s+)?pathogenic\b", sig_low))


def _parse_bool_flag(raw: Any) -> bool:
    """Parse boolean VCF INFO values safely (so string 'false'/'0' evaluates to False)."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return math.isfinite(float(raw)) and raw != 0
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "y", "t"}
    return False


def _lookup_clingen_expert_benign(
    cand: VariantAuditCandidate,
    *,
    clingen_benign_overrides: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    config_path: Optional[Path | str] = None,
) -> tuple[bool, str, Optional[str]]:
    """Check ClinGen Expert Panel Benign precedence, returning `(matched, description, cache_vid)`."""
    is_benign_sig = _is_clinvar_benign_sig(cand.clinvar_sig)
    is_pathogenic_sig = _is_clinvar_pathogenic_sig(cand.clinvar_sig)
    has_live_expert_review = cand.clingen_expert_panel or (cand.clinvar_review_stars or 0) >= 3

    # Precedence 1: Live / explicit ClinVar expert-panel adjudication ALWAYS wins
    if has_live_expert_review and is_pathogenic_sig:
        return False, "", None
    if cand.clingen_expert_panel and is_benign_sig:
        return True, f"ClinGen Expert Panel {cand.clinvar_sig}", cand.clinvar_vid
    if (cand.clinvar_review_stars or 0) >= 3 and is_benign_sig:
        return True, f"ClinVar {cand.clinvar_review_stars}-star Expert Panel {cand.clinvar_sig}", cand.clinvar_vid

    # Precedence 2 & 3: Config/caller overrides -> minimal built-in offline fallback cache
    cache = load_clingen_benign_clearances(config_path=config_path, overrides=clingen_benign_overrides)
    gene_u = cand.gene.strip().upper()
    vid_clean = _clean_vid(cand.clinvar_vid)
    if vid_clean and (gene_u, vid_clean) in cache:
        entry = cache[(gene_u, vid_clean)]
        return (
            True,
            f"{entry.get('panel', 'ClinGen Expert Panel')} ({entry.get('classification', 'Benign')}, VID {vid_clean})",
            vid_clean,
        )
    if (gene_u, cand.hgvs_c.strip()) in cache:
        entry = cache[(gene_u, cand.hgvs_c.strip())]
        vid_note = str(entry.get("clinvar_vid") or "").strip() or None
        return (
            True,
            f"{entry.get('panel', 'ClinGen Expert Panel')} ({entry.get('classification', 'Benign')}, VID {vid_note or ''})",
            vid_note,
        )

    return False, "", None


def _is_clingen_expert_benign(
    cand: VariantAuditCandidate,
    *,
    clingen_benign_overrides: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    config_path: Optional[Path | str] = None,
) -> tuple[bool, str]:
    """Check ClinGen Expert Panel Benign precedence (live ClinVar metadata > config overrides > offline cache)."""
    matched, desc, _ = _lookup_clingen_expert_benign(
        cand,
        clingen_benign_overrides=clingen_benign_overrides,
        config_path=config_path,
    )
    return matched, desc


def candidate_from_vcf_record(
    rec: VcfVariantRecord,
    *,
    grch38_coord: Optional[str] = None,
    ref_base_verified: bool = True,
    origin: Literal["somatic", "germline", "unknown"] = "somatic",
    sample_name: Optional[str] = None,
    upstream_pathway_flag: Optional[str] = None,
    upstream_warning_flag: Optional[str] = None,
) -> VariantAuditCandidate:
    """Convert a parsed `VcfVariantRecord` into a `VariantAuditCandidate` for Stage 2B auditing."""
    info = rec.info
    gene = str(info.get("GENE") or info.get("SYMBOL") or info.get("Gene") or "UNKNOWN")
    hgvs_c = str(info.get("HGVS_C") or info.get("HGVSc") or info.get("HGVSC") or f"g.{rec.pos}{rec.ref}>{rec.alt}")
    hgvs_p_raw = info.get("HGVS_P") or info.get("HGVSp") or info.get("HGVSP")
    hgvs_p = str(hgvs_p_raw) if hgvs_p_raw is not None else None

    coord_default = rec.coord_str
    resolved_ref_verified = ref_base_verified
    if grch38_coord:
        resolved_grch38 = grch38_coord
    elif rec.genome_build == "GRCh38":
        resolved_grch38 = (
            coord_default if rec.chrom.startswith("chr") else f"chr{rec.chrom}:{rec.pos}:{rec.ref}>{rec.alt}"
        )
    elif rec.genome_build == "GRCh37":
        try:
            lifted = liftover_coordinate(
                rec.chrom,
                rec.pos,
                rec.ref,
                rec.alt,
                source_build="GRCh37",
                target_build="GRCh38",
            )
            resolved_grch38 = lifted.target_coord
        except ValueError:
            # Never fabricate a GRCh38 coordinate by prepending "chr" to a GRCh37 position!
            resolved_grch38 = f"UNLIFTED_GRCh37:{coord_default}"
            resolved_ref_verified = False
    else:
        resolved_grch38 = (
            coord_default if rec.chrom.startswith("chr") else f"chr{rec.chrom}:{rec.pos}:{rec.ref}>{rec.alt}"
        )
    grch37_coord = coord_default if rec.genome_build == "GRCh37" else None

    sample_obj = None
    if sample_name and sample_name in rec.samples:
        sample_obj = rec.samples[sample_name]
    elif rec.samples:
        sample_obj = next(iter(rec.samples.values()))

    alt_dp: Optional[tuple[int, int]] = None
    gt: Optional[str] = None
    if sample_obj is not None:
        gt = sample_obj.gt
        if sample_obj.alt_ad is not None and sample_obj.dp is not None:
            alt_dp = (sample_obj.alt_ad, sample_obj.dp)

    # Read ONLY explicit gnomAD population frequency keys (never bare somatic INFO/AF)
    gnomad_af: Optional[float] = None
    for k in ("GNOMAD_AF", "gnomAD_AF", "AF_GNOMAD", "GNOMAD_GLOBAL_AF"):
        raw_v = info.get(k)
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
            val = float(raw_v)
            if math.isfinite(val) and 0.0 <= val <= 1.0:
                gnomad_af = val
                break

    # Read ONLY explicit gnomAD homozygote keys (never bare HOM)
    gnomad_hom: Optional[int] = None
    for k in ("GNOMAD_HOM", "gnomAD_HOM", "NHOMALT", "GNOMAD_NHOMALT"):
        raw_v = info.get(k)
        if isinstance(raw_v, int) and not isinstance(raw_v, bool) and raw_v >= 0:
            gnomad_hom = int(raw_v)
            break

    gnomad_dataset: Optional[str] = None
    if gnomad_af is not None or gnomad_hom is not None:
        gnomad_dataset = str(info.get("GNOMAD_DATASET") or "gnomAD v4.1")

    clinvar_vid = str(info["CLINVAR_VID"]) if "CLINVAR_VID" in info else None
    clinvar_sig = str(info["CLINVAR_SIG"]) if "CLINVAR_SIG" in info else None
    raw_stars = info.get("CLINVAR_STARS")
    clinvar_stars = (
        int(raw_stars)
        if isinstance(raw_stars, int) and not isinstance(raw_stars, bool) and 0 <= raw_stars <= 4
        else None
    )
    clingen_ep = _parse_bool_flag(info.get("CLINGEN_EXPERT_PANEL"))
    resolved_origin = str(info.get("ORIGIN") or origin).lower()
    if resolved_origin not in {"somatic", "germline", "unknown"}:
        resolved_origin = origin

    return VariantAuditCandidate(
        gene=gene,
        hgvs_c=hgvs_c,
        hgvs_p=hgvs_p,
        mane_transcript=str(info["MANE"]) if "MANE" in info else None,
        grch37_coord=grch37_coord,
        grch38_coord=resolved_grch38,
        ref_base_verified=resolved_ref_verified,
        origin=resolved_origin,  # type: ignore[arg-type]
        caller_filter=rec.filter_raw,
        genotype=gt,
        bam_dna_t_alt_dp=alt_dp if resolved_origin == "somatic" else None,
        bam_dna_n_alt_dp=alt_dp if resolved_origin == "germline" else None,
        clinvar_vid=clinvar_vid,
        clinvar_sig=clinvar_sig,
        clinvar_review_stars=clinvar_stars,
        clingen_expert_panel=clingen_ep,
        gnomad_dataset=gnomad_dataset,
        gnomad_global_af=gnomad_af,
        gnomad_hom_count=gnomad_hom,
        upstream_pathway_flag=upstream_pathway_flag or (str(info["UPSTREAM_FLAG"]) if "UPSTREAM_FLAG" in info else None),
        upstream_warning_flag=upstream_warning_flag,
    )


def audit_variant_candidate(
    cand: VariantAuditCandidate,
    *,
    ref_minor_af_cutoff: float = 0.80,
    retrocopy_psv_af_cutoff: float = 0.05,
    retrocopy_psv_hom_count: int = 0,
    clingen_benign_overrides: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    config_path: Optional[Path | str] = None,
) -> tuple[VerifiedVariant, Optional[dict[str, str]], Optional[PathwayFlagOverride]]:
    """Deterministically audit a single variant candidate under Stage 2B zero-trust rules."""
    variant_label = f"{cand.gene} {cand.hgvs_p or cand.hgvs_c}"

    # Ensure gnomad_dataset is always populated whenever any gnomAD field is present (contracts invariant)
    has_gnomad = any(
        x is not None
        for x in (cand.gnomad_global_af, cand.gnomad_max_pop_af, cand.gnomad_hom_count)
    )
    resolved_gnomad_dataset = (
        (cand.gnomad_dataset or "gnomAD v4.1") if has_gnomad else None
    )

    flt = cand.caller_filter.strip()
    flt_low = flt.lower()
    artifact_tokens = has_artifact_filter_token(flt)
    bam_rescued = (
        flt_low in {"no_call_bam_fallback", "bam_rescued"}
        and (cand.mapq_ge60_alt or 0) >= 3
        and cand.ref_base_verified
    )

    # Rule 1: Quarantine ANY non-PASS / artifact-token Mutect2 call (unless verified BAM rescue)
    if artifact_tokens or (flt != "PASS" and not bam_rescued):
        vv = VerifiedVariant(
            gene=cand.gene,
            hgvs_c=cand.hgvs_c,
            hgvs_p=cand.hgvs_p,
            mane_transcript=cand.mane_transcript,
            grch37_coord=cand.grch37_coord,
            grch38_coord=cand.grch38_coord,
            ref_base_verified=cand.ref_base_verified,
            origin=cand.origin,
            caller_filter=flt,
            bam_dna_n_alt_dp=cand.bam_dna_n_alt_dp,
            bam_dna_t_alt_dp=cand.bam_dna_t_alt_dp,
            bam_rna_t_alt_dp=cand.bam_rna_t_alt_dp,
            mapq_ge60_alt=cand.mapq_ge60_alt,
            strand_bias=cand.strand_bias,
            unique_frags=cand.unique_frags,
            clinvar_vid=cand.clinvar_vid,
            clinvar_sig=cand.clinvar_sig,
            clinvar_review_stars=cand.clinvar_review_stars,
            clingen_expert_override=False,
            gnomad_dataset=resolved_gnomad_dataset,
            gnomad_global_af=cand.gnomad_global_af,
            gnomad_max_pop_af=cand.gnomad_max_pop_af,
            gnomad_hom_count=cand.gnomad_hom_count,
            evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
            verdict="FALSE_POSITIVE_ARTIFACT",
        )
        override: Optional[PathwayFlagOverride] = None
        flag_note = ""
        if cand.upstream_pathway_flag:
            override = PathwayFlagOverride(
                pathway_or_flag=cand.upstream_pathway_flag,
                upstream_claimed_value="true",
                overridden_value="false",
                triggering_variant=variant_label,
                caller_filter=flt,
                rationale=(
                    f"Overrode upstream '{cand.upstream_pathway_flag}' flag: underlying variant "
                    f"{variant_label} failed raw caller FILTER='{flt}' ({', '.join(artifact_tokens) or 'non-PASS'})."
                ),
            )
            flag_note = f"; overrode upstream flag '{cand.upstream_pathway_flag}' -> false"

        ruled = {
            "candidate": variant_label,
            "gene": cand.gene,
            "reason_code": "NON_PASS_CALLER_ARTIFACT",
            "verdict": "FALSE_POSITIVE_ARTIFACT",
            "reason": (
                f"Quarantined non-PASS variant {variant_label} with raw caller FILTER='{flt}'"
                f"{flag_note}."
            ),
        }
        return vv, ruled, override

    # Rule 2: ClinGen Expert Panel Benign precedence -> FALSE_ALARM_CLEARANCE
    is_clingen_benign, clingen_desc, cache_vid = _lookup_clingen_expert_benign(
        cand,
        clingen_benign_overrides=clingen_benign_overrides,
        config_path=config_path,
    )
    if is_clingen_benign:
        hom_str = (
            f" ({cand.gnomad_hom_count:,} homozygotes in {resolved_gnomad_dataset})"
            if cand.gnomad_hom_count is not None
            else ""
        )
        vv = VerifiedVariant(
            gene=cand.gene,
            hgvs_c=cand.hgvs_c,
            hgvs_p=cand.hgvs_p,
            mane_transcript=cand.mane_transcript,
            grch37_coord=cand.grch37_coord,
            grch38_coord=cand.grch38_coord,
            ref_base_verified=cand.ref_base_verified,
            origin=cand.origin,
            caller_filter=flt,
            bam_dna_n_alt_dp=cand.bam_dna_n_alt_dp,
            bam_dna_t_alt_dp=cand.bam_dna_t_alt_dp,
            bam_rna_t_alt_dp=cand.bam_rna_t_alt_dp,
            mapq_ge60_alt=cand.mapq_ge60_alt,
            strand_bias=cand.strand_bias,
            unique_frags=cand.unique_frags,
            clinvar_vid=cand.clinvar_vid or cache_vid or None,
            clinvar_sig=cand.clinvar_sig or "Benign",
            clinvar_review_stars=cand.clinvar_review_stars if cand.clinvar_review_stars is not None else 3,
            clingen_expert_override=True,
            gnomad_dataset=resolved_gnomad_dataset,
            gnomad_global_af=cand.gnomad_global_af,
            gnomad_max_pop_af=cand.gnomad_max_pop_af,
            gnomad_hom_count=cand.gnomad_hom_count,
            evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
            verdict="FALSE_ALARM_CLEARANCE",
        )
        ruled = {
            "candidate": variant_label,
            "gene": cand.gene,
            "reason_code": "CLINGEN_EXPERT_PANEL_BENIGN",
            "verdict": "FALSE_ALARM_CLEARANCE",
            "reason": (
                f"Cleared false-alarm warning for {variant_label} under {clingen_desc}{hom_str}."
            ),
        }
        return vv, ruled, None

    # Rule 3: GRCh37 0/N reference-minor allele filter (AF > 0.80)
    effective_af = max(
        (x for x in (cand.gnomad_global_af, cand.gnomad_max_pop_af) if x is not None),
        default=None,
    )
    if effective_af is not None and effective_af > ref_minor_af_cutoff:
        vv = VerifiedVariant(
            gene=cand.gene,
            hgvs_c=cand.hgvs_c,
            hgvs_p=cand.hgvs_p,
            mane_transcript=cand.mane_transcript,
            grch37_coord=cand.grch37_coord,
            grch38_coord=cand.grch38_coord,
            ref_base_verified=cand.ref_base_verified,
            origin=cand.origin,
            caller_filter=flt,
            bam_dna_n_alt_dp=cand.bam_dna_n_alt_dp,
            bam_dna_t_alt_dp=cand.bam_dna_t_alt_dp,
            bam_rna_t_alt_dp=cand.bam_rna_t_alt_dp,
            mapq_ge60_alt=cand.mapq_ge60_alt,
            strand_bias=cand.strand_bias,
            unique_frags=cand.unique_frags,
            clinvar_vid=cand.clinvar_vid,
            clinvar_sig=cand.clinvar_sig,
            clinvar_review_stars=cand.clinvar_review_stars,
            clingen_expert_override=False,
            gnomad_dataset=resolved_gnomad_dataset,
            gnomad_global_af=cand.gnomad_global_af,
            gnomad_max_pop_af=cand.gnomad_max_pop_af,
            gnomad_hom_count=cand.gnomad_hom_count,
            evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
            verdict="BENIGN_OR_PARALOG_FILTERED",
        )
        ruled = {
            "candidate": variant_label,
            "gene": cand.gene,
            "reason_code": "GRCH37_REF_MINOR_ALLELE",
            "verdict": "BENIGN_OR_PARALOG_FILTERED",
            "reason": (
                f"Filtered GRCh37 0/N reference-minor allele {variant_label}: population AF="
                f"{effective_af:.4f} > {ref_minor_af_cutoff:.2f} ({resolved_gnomad_dataset})."
            ),
        }
        return vv, ruled, None

    # Rule 4: Retrocopy / processed-pseudogene paralog PSV filter (AF > 0.05 & hom == 0)
    if (
        effective_af is not None
        and effective_af > retrocopy_psv_af_cutoff
        and cand.gnomad_hom_count is not None
        and cand.gnomad_hom_count == retrocopy_psv_hom_count
    ):
        vv = VerifiedVariant(
            gene=cand.gene,
            hgvs_c=cand.hgvs_c,
            hgvs_p=cand.hgvs_p,
            mane_transcript=cand.mane_transcript,
            grch37_coord=cand.grch37_coord,
            grch38_coord=cand.grch38_coord,
            ref_base_verified=cand.ref_base_verified,
            origin=cand.origin,
            caller_filter=flt,
            bam_dna_n_alt_dp=cand.bam_dna_n_alt_dp,
            bam_dna_t_alt_dp=cand.bam_dna_t_alt_dp,
            bam_rna_t_alt_dp=cand.bam_rna_t_alt_dp,
            mapq_ge60_alt=cand.mapq_ge60_alt,
            strand_bias=cand.strand_bias,
            unique_frags=cand.unique_frags,
            clinvar_vid=cand.clinvar_vid,
            clinvar_sig=cand.clinvar_sig,
            clinvar_review_stars=cand.clinvar_review_stars,
            clingen_expert_override=False,
            gnomad_dataset=resolved_gnomad_dataset,
            gnomad_global_af=cand.gnomad_global_af,
            gnomad_max_pop_af=cand.gnomad_max_pop_af,
            gnomad_hom_count=cand.gnomad_hom_count,
            evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
            verdict="BENIGN_OR_PARALOG_FILTERED",
        )
        ruled = {
            "candidate": variant_label,
            "gene": cand.gene,
            "reason_code": "RETROCOPY_PARALOG_PSV",
            "verdict": "BENIGN_OR_PARALOG_FILTERED",
            "reason": (
                f"Filtered retrocopy paralog PSV {variant_label}: AF={effective_af:.4f} > "
                f"{retrocopy_psv_af_cutoff:.2f} with hom_count={cand.gnomad_hom_count} "
                f"(Hardy-Weinberg violation characteristic of processed-pseudogene mismapping)."
            ),
        }
        return vv, ruled, None

    # Rule 5: Unverified GRCh38 reference base cannot be promoted to actionable/hazard/VUS
    if not cand.ref_base_verified:
        vv = VerifiedVariant(
            gene=cand.gene,
            hgvs_c=cand.hgvs_c,
            hgvs_p=cand.hgvs_p,
            mane_transcript=cand.mane_transcript,
            grch37_coord=cand.grch37_coord,
            grch38_coord=cand.grch38_coord,
            ref_base_verified=False,
            origin=cand.origin,
            caller_filter=flt,
            bam_dna_n_alt_dp=cand.bam_dna_n_alt_dp,
            bam_dna_t_alt_dp=cand.bam_dna_t_alt_dp,
            bam_rna_t_alt_dp=cand.bam_rna_t_alt_dp,
            mapq_ge60_alt=cand.mapq_ge60_alt,
            strand_bias=cand.strand_bias,
            unique_frags=cand.unique_frags,
            clinvar_vid=cand.clinvar_vid,
            clinvar_sig=cand.clinvar_sig,
            clinvar_review_stars=cand.clinvar_review_stars,
            clingen_expert_override=False,
            gnomad_dataset=resolved_gnomad_dataset,
            gnomad_global_af=cand.gnomad_global_af,
            gnomad_max_pop_af=cand.gnomad_max_pop_af,
            gnomad_hom_count=cand.gnomad_hom_count,
            evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
            verdict="FALSE_POSITIVE_ARTIFACT",
        )
        ruled = {
            "candidate": variant_label,
            "gene": cand.gene,
            "reason_code": "REF_BASE_UNVERIFIED",
            "verdict": "FALSE_POSITIVE_ARTIFACT",
            "reason": f"Quarantined {variant_label}: GRCh38 ref_base_verified=False at {cand.grch38_coord}.",
        }
        return vv, ruled, None

    # Rule 6: Clean PASS (or verified BAM-rescued) variant classification
    is_benign = _is_clinvar_benign_sig(cand.clinvar_sig)
    is_pathogenic = _is_clinvar_pathogenic_sig(cand.clinvar_sig)

    if is_benign:
        vv = VerifiedVariant(
            gene=cand.gene,
            hgvs_c=cand.hgvs_c,
            hgvs_p=cand.hgvs_p,
            mane_transcript=cand.mane_transcript,
            grch37_coord=cand.grch37_coord,
            grch38_coord=cand.grch38_coord,
            ref_base_verified=True,
            origin=cand.origin,
            caller_filter=flt,
            bam_dna_n_alt_dp=cand.bam_dna_n_alt_dp,
            bam_dna_t_alt_dp=cand.bam_dna_t_alt_dp,
            bam_rna_t_alt_dp=cand.bam_rna_t_alt_dp,
            mapq_ge60_alt=cand.mapq_ge60_alt,
            strand_bias=cand.strand_bias,
            unique_frags=cand.unique_frags,
            clinvar_vid=cand.clinvar_vid,
            clinvar_sig=cand.clinvar_sig,
            clinvar_review_stars=cand.clinvar_review_stars,
            clingen_expert_override=False,
            gnomad_dataset=resolved_gnomad_dataset,
            gnomad_global_af=cand.gnomad_global_af,
            gnomad_max_pop_af=cand.gnomad_max_pop_af,
            gnomad_hom_count=cand.gnomad_hom_count,
            evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
            verdict="BENIGN_OR_PARALOG_FILTERED",
        )
        ruled = {
            "candidate": variant_label,
            "gene": cand.gene,
            "reason_code": "CLINVAR_BENIGN",
            "verdict": "BENIGN_OR_PARALOG_FILTERED",
            "reason": f"Filtered ClinVar {cand.clinvar_sig} variant {variant_label}.",
        }
        return vv, ruled, None

    if cand.origin == "germline":
        if is_pathogenic:
            verdict: Literal[
                "VERIFIED_ACTIONABLE",
                "VERIFIED_GERMLINE_HAZARD",
                "VUS_FRONTIER_CANDIDATE",
            ] = "VERIFIED_GERMLINE_HAZARD"
        elif cand.is_known_driver_or_pgx:
            verdict = "VERIFIED_ACTIONABLE"
        else:
            verdict = "VUS_FRONTIER_CANDIDATE"
    elif cand.origin == "somatic" or is_pathogenic or cand.is_known_driver_or_pgx or bam_rescued:
        verdict = "VERIFIED_ACTIONABLE"
    else:
        verdict = "VUS_FRONTIER_CANDIDATE"

    vv = VerifiedVariant(
        gene=cand.gene,
        hgvs_c=cand.hgvs_c,
        hgvs_p=cand.hgvs_p,
        mane_transcript=cand.mane_transcript,
        grch37_coord=cand.grch37_coord,
        grch38_coord=cand.grch38_coord,
        ref_base_verified=True,
        origin=cand.origin,
        caller_filter=flt,
        bam_dna_n_alt_dp=cand.bam_dna_n_alt_dp,
        bam_dna_t_alt_dp=cand.bam_dna_t_alt_dp,
        bam_rna_t_alt_dp=cand.bam_rna_t_alt_dp,
        mapq_ge60_alt=cand.mapq_ge60_alt,
        strand_bias=cand.strand_bias,
        unique_frags=cand.unique_frags,
        clinvar_vid=cand.clinvar_vid,
        clinvar_sig=cand.clinvar_sig,
        clinvar_review_stars=cand.clinvar_review_stars,
        clingen_expert_override=False,
        gnomad_dataset=resolved_gnomad_dataset,
        gnomad_global_af=cand.gnomad_global_af,
        gnomad_max_pop_af=cand.gnomad_max_pop_af,
        gnomad_hom_count=cand.gnomad_hom_count,
        evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        verdict=verdict,
    )
    return vv, None, None


def audit_cnv_against_rna_expression(
    cnv_inputs: Sequence[CnvExpressionInput],
    *,
    silent_tpm_threshold: float = 2.0,
    low_expression_tpm_threshold: float = 5.0,
) -> tuple[list[CnvExpressionAudit], list[TranscriptomeTargetRecord], list[dict[str, str]]]:
    """Cross-check CNV amplifications against RNA expression while isolating pipeline units.

    Blocks silent amplifications (e.g., `MET CN=3` at `1.15 TPM` -> `SILENT_NON_EXPRESSED`)
    by appending an explicit entry to `ruled_out[]`.
    """
    audits: list[CnvExpressionAudit] = []
    targets: list[TranscriptomeTargetRecord] = []
    ruled_out: list[dict[str, str]] = []

    for item in cnv_inputs:
        cn_finite = math.isfinite(item.copy_number)
        rna_finite = math.isfinite(item.rna_value)
        safe_cn = float(item.copy_number) if cn_finite else 0.0
        safe_rna = float(item.rna_value) if rna_finite else 0.0
        safe_gtex = (
            float(item.gtex_normal_brain_tpm)
            if item.gtex_normal_brain_tpm is not None and math.isfinite(item.gtex_normal_brain_tpm)
            else None
        )
        is_amplified = item.call_type in {"AMP", "GAIN"} or (cn_finite and item.copy_number >= 3.0)

        if not rna_finite:
            # Fail-closed on non-finite RNA values so NaN/Inf never promotes a target to EXPRESSED_TARGET
            if is_amplified:
                status: Literal["EXPRESSED_TARGET", "LOW_EXPRESSION_CAVEAT", "SILENT_NON_EXPRESSED"] = (
                    "SILENT_NON_EXPRESSED"
                )
                blocks = True
                drug_note = (
                    f" ({item.pitched_drug_class})"
                    if item.pitched_drug_class
                    else f" ({item.gene} inhibitor pitch blocked)"
                )
                rationale = (
                    f"{item.gene} CN={safe_cn:g} amplification has non-finite RNA expression "
                    f"({item.rna_value!r} {item.rna_metric_unit} in {item.source_pipeline}); "
                    f"fail-closed as transcriptionally unverified/silent{drug_note}."
                )
                ruled_out.append(
                    {
                        "candidate": item.pitched_drug_class or f"{item.gene}_inhibitor",
                        "gene": item.gene,
                        "status": "SILENT_NON_EXPRESSED",
                        "reason_code": "SILENT_NON_EXPRESSED",
                        "reason": rationale,
                    }
                )
            else:
                status = "LOW_EXPRESSION_CAVEAT"
                blocks = False
                rationale = (
                    f"{item.gene} CN={safe_cn:g} has non-finite RNA expression "
                    f"({item.rna_value!r} {item.rna_metric_unit} in {item.source_pipeline}); "
                    f"requires orthogonal IHC/RNA confirmation."
                )
        else:
            # Convert log2 scales strictly for silence-gating comparison without mutating source metric!
            if item.rna_metric_unit == "TPM":
                approx_tpm = safe_rna
            elif item.rna_metric_unit == "log2_TPM":
                clamped_exp = max(-100.0, min(100.0, safe_rna))
                approx_tpm = 2.0 ** clamped_exp
            elif item.rna_metric_unit == "log2_TPM_plus_1":
                clamped_exp = max(-100.0, min(100.0, safe_rna))
                approx_tpm = max(0.0, (2.0 ** clamped_exp) - 1.0)
            else:
                approx_tpm = safe_rna

            if is_amplified and approx_tpm <= silent_tpm_threshold:
                status = "SILENT_NON_EXPRESSED"
                blocks = True
                drug_note = (
                    f" ({item.pitched_drug_class})"
                    if item.pitched_drug_class
                    else f" ({item.gene} inhibitor pitch blocked)"
                )
                rationale = (
                    f"{item.gene} CN={safe_cn:g} amplification is transcriptionally silent "
                    f"({safe_rna:g} {item.rna_metric_unit} in {item.source_pipeline}; "
                    f"<= {silent_tpm_threshold:g} TPM cutoff){drug_note}."
                )
                ruled_out.append(
                    {
                        "candidate": item.pitched_drug_class or f"{item.gene}_inhibitor",
                        "gene": item.gene,
                        "status": "SILENT_NON_EXPRESSED",
                        "reason_code": "SILENT_NON_EXPRESSED",
                        "reason": rationale,
                    }
                )
            elif approx_tpm < low_expression_tpm_threshold:
                status = "LOW_EXPRESSION_CAVEAT"
                blocks = False
                rationale = (
                    f"{item.gene} CN={safe_cn:g} has low RNA expression "
                    f"({safe_rna:g} {item.rna_metric_unit} in {item.source_pipeline}); "
                    f"requires orthogonal IHC confirmation."
                )
            else:
                status = "EXPRESSED_TARGET"
                blocks = False
                rationale = (
                    f"{item.gene} shows expressed tumor RNA ({safe_rna:g} {item.rna_metric_unit} "
                    f"in {item.source_pipeline}, CN={safe_cn:g})."
                )

        rec = TranscriptomeTargetRecord(
            gene=item.gene,
            source_pipeline=item.source_pipeline,
            metric_unit=item.rna_metric_unit,
            value=safe_rna,
            gtex_normal_brain_tpm=safe_gtex,
            copy_number_context=f"CN={safe_cn:g}; {status} ({safe_rna:g} {item.rna_metric_unit})",
        )
        targets.append(rec)
        audits.append(
            CnvExpressionAudit(
                gene=item.gene,
                copy_number=safe_cn,
                rna_value=safe_rna,
                rna_metric_unit=item.rna_metric_unit,
                source_pipeline=item.source_pipeline,
                status=status,
                blocks_targeted_therapy=blocks,
                transcriptome_record=rec,
                rationale=rationale,
            )
        )

    return audits, targets, ruled_out


def _apply_expected_mutation(sequence: str, expected_mutation: Optional[str]) -> str:
    """Apply a 1-based missense mutation such as `p.R132C` / `p.Arg132Cys` onto a UniProt sequence."""
    if not expected_mutation:
        return sequence
    m = _HGVS_P_SUB_RE.match(expected_mutation.strip())
    if not m:
        return sequence
    wt_raw, pos_s, mut_raw = m.group(1), m.group(2), m.group(3)
    wt = _AA1_MAP.get(wt_raw, wt_raw).upper()
    mut = _AA1_MAP.get(mut_raw, mut_raw).upper()
    pos_1b = int(pos_s)
    idx = pos_1b - 1
    if 0 <= idx < len(sequence) and sequence[idx] == wt:
        return sequence[:idx] + mut + sequence[idx + 1 :]
    return sequence


def _damerau_levenshtein(a: str, b: str) -> int:
    """Compute Optimal String Alignment (Damerau-Levenshtein) distance handling adjacent transpositions."""
    la, lb = len(a), len(b)
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if (
                i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)
    return dp[la][lb]


def _describe_peptide_discrepancy(printed: str, canonical: str) -> str:
    """Produce a concise, exact human-readable diff between printed and canonical peptide sequences."""
    if len(printed) == len(canonical):
        # Check for adjacent transposition (e.g., DQDI vs QDQI)
        transpositions: list[str] = []
        substitutions: list[str] = []
        i = 0
        while i < len(printed):
            if printed[i] == canonical[i]:
                i += 1
                continue
            if (
                i + 1 < len(printed)
                and printed[i] == canonical[i + 1]
                and printed[i + 1] == canonical[i]
            ):
                transpositions.append(
                    f"transposition at pos {i + 1}-{i + 2}: printed '{printed[i:i+2]}' vs canonical '{canonical[i:i+2]}'"
                )
                i += 2
            else:
                substitutions.append(
                    f"pos {i + 1}: printed '{printed[i]}' vs canonical '{canonical[i]}'"
                )
                i += 1
        parts = [*transpositions, *substitutions]
        return "; ".join(parts) if parts else f"mismatch '{printed}' vs '{canonical}'"

    if len(printed) < len(canonical):
        missing_count = len(canonical) - len(printed)
        # Identify first diverging index
        i = 0
        while i < len(printed) and printed[i] == canonical[i]:
            i += 1
        missing_slice = canonical[i : i + missing_count]
        return (
            f"printed sequence ({len(printed)} aa) is missing {missing_count} residue(s) "
            f"'{missing_slice}' at local pos {i + 1} relative to canonical '{canonical}' ({len(canonical)} aa)"
        )

    extra_count = len(printed) - len(canonical)
    i = 0
    while i < len(canonical) and printed[i] == canonical[i]:
        i += 1
    extra_slice = printed[i : i + extra_count]
    return (
        f"printed sequence ({len(printed)} aa) contains {extra_count} extra residue(s) "
        f"'{extra_slice}' at local pos {i + 1} relative to canonical '{canonical}' ({len(canonical)} aa)"
    )


def _resolve_live_uniprot_sequence(
    uniprot_fetcher: Any,
    *,
    gene: str,
    accession: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Query an optional live UniProt fetcher callback or LiveBioEvidenceFetcher for canonical protein sequence."""
    if uniprot_fetcher is None:
        return None
    query_tok = (accession or gene or "").strip()
    if not query_tok:
        return None
    try:
        if callable(uniprot_fetcher):
            res = uniprot_fetcher(query_tok)
            if isinstance(res, tuple) and len(res) >= 2 and res[1]:
                return str(res[0]).strip(), re.sub(r"\s+", "", str(res[1]).strip().upper())
            if isinstance(res, Mapping) and res.get("sequence"):
                return (
                    str(res.get("accession") or query_tok).strip(),
                    re.sub(r"\s+", "", str(res["sequence"]).strip().upper()),
                )
        elif hasattr(uniprot_fetcher, "query"):
            payload = uniprot_fetcher.query("uniprot", query_tok, limit=1)
            if isinstance(payload, Mapping):
                seq = payload.get("sequence") or (
                    payload.get("entries", [{}])[0].get("sequence")
                    if isinstance(payload.get("entries"), list) and payload.get("entries")
                    else None
                )
                acc = payload.get("accession") or (
                    payload.get("entries", [{}])[0].get("accession")
                    if isinstance(payload.get("entries"), list) and payload.get("entries")
                    else query_tok
                )
                if isinstance(seq, str) and seq.strip():
                    return str(acc).strip(), re.sub(r"\s+", "", seq.strip().upper())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Live UniProt lookup failed for %s: %s", query_tok, exc)
        return None
    return None


def audit_vaccine_peptides_against_uniprot(
    peptides: Sequence[VaccinePeptideCandidate],
    *,
    uniprot_reference_map: Optional[Mapping[str, tuple[str, str]]] = None,
    uniprot_fetcher: Optional[Callable[[str], Optional[tuple[str, str]]] | Any] = None,
    config_path: Optional[Path | str] = None,
    max_typo_edit_distance: int = 3,
) -> list[PeptideAlignmentAudit]:
    """Align printed personalized vaccine peptide sequences against canonical UniProt proteins.

    Precedence:
      1. `pep.canonical_protein_sequence`
      2. Caller-supplied `uniprot_reference_map`
      3. Optional live `uniprot_fetcher` (live UniProt REST query)
      4. Config overrides in `config/oncology_multiomic.yaml` -> `offline_fallback_caches.uniprot_sequences`
      5. Minimal built-in offline fallback cache `CANONICAL_UNIPROT_SEQUENCES`

    Emits strictly neutral GMP Certificate of Analysis (CoA) verification guidance
    (`assumes_compounding_error=False`) rather than assuming a synthesis/compounding error.
    """
    caller_map: dict[str, tuple[str, str]] = {
        k.strip().upper(): (str(v[0]), re.sub(r"\s+", "", str(v[1]).strip().upper()))
        for k, v in (uniprot_reference_map or {}).items()
    }
    fallback_store: dict[str, tuple[str, str]] = load_uniprot_sequence_cache(config_path=config_path)

    audits: list[PeptideAlignmentAudit] = []

    for pep in peptides:
        printed = re.sub(r"\s+", "", pep.printed_sequence.strip().upper())
        gene_u = pep.gene.strip().upper()
        if not printed:
            audits.append(
                PeptideAlignmentAudit(
                    peptide_id=pep.peptide_id,
                    gene=pep.gene,
                    uniprot_accession=pep.uniprot_accession or "UNAVAILABLE",
                    printed_sequence="",
                    canonical_matched_subsequence=None,
                    start_residue_1b=None,
                    end_residue_1b=None,
                    edit_distance=0,
                    status="NO_REFERENCE_ALIGNMENT",
                    discrepancy_summary=f"Printed peptide sequence for {pep.peptide_id} is empty.",
                    recommended_action_type="GMP_COA_VERIFICATION",
                    assumes_compounding_error=False,
                    clinical_guidance=(
                        f"Printed peptide sequence for {pep.peptide_id} is blank; obtain the "
                        f"manufacturer GMP Certificate of Analysis (CoA) to verify the intended sequence."
                    ),
                )
            )
            continue
        if pep.canonical_protein_sequence:
            uniprot_acc = pep.uniprot_accession or "CUSTOM_UNIPROT"
            base_protein = re.sub(r"\s+", "", pep.canonical_protein_sequence.strip().upper())
        elif gene_u in caller_map:
            uniprot_acc, base_protein = caller_map[gene_u]
            if pep.uniprot_accession:
                uniprot_acc = pep.uniprot_accession
        else:
            live_hit = _resolve_live_uniprot_sequence(
                uniprot_fetcher,
                gene=pep.gene,
                accession=pep.uniprot_accession,
            )
            if live_hit is not None:
                uniprot_acc, base_protein = live_hit
                if pep.uniprot_accession:
                    uniprot_acc = pep.uniprot_accession
            elif gene_u in fallback_store:
                uniprot_acc, base_protein = fallback_store[gene_u]
                if pep.uniprot_accession:
                    uniprot_acc = pep.uniprot_accession
            else:
                audits.append(
                    PeptideAlignmentAudit(
                        peptide_id=pep.peptide_id,
                        gene=pep.gene,
                        uniprot_accession=pep.uniprot_accession or "UNAVAILABLE",
                        printed_sequence=printed,
                        canonical_matched_subsequence=None,
                        start_residue_1b=None,
                        end_residue_1b=None,
                        edit_distance=len(printed),
                        status="NO_REFERENCE_ALIGNMENT",
                        discrepancy_summary=f"No canonical UniProt reference sequence provided for {pep.gene}.",
                        recommended_action_type="GMP_COA_VERIFICATION",
                        assumes_compounding_error=False,
                        clinical_guidance=(
                            f"Obtain canonical UniProt sequence and manufacturer GMP Certificate of Analysis (CoA) "
                            f"to verify printed sequence for {pep.peptide_id}."
                        ),
                    )
                )
                continue

        # Build candidate reference protein(s): expected mutant protein first (if specified), plus WT
        candidate_proteins: list[str] = []
        mut_protein = _apply_expected_mutation(base_protein, pep.expected_mutation)
        candidate_proteins.append(mut_protein)
        if mut_protein != base_protein:
            candidate_proteins.append(base_protein)

        # 1. Exact substring match check
        exact_hit: Optional[tuple[int, int, str]] = None
        for prot in candidate_proteins:
            idx = prot.find(printed)
            if idx != -1:
                exact_hit = (idx + 1, idx + len(printed), printed)
                break

        if exact_hit is not None:
            audits.append(
                PeptideAlignmentAudit(
                    peptide_id=pep.peptide_id,
                    gene=pep.gene,
                    uniprot_accession=uniprot_acc,
                    printed_sequence=printed,
                    canonical_matched_subsequence=exact_hit[2],
                    start_residue_1b=exact_hit[0],
                    end_residue_1b=exact_hit[1],
                    edit_distance=0,
                    status="EXACT_MATCH",
                    discrepancy_summary=None,
                    recommended_action_type="NONE",
                    assumes_compounding_error=False,
                    clinical_guidance=(
                        f"{pep.peptide_id} matches canonical {pep.gene} ({uniprot_acc}) "
                        f"residues {exact_hit[0]}-{exact_hit[1]} exactly."
                    ),
                )
            )
            continue

        # 2. Best local sliding-window alignment: prioritize exact length L before L+/-1, L+/-2
        best_dist = 10**9
        best_start_1b = 1
        best_subseq = ""
        plen = len(printed)
        win_lengths = [
            w for w in dict.fromkeys(max(1, plen + d) for d in (0, -1, 1, -2, 2)) if w >= 1
        ]

        for prot in candidate_proteins:
            for wlen in win_lengths:
                if wlen > len(prot):
                    continue
                for start in range(0, len(prot) - wlen + 1):
                    sub = prot[start : start + wlen]
                    dist = _damerau_levenshtein(printed, sub)
                    if dist < best_dist:
                        best_dist = dist
                        best_start_1b = start + 1
                        best_subseq = sub
                        if best_dist == 1:
                            break
                if best_dist == 1:
                    break
            if best_dist == 1:
                break

        if best_dist <= max_typo_edit_distance and best_subseq:
            diff_desc = _describe_peptide_discrepancy(printed, best_subseq)
            end_1b = best_start_1b + len(best_subseq) - 1
            audits.append(
                PeptideAlignmentAudit(
                    peptide_id=pep.peptide_id,
                    gene=pep.gene,
                    uniprot_accession=uniprot_acc,
                    printed_sequence=printed,
                    canonical_matched_subsequence=best_subseq,
                    start_residue_1b=best_start_1b,
                    end_residue_1b=end_1b,
                    edit_distance=best_dist,
                    status="TYPO_OR_MISMATCH_DETECTED",
                    discrepancy_summary=(
                        f"{pep.peptide_id} ({pep.gene}, {uniprot_acc} aa {best_start_1b}-{end_1b}, "
                        f"edit_distance={best_dist}): {diff_desc}"
                    ),
                    recommended_action_type="GMP_COA_VERIFICATION",
                    assumes_compounding_error=False,
                    clinical_guidance=(
                        f"Printed sequence discrepancy detected for {pep.peptide_id} relative to canonical "
                        f"{pep.gene} ({uniprot_acc} residues {best_start_1b}-{end_1b}). Request the "
                        f"manufacturer GMP Certificate of Analysis (CoA) and MS/HPLC release record to "
                        f"verify whether this reflects a printed-report typographical discrepancy versus "
                        f"synthesized lot sequence; do not assume a compounding error prior to CoA review."
                    ),
                )
            )
        else:
            audits.append(
                PeptideAlignmentAudit(
                    peptide_id=pep.peptide_id,
                    gene=pep.gene,
                    uniprot_accession=uniprot_acc,
                    printed_sequence=printed,
                    canonical_matched_subsequence=best_subseq or None,
                    start_residue_1b=best_start_1b if best_subseq else None,
                    end_residue_1b=(best_start_1b + len(best_subseq) - 1) if best_subseq else None,
                    edit_distance=best_dist if best_subseq else plen,
                    status="NO_REFERENCE_ALIGNMENT",
                    discrepancy_summary=(
                        f"{pep.peptide_id} did not align within edit distance <= {max_typo_edit_distance} "
                        f"to canonical {pep.gene} ({uniprot_acc})."
                    ),
                    recommended_action_type="GMP_COA_VERIFICATION",
                    assumes_compounding_error=False,
                    clinical_guidance=(
                        f"Sequence for {pep.peptide_id} did not match canonical {pep.gene} ({uniprot_acc}); "
                        f"request the manufacturer GMP Certificate of Analysis (CoA) and isoform mapping "
                        f"to verify the intended antigen sequence without assuming a compounding error."
                    ),
                )
            )

    return audits


_INDEL_OR_FRAMESHIFT_RE = re.compile(
    r"(?:fs|del|ins|dup|indel|frameshift|shift)",
    re.IGNORECASE,
)


def _looks_like_indel_or_frameshift(variant: str) -> bool:
    s = (variant or "").strip()
    if not s:
        return True
    if _INDEL_OR_FRAMESHIFT_RE.search(s):
        return True
    # Check coord style like 12-104373728-G-GA or chr12:104373728:G>GA or _G_GA
    m = re.search(r"([ACGTacgt]+)[:\->/_]([ACGTacgt]+)$", s)
    if m and len(m.group(1)) != len(m.group(2)):
        return True
    return False


def detect_ref_minor_allele_artifact(
    *,
    gene: str,
    variant: str = "",
    gnomad_af: Optional[float] = None,
    genotype: Optional[str] = None,
    dna_n_ref_alt: Optional[tuple[int, int]] = None,
    origin: str = "germline",
    af_cutoff: float = 0.80,
) -> Optional[DeterministicForensicFlag]:
    """Detect germline 0/N or homozygous-alt reference-minor allele artifacts (`gnomAD AF > 0.80`)."""
    orig = (origin or "germline").strip().lower()
    if orig not in {"germline", "unknown", ""}:
        return None
    if (
        gnomad_af is None
        or isinstance(gnomad_af, bool)
        or not math.isfinite(float(gnomad_af))
        or gnomad_af <= af_cutoff
    ):
        return None

    gt_norm = (genotype or "").strip().lower()
    if gt_norm in {"0/0", "0|0", "hom_ref"}:
        return None
    if dna_n_ref_alt is not None:
        ref_reads, alt_reads = int(dna_n_ref_alt[0]), int(dna_n_ref_alt[1])
        if alt_reads <= 0:
            return None
        is_zero_over_n = ref_reads == 0 and alt_reads > 0
    else:
        is_zero_over_n = False

    is_hom_alt = gt_norm in {"1/1", "1|1", "hom", "hom_alt", "homozygous"} or is_zero_over_n
    if genotype is not None and not is_hom_alt and not is_zero_over_n:
        # Still require either 0/N or homozygous-alt (or unspecified genotype)
        if gt_norm not in {"", "0/n"}:
            return None

    return DeterministicForensicFlag(
        flag_code="REF_MINOR_ALLELE_ARTIFACT",
        gene=gene.strip(),
        locus_or_variant=variant.strip(),
        severity="HIGH",
        summary=(
            f"Germline reference-minor allele artifact in {gene} {variant}: "
            f"gnomAD AF={gnomad_af:.4f} (> {af_cutoff:.2f})"
            + (f", dna_N={dna_n_ref_alt[0]}/{dna_n_ref_alt[1]}" if dna_n_ref_alt else "")
            + (f", genotype={genotype}" if genotype else "")
            + "."
        ),
        metrics={
            "gnomad_af": round(float(gnomad_af), 6),
            "af_cutoff": af_cutoff,
            "genotype": genotype,
            "dna_n_ref_alt": list(dna_n_ref_alt) if dna_n_ref_alt is not None else None,
        },
        recommended_action=(
            "Verify reference allele on GRCh38 and population allele frequency; do not report a "
            "reference-minor allele (AF > 0.80) as a pathogenic germline mutation."
        ),
    )


def detect_retrocopy_psv(
    *,
    gene: str,
    variant: str = "",
    gnomad_af: Optional[float] = None,
    homozygote_count: Optional[int] = None,
    allele_number: Optional[int] = None,
    is_indel_or_frameshift: Optional[bool] = None,
    origin: str = "germline",
    af_cutoff: float = 0.05,
    min_an: int = 10_000,
) -> Optional[DeterministicForensicFlag]:
    """Detect germline indel/frameshift retrocopy/paralog PSVs (`AF > 0.05`, `hom == 0`, `AN >= 10,000`)."""
    orig = (origin or "germline").strip().lower()
    if orig not in {"germline", "unknown", ""}:
        return None
    if is_indel_or_frameshift is False:
        return None
    if is_indel_or_frameshift is None and variant and not _looks_like_indel_or_frameshift(variant):
        return None
    if (
        gnomad_af is None
        or isinstance(gnomad_af, bool)
        or not math.isfinite(float(gnomad_af))
        or gnomad_af <= af_cutoff
    ):
        return None
    if homozygote_count is None or isinstance(homozygote_count, bool) or int(homozygote_count) != 0:
        return None
    if allele_number is not None and int(allele_number) < min_an:
        return None

    return DeterministicForensicFlag(
        flag_code="SUSPECTED_RETROCOPY_PSV",
        gene=gene.strip(),
        locus_or_variant=variant.strip(),
        severity="HIGH",
        summary=(
            f"Suspected retrocopy / processed-pseudogene PSV in {gene} {variant}: "
            f"germline indel/frameshift with gnomAD AF={gnomad_af:.4f} (> {af_cutoff:.2f}), "
            f"homozygote_count=0"
            + (f", AN={int(allele_number):,}" if allele_number is not None else "")
            + " (severe Hardy-Weinberg excess heterozygosity)."
        ),
        metrics={
            "gnomad_af": round(float(gnomad_af), 6),
            "homozygote_count": 0,
            "allele_number": int(allele_number) if allele_number is not None else None,
            "af_cutoff": af_cutoff,
            "min_an": min_an,
        },
        recommended_action=(
            "Require spliced RNA junction validation before calling as a real germline frameshift; "
            "never classify a suspected retrocopy PSV as a pathogenic germline loss-of-function variant."
        ),
    )


def detect_isoform_exon_depth_split(
    *,
    gene: str,
    isoform_first_exons: Optional[Sequence[Mapping[str, Any]]] = None,
    locus_data: Optional[Mapping[str, Any]] = None,
    silenced_max_depth: float = 0.5,
    expressed_min_depth: float = 5.0,
) -> Optional[DeterministicForensicFlag]:
    """Flag genes where one alternative first exon has `< 0.5x` RNA depth & `0` splice junctions
    while another isoform's alternative first exon has `>= 5.0x` RNA depth.
    """
    candidates: list[dict[str, Any]] = []

    if isoform_first_exons is not None:
        for idx, item in enumerate(isoform_first_exons):
            if not isinstance(item, Mapping):
                continue
            depth_raw = item.get("rna_depth") if item.get("rna_depth") is not None else item.get("rna_mean_depth")
            if depth_raw is None:
                continue
            junc_raw = (
                item.get("splice_junctions")
                if item.get("splice_junctions") is not None
                else item.get("junction_reads", 0)
            )
            candidates.append(
                {
                    "isoform": str(item.get("isoform") or item.get("transcript") or f"isoform_{idx + 1}"),
                    "rna_depth": float(depth_raw),
                    "splice_junctions": int(junc_raw or 0),
                    "start": item.get("start"),
                    "end": item.get("end"),
                }
            )
    elif isinstance(locus_data, Mapping):
        tx_map = locus_data.get("transcript_exon_dna_rna_depths")
        junc_block = locus_data.get("rna_splice_junctions")
        top_juncs = (
            junc_block.get("top_junctions")
            if isinstance(junc_block, Mapping) and isinstance(junc_block.get("top_junctions"), list)
            else []
        )
        if isinstance(tx_map, Mapping):
            for tx_name, exons in tx_map.items():
                if not isinstance(exons, list):
                    continue
                ex1 = next(
                    (
                        e
                        for e in exons
                        if isinstance(e, Mapping) and int(e.get("tx_exon_num") or 0) == 1
                    ),
                    None,
                )
                if ex1 is None or ex1.get("rna_mean_depth") is None:
                    continue
                ex_start = ex1.get("start")
                ex_end = ex1.get("end")
                junc_reads = 0
                if isinstance(ex_start, int) and isinstance(ex_end, int):
                    for j in top_juncs:
                        if not isinstance(j, Mapping):
                            continue
                        istart = j.get("intron_start1")
                        iend = j.get("intron_end1")
                        jreads = int(j.get("reads") or 0)
                        if isinstance(istart, int) and abs(istart - (ex_end + 1)) <= 2:
                            junc_reads += jreads
                        elif isinstance(iend, int) and abs(iend - (ex_start - 1)) <= 2:
                            junc_reads += jreads
                candidates.append(
                    {
                        "isoform": str(tx_name),
                        "rna_depth": float(ex1["rna_mean_depth"]),
                        "splice_junctions": junc_reads,
                        "start": ex_start,
                        "end": ex_end,
                    }
                )

    if len(candidates) < 2:
        return None

    def _intervals_overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
        sa, ea, sb, eb = a.get("start"), a.get("end"), b.get("start"), b.get("end")
        if all(isinstance(v, int) for v in (sa, ea, sb, eb)):
            return not (ea < sb or eb < sa)
        return a["isoform"] == b["isoform"]

    silenced = [
        c
        for c in candidates
        if c["rna_depth"] < silenced_max_depth and c["splice_junctions"] == 0
    ]
    expressed = [c for c in candidates if c["rna_depth"] >= expressed_min_depth]

    matched_pair: Optional[tuple[dict[str, Any], dict[str, Any]]] = None
    for s_item in sorted(silenced, key=lambda x: x["rna_depth"]):
        for e_item in sorted(expressed, key=lambda x: x["rna_depth"], reverse=True):
            if not _intervals_overlap(s_item, e_item):
                matched_pair = (s_item, e_item)
                break
        if matched_pair is not None:
            break

    if matched_pair is None:
        return None

    s_item, e_item = matched_pair
    return DeterministicForensicFlag(
        flag_code="ISOFORM_EXON_SILENCING_SPLIT",
        gene=gene.strip(),
        locus_or_variant=f"{s_item['isoform']} vs {e_item['isoform']}",
        severity="HIGH",
        summary=(
            f"Alternative first-exon RNA silencing split in {gene}: "
            f"{s_item['isoform']} exon 1 has {s_item['rna_depth']:.2f}x RNA depth with 0 splice junctions, "
            f"whereas {e_item['isoform']} exon 1 remains expressed at {e_item['rna_depth']:.2f}x "
            f"({e_item['splice_junctions']} splice junction reads)."
        ),
        metrics={
            "silenced_isoform": s_item["isoform"],
            "silenced_rna_depth": s_item["rna_depth"],
            "silenced_splice_junctions": s_item["splice_junctions"],
            "expressed_isoform": e_item["isoform"],
            "expressed_rna_depth": e_item["rna_depth"],
            "expressed_splice_junctions": e_item["splice_junctions"],
            "silenced_max_depth_threshold": silenced_max_depth,
            "expressed_min_depth_threshold": expressed_min_depth,
        },
        recommended_action=(
            "Evaluate isoform-selective promoter methylation or epigenetic silencing via orthogonal "
            "DNA methylation profiling rather than assuming biallelic gene-wide deletion."
        ),
    )


def detect_paralog_mapq_drop(
    *,
    gene: str,
    locus: str = "",
    alt_allele: Optional[str] = None,
    alt_mq_lt60: Optional[int] = None,
    alt_mq_ge60: Optional[int] = None,
    by_mapq: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ref_allele: Optional[str] = None,
    min_low_mq_alt: int = 3,
) -> Optional[DeterministicForensicFlag]:
    """Flag clinical/PGx loci where `alt(MQ<60) >= 3` and `alt(MQ>=60) == 0` (`PARALOG_MAPQ_CROSSMAPPING`)."""
    if alt_mq_lt60 is not None and alt_mq_ge60 is not None:
        low_cnt = int(alt_mq_lt60)
        high_cnt = int(alt_mq_ge60)
        if low_cnt >= min_low_mq_alt and high_cnt == 0:
            al_label = alt_allele or "ALT"
            return DeterministicForensicFlag(
                flag_code="PARALOG_MAPQ_CROSSMAPPING",
                gene=gene.strip(),
                locus_or_variant=f"{locus} ({al_label})".strip(),
                severity="HIGH",
                summary=(
                    f"Paralog MAPQ cross-mapping artifact at {gene} {locus} allele '{al_label}': "
                    f"{low_cnt} alt reads at MQ<60 vs 0 alt reads at MQ>=60."
                ),
                metrics={
                    "locus": locus,
                    "alt_allele": al_label,
                    "alt_mq_lt60": low_cnt,
                    "alt_mq_ge60": high_cnt,
                },
                recommended_action=(
                    "Do not assign a clinical/PGx star allele from MQ<60 reads alone; confirm with "
                    "CLIA clinical PGx assay using paralog-specific primers/long-read phasing."
                ),
            )
        return None

    if not isinstance(by_mapq, Mapping):
        return None

    high_counts: dict[str, int] = {}
    low_counts: dict[str, int] = {}
    for bucket_name, allele_map in by_mapq.items():
        if not isinstance(allele_map, Mapping):
            continue
        b_norm = str(bucket_name).strip().lower().replace(" ", "")
        is_high = ">=60" in b_norm or "ge60" in b_norm or "high" in b_norm
        is_low = (
            "<60" in b_norm
            or "lt60" in b_norm
            or "<20" in b_norm
            or "20-59" in b_norm
            or "low" in b_norm
        ) and not is_high
        if not (is_high or is_low):
            continue
        target = high_counts if is_high else low_counts
        for al, cnt in allele_map.items():
            if isinstance(cnt, (int, float)) and not isinstance(cnt, bool) and math.isfinite(float(cnt)):
                al_str = str(al)
                target[al_str] = target.get(al_str, 0) + int(cnt)

    if not low_counts:
        return None

    resolved_ref = ref_allele
    if not resolved_ref:
        if high_counts:
            resolved_ref = max(high_counts, key=lambda k: high_counts[k])
        else:
            resolved_ref = max(low_counts, key=lambda k: low_counts[k])

    candidate_alleles = [alt_allele] if alt_allele else sorted(low_counts, key=lambda k: low_counts[k], reverse=True)
    for al in candidate_alleles:
        if not al or al == resolved_ref:
            continue
        low_cnt = int(low_counts.get(al, 0))
        high_cnt = int(high_counts.get(al, 0))
        if low_cnt >= min_low_mq_alt and high_cnt == 0:
            return DeterministicForensicFlag(
                flag_code="PARALOG_MAPQ_CROSSMAPPING",
                gene=gene.strip(),
                locus_or_variant=f"{locus} ({resolved_ref}>{al})".strip(),
                severity="HIGH",
                summary=(
                    f"Paralog MAPQ cross-mapping artifact at {gene} {locus} ({resolved_ref}>{al}): "
                    f"{low_cnt} alt reads at MQ<60 vs 0 alt reads at MQ>=60 "
                    f"(ref '{resolved_ref}' has {high_counts.get(resolved_ref, 0)} MQ>=60 reads)."
                ),
                metrics={
                    "locus": locus,
                    "ref_allele": resolved_ref,
                    "alt_allele": al,
                    "alt_mq_lt60": low_cnt,
                    "alt_mq_ge60": high_cnt,
                    "ref_mq_ge60": int(high_counts.get(resolved_ref, 0)),
                },
                recommended_action=(
                    "Do not call a star allele or clinical variant solely from MQ<60 reads; "
                    "verify via CLIA paralog-resolved clinical assay."
                ),
            )
    return None


def detect_clingen_expert_benign(
    *,
    gene: str,
    variant: str = "",
    clinvar_sig: Optional[str] = None,
    clinvar_review_status: Optional[str] = None,
    clinvar_review_stars: Optional[int] = None,
    clinvar_vid: Optional[str] = None,
    gnomad_hom_count: Optional[int] = None,
    gnomad_af: Optional[float] = None,
    upstream_warning_flag: Optional[str] = None,
) -> Optional[DeterministicForensicFlag]:
    """Flag automated warnings overridden by ClinVar Expert Panel Benign adjudication."""
    sig_low = (clinvar_sig or "").strip().lower()
    is_benign = sig_low in {"benign", "likely benign", "benign/likely benign"}
    if not is_benign:
        return None

    rev_low = (clinvar_review_status or "").strip().lower()
    is_expert_panel = (
        "reviewed by expert panel" in rev_low
        or "practice guideline" in rev_low
        or (clinvar_review_stars is not None and int(clinvar_review_stars) >= 3)
    )
    if not is_expert_panel:
        return None

    vid_clean = _clean_vid(clinvar_vid) if clinvar_vid else ""
    hom_note = f", {int(gnomad_hom_count):,} gnomAD homozygotes" if gnomad_hom_count is not None else ""
    af_note = f", AF={gnomad_af:.4f}" if gnomad_af is not None else ""
    warn_note = f" (overrides automated warning: {upstream_warning_flag})" if upstream_warning_flag else ""
    return DeterministicForensicFlag(
        flag_code="CLINGEN_EXPERT_BENIGN_OVERRIDE",
        gene=gene.strip(),
        locus_or_variant=variant.strip() or (f"ClinVar:{vid_clean}" if vid_clean else ""),
        severity="HIGH",
        summary=(
            f"ClinGen/ClinVar Expert Panel Benign override for {gene} {variant}: "
            f"ClinVar '{clinvar_sig}' ('{clinvar_review_status or '3+ star expert panel'}'"
            + (f", VID {vid_clean}" if vid_clean else "")
            + f"{af_note}{hom_note}){warn_note}."
        ),
        metrics={
            "clinvar_vid": vid_clean or None,
            "clinvar_sig": clinvar_sig,
            "clinvar_review_status": clinvar_review_status,
            "clinvar_review_stars": clinvar_review_stars,
            "gnomad_hom_count": gnomad_hom_count,
            "gnomad_af": gnomad_af,
            "upstream_warning_flag": upstream_warning_flag,
        },
        recommended_action=(
            "Override automated pathogenicity/PGx warning; document benign expert-panel clearance "
            "and avoid unnecessary contraindications or surveillance."
        ),
    )


def align_vaccine_peptides_against_uniprot(
    peptides: Sequence[VaccinePeptideCandidate | Mapping[str, Any]],
    *,
    uniprot_reference_map: Optional[Mapping[str, tuple[str, str]]] = None,
    uniprot_fetcher: Optional[Callable[[str], Optional[tuple[str, str]]] | Any] = None,
    config_path: Optional[Path | str] = None,
    max_typo_edit_distance: int = 3,
) -> list[PeptideAlignmentAudit]:
    """Clean helper callable from `case-query --action peptide_check` and pipeline Stage 2B.

    Accepts typed `VaccinePeptideCandidate` objects OR neutral dict records (including
    `raw_bam_metrics_neutral.json["peptide_alignment_measurements"]`), flagging length and
    character mismatches strictly as neutral GMP Certificate of Analysis (CoA) verification checks.
    """
    normalized: list[VaccinePeptideCandidate] = []
    for idx, item in enumerate(peptides, start=1):
        if isinstance(item, VaccinePeptideCandidate):
            normalized.append(item)
            continue
        if not isinstance(item, Mapping):
            continue
        gene = str(item.get("gene") or "UNKNOWN").strip()
        entry_num = item.get("entry_number")
        pid = str(
            item.get("peptide_id")
            or item.get("peptide_name")
            or (f"{gene} #{entry_num}" if entry_num is not None else f"{gene}_peptide_{idx}")
        ).strip()
        printed = str(
            item.get("printed_sequence")
            or item.get("document_printed_sequence")
            or item.get("sequence")
            or ""
        ).strip()
        if not printed:
            continue
        uniprot_acc = item.get("uniprot_accession")
        expected_mut = item.get("expected_mutation") or item.get("substitution_applied")
        canonical_prot = item.get("canonical_protein_sequence")
        # If no full protein sequence is provided and gene is not in offline/config/caller maps,
        # allow comparing directly against an explicit `uniprot_substituted_sequence` window.
        gene_u = gene.upper()
        ref_exists = (
            gene_u in load_uniprot_sequence_cache(config_path=config_path, overrides=uniprot_reference_map)
            or uniprot_fetcher is not None
        )
        if not canonical_prot and not ref_exists and item.get("uniprot_substituted_sequence"):
            canonical_prot = str(item["uniprot_substituted_sequence"]).strip()
            expected_mut = None
        normalized.append(
            VaccinePeptideCandidate(
                peptide_id=pid,
                gene=gene,
                printed_sequence=printed,
                uniprot_accession=str(uniprot_acc).strip() if uniprot_acc else None,
                expected_mutation=str(expected_mut).strip() if expected_mut else None,
                canonical_protein_sequence=str(canonical_prot).strip() if canonical_prot else None,
            )
        )

    return audit_vaccine_peptides_against_uniprot(
        normalized,
        uniprot_reference_map=uniprot_reference_map,
        uniprot_fetcher=uniprot_fetcher,
        config_path=config_path,
        max_typo_edit_distance=max_typo_edit_distance,
    )


def scan_bam_locus_forensic_flags(
    locus_name: str,
    locus_payload: Mapping[str, Any],
    *,
    gnomad_records: Sequence[Mapping[str, Any]] = (),
    clinvar_records: Sequence[Mapping[str, Any]] = (),
) -> list[DeterministicForensicFlag]:
    """Scan a neutral BAM locus dictionary (plus optional cached gnomAD/ClinVar records)
    and return all triggered deterministic Stage 2/3 forensic flags.
    """
    flags: list[DeterministicForensicFlag] = []
    seen_keys: set[tuple[str, str, str]] = set()
    gene_clean = re.split(r"[_\s:/]+", locus_name.strip())[0] or locus_name.strip()

    def _add(flag: Optional[DeterministicForensicFlag]) -> None:
        if flag is None:
            return
        k = (flag.flag_code, flag.gene.upper(), flag.locus_or_variant)
        if k not in seen_keys:
            seen_keys.add(k)
            flags.append(flag)

    if isinstance(locus_payload, Mapping):
        # 1. Isoform alternative first-exon silencing split
        _add(detect_isoform_exon_depth_split(gene=gene_clean, locus_data=locus_payload))

        # 2. Paralog MAPQ drop across DNA tracks (explicitly skip STAR RNA tracks where unique MQ=50)
        def _walk_mapq(node: Any, path_prefix: str) -> None:
            if not isinstance(node, Mapping):
                return
            for key, val in node.items():
                k_low = str(key).lower()
                if k_low.startswith("rna"):
                    continue
                cur_path = f"{path_prefix}.{key}" if path_prefix else str(key)
                if k_low == "by_mapq" and isinstance(val, Mapping):
                    # Shape: {"dna_N": {"MQ>=60": ..., "MQ20-59": ...}, "dna_T": ...} or direct {"MQ>=60": ...}
                    if any(
                        isinstance(sv, Mapping) and any("mq" in str(sk).lower() for sk in sv.keys())
                        for sv in val.values()
                    ):
                        for track_k, track_v in val.items():
                            if str(track_k).lower().startswith("rna"):
                                continue
                            if isinstance(track_v, Mapping):
                                _add(
                                    detect_paralog_mapq_drop(
                                        gene=gene_clean,
                                        locus=f"{path_prefix}:{track_k}" if path_prefix else str(track_k),
                                        by_mapq=track_v,
                                    )
                                )
                    else:
                        _add(detect_paralog_mapq_drop(gene=gene_clean, locus=path_prefix, by_mapq=val))
                elif k_low == "by_mq" and isinstance(val, Mapping):
                    _add(detect_paralog_mapq_drop(gene=gene_clean, locus=path_prefix, by_mapq=val))
                elif isinstance(val, Mapping):
                    _walk_mapq(val, cur_path)

        _walk_mapq(locus_payload, locus_name)

        # 3. Neutral BAM DNA/RNA germline indel discordance check (when germline indel ~40-50% in DNA
        #    is virtually absent <=3% in spliced RNA at high RNA depth >= 30 -> flag for retrocopy/spliced-RNA check)
        dna_n = locus_payload.get("dna_N")
        rna_t = locus_payload.get("rna_T")
        if (
            isinstance(dna_n, Mapping)
            and isinstance(rna_t, Mapping)
            and _looks_like_indel_or_frameshift(locus_name)
        ):
            dna_vaf = dna_n.get("vaf")
            rna_ref = rna_t.get("ref")
            rna_alt = rna_t.get("target_alt")
            rna_vaf = rna_t.get("vaf")
            if (
                isinstance(dna_vaf, (int, float))
                and dna_vaf >= 0.30
                and isinstance(rna_ref, int)
                and isinstance(rna_alt, int)
                and (rna_ref + rna_alt) >= 30
                and isinstance(rna_vaf, (int, float))
                and rna_vaf <= 0.03
            ):
                _add(
                    DeterministicForensicFlag(
                        flag_code="SUSPECTED_RETROCOPY_PSV",
                        gene=gene_clean,
                        locus_or_variant=locus_name,
                        severity="HIGH",
                        summary=(
                            f"Germline indel/frameshift {locus_name} shows high normal-DNA VAF "
                            f"({dna_vaf:.1%}) but near-absent spliced tumor RNA support "
                            f"({rna_alt}/{rna_ref + rna_alt}, {rna_vaf:.1%}); check gnomAD HWE "
                            f"(AF>0.05, hom=0) for processed-pseudogene/retrocopy PSV cross-mapping."
                        ),
                        metrics={
                            "dna_N_vaf": dna_vaf,
                            "rna_T_alt": rna_alt,
                            "rna_T_ref": rna_ref,
                            "rna_T_vaf": rna_vaf,
                        },
                        recommended_action=(
                            "Require spliced RNA junction validation and gnomAD AF/homozygote-count "
                            "verification; never call as a confirmed germline frameshift without validation."
                        ),
                    )
                )

    # 4. Optional cached gnomAD checks -> REF_MINOR_ALLELE_ARTIFACT & SUSPECTED_RETROCOPY_PSV
    for g_rec in gnomad_records:
        if not isinstance(g_rec, Mapping):
            continue
        vid = str(g_rec.get("variant_id") or "")
        af = g_rec.get("af") if g_rec.get("af") is not None else g_rec.get("global_af")
        hom = g_rec.get("homozygote_count") if g_rec.get("homozygote_count") is not None else g_rec.get("hom_count")
        an = g_rec.get("an")
        if isinstance(af, (int, float)) and not isinstance(af, bool) and math.isfinite(float(af)):
            hom_val = int(hom) if isinstance(hom, int) and not isinstance(hom, bool) else None
            an_val = int(an) if isinstance(an, int) and not isinstance(an, bool) else None
            _add(
                detect_ref_minor_allele_artifact(
                    gene=gene_clean,
                    variant=vid,
                    gnomad_af=float(af),
                )
            )
            _add(
                detect_retrocopy_psv(
                    gene=gene_clean,
                    variant=vid,
                    gnomad_af=float(af),
                    homozygote_count=hom_val,
                    allele_number=an_val,
                )
            )

    # 5. Optional cached ClinVar checks -> CLINGEN_EXPERT_BENIGN_OVERRIDE
    for c_rec in clinvar_records:
        if not isinstance(c_rec, Mapping):
            continue
        _add(
            detect_clingen_expert_benign(
                gene=gene_clean,
                variant=str(c_rec.get("title") or c_rec.get("variant") or ""),
                clinvar_sig=str(c_rec.get("clinical_significance") or ""),
                clinvar_review_status=str(c_rec.get("review_status") or ""),
                clinvar_vid=str(c_rec.get("variant_id") or c_rec.get("variation_id") or "") or None,
            )
        )

    return flags


def run_local_omics_forensics(
    variants: Sequence[VariantAuditCandidate] = (),
    *,
    cnv_expression_inputs: Sequence[CnvExpressionInput] = (),
    extra_transcriptome_targets: Sequence[TranscriptomeTargetRecord] = (),
    vaccine_peptides: Sequence[VaccinePeptideCandidate] = (),
    uniprot_reference_map: Optional[Mapping[str, tuple[str, str]]] = None,
    uniprot_fetcher: Optional[Callable[[str], Optional[tuple[str, str]]] | Any] = None,
    clingen_benign_overrides: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    config_path: Optional[Path | str] = None,
    ref_minor_af_cutoff: float = 0.80,
    retrocopy_psv_af_cutoff: float = 0.05,
    silent_tpm_threshold: float = 2.0,
) -> LocalOmicsForensicsReport:
    """Execute complete Stage 2B local multi-omic forensics returning typed `CaseLedger` components."""
    verified_variants: list[VerifiedVariant] = []
    ruled_out: list[dict[str, str]] = []
    overrides: list[PathwayFlagOverride] = []
    forensic_flags: list[DeterministicForensicFlag] = []

    for cand in variants:
        vv, ro, ov = audit_variant_candidate(
            cand,
            ref_minor_af_cutoff=ref_minor_af_cutoff,
            retrocopy_psv_af_cutoff=retrocopy_psv_af_cutoff,
            clingen_benign_overrides=clingen_benign_overrides,
            config_path=config_path,
        )
        verified_variants.append(vv)
        if ro is not None:
            ruled_out.append(ro)
        if ov is not None:
            overrides.append(ov)

        eff_af = max(
            (x for x in (cand.gnomad_global_af, cand.gnomad_max_pop_af) if x is not None),
            default=None,
        )
        v_label = cand.hgvs_p or cand.hgvs_c
        for flg in (
            detect_clingen_expert_benign(
                gene=cand.gene,
                variant=v_label,
                clinvar_sig=cand.clinvar_sig,
                clinvar_review_status="reviewed by expert panel" if cand.clingen_expert_panel else None,
                clinvar_review_stars=cand.clinvar_review_stars,
                clinvar_vid=cand.clinvar_vid,
                gnomad_hom_count=cand.gnomad_hom_count,
                gnomad_af=eff_af,
                upstream_warning_flag=cand.upstream_warning_flag,
            ),
            detect_ref_minor_allele_artifact(
                gene=cand.gene,
                variant=v_label,
                gnomad_af=eff_af,
                genotype=cand.genotype,
                origin=cand.origin,
                af_cutoff=ref_minor_af_cutoff,
            ),
            detect_retrocopy_psv(
                gene=cand.gene,
                variant=v_label,
                gnomad_af=eff_af,
                homozygote_count=cand.gnomad_hom_count,
                origin=cand.origin,
                af_cutoff=retrocopy_psv_af_cutoff,
            ),
        ):
            if flg is not None:
                forensic_flags.append(flg)

    cnv_audits, cnv_targets, cnv_ruled = audit_cnv_against_rna_expression(
        cnv_expression_inputs,
        silent_tpm_threshold=silent_tpm_threshold,
    )
    ruled_out.extend(cnv_ruled)

    all_targets = [*cnv_targets, *extra_transcriptome_targets]
    peptide_audits = audit_vaccine_peptides_against_uniprot(
        vaccine_peptides,
        uniprot_reference_map=uniprot_reference_map,
        uniprot_fetcher=uniprot_fetcher,
        config_path=config_path,
    )

    return LocalOmicsForensicsReport(
        verified_variants=verified_variants,
        transcriptome_targets=all_targets,
        ruled_out=ruled_out,
        pathway_flag_overrides=overrides,
        cnv_audits=cnv_audits,
        peptide_audits=peptide_audits,
        deterministic_forensic_flags=forensic_flags,
    )
