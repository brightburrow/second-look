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

from datetime import date, datetime
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, Field
import yaml

from patient_harness.grounding.ontology_tables import (
    CLINICAL_PARALOG_WATCHLIST,
    lookup_paralog_watchlist,
)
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
    "normal_artifact",
    "alt_allele_in_normal",
    "read_position",
)

# Exact-token-only non-PASS caller filter labels (avoid substring false positives inside custom labels)
_EXACT_ARTIFACT_FILTER_TOKENS: frozenset[str] = frozenset(
    {
        "germline",
        "position",
        "fragment",
        "fail",
        "failed",
        "reject",
        "rejected",
        "lowqual",
    }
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
    gnomad_an: Optional[int] = Field(default=None, ge=0)
    consequence: Optional[str] = None
    oncogenicity: Optional[str] = None
    oncokb_level: Optional[str] = None
    civic_evidence_level: Optional[str] = None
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
        "SUSPECTED_CHIP_ARTIFACT",
        "GERMLINE_CONFIRMATION_INDICATED",
        "LOW_TUMOR_CELLULARITY_PURITY",
        "BONE_BIOPSY_ACID_DECALCIFICATION_RISK",
        "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT",
        "STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION",
        "UNREVIEWED_OUTSIDE_PATHOLOGY",
        "CTDNA_LOW_TUMOR_FRACTION_RISK",
        "FFPE_DEAMINATION_CT_ARTIFACT_RISK",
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
    for tok in tokens:
        if tok in _EXACT_ARTIFACT_FILTER_TOKENS and tok not in matched:
            matched.append(tok)
    return matched


def _clean_vid(vid: Optional[str]) -> str:
    if not vid:
        return ""
    return re.sub(r"^(?:VID|VCV|ClinVar)[:\s#]*", "", vid.strip(), flags=re.IGNORECASE).lstrip("0") or "0"


def _is_clinvar_benign_sig(clinvar_sig: Optional[str]) -> bool:
    """Return True strictly for Benign / Likely benign ClinVar significance (never Conflicting/VUS/Pathogenic)."""
    sig_low = re.sub(r"[_\s]+", " ", (clinvar_sig or "").strip().lower())
    if not sig_low:
        return False
    if any(
        tok in sig_low
        for tok in (
            "conflicting",
            "uncertain",
            "vus",
            "pathogenic",
            "not benign",
            "not likely benign",
            "non-benign",
            "nonbenign",
        )
    ):
        return False
    return sig_low in {"benign", "likely benign", "benign/likely benign"} or bool(
        re.search(r"\b(?:likely\s+)?benign\b", sig_low)
    )


def _is_clinvar_pathogenic_sig(clinvar_sig: Optional[str]) -> bool:
    """Return True strictly for Pathogenic / Likely pathogenic ClinVar significance (never Conflicting/VUS/Benign)."""
    sig_low = re.sub(r"[_\s]+", " ", (clinvar_sig or "").strip().lower())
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
            "not likely pathogenic",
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


def _is_somatic_oncogenic_override(cand: VariantAuditCandidate) -> bool:
    """Return True when a somatic call carries explicit driver/hotspot/oncogenic evidence overriding germline ClinVar Benign."""
    if cand.origin != "somatic":
        return False
    if cand.is_known_driver_or_pgx:
        return True
    if _is_pathogenic_or_oncogenic_sig(cand.oncogenicity):
        return True
    okb = (cand.oncokb_level or "").strip().upper()
    if okb in {"LEVEL_1", "LEVEL_2", "LEVEL_3A", "LEVEL_3B", "LEVEL_4", "LEVEL_R1", "LEVEL_R2", "1", "2", "3A", "3B", "4", "R1", "R2"}:
        return True
    civ = (cand.civic_evidence_level or "").strip().upper()
    if civ in {"A", "B", "TIER_I_LEVEL_A", "TIER_I_LEVEL_B"}:
        return True
    # Also check canonical somatic hotspot / TSG LoF / fusion driver status (guarded against recursion)
    return _is_canonical_somatic_locus_driver(cand)


def _lookup_clingen_expert_benign(
    cand: VariantAuditCandidate,
    *,
    clingen_benign_overrides: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    config_path: Optional[Path | str] = None,
) -> tuple[bool, str, Optional[str]]:
    """Check ClinGen Expert Panel Benign precedence, returning `(matched, description, cache_vid)`."""
    if _is_somatic_oncogenic_override(cand):
        return False, "", None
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


_DEFAULT_VEP_CSQ_FIELDS: tuple[str, ...] = (
    "Allele",
    "Consequence",
    "IMPACT",
    "SYMBOL",
    "Gene",
    "Feature_type",
    "Feature",
    "BIOTYPE",
    "EXON",
    "INTRON",
    "HGVSc",
    "HGVSp",
)
_DEFAULT_SNPEFF_ANN_FIELDS: tuple[str, ...] = (
    "Allele",
    "Annotation",
    "Annotation_Impact",
    "Gene_Name",
    "Gene_ID",
    "Feature_Type",
    "Feature_ID",
    "Transcript_BioType",
    "Rank",
    "HGVS.c",
    "HGVS.p",
)
_DEFAULT_BCSQ_FIELDS: tuple[str, ...] = (
    "Consequence",
    "gene",
    "transcript",
    "biotype",
    "strand",
    "amino_acid_change",
    "dna_change",
)
_IMPACT_RANK: dict[str, int] = {"HIGH": 4, "MODERATE": 3, "LOW": 2, "MODIFIER": 1}


def _extract_pipe_annotations_from_vcf_record(
    rec: VcfVariantRecord,
    *,
    target_alt: str,
) -> dict[str, Optional[str]]:
    """Extract `(gene, hgvs_c, hgvs_p, mane_transcript, consequence)` from VEP `CSQ`, SnpEff `ANN`, or `BCSQ`."""
    info = rec.info
    alt_u = target_alt.strip().upper()
    ref_u = rec.ref.strip().upper()
    stripped_alt = alt_u[1:] if (len(ref_u) >= 1 and len(alt_u) > 1 and alt_u[0] == ref_u[0]) else alt_u

    candidates: list[tuple[tuple[int, int, int], dict[str, Optional[str]]]] = []

    def _clean_hgvs_token(tok: str) -> Optional[str]:
        s = tok.strip().replace("%3D", "=")
        if not s or s == ".":
            return None
        return s.split(":", 1)[1] if ":" in s and (":c." in s or ":p." in s or ":n." in s) else s

    def _transcript_from_hgvs(tok: str) -> Optional[str]:
        s = tok.strip()
        if ":" in s and (s.startswith("NM_") or s.startswith("ENST")):
            return s.split(":", 1)[0]
        return None

    # 1. VEP CSQ
    raw_csq = info.get("CSQ") or info.get("vep")
    if isinstance(raw_csq, str) and raw_csq.strip() and "|" in raw_csq:
        fields = [f.strip() for f in (rec.csq_fields or list(_DEFAULT_VEP_CSQ_FIELDS))]
        f_idx = {f.lower(): idx for idx, f in enumerate(fields)}
        for entry in raw_csq.split(","):
            parts = entry.split("|")
            if len(parts) < 4:
                continue
            al = parts[f_idx["allele"]].strip().upper() if "allele" in f_idx and f_idx["allele"] < len(parts) else ""
            if al and al not in {alt_u, stripped_alt, "-"}:
                continue
            sym = parts[f_idx["symbol"]].strip() if "symbol" in f_idx and f_idx["symbol"] < len(parts) else ""
            cons = parts[f_idx["consequence"]].strip() if "consequence" in f_idx and f_idx["consequence"] < len(parts) else ""
            imp = parts[f_idx["impact"]].strip().upper() if "impact" in f_idx and f_idx["impact"] < len(parts) else ""
            hgvsc_raw = parts[f_idx["hgvsc"]].strip() if "hgvsc" in f_idx and f_idx["hgvsc"] < len(parts) else ""
            hgvsp_raw = parts[f_idx["hgvsp"]].strip() if "hgvsp" in f_idx and f_idx["hgvsp"] < len(parts) else ""
            mane_raw = ""
            for mk in ("mane_select", "mane"):
                if mk in f_idx and f_idx[mk] < len(parts) and parts[f_idx[mk]].strip():
                    mane_raw = parts[f_idx[mk]].strip()
                    break
            canon_raw = parts[f_idx["canonical"]].strip().upper() if "canonical" in f_idx and f_idx["canonical"] < len(parts) else ""
            bio_raw = parts[f_idx["biotype"]].strip().lower() if "biotype" in f_idx and f_idx["biotype"] < len(parts) else ""
            feat_raw = parts[f_idx["feature"]].strip() if "feature" in f_idx and f_idx["feature"] < len(parts) else ""
            score = (
                1 if mane_raw else 0,
                1 if canon_raw in {"YES", "1"} else (1 if bio_raw == "protein_coding" else 0),
                _IMPACT_RANK.get(imp, 0),
            )
            candidates.append(
                (
                    score,
                    {
                        "gene": sym or None,
                        "hgvs_c": _clean_hgvs_token(hgvsc_raw),
                        "hgvs_p": _clean_hgvs_token(hgvsp_raw),
                        "mane_transcript": mane_raw or _transcript_from_hgvs(hgvsc_raw) or (feat_raw or None),
                        "consequence": cons or None,
                    },
                )
            )

    # 2. SnpEff ANN
    raw_ann = info.get("ANN")
    if isinstance(raw_ann, str) and raw_ann.strip() and "|" in raw_ann:
        fields = [f.strip() for f in (rec.ann_fields or list(_DEFAULT_SNPEFF_ANN_FIELDS))]
        f_idx = {f.lower(): idx for idx, f in enumerate(fields)}
        for entry in raw_ann.split(","):
            parts = entry.split("|")
            if len(parts) < 4:
                continue
            al = parts[f_idx.get("allele", 0)].strip().upper()
            if al and al not in {alt_u, stripped_alt}:
                continue
            sym = parts[f_idx.get("gene_name", 3)].strip() if len(parts) > f_idx.get("gene_name", 3) else ""
            cons = parts[f_idx.get("annotation", 1)].strip() if len(parts) > f_idx.get("annotation", 1) else ""
            imp = parts[f_idx.get("annotation_impact", 2)].strip().upper() if len(parts) > f_idx.get("annotation_impact", 2) else ""
            feat = parts[f_idx.get("feature_id", 6)].strip() if len(parts) > f_idx.get("feature_id", 6) else ""
            bio = parts[f_idx.get("transcript_biotype", 7)].strip().lower() if len(parts) > f_idx.get("transcript_biotype", 7) else ""
            hgvsc_raw = parts[f_idx.get("hgvs.c", 9)].strip() if len(parts) > f_idx.get("hgvs.c", 9) else ""
            hgvsp_raw = parts[f_idx.get("hgvs.p", 10)].strip() if len(parts) > f_idx.get("hgvs.p", 10) else ""
            score = (
                1 if feat.startswith("NM_") else 0,
                1 if bio == "protein_coding" else 0,
                _IMPACT_RANK.get(imp, 0),
            )
            candidates.append(
                (
                    score,
                    {
                        "gene": sym or None,
                        "hgvs_c": _clean_hgvs_token(hgvsc_raw),
                        "hgvs_p": _clean_hgvs_token(hgvsp_raw),
                        "mane_transcript": feat or None,
                        "consequence": cons or None,
                    },
                )
            )

    # 3. bcftools BCSQ
    raw_bcsq = info.get("BCSQ")
    if isinstance(raw_bcsq, str) and raw_bcsq.strip() and "|" in raw_bcsq:
        fields = [f.strip() for f in (rec.bcsq_fields or list(_DEFAULT_BCSQ_FIELDS))]
        f_idx = {f.lower(): idx for idx, f in enumerate(fields)}
        for entry in raw_bcsq.split(","):
            if entry.startswith("@"):
                continue
            parts = entry.split("|")
            if len(parts) < 3:
                continue
            cons = parts[f_idx.get("consequence", 0)].strip()
            sym = parts[f_idx.get("gene", 1)].strip()
            tx = parts[f_idx.get("transcript", 2)].strip()
            bio = parts[f_idx.get("biotype", 3)].strip().lower() if len(parts) > f_idx.get("biotype", 3) else ""
            aa_raw = parts[f_idx.get("amino_acid_change", 5)].strip() if len(parts) > f_idx.get("amino_acid_change", 5) else ""
            dna_raw = parts[f_idx.get("dna_change", 6)].strip() if len(parts) > f_idx.get("dna_change", 6) else ""
            hgvs_p_val: Optional[str] = None
            if aa_raw and aa_raw != ".":
                m_bcsq_p = re.match(r"^(\d+)([A-Z*]+)>(\d+)?([A-Z*]+)$", aa_raw)
                if m_bcsq_p:
                    hgvs_p_val = f"p.{m_bcsq_p.group(2)}{m_bcsq_p.group(1)}{m_bcsq_p.group(4)}"
                else:
                    hgvs_p_val = aa_raw if aa_raw.startswith("p.") else f"p.{aa_raw}"
            hgvs_c_val = _clean_hgvs_token(dna_raw) if dna_raw else None
            score = (0, 1 if bio == "protein_coding" else 0, 2 if hgvs_p_val else 1)
            candidates.append(
                (
                    score,
                    {
                        "gene": sym or None,
                        "hgvs_c": hgvs_c_val,
                        "hgvs_p": hgvs_p_val,
                        "mane_transcript": tx or None,
                        "consequence": cons or None,
                    },
                )
            )

    if not candidates:
        return {"gene": None, "hgvs_c": None, "hgvs_p": None, "mane_transcript": None, "consequence": None}
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


_NORMAL_SAMPLE_NAME_RE = re.compile(
    r"(?:^|[_.\-])(?:normal|norm|germline|blood|wbc|pbmc|buffy|saliva|control|ctrl|n)(?:$|[_.\-\d])",
    re.IGNORECASE,
)
_TUMOR_SAMPLE_NAME_RE = re.compile(
    r"(?:^|[_.\-])(?:tumor|tumour|somatic|primary|met|metastasis|biopsy|plasma|ctdna|cfdna|t)(?:$|[_.\-\d])",
    re.IGNORECASE,
)


def _resolve_tumor_and_normal_samples(
    rec: VcfVariantRecord,
    *,
    explicit_sample_name: Optional[str],
    resolved_origin: str,
) -> tuple[Optional[Any], Optional[Any]]:
    """Return `(tumor_sample_metrics, normal_sample_metrics)` from VCF sample columns and headers."""
    if not rec.samples:
        return None, None
    if explicit_sample_name and explicit_sample_name in rec.samples:
        chosen = rec.samples[explicit_sample_name]
        if resolved_origin == "germline":
            return None, chosen
        return chosen, None

    t_sample = rec.samples.get(rec.tumor_sample_name) if rec.tumor_sample_name else None
    n_sample = rec.samples.get(rec.normal_sample_name) if rec.normal_sample_name else None

    unassigned = [
        (sname, sobj)
        for sname, sobj in rec.samples.items()
        if sobj is not t_sample and sobj is not n_sample
    ]
    for sname, sobj in list(unassigned):
        if n_sample is None and _NORMAL_SAMPLE_NAME_RE.search(sname) and not _TUMOR_SAMPLE_NAME_RE.search(sname):
            n_sample = sobj
            unassigned.remove((sname, sobj))
        elif t_sample is None and _TUMOR_SAMPLE_NAME_RE.search(sname) and not _NORMAL_SAMPLE_NAME_RE.search(sname):
            t_sample = sobj
            unassigned.remove((sname, sobj))

    if len(rec.samples) == 1:
        only = next(iter(rec.samples.values()))
        if n_sample is only or resolved_origin == "germline":
            return None, only
        return only, None

    # Multi-sample fallback when one of T/N was matched by name/header and the remaining sample is its pair
    if t_sample is not None and n_sample is None and len(unassigned) == 1:
        n_sample = unassigned[0][1]
    elif n_sample is not None and t_sample is None and len(unassigned) == 1:
        t_sample = unassigned[0][1]
    elif t_sample is None and n_sample is None and unassigned:
        first_obj = unassigned[0][1]
        if resolved_origin == "germline":
            n_sample = first_obj
        else:
            t_sample = first_obj

    return t_sample, n_sample


def _extract_allele_alt_dp(sample_obj: Any, *, alt_index: int) -> Optional[tuple[int, int]]:
    """Extract `(alt_ad_for_allele, dp)` for multi-allelic index `alt_index` (0-based into `ALT`)."""
    if sample_obj is None:
        return None
    dp = sample_obj.dp
    alt_ad: Optional[int] = None
    raw_ad = (sample_obj.raw_fields or {}).get("AD", "")
    if raw_ad and raw_ad != ".":
        parts = [p.strip() for p in raw_ad.split(",")]
        target_pos = alt_index + 1
        if target_pos < len(parts) and parts[target_pos].isdigit():
            alt_ad = int(parts[target_pos])
    if alt_ad is None and alt_index == 0:
        alt_ad = sample_obj.alt_ad
    if alt_ad is not None and dp is not None:
        return (alt_ad, dp)
    return None


def _detect_vcf_extreme_strand_bias(rec: VcfVariantRecord, sample_obj: Any, *, alt_index: int) -> Optional[str]:
    """Return an explicit strand-bias descriptor when VCF INFO/FORMAT demonstrates extreme single-strand artifact."""
    info = rec.info
    # 1. GATK FisherStrand (FS > 60) or StrandOddsRatio (SOR > 3.0)
    fs_val = info.get("FS")
    if isinstance(fs_val, (int, float)) and not isinstance(fs_val, bool) and math.isfinite(float(fs_val)) and float(fs_val) > 60.0:
        return f"EXTREME_SINGLE_STRAND_BIAS:FS={float(fs_val):.1f}"
    sor_val = info.get("SOR")
    if isinstance(sor_val, (int, float)) and not isinstance(sor_val, bool) and math.isfinite(float(sor_val)) and float(sor_val) > 3.0:
        return f"EXTREME_SINGLE_STRAND_BIAS:SOR={float(sor_val):.2f}"

    # 2. Samtools/bcftools DP4 = ref_fwd,ref_rev,alt_fwd,alt_rev
    dp4 = info.get("DP4")
    if isinstance(dp4, str) and dp4.count(",") == 3:
        parts = [p.strip() for p in dp4.split(",")]
        if all(p.isdigit() for p in parts):
            afwd, arev = int(parts[2]), int(parts[3])
            if (afwd + arev) >= 5 and (afwd == 0 or arev == 0):
                return f"EXTREME_SINGLE_STRAND_BIAS:ALT_FWD={afwd},ALT_REV={arev}"

    # 3. Sample FORMAT SB (ref_fwd,ref_rev,alt_fwd,alt_rev) or ADF/ADR
    if sample_obj is not None and getattr(sample_obj, "raw_fields", None):
        rf = sample_obj.raw_fields
        sb_raw = rf.get("SB", "")
        if sb_raw and sb_raw.count(",") == 3:
            parts = [p.strip() for p in sb_raw.split(",")]
            if all(p.isdigit() for p in parts):
                afwd, arev = int(parts[2]), int(parts[3])
                if (afwd + arev) >= 5 and (afwd == 0 or arev == 0):
                    return f"EXTREME_SINGLE_STRAND_BIAS:ALT_FWD={afwd},ALT_REV={arev}"
        adf_raw, adr_raw = rf.get("ADF", ""), rf.get("ADR", "")
        if adf_raw and adr_raw:
            f_parts = [p.strip() for p in adf_raw.split(",")]
            r_parts = [p.strip() for p in adr_raw.split(",")]
            t_idx = alt_index + 1
            if t_idx < len(f_parts) and t_idx < len(r_parts) and f_parts[t_idx].isdigit() and r_parts[t_idx].isdigit():
                afwd, arev = int(f_parts[t_idx]), int(r_parts[t_idx])
                if (afwd + arev) >= 5 and (afwd == 0 or arev == 0):
                    return f"EXTREME_SINGLE_STRAND_BIAS:ALT_FWD={afwd},ALT_REV={arev}"
    return None


def candidate_from_vcf_record(
    rec: VcfVariantRecord,
    *,
    alt_index: int = 0,
    grch38_coord: Optional[str] = None,
    ref_base_verified: Optional[bool] = None,
    origin: Literal["somatic", "germline", "unknown"] = "somatic",
    sample_name: Optional[str] = None,
    upstream_pathway_flag: Optional[str] = None,
    upstream_warning_flag: Optional[str] = None,
    min_unfiltered_dp: int = 20,
    min_unfiltered_alt_ad: int = 3,
) -> VariantAuditCandidate:
    """Convert a parsed `VcfVariantRecord` into a `VariantAuditCandidate` for Stage 2B auditing."""
    alts_list = rec.alts if rec.alts else [rec.alt]
    if alt_index < 0 or alt_index >= len(alts_list):
        raise IndexError(f"alt_index {alt_index} out of range for VCF record with {len(alts_list)} ALT allele(s)")
    selected_alt = alts_list[alt_index]

    info = rec.info
    pipe_ann = _extract_pipe_annotations_from_vcf_record(rec, target_alt=selected_alt)

    top_gene = info.get("GENE") or info.get("SYMBOL") or info.get("Gene")
    gene = str(top_gene or pipe_ann.get("gene") or "UNKNOWN")

    top_hgvs_c = info.get("HGVS_C") or info.get("HGVSc") or info.get("HGVSC")
    hgvs_c = str(top_hgvs_c or pipe_ann.get("hgvs_c") or f"g.{rec.pos}{rec.ref}>{selected_alt}")

    hgvs_p_raw = info.get("HGVS_P") or info.get("HGVSp") or info.get("HGVSP") or pipe_ann.get("hgvs_p")
    hgvs_p = str(hgvs_p_raw) if hgvs_p_raw is not None else None
    mane_tx = str(info["MANE"]) if "MANE" in info else pipe_ann.get("mane_transcript")
    consequence = str(info["CONSEQUENCE"]) if "CONSEQUENCE" in info else pipe_ann.get("consequence")

    coord_for_alt = f"{rec.chrom}:{rec.pos}:{rec.ref}>{selected_alt}"
    if grch38_coord:
        resolved_grch38 = grch38_coord
        resolved_ref_verified = True if ref_base_verified is None else bool(ref_base_verified)
    elif rec.genome_build == "GRCh38":
        resolved_grch38 = (
            coord_for_alt if rec.chrom.startswith("chr") else f"chr{rec.chrom}:{rec.pos}:{rec.ref}>{selected_alt}"
        )
        resolved_ref_verified = True if ref_base_verified is None else bool(ref_base_verified)
    elif rec.genome_build == "GRCh37":
        try:
            lifted = liftover_coordinate(
                rec.chrom,
                rec.pos,
                rec.ref,
                selected_alt,
                source_build="GRCh37",
                target_build="GRCh38",
            )
            resolved_grch38 = lifted.target_coord
            # Minus-strand indels without 5' target sequence re-anchoring must remain unverified
            if len(rec.ref) != len(selected_alt) and lifted.failure_reason and "Minus-strand indel" in lifted.failure_reason:
                resolved_ref_verified = False
            else:
                resolved_ref_verified = True if ref_base_verified is None else bool(ref_base_verified)
        except ValueError:
            # Never fabricate a GRCh38 coordinate by prepending "chr" to a GRCh37 position!
            resolved_grch38 = f"UNLIFTED_GRCh37:{coord_for_alt}"
            resolved_ref_verified = False
    else:
        resolved_grch38 = (
            coord_for_alt if rec.chrom.startswith("chr") else f"chr{rec.chrom}:{rec.pos}:{rec.ref}>{selected_alt}"
        )
        # Unknown genome build without explicit grch38_coord or caller override defaults to ref_base_verified=False
        resolved_ref_verified = False if ref_base_verified is None else bool(ref_base_verified)
    grch37_coord = coord_for_alt if rec.genome_build == "GRCh37" else None

    resolved_origin = str(info.get("ORIGIN") or origin).lower()
    if resolved_origin not in {"somatic", "germline", "unknown"}:
        resolved_origin = origin

    t_sample, n_sample = _resolve_tumor_and_normal_samples(
        rec,
        explicit_sample_name=sample_name,
        resolved_origin=resolved_origin,
    )
    t_alt_dp = _extract_allele_alt_dp(t_sample, alt_index=alt_index)
    n_alt_dp = _extract_allele_alt_dp(n_sample, alt_index=alt_index)
    primary_sample = n_sample if (resolved_origin == "germline" and n_sample is not None) else (t_sample or n_sample)
    gt = primary_sample.gt if primary_sample is not None else None

    strand_bias = _detect_vcf_extreme_strand_bias(rec, primary_sample, alt_index=alt_index)

    # Quantitative evaluation for unfiltered VCF rows (`FILTER == "."`) and extreme strand-bias
    raw_flt = (rec.filter_raw or "").strip()
    if raw_flt in {".", ""}:
        primary_alt_dp = n_alt_dp if (resolved_origin == "germline" and n_alt_dp is not None) else (t_alt_dp or n_alt_dp)
        if strand_bias is not None:
            effective_filter = "strand_bias"
        elif primary_alt_dp is not None:
            obs_alt, obs_dp = primary_alt_dp
            if obs_dp >= min_unfiltered_dp and obs_alt >= min_unfiltered_alt_ad:
                effective_filter = "PASS"
            else:
                effective_filter = f"low_qual_unfiltered(alt={obs_alt},dp={obs_dp})"
        elif rec.qual is not None and rec.qual >= 30.0:
            effective_filter = "PASS"
        else:
            effective_filter = "."
    else:
        effective_filter = raw_flt

    # Read ONLY explicit gnomAD population frequency keys (never bare somatic INFO/AF)
    gnomad_af: Optional[float] = None
    for k in ("GNOMAD_AF", "gnomAD_AF", "AF_GNOMAD", "GNOMAD_GLOBAL_AF"):
        raw_v = info.get(k)
        if isinstance(raw_v, str) and "," in raw_v:
            parts = [p.strip() for p in raw_v.split(",")]
            raw_v = parts[alt_index] if alt_index < len(parts) else parts[0]
            try:
                raw_v = float(raw_v)
            except ValueError:
                raw_v = None
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
            val = float(raw_v)
            if math.isfinite(val) and 0.0 <= val <= 1.0:
                gnomad_af = val
                break

    gnomad_max_pop: Optional[float] = None
    for k in ("GNOMAD_MAX_AF", "gnomAD_AF_popmax", "GNOMAD_POPMAX_AF", "AF_popmax"):
        raw_v = info.get(k)
        if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
            val = float(raw_v)
            if math.isfinite(val) and 0.0 <= val <= 1.0:
                gnomad_max_pop = val
                break

    # Read ONLY explicit gnomAD homozygote & AN keys (never bare HOM/AN)
    gnomad_hom: Optional[int] = None
    for k in ("GNOMAD_HOM", "gnomAD_HOM", "NHOMALT", "GNOMAD_NHOMALT"):
        raw_v = info.get(k)
        if isinstance(raw_v, int) and not isinstance(raw_v, bool) and raw_v >= 0:
            gnomad_hom = int(raw_v)
            break

    gnomad_an: Optional[int] = None
    for k in ("GNOMAD_AN", "gnomAD_AN", "AN_GNOMAD"):
        raw_v = info.get(k)
        if isinstance(raw_v, int) and not isinstance(raw_v, bool) and raw_v >= 0:
            gnomad_an = int(raw_v)
            break

    gnomad_dataset: Optional[str] = None
    if any(x is not None for x in (gnomad_af, gnomad_max_pop, gnomad_hom)):
        gnomad_dataset = str(info.get("GNOMAD_DATASET") or "gnomAD v4.1")

    clinvar_vid = str(info["CLINVAR_VID"]) if "CLINVAR_VID" in info else None
    clinvar_sig = str(info["CLINVAR_SIG"]) if "CLINVAR_SIG" in info else (str(info["CLNSIG"]) if "CLNSIG" in info else None)
    raw_stars = info.get("CLINVAR_STARS")
    clinvar_stars = (
        int(raw_stars)
        if isinstance(raw_stars, int) and not isinstance(raw_stars, bool) and 0 <= raw_stars <= 4
        else None
    )
    clingen_ep = _parse_bool_flag(info.get("CLINGEN_EXPERT_PANEL"))

    return VariantAuditCandidate(
        gene=gene,
        hgvs_c=hgvs_c,
        hgvs_p=hgvs_p,
        mane_transcript=mane_tx,
        grch37_coord=grch37_coord,
        grch38_coord=resolved_grch38,
        ref_base_verified=resolved_ref_verified,
        origin=resolved_origin,  # type: ignore[arg-type]
        caller_filter=effective_filter,
        genotype=gt,
        bam_dna_t_alt_dp=t_alt_dp,
        bam_dna_n_alt_dp=n_alt_dp,
        strand_bias=strand_bias,
        clinvar_vid=clinvar_vid,
        clinvar_sig=clinvar_sig,
        clinvar_review_stars=clinvar_stars,
        clingen_expert_panel=clingen_ep,
        gnomad_dataset=gnomad_dataset,
        gnomad_global_af=gnomad_af,
        gnomad_max_pop_af=gnomad_max_pop,
        gnomad_hom_count=gnomad_hom,
        gnomad_an=gnomad_an,
        consequence=consequence,
        upstream_pathway_flag=upstream_pathway_flag or (str(info["UPSTREAM_FLAG"]) if "UPSTREAM_FLAG" in info else None),
        upstream_warning_flag=upstream_warning_flag,
    )


def candidates_from_vcf_record(
    rec: VcfVariantRecord,
    *,
    grch38_coord: Optional[str] = None,
    ref_base_verified: Optional[bool] = None,
    origin: Literal["somatic", "germline", "unknown"] = "somatic",
    sample_name: Optional[str] = None,
    upstream_pathway_flag: Optional[str] = None,
    upstream_warning_flag: Optional[str] = None,
    min_unfiltered_dp: int = 20,
    min_unfiltered_alt_ad: int = 3,
) -> list[VariantAuditCandidate]:
    """Expand a single- or multi-allelic `VcfVariantRecord` into one `VariantAuditCandidate` per non-star `ALT` allele."""
    alts_list = rec.alts if rec.alts else [rec.alt]
    out: list[VariantAuditCandidate] = []
    for idx, alt_tok in enumerate(alts_list):
        if alt_tok in {"*", ".", "<NON_REF>"}:
            continue
        out.append(
            candidate_from_vcf_record(
                rec,
                alt_index=idx,
                grch38_coord=grch38_coord if len(alts_list) == 1 else None,
                ref_base_verified=ref_base_verified,
                origin=origin,
                sample_name=sample_name,
                upstream_pathway_flag=upstream_pathway_flag,
                upstream_warning_flag=upstream_warning_flag,
                min_unfiltered_dp=min_unfiltered_dp,
                min_unfiltered_alt_ad=min_unfiltered_alt_ad,
            )
        )
    return out


_CANONICAL_SOMATIC_TSG_LOF_GENES: frozenset[str] = frozenset(
    {
        "TP53",
        "BRCA1",
        "BRCA2",
        "PALB2",
        "RAD51C",
        "RAD51D",
        "BRIP1",
        "ATRX",
        "PTEN",
        "RB1",
        "NF1",
        "NF2",
        "VHL",
        "APC",
        "STK11",
        "CDKN2A",
        "CDKN2B",
        "BAP1",
        "ARID1A",
        "SMARCA4",
        "SMARCB1",
        "MLH1",
        "MSH2",
        "MSH6",
        "PMS2",
        "EPCAM",
        "SDHA",
        "SDHB",
        "SDHC",
        "SDHD",
        "FH",
        "FLCN",
        "MEN1",
        "TSC1",
        "TSC2",
        "DICER1",
        "FBXW7",
        "KEAP1",
        "PBRM1",
        "SETD2",
        "ATM",
        "CHEK2",
        "MUTYH",
    }
)
_CANONICAL_SOMATIC_HOTSPOT_CODONS: dict[str, frozenset[int]] = {
    "IDH1": frozenset({132}),
    "IDH2": frozenset({140, 172}),
    "KRAS": frozenset({12, 13, 59, 61, 117, 146}),
    "NRAS": frozenset({12, 13, 59, 61, 117, 146}),
    "HRAS": frozenset({12, 13, 59, 61, 117, 146}),
    "BRAF": frozenset({464, 466, 469, 594, 597, 600, 601}),
    "EGFR": frozenset({719, 768, 790, 797, 858, 861}),
    "PIK3CA": frozenset({88, 345, 420, 542, 545, 546, 1047, 1049}),
    "ERBB2": frozenset({310, 655, 755, 767, 769, 772, 775, 776, 777, 842}),
    "MET": frozenset({1010, 1228, 1230, 1250}),
    "ALK": frozenset({1151, 1174, 1196, 1202, 1269}),
    "RET": frozenset({609, 611, 618, 620, 634, 790, 791, 804, 883, 891, 918}),
    "ROS1": frozenset({2032}),
    "FGFR1": frozenset({546, 656}),
    "FGFR2": frozenset({252, 373, 382, 549}),
    "FGFR3": frozenset({248, 249, 373, 650}),
    "KIT": frozenset({557, 558, 559, 560, 642, 816, 822}),
    "PDGFRA": frozenset({561, 842}),
    "AKT1": frozenset({17}),
    "ESR1": frozenset({380, 536, 537, 538}),
    "GNAS": frozenset({201}),
    "JAK2": frozenset({617}),
    "CTNNB1": frozenset(range(32, 46)),
    "SF3B1": frozenset({625, 666, 700}),
    "U2AF1": frozenset({34, 157}),
    "H3-3A": frozenset({27, 28, 34, 35}),
    "H3F3A": frozenset({27, 28, 34, 35}),
    "POLE": frozenset({275, 286, 297, 367, 411, 424, 436, 444, 456, 459}),
    "POLD1": frozenset({316, 318, 474, 478, 506}),
}
_CANONICAL_FUSION_DRIVER_GENES: frozenset[str] = frozenset(
    {
        "ALK",
        "ROS1",
        "RET",
        "NTRK1",
        "NTRK2",
        "NTRK3",
        "NRG1",
        "FGFR1",
        "FGFR2",
        "FGFR3",
        "MET",
        "BRAF",
        "BCR",
        "ABL1",
        "PDGFRA",
        "PDGFRB",
        "EWSR1",
        "TMPRSS2",
        "ERG",
    }
)
_SYNON_HGVS_P_RE = re.compile(
    r"^(?:p\.)?(?:([A-Z][a-z]{2}|[A-Z])\d+\1|=|\(=?\))$",
    re.IGNORECASE,
)


def _has_extreme_strand_bias_token(strand_bias: Optional[str]) -> bool:
    s = (strand_bias or "").strip()
    if not s:
        return False
    low = s.lower()
    if "extreme_single_strand_bias" in low or "100%_single_strand" in low:
        return True
    m_pair = re.search(r"(\d+)\s*\+\s*[,/]\s*(\d+)\s*-", low)
    if m_pair:
        f_cnt, r_cnt = int(m_pair.group(1)), int(m_pair.group(2))
        if (f_cnt + r_cnt) >= 5 and (f_cnt == 0 or r_cnt == 0):
            return True
    return False


def _is_canonical_somatic_locus_driver(cand: VariantAuditCandidate) -> bool:
    """Return True when `(gene, hgvs_c, hgvs_p, consequence)` matches a canonical somatic driver, LoF TSG, or fusion."""
    gene_u = cand.gene.strip().upper()
    hgvs_c = (cand.hgvs_c or "").strip()
    hgvs_p = (cand.hgvs_p or "").strip()
    cons_low = (cand.consequence or "").strip().lower()
    combined = f"{hgvs_c} {hgvs_p} {cons_low}".strip()

    if (
        (hgvs_p and _SYNON_HGVS_P_RE.match(hgvs_p))
        or ("synonymous" in cons_low and "splice" not in cons_low)
        or (cons_low in {"intron_variant", "intergenic_variant", "downstream_gene_variant", "upstream_gene_variant"} and gene_u != "TERT")
    ):
        return False

    if any(g in _CANONICAL_FUSION_DRIVER_GENES for g in re.split(r"[-/::_\s]+", gene_u)) and (
        "::" in combined or "fusion" in combined.lower() or "rearrangement" in combined.lower()
    ):
        return True

    if gene_u == "TERT" and re.search(r"c\.-(?:124|146)C>T|C228T|C250T", combined, re.IGNORECASE):
        return True
    if gene_u == "MET" and (
        re.search(r"ex(?:on)?\s*14|c\.(?:2888|3028|3082)[+-]?\d*", combined, re.IGNORECASE)
        or "splice" in cons_low
    ):
        return True
    if gene_u == "EGFR" and re.search(r"ex(?:on)?\s*(?:19|20)|vIII|del|ins|dup|746_750|747_75", combined, re.IGNORECASE):
        return True
    if gene_u == "ERBB2" and re.search(r"ex(?:on)?\s*20|772_775|776|ins|dup", combined, re.IGNORECASE):
        return True
    if gene_u == "KIT" and re.search(r"ex(?:on)?\s*(?:9|11)|55[0-9]_", combined, re.IGNORECASE):
        return True

    if gene_u in _CANONICAL_SOMATIC_TSG_LOF_GENES and _is_truncating_variant(
        hgvs_c=hgvs_c,
        hgvs_p=hgvs_p,
        variant=combined,
        consequence=cand.consequence,
    ):
        return True

    codon = _extract_codon_number(hgvs_p or hgvs_c)
    if gene_u == "TP53" and codon is not None and (100 <= codon <= 300 or codon == 337):
        return True
    hotspots = _CANONICAL_SOMATIC_HOTSPOT_CODONS.get(gene_u)
    if hotspots and codon is not None and codon in hotspots:
        return True
    return False


def _is_known_somatic_driver_or_actionable(
    cand: VariantAuditCandidate,
    *,
    is_pathogenic: bool,
    bam_rescued: bool,
) -> bool:
    """Return True strictly when a somatic PASS call has driver, hotspot, LoF TSG, fusion, or KB actionability."""
    if is_pathogenic or cand.is_known_driver_or_pgx or bam_rescued or _is_somatic_oncogenic_override(cand):
        return True
    return _is_canonical_somatic_locus_driver(cand)


def audit_variant_candidate(
    cand: VariantAuditCandidate,
    *,
    ref_minor_af_cutoff: float = 0.80,
    retrocopy_psv_af_cutoff: float = 0.05,
    retrocopy_psv_hom_count: int = 0,
    retrocopy_psv_min_an: int = 10_000,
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
    if _has_extreme_strand_bias_token(cand.strand_bias) and "strand_bias" not in artifact_tokens:
        artifact_tokens = [*artifact_tokens, "strand_bias"]
    bam_rescued = (
        flt_low in {"no_call_bam_fallback", "bam_rescued"}
        and (cand.mapq_ge60_alt or 0) >= 3
        and cand.ref_base_verified
        and not _has_extreme_strand_bias_token(cand.strand_bias)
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

    # Rule 3: GRCh37 0/N reference-minor allele filter (global AF > 0.80; never trigger on subpop-only AF when global AF <= 0.80)
    ref_minor_af = (
        cand.gnomad_global_af
        if cand.gnomad_global_af is not None
        else (cand.gnomad_max_pop_af if cand.origin != "somatic" else None)
    )
    is_ref_minor_context = (
        cand.grch37_coord is not None
        or cand.origin in {"germline", "unknown"}
        or not _is_somatic_oncogenic_override(cand)
    )
    if is_ref_minor_context and ref_minor_af is not None and ref_minor_af > ref_minor_af_cutoff:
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
                f"{ref_minor_af:.4f} > {ref_minor_af_cutoff:.2f} ({resolved_gnomad_dataset})."
            ),
        }
        return vv, ruled, None

    # Rule 4: Retrocopy / processed-pseudogene paralog PSV filter (AF > 0.05, hom == 0, AN >= 10,000)
    # Pair global homozygote_count strictly with global AF and adequate AN so low-coverage sites don't false-fire.
    retrocopy_af = cand.gnomad_global_af
    if (
        retrocopy_af is not None
        and retrocopy_af > retrocopy_psv_af_cutoff
        and cand.gnomad_hom_count is not None
        and cand.gnomad_hom_count == retrocopy_psv_hom_count
        and (cand.gnomad_an is None or cand.gnomad_an >= retrocopy_psv_min_an)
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
                f"Filtered retrocopy paralog PSV {variant_label}: AF={retrocopy_af:.4f} > "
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
    somatic_driver_ok = (
        _is_known_somatic_driver_or_actionable(cand, is_pathogenic=is_pathogenic, bam_rescued=bam_rescued)
        if cand.origin == "somatic"
        else False
    )

    if is_benign and not (cand.origin == "somatic" and (_is_somatic_oncogenic_override(cand) or somatic_driver_ok)):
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
    elif cand.origin == "somatic":
        verdict = "VERIFIED_ACTIONABLE" if somatic_driver_ok else "VUS_FRONTIER_CANDIDATE"
    elif is_pathogenic or cand.is_known_driver_or_pgx or bam_rescued:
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
        is_high_amp = cn_finite and item.copy_number >= 6.0
        is_homdel = item.call_type == "HOMDEL" or (cn_finite and item.copy_number < 0.8)
        is_het_loss = (not is_homdel) and (item.call_type == "LOSS" or (cn_finite and item.copy_number < 1.5))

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

            if is_homdel:
                discordant_rna_cutoff = max(10.0, low_expression_tpm_threshold * 2.0)
                if approx_tpm <= silent_tpm_threshold:
                    status = "SILENT_NON_EXPRESSED"
                    blocks = False
                    rationale = (
                        f"{item.gene} homozygous deletion (CN={safe_cn:g}) shows concordant transcriptional "
                        f"loss ({safe_rna:g} {item.rna_metric_unit} in {item.source_pipeline}; "
                        f"<= {silent_tpm_threshold:g} TPM), supporting biallelic inactivation."
                    )
                elif approx_tpm >= discordant_rna_cutoff:
                    status = "LOW_EXPRESSION_CAVEAT"
                    blocks = False
                    rationale = (
                        f"Discordant CNV/RNA signal for {item.gene}: putative homozygous deletion "
                        f"(CN={safe_cn:g}) retains substantial RNA expression ({safe_rna:g} {item.rna_metric_unit} "
                        f"in {item.source_pipeline}); evaluate for FFPE high-GC exon dropout, normal stromal "
                        f"admixture, or hemizygous loss rather than biallelic deletion."
                    )
                else:
                    status = "LOW_EXPRESSION_CAVEAT"
                    blocks = False
                    rationale = (
                        f"{item.gene} putative homozygous deletion (CN={safe_cn:g}) shows residual RNA "
                        f"({safe_rna:g} {item.rna_metric_unit} in {item.source_pipeline}), compatible with "
                        f"non-neoplastic stromal admixture or partial retention; discuss orthogonal verification."
                    )
            elif is_het_loss:
                if approx_tpm <= silent_tpm_threshold:
                    status = "SILENT_NON_EXPRESSED"
                    blocks = False
                    rationale = (
                        f"{item.gene} copy-number loss (CN={safe_cn:g}) is accompanied by absent tumor RNA "
                        f"({safe_rna:g} {item.rna_metric_unit} in {item.source_pipeline}), suggesting second-allele "
                        f"epigenetic silencing or LOH."
                    )
                else:
                    status = "EXPRESSED_TARGET" if approx_tpm >= low_expression_tpm_threshold else "LOW_EXPRESSION_CAVEAT"
                    blocks = False
                    rationale = (
                        f"{item.gene} heterozygous copy-number loss (CN={safe_cn:g}) retains RNA expression "
                        f"({safe_rna:g} {item.rna_metric_unit} in {item.source_pipeline})."
                    )
            elif is_amplified and approx_tpm <= silent_tpm_threshold:
                status = "SILENT_NON_EXPRESSED"
                blocks = True
                amp_tier = "high-level amplification" if is_high_amp else "low-level copy gain"
                drug_note = (
                    f" ({item.pitched_drug_class})"
                    if item.pitched_drug_class
                    else f" ({item.gene} inhibitor pitch blocked)"
                )
                rationale = (
                    f"{item.gene} CN={safe_cn:g} {amp_tier} is transcriptionally silent "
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
            elif (
                is_amplified
                and not is_high_amp
                and safe_gtex is not None
                and safe_gtex > 0.0
                and approx_tpm < (safe_gtex * 1.5)
            ):
                status = "LOW_EXPRESSION_CAVEAT"
                blocks = False
                fold_vs_norm = approx_tpm / safe_gtex
                rationale = (
                    f"{item.gene} low-level copy gain (CN={safe_cn:g}, 3<=CN<6) shows tumor RNA "
                    f"({safe_rna:g} {item.rna_metric_unit}; ~{fold_vs_norm:.2f}x normal baseline "
                    f"{safe_gtex:g} TPM) without transcriptional overexpression above physiological "
                    f"tissue baseline; discuss orthogonal IHC confirmation before targeted ADC/mAb/TKI use."
                )
            else:
                status = "EXPRESSED_TARGET"
                blocks = False
                amp_tier_note = (
                    "high-level focal amplification"
                    if is_high_amp
                    else ("low-level copy gain" if is_amplified else "copy-neutral")
                )
                fold_note = (
                    f", {approx_tpm / safe_gtex:.1f}x normal baseline"
                    if (safe_gtex is not None and safe_gtex > 0.0)
                    else ""
                )
                rationale = (
                    f"{item.gene} shows expressed tumor RNA ({safe_rna:g} {item.rna_metric_unit} "
                    f"in {item.source_pipeline}, CN={safe_cn:g} [{amp_tier_note}]{fold_note})."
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


_NON_MISSENSE_EXPECTED_MUT_RE = re.compile(
    r"(?:::\s*[A-Za-z0-9]+|\b(?:fusion|rearrangement)\b|"
    r"(?:p\.|\b)[A-Za-z]+\d+[A-Za-z0-9_]*(?:fs[A-Za-z0-9*]*|(?:del|ins|dup)[A-Za-z0-9*]*)|"
    r"c\.\d+[\d_+\-]*?(?:del|ins|dup))",
    re.IGNORECASE,
)


def _inspect_expected_missense_mutation(
    sequence: str,
    expected_mutation: Optional[str],
) -> tuple[str, Optional[int], Optional[str]]:
    """Apply a 1-based missense mutation onto `sequence`, returning `(mut_seq, pos_1b, error_kind)`."""
    if not expected_mutation:
        return sequence, None, None
    s = expected_mutation.strip()
    if _NON_MISSENSE_EXPECTED_MUT_RE.search(s):
        return sequence, None, "NON_CANONICAL_NEOORF"
    m = _HGVS_P_SUB_RE.match(s)
    if not m:
        return sequence, None, None
    wt_raw, pos_s, mut_raw = m.group(1), m.group(2), m.group(3)
    wt = _AA1_MAP.get(wt_raw, wt_raw).upper()
    mut = _AA1_MAP.get(mut_raw, mut_raw).upper()
    pos_1b = int(pos_s)
    idx = pos_1b - 1
    if idx < 0 or idx >= len(sequence):
        return sequence, pos_1b, f"ISOFORM_RESIDUE_MISMATCH:pos_{pos_1b}_exceeds_canonical_len_{len(sequence)}"
    if sequence[idx] != wt:
        return (
            sequence,
            pos_1b,
            f"ISOFORM_RESIDUE_MISMATCH:pos_{pos_1b}_expected_wt_{wt}_canonical_has_{sequence[idx]}",
        )
    return sequence[:idx] + mut + sequence[idx + 1 :], pos_1b, None


def _apply_expected_mutation(sequence: str, expected_mutation: Optional[str]) -> str:
    """Apply a 1-based missense mutation such as `p.R132C` / `p.Arg132Cys` onto a UniProt sequence."""
    mut_seq, _, _ = _inspect_expected_missense_mutation(sequence, expected_mutation)
    return mut_seq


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
                raw_entries = payload.get("entries")
                first_entry = (
                    raw_entries[0]
                    if isinstance(raw_entries, list) and raw_entries and isinstance(raw_entries[0], Mapping)
                    else {}
                )
                seq = payload.get("sequence") or first_entry.get("sequence")
                acc = payload.get("accession") or first_entry.get("accession") or query_tok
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

        # Check for non-missense neoORF (frameshift/indel/fusion) or canonical isoform residue mismatch
        mut_protein, expected_mut_pos_1b, mut_error = _inspect_expected_missense_mutation(
            base_protein,
            pep.expected_mutation,
        )
        if mut_error == "NON_CANONICAL_NEOORF":
            audits.append(
                PeptideAlignmentAudit(
                    peptide_id=pep.peptide_id,
                    gene=pep.gene,
                    uniprot_accession=uniprot_acc,
                    printed_sequence=printed,
                    canonical_matched_subsequence=None,
                    start_residue_1b=None,
                    end_residue_1b=None,
                    edit_distance=len(printed),
                    status="NO_REFERENCE_ALIGNMENT",
                    discrepancy_summary=(
                        f"NON_CANONICAL_NEOORF_REQUIRES_TRANSCRIPT_TRANSLATION: expected alteration "
                        f"'{pep.expected_mutation}' is a frameshift, indel, or fusion neoORF rather than a "
                        f"single-residue canonical UniProt substitution."
                    ),
                    recommended_action_type="GMP_COA_VERIFICATION",
                    assumes_compounding_error=False,
                    clinical_guidance=(
                        f"{pep.peptide_id} targets non-canonical neoORF '{pep.expected_mutation}', which cannot "
                        f"be verified by single-amino-acid substitution against canonical {pep.gene} ({uniprot_acc}); "
                        f"discuss transcript-specific cDNA translation and manufacturer GMP Certificate of Analysis "
                        f"(CoA) review with the care team."
                    ),
                )
            )
            continue
        if mut_error and mut_error.startswith("ISOFORM_RESIDUE_MISMATCH"):
            audits.append(
                PeptideAlignmentAudit(
                    peptide_id=pep.peptide_id,
                    gene=pep.gene,
                    uniprot_accession=uniprot_acc,
                    printed_sequence=printed,
                    canonical_matched_subsequence=None,
                    start_residue_1b=None,
                    end_residue_1b=None,
                    edit_distance=1,
                    status="NO_REFERENCE_ALIGNMENT",
                    discrepancy_summary=(
                        f"{mut_error} for {pep.expected_mutation} against canonical {pep.gene} ({uniprot_acc})."
                    ),
                    recommended_action_type="GMP_COA_VERIFICATION",
                    assumes_compounding_error=False,
                    clinical_guidance=(
                        f"Expected wild-type residue in {pep.expected_mutation} does not match canonical UniProt "
                        f"isoform {uniprot_acc} for {pep.gene} ({mut_error}); verify transcript/UniProt isoform "
                        f"numbering and manufacturer GMP Certificate of Analysis (CoA)."
                    ),
                )
            )
            continue

        # Build candidate reference protein(s): expected mutant protein first (if specified), plus WT
        candidate_proteins: list[str] = []
        candidate_proteins.append(mut_protein)
        if mut_protein != base_protein:
            candidate_proteins.append(base_protein)

        # 1. Exact substring match check (distinguish expected-mutant match from unintended WT-only match)
        mut_applied = mut_protein != base_protein
        exact_hit: Optional[tuple[int, int, str]] = None
        matched_wt_only = False
        outside_mut_window_hit: Optional[tuple[int, int]] = None
        for p_idx, prot in enumerate(candidate_proteins):
            idx = prot.find(printed)
            if idx != -1:
                hit_start_1b = idx + 1
                hit_end_1b = idx + len(printed)
                if mut_applied and p_idx == 1:
                    matched_wt_only = True
                elif (
                    mut_applied
                    and expected_mut_pos_1b is not None
                    and not (hit_start_1b <= expected_mut_pos_1b <= hit_end_1b)
                ):
                    outside_mut_window_hit = (hit_start_1b, hit_end_1b)
                else:
                    exact_hit = (hit_start_1b, hit_end_1b, printed)
                break

        if outside_mut_window_hit is not None:
            audits.append(
                PeptideAlignmentAudit(
                    peptide_id=pep.peptide_id,
                    gene=pep.gene,
                    uniprot_accession=uniprot_acc,
                    printed_sequence=printed,
                    canonical_matched_subsequence=printed,
                    start_residue_1b=outside_mut_window_hit[0],
                    end_residue_1b=outside_mut_window_hit[1],
                    edit_distance=1,
                    status="TYPO_OR_MISMATCH_DETECTED",
                    discrepancy_summary=(
                        f"Printed peptide aligns to wild-type {pep.gene} ({uniprot_acc}) residues "
                        f"{outside_mut_window_hit[0]}-{outside_mut_window_hit[1]}, which does not span "
                        f"expected mutated position {expected_mut_pos_1b} ({pep.expected_mutation})."
                    ),
                    recommended_action_type="GMP_COA_VERIFICATION",
                    assumes_compounding_error=False,
                    clinical_guidance=(
                        f"Printed peptide {pep.peptide_id} maps to {pep.gene} residues "
                        f"{outside_mut_window_hit[0]}-{outside_mut_window_hit[1]} outside mutated residue "
                        f"{expected_mut_pos_1b} ({pep.expected_mutation}); review the manufacturer GMP "
                        f"Certificate of Analysis (CoA) to confirm neoepitope placement."
                    ),
                )
            )
            continue

        if matched_wt_only:
            wt_idx = base_protein.find(printed)
            audits.append(
                PeptideAlignmentAudit(
                    peptide_id=pep.peptide_id,
                    gene=pep.gene,
                    uniprot_accession=uniprot_acc,
                    printed_sequence=printed,
                    canonical_matched_subsequence=printed,
                    start_residue_1b=wt_idx + 1 if wt_idx != -1 else None,
                    end_residue_1b=(wt_idx + len(printed)) if wt_idx != -1 else None,
                    edit_distance=1,
                    status="TYPO_OR_MISMATCH_DETECTED",
                    discrepancy_summary=(
                        f"Printed sequence matches wild-type {pep.gene} ({uniprot_acc}) rather than "
                        f"expected mutant substitution {pep.expected_mutation}."
                    ),
                    recommended_action_type="GMP_COA_VERIFICATION",
                    assumes_compounding_error=False,
                    clinical_guidance=(
                        f"Verify {pep.peptide_id} against the manufacturer GMP Certificate of Analysis (CoA) "
                        f"to confirm whether {pep.expected_mutation} is present."
                    ),
                )
            )
            continue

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
    r"(?:p\.[A-Za-z*]+\d+[A-Za-z0-9_*]*(?:fs|del|ins|dup)(?:$|[^A-Za-z])|"
    r"c\.\d+[\d_+\-]*?(?:del|ins|dup)|"
    r"(?:^|[_\s:])(?:[A-Za-z*]\d+fs|fs|del|ins|dup|indel|frameshift|shift)(?:$|[_\s:\d]))",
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


def detect_internal_oncogenic_exon_skipping_or_deletion(
    *,
    gene: str,
    locus_data: Optional[Mapping[str, Any]] = None,
    splice_junction_counts: Optional[Mapping[str, int]] = None,
    exon_depths: Optional[Sequence[Mapping[str, Any]]] = None,
    min_skip_junction_reads: int = 3,
    homdel_cn_cutoff: float = 0.25,
    het_lgr_cn_cutoff: float = 0.60,
) -> Optional[DeterministicForensicFlag]:
    """Detect internal oncogenic exon-skipping isoforms (`METex14`, `EGFRvIII`, `AR-V7`) and intragenic `BRCA1/2` exon deletions."""
    gene_u = (gene or "").strip().upper()
    if not gene_u:
        return None

    j_counts: dict[str, int] = {}
    if isinstance(splice_junction_counts, Mapping):
        for k, v in splice_junction_counts.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                j_counts[str(k)] = int(v)
    if isinstance(locus_data, Mapping):
        j_block = locus_data.get("rna_splice_junctions")
        if isinstance(j_block, Mapping) and isinstance(j_block.get("junction_counts"), Mapping):
            for k, v in j_block["junction_counts"].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    j_counts[str(k)] = j_counts.get(str(k), 0) + int(v)

    ex_rows: list[Mapping[str, Any]] = list(exon_depths or ())
    if not ex_rows and isinstance(locus_data, Mapping):
        raw_ex = locus_data.get("gc_normalized_exon_depths") or locus_data.get("exon_depths")
        if isinstance(raw_ex, list):
            ex_rows.extend(r for r in raw_ex if isinstance(r, Mapping))
        tx_map = locus_data.get("transcript_exon_dna_rna_depths")
        if isinstance(tx_map, Mapping):
            for tx_exons in tx_map.values():
                if isinstance(tx_exons, list):
                    ex_rows.extend(r for r in tx_exons if isinstance(r, Mapping))

    # 1. Explicit RNA splice-junction signatures for METex14, EGFRvIII, AR-V7
    splice_patterns: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
        (
            "MET",
            re.compile(r"(?:ex(?:on)?13[_:\->]+ex(?:on)?15|met[_-]?ex14|skip[_-]?14)", re.IGNORECASE),
            "MET exon 14 skipping",
            "Discuss RNA-confirmed MET exon 14 skipping targeted therapy options (capmatinib / tepotinib) with the oncology care team.",
        ),
        (
            "EGFR",
            re.compile(r"(?:ex(?:on)?1[_:\->]+ex(?:on)?8|egfr[_-]?viii|skip[_-]?2[_-]?7)", re.IGNORECASE),
            "EGFRvIII (exons 2-7 skipping)",
            "Discuss EGFRvIII isoform expression and clinical trial options with neuro-oncology / molecular pathology.",
        ),
        (
            "AR",
            re.compile(r"(?:ex(?:on)?3[_:\->]+ce3|ar[_-]?v7|cryptic[_-]?ce3)", re.IGNORECASE),
            "AR-V7 cryptic exon CE3 splice variant",
            "Discuss AR-V7 expression (associated with androgen-receptor pathway inhibitor resistance) with the oncology care team.",
        ),
    )
    for target_gene, pat, label, action in splice_patterns:
        if gene_u != target_gene:
            continue
        for j_label, cnt in j_counts.items():
            if cnt >= min_skip_junction_reads and pat.search(j_label):
                return DeterministicForensicFlag(
                    flag_code="ISOFORM_EXON_SILENCING_SPLIT",
                    gene=gene.strip(),
                    locus_or_variant=label,
                    severity="HIGH",
                    summary=(
                        f"Internal oncogenic splice variant detected in {gene}: {label} supported by "
                        f"{cnt} spliced RNA junction reads ({j_label})."
                    ),
                    metrics={"variant_class": label, "junction_label": j_label, "junction_reads": cnt},
                    recommended_action=action,
                )

    # 2. Internal exon RNA/DNA depth drop (MET exon 14, EGFR exons 2-7, BRCA1/BRCA2/PTEN/RB1 intragenic LGRs)
    if len(ex_rows) >= 3:
        parsed_ex: list[tuple[str, Optional[float], Optional[float]]] = []
        for idx, r in enumerate(ex_rows, start=1):
            ename = str(r.get("exon") or r.get("tx_exon_num") or f"exon_{idx}")
            cn_v = _safe_finite_float(r.get("estimated_copy_number"))
            rna_v = _safe_finite_float(r.get("rna_mean_depth") if r.get("rna_mean_depth") is not None else r.get("rna_depth"))
            parsed_ex.append((ename, cn_v, rna_v))

        flanking_cns = [c for _, c, _ in (parsed_ex[0], parsed_ex[-1]) if c is not None]
        if len(flanking_cns) == 2 and min(flanking_cns) >= 1.5:
            dropped = [
                (ename, c)
                for ename, c, _ in parsed_ex[1:-1]
                if c is not None and c <= het_lgr_cn_cutoff
            ]
            if dropped:
                ex_names = ", ".join(e for e, _ in dropped)
                min_cn = min(c for _, c in dropped)
                loss_kind = "homozygous intragenic exon deletion" if min_cn <= homdel_cn_cutoff else "heterozygous intragenic exon deletion (LGR)"
                return DeterministicForensicFlag(
                    flag_code="ISOFORM_EXON_SILENCING_SPLIT",
                    gene=gene.strip(),
                    locus_or_variant=f"intragenic_exon_drop:{ex_names}",
                    severity="HIGH",
                    summary=(
                        f"Internal exon copy-number drop in {gene} ({ex_names}; min estimated CN={min_cn:.2f} "
                        f"vs flanking exons >= {min(flanking_cns):.2f}), consistent with {loss_kind}."
                    ),
                    metrics={
                        "affected_exons": [e for e, _ in dropped],
                        "min_internal_exon_cn": round(min_cn, 4),
                        "flanking_exon_cns": [round(x, 4) for x in flanking_cns],
                    },
                    recommended_action=(
                        f"Discuss orthogonal MLPA, exon-array, or RNA splicing confirmation of suspected "
                        f"{gene} intragenic exon deletion ({ex_names}) with molecular pathology and clinical genetics."
                    ),
                )

        flanking_rnas = [rv for _, _, rv in (parsed_ex[0], parsed_ex[-1]) if rv is not None]
        if len(flanking_rnas) == 2 and min(flanking_rnas) >= 10.0:
            flank_mean = sum(flanking_rnas) / 2.0
            rna_dropped = [
                (ename, rv)
                for ename, _, rv in parsed_ex[1:-1]
                if rv is not None and rv <= (0.25 * flank_mean)
            ]
            if rna_dropped and gene_u in {"MET", "EGFR", "BRCA1", "BRCA2"}:
                ex_names = ", ".join(e for e, _ in rna_dropped)
                min_rna = min(rv for _, rv in rna_dropped)
                return DeterministicForensicFlag(
                    flag_code="ISOFORM_EXON_SILENCING_SPLIT",
                    gene=gene.strip(),
                    locus_or_variant=f"internal_exon_skip:{ex_names}",
                    severity="HIGH",
                    summary=(
                        f"Internal exon RNA depth drop in {gene} ({ex_names}; {min_rna:.1f}x vs flanking "
                        f"exons {flank_mean:.1f}x), suggesting oncogenic exon skipping or intragenic deletion."
                    ),
                    metrics={
                        "skipped_exons": [e for e, _ in rna_dropped],
                        "min_internal_rna_depth": round(min_rna, 3),
                        "flanking_mean_rna_depth": round(flank_mean, 3),
                    },
                    recommended_action=(
                        f"Discuss targeted RNA splice-junction verification for {gene} ({ex_names}) with "
                        f"molecular pathology and the oncology care team."
                    ),
                )
    return None


def detect_clinical_paralog_watchlist_locus(
    *,
    gene: str,
    grch38_coord: str = "",
    hgvs_c: str = "",
    mapq_ge60_alt: Optional[int] = None,
) -> Optional[DeterministicForensicFlag]:
    """Emit a paralog/pseudogene cross-mapping caution when a variant falls inside a known high-homology paralog interval."""
    entry = lookup_paralog_watchlist(gene)
    if entry is None:
        return None
    if mapq_ge60_alt is not None and int(mapq_ge60_alt) >= 5:
        return None

    watch_chrom = str(entry.get("grch38_chrom") or "")
    watch_iv = entry.get("grch38_interval")
    in_watch_region = True
    m_coord = re.match(r"^(chr[0-9XYM]+|[0-9XYM]+):(\d+):", (grch38_coord or "").strip())
    if m_coord and isinstance(watch_iv, tuple) and len(watch_iv) == 2:
        c_raw = m_coord.group(1)
        c_norm = c_raw if c_raw.startswith("chr") else f"chr{c_raw}"
        pos = int(m_coord.group(2))
        in_watch_region = (c_norm == watch_chrom) and (int(watch_iv[0]) <= pos <= int(watch_iv[1]))

    if not in_watch_region:
        return None

    ex_list = entry.get("affected_exons") or []
    ex_label = f"exons {ex_list[0]}-{ex_list[-1]}" if len(ex_list) >= 2 else "homologous exons"
    var_desc = hgvs_c or grch38_coord or ex_label
    return DeterministicForensicFlag(
        flag_code="PARALOG_MAPQ_CROSSMAPPING",
        gene=entry["gene"],
        locus_or_variant=var_desc,
        severity="MEDIUM",
        summary=(
            f"Clinical paralog/pseudogene homology caution at {entry['gene']} ({var_desc}; {ex_label} "
            f"share ~{entry['sequence_identity_pct']}% identity with {entry['homolog']}): short-read "
            f"NGS calls without verified unique alignment can reflect pseudogene cross-mapping or gene conversion."
        ),
        metrics={
            "homolog": entry["homolog"],
            "affected_exons": ex_list,
            "sequence_identity_pct": entry["sequence_identity_pct"],
            "grch38_coord": grch38_coord or None,
        },
        recommended_action=str(entry["orthogonal_assay_cue"]),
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
    aligner_max_mapq: Optional[int] = None,
) -> Optional[DeterministicForensicFlag]:
    """Flag clinical/PGx loci where low-MAPQ alt reads >= 3 and clean high-MAPQ alt reads == 0 (`PARALOG_MAPQ_CROSSMAPPING`).

    Automatically calibrates the clean MAPQ threshold to the aligner ceiling when `aligner_max_mapq`
    or Bowtie2-style buckets (`MQ>=40` / `MQ>=42`) are provided instead of BWA-MEM's `MQ>=60`.
    """
    clean_cutoff = 60
    if aligner_max_mapq is not None and int(aligner_max_mapq) > 0:
        clean_cutoff = min(60, max(30, int(aligner_max_mapq) - 2 if int(aligner_max_mapq) < 60 else 60))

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
                    f"{low_cnt} alt reads at MQ<{clean_cutoff} vs 0 alt reads at MQ>={clean_cutoff}."
                ),
                metrics={
                    "locus": locus,
                    "alt_allele": al_label,
                    "alt_mq_lt60": low_cnt,
                    "alt_mq_ge60": high_cnt,
                    "clean_mapq_cutoff": clean_cutoff,
                },
                recommended_action=(
                    "Do not assign a clinical/PGx star allele from low-MAPQ reads alone; confirm with "
                    "CLIA clinical PGx assay using paralog-specific primers/long-read phasing."
                ),
            )
        return None

    if not isinstance(by_mapq, Mapping):
        return None

    # Auto-calibrate clean MAPQ cutoff when bucket labels reflect Bowtie2/Minimap2 ceilings (e.g., MQ>=40 or MQ>=42)
    if aligner_max_mapq is None:
        ge_cutoffs: list[int] = []
        for b_key in by_mapq.keys():
            m_ge = re.search(r"(?:>=|ge)(\d+)", str(b_key).strip().lower().replace(" ", ""))
            if m_ge:
                ge_cutoffs.append(int(m_ge.group(1)))
        if ge_cutoffs and max(ge_cutoffs) < 60 and max(ge_cutoffs) >= 30:
            clean_cutoff = max(ge_cutoffs)

    high_counts: dict[str, int] = {}
    low_counts: dict[str, int] = {}
    for bucket_name, allele_map in by_mapq.items():
        if not isinstance(allele_map, Mapping):
            continue
        b_norm = str(bucket_name).strip().lower().replace(" ", "")
        ge_m = re.search(r"(?:>=|ge)(\d+)", b_norm)
        lt_m = re.search(r"(?:<|lt)(\d+)", b_norm)
        rng_m = re.search(r"(\d+)[-–](\d+)", b_norm)
        is_high = (
            f">={clean_cutoff}" in b_norm
            or f"ge{clean_cutoff}" in b_norm
            or (ge_m is not None and int(ge_m.group(1)) >= clean_cutoff)
            or "high" in b_norm
            or bool(re.match(rf"^(?:m(?:ap)?)?q?(?:>=|==|=)?{clean_cutoff}\+?$", b_norm))
            or b_norm == f">{clean_cutoff - 1}"
        )
        if not is_high and rng_m and int(rng_m.group(1)) >= clean_cutoff:
            is_high = True
        is_low = (
            f"<{clean_cutoff}" in b_norm
            or f"lt{clean_cutoff}" in b_norm
            or "low" in b_norm
            or bool(lt_m and int(lt_m.group(1)) <= clean_cutoff)
            or bool(rng_m and int(rng_m.group(2)) < clean_cutoff)
            or bool(re.match(r"^(?:m(?:ap)?)?q?=?0$", b_norm))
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
                    f"{low_cnt} alt reads at MQ<{clean_cutoff} vs 0 alt reads at MQ>={clean_cutoff} "
                    f"(ref '{resolved_ref}' has {high_counts.get(resolved_ref, 0)} MQ>={clean_cutoff} reads)."
                ),
                metrics={
                    "locus": locus,
                    "ref_allele": resolved_ref,
                    "alt_allele": al,
                    "alt_mq_lt60": low_cnt,
                    "alt_mq_ge60": high_cnt,
                    "ref_mq_ge60": int(high_counts.get(resolved_ref, 0)),
                    "clean_mapq_cutoff": clean_cutoff,
                },
                recommended_action=(
                    "Do not call a star allele or clinical variant solely from low-MAPQ reads; "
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
    is_benign = _is_clinvar_benign_sig(clinvar_sig)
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
        # 1. Isoform alternative first-exon silencing split + internal oncogenic exon skipping / deletion
        _add(detect_isoform_exon_depth_split(gene=gene_clean, locus_data=locus_payload))
        _add(detect_internal_oncogenic_exon_skipping_or_deletion(gene=gene_clean, locus_data=locus_payload))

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
            (
                None
                if _is_somatic_oncogenic_override(cand)
                else detect_clingen_expert_benign(
                    gene=cand.gene,
                    variant=v_label,
                    clinvar_sig=cand.clinvar_sig,
                    clinvar_review_status="reviewed by expert panel" if cand.clingen_expert_panel else None,
                    clinvar_review_stars=cand.clinvar_review_stars,
                    clinvar_vid=cand.clinvar_vid,
                    gnomad_hom_count=cand.gnomad_hom_count,
                    gnomad_af=eff_af,
                    upstream_warning_flag=cand.upstream_warning_flag,
                )
            ),
            detect_ref_minor_allele_artifact(
                gene=cand.gene,
                variant=v_label,
                gnomad_af=cand.gnomad_global_af if cand.gnomad_global_af is not None else cand.gnomad_max_pop_af,
                genotype=cand.genotype,
                origin=cand.origin,
                af_cutoff=ref_minor_af_cutoff,
            ),
            detect_retrocopy_psv(
                gene=cand.gene,
                variant=v_label,
                gnomad_af=cand.gnomad_global_af if cand.gnomad_global_af is not None else cand.gnomad_max_pop_af,
                homozygote_count=cand.gnomad_hom_count,
                allele_number=cand.gnomad_an,
                origin=cand.origin,
                af_cutoff=retrocopy_psv_af_cutoff,
            ),
            (
                detect_clinical_paralog_watchlist_locus(
                    gene=cand.gene,
                    grch38_coord=cand.grch38_coord,
                    hgvs_c=cand.hgvs_c,
                    mapq_ge60_alt=cand.mapq_ge60_alt,
                )
                if vv.verdict in {"VERIFIED_ACTIONABLE", "VERIFIED_GERMLINE_HAZARD", "VUS_FRONTIER_CANDIDATE"}
                else None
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


# ===========================================================================
# Wave 1 (v0.3.0 NCI-CCC Edition): CHIP, ESMO PMWG Germline Conversion Triage,
# Pre-Analytical Tissue & Assay Adequacy Audit, and Pan-Tumor Biomarker Matrix
# ===========================================================================

# 1. Canonical Clonal Hematopoiesis of Indeterminate Potential (CHIP) gene sets
CANONICAL_CHIP_GENES: frozenset[str] = frozenset(
    {
        "DNMT3A",
        "TET2",
        "ASXL1",
        "PPM1D",
        "JAK2",
        "SF3B1",
        "SRSF2",
        "CBL",
    }
)
LOW_VAF_CHIP_CONFOUNDER_GENES: frozenset[str] = frozenset({"TP53", "ATM", "CHEK2"})
CTDNA_EXTENDED_CHIP_GENES: frozenset[str] = frozenset({"IDH1", "IDH2", "U2AF1", "ZRSR2", "GNAS"})
PARP_CHIP_SENSITIVE_GENES: frozenset[str] = frozenset({"ATM", "CHEK2"})

# 2. ESMO Precision Medicine Working Group (PMWG) Tumor-Only -> Germline Conversion gene sets
ESMO_HIGH_GCR_GENES: frozenset[str] = frozenset(
    {
        "BRCA1",
        "BRCA2",
        "PALB2",
        "MLH1",
        "MSH2",
        "MSH6",
        "PMS2",
        "EPCAM",
        "RET",
        "VHL",
        "SDHA",
        "SDHAF2",
        "SDHB",
        "SDHC",
        "SDHD",
        "MAX",
        "TMEM127",
        "BAP1",
        "RAD51C",
        "RAD51D",
        "BRIP1",
        "FH",
        "FLCN",
        "MUTYH",
        "MEN1",
        "DICER1",
        "SMARCA4",
    }
)
ESMO_AGE_CONDITIONAL_GCR_GENES: frozenset[str] = frozenset({"TP53"})
ESMO_EARLY_ONSET_OR_SYNDROMIC_GCR_GENES: frozenset[str] = frozenset({"PTEN", "RB1", "NF1", "CDKN2A"})
ESMO_LOW_GCR_SOMATIC_SUPPRESSED_GENES: frozenset[str] = frozenset({"APC", "STK11"})
FOUNDER_GERMLINE_ALLELE_PATTERNS: dict[str, re.Pattern[str]] = {
    "BRCA1": re.compile(r"(?:c\.68_69del(?:AG)?|185delAG|c\.5266dup(?:C)?|5382insC)", re.IGNORECASE),
    "BRCA2": re.compile(r"(?:c\.5946del(?:T)?|6174delT)", re.IGNORECASE),
    "CHEK2": re.compile(r"(?:c\.1100del(?:C)?|p\.Thr367Metfs|p\.T367fs)", re.IGNORECASE),
    "MUTYH": re.compile(r"(?:p\.(?:Tyr179Cys|Y179C|Gly396Asp|G396D)|c\.(?:536A>G|1187G>A))", re.IGNORECASE),
    "TP53": re.compile(r"(?:p\.(?:Arg337His|R337H)|c\.1010G>A)", re.IGNORECASE),
}

# Canonical high-GCR pathogenic missense hotspots (codon-based, strictly additive to P/LP & truncating rules)
_ESMO_CANONICAL_HOTSPOT_CODONS: dict[str, frozenset[int]] = {
    "RET": frozenset({609, 611, 618, 620, 634, 790, 791, 804, 883, 891, 918}),
    "TP53": frozenset({175, 220, 245, 248, 249, 273, 282, 337}),
    "VHL": frozenset({98, 158, 161, 167}),
    "BRCA1": frozenset({61, 1699, 1775}),
    "SDHB": frozenset({46, 230, 242}),
    "FH": frozenset({233, 300}),
}

# 3. Pre-Analytical NCI-CCC Adequacy constants
RNA_FUSION_BLIND_SPOT_TARGETS: tuple[str, ...] = (
    "NTRK1/2/3",
    "RET",
    "ROS1",
    "ALK",
    "FGFR2/3",
    "NRG1",
    "MET exon 14 skipping",
)
HIGH_DISCORDANCE_PATHOLOGY_HISTOLOGIES: tuple[str, ...] = (
    "sarcoma",
    "glioma",
    "astrocytoma",
    "oligodendroglioma",
    "glioblastoma",
    "lymphoma",
    "cup",
    "carcinoma of unknown primary",
    "unknown primary",
    "neuroendocrine",
    "mesothelioma",
)
PREANALYTICAL_CHECK_CODES: tuple[str, ...] = (
    "LOW_TUMOR_CELLULARITY_PURITY",
    "BONE_BIOPSY_ACID_DECALCIFICATION_RISK",
    "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT",
    "STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION",
    "UNREVIEWED_OUTSIDE_PATHOLOGY",
)
_CANONICAL_SOLID_TUMOR_DRIVER_GENES: frozenset[str] = frozenset(
    {
        "EGFR",
        "KRAS",
        "NRAS",
        "HRAS",
        "BRAF",
        "ALK",
        "ROS1",
        "RET",
        "NTRK1",
        "NTRK2",
        "NTRK3",
        "MET",
        "ERBB2",
        "NRG1",
        "FGFR2",
        "FGFR3",
        "IDH1",
        "IDH2",
        "KIT",
        "PDGFRA",
    }
)

# 4. Pan-Tumor / Tissue-Agnostic Biomarker Matrix constants
PanTumorBiomarkerStatus = Literal[
    "TESTED_POSITIVE",
    "TESTED_NEGATIVE",
    "NOT_TESTED",
    "INADEQUATE_ASSAY",
]
PAN_TUMOR_BIOMARKER_ORDER: tuple[tuple[str, str], ...] = (
    ("MSI_H_DMMR", "MSI-H/dMMR"),
    ("TMB_H", "TMB-H (>=10 mut/Mb)"),
    ("HER2_IHC_3PLUS", "HER2 IHC 3+"),
    ("NTRK_FUSIONS", "NTRK1/2/3 fusions"),
    ("RET_FUSIONS", "RET fusions"),
    ("BRAF_V600E", "BRAF V600E"),
    ("NRG1_FUSIONS", "NRG1 fusions"),
    ("HRD_BRCA1_2", "HRD / BRCA1/2"),
    ("POLE_POLD1", "POLE / POLD1"),
)
POLE_EXONUCLEASE_DOMAIN_RANGE: tuple[int, int] = (268, 471)
POLD1_EXONUCLEASE_DOMAIN_RANGE: tuple[int, int] = (304, 533)
_POLE_HOTSPOT_CODONS: frozenset[int] = frozenset({275, 286, 297, 367, 411, 424, 436, 444, 456, 459})
_POLD1_HOTSPOT_CODONS: frozenset[int] = frozenset({316, 318, 474, 478, 506})


# ---------------------------------------------------------------------------
# Wave 1 Pydantic Models
# ---------------------------------------------------------------------------


class ChipVariantInput(BaseModel):
    """Input representation for CHIP (Clonal Hematopoiesis) forensic screening."""

    gene: str
    variant: str = ""
    hgvs_c: Optional[str] = None
    hgvs_p: Optional[str] = None
    vaf: Optional[float] = None
    vaf_pct: Optional[float] = None
    assay_type: str = "unknown"  # e.g., "ctdna", "liquid_biopsy", "tumor_only", "tumor_normal", "germline_blood"
    matched_normal_sequenced: Optional[bool] = None
    matched_normal_vaf: Optional[float] = None
    matched_normal_alt_reads: Optional[int] = None
    matched_normal_depth: Optional[int] = None
    matched_normal_cleared: Optional[bool] = None
    detected_in_wbc: Optional[bool] = None
    tumor_type: Optional[str] = None
    tumor_purity: Optional[float] = None
    ctdna_max_somatic_driver_vaf: Optional[float] = None
    ctdna_tumor_fraction: Optional[float] = None
    bam_dna_t_alt_dp: Optional[tuple[int, int]] = None
    bam_dna_n_alt_dp: Optional[tuple[int, int]] = None
    caller_filter: str = "PASS"
    origin: str = "somatic"


class GermlineTriageVariantInput(BaseModel):
    """Input representation for ESMO PMWG tumor-only somatic->germline conversion triage."""

    gene: str
    variant: str = ""
    hgvs_c: Optional[str] = None
    hgvs_p: Optional[str] = None
    vaf: Optional[float] = None
    vaf_pct: Optional[float] = None
    clinvar_sig: Optional[str] = None
    pathogenicity: Optional[str] = None
    consequence: Optional[str] = None
    is_truncating: Optional[bool] = None
    is_canonical_hotspot: bool = False
    assay_type: str = "tumor_only"
    matched_normal_sequenced: Optional[bool] = None
    matched_normal_cleared: Optional[bool] = None
    patient_age_years: Optional[float] = None
    hereditary_or_lfs_context: Optional[bool] = None
    bam_dna_t_alt_dp: Optional[tuple[int, int]] = None
    bam_dna_n_alt_dp: Optional[tuple[int, int]] = None
    caller_filter: str = "PASS"
    origin: str = "somatic"


class GermlineTriageDecision(BaseModel):
    """Single variant decision from ESMO PMWG tumor-only germline conversion triage."""

    gene: str
    variant: str = ""
    status: Literal["INDICATED", "SUPPRESSED"]
    flag_code: Optional[Literal["GERMLINE_CONFIRMATION_INDICATED"]] = None
    reason_code: str
    vaf: Optional[float] = None
    vaf_regime: Optional[str] = None
    patient_age_years: Optional[float] = None
    hereditary_or_lfs_context: bool = False
    rationale: str
    recommended_action: Optional[str] = None


class GermlineConversionTriageReport(BaseModel):
    """Structured output of ESMO PMWG tumor-only germline conversion triage."""

    flags: list[DeterministicForensicFlag] = Field(default_factory=list)
    suppressed_decisions: list[GermlineTriageDecision] = Field(default_factory=list)
    evaluated_decisions: list[GermlineTriageDecision] = Field(default_factory=list)


class SpecimenAssayMetadata(BaseModel):
    """Specimen, pathology, and sequencing assay metadata for NCI-CCC pre-analytical adequacy audit."""

    specimen_id: str = "primary_specimen"
    tumor_type: Optional[str] = None
    specimen_site: Optional[str] = None
    is_bone_specimen: Optional[bool] = None
    decalcification_method: Optional[str] = None
    edta_decalcification_documented: Optional[bool] = None
    tumor_cellularity_pct: Optional[float] = None  # 0-100 scale
    tumor_purity: Optional[float] = None  # 0.0-1.0 fraction
    dna_ngs_performed: Optional[bool] = None
    rna_fusion_testing_performed: Optional[bool] = None
    sequencing_panel_type: Optional[str] = None  # e.g., "dna_only", "dna_and_rna", "ctdna_dna_only"
    panel_genes: list[str] = Field(default_factory=list)
    tmb_panel_size_mb: Optional[float] = None
    her2_ihc_performed: Optional[bool] = None
    erbb2_dna_cnv_checked: Optional[bool] = None
    pole_pold1_covered: Optional[bool] = None
    is_driver_negative: Optional[bool] = None
    detected_drivers: list[str] = Field(default_factory=list)
    specimen_collection_date: Optional[date | str] = None
    specimen_age_months: Optional[float] = None
    disease_progression_documented: Optional[bool] = None
    prior_targeted_or_endocrine_therapy: Optional[bool] = None
    obtained_prior_to_targeted_or_endocrine_progression: Optional[bool] = None
    fresh_rebiopsy_performed: Optional[bool] = None
    pathology_origin: Optional[str] = None  # e.g., "outside_community", "nci_ccc_academic", "in_house_subspecialty"
    is_outside_community_pathology: Optional[bool] = None
    academic_or_subspecialty_rereview_documented: Optional[bool] = None
    ctdna_tumor_fraction: Optional[float] = None
    ctdna_max_somatic_vaf: Optional[float] = None
    ffpe_low_vaf_snv_count: Optional[int] = None
    ffpe_low_vaf_ct_ga_fraction: Optional[float] = None
    suppress_primary_cns_her2_tissue_wasting_gap: bool = False
    notes: str = ""


class PreAnalyticalAdequacyFinding(BaseModel):
    """Single NCI-CCC pre-analytical tissue or assay adequacy blind-spot finding."""

    flag_code: Literal[
        "LOW_TUMOR_CELLULARITY_PURITY",
        "BONE_BIOPSY_ACID_DECALCIFICATION_RISK",
        "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT",
        "STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION",
        "UNREVIEWED_OUTSIDE_PATHOLOGY",
        "CTDNA_LOW_TUMOR_FRACTION_RISK",
        "FFPE_DEAMINATION_CT_ARTIFACT_RISK",
    ]
    category: str
    specimen_id: str = "primary_specimen"
    severity: Literal["HIGH", "MEDIUM", "INFO"] = "HIGH"
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    recommended_action: str


class PreAnalyticalAdequacyReport(BaseModel):
    """Combined NCI-CCC 5-point pre-analytical tissue & assay adequacy report."""

    findings: list[PreAnalyticalAdequacyFinding] = Field(default_factory=list)
    checks_evaluated: list[str] = Field(default_factory=lambda: list(PREANALYTICAL_CHECK_CODES))
    passed_checks: list[str] = Field(default_factory=list)
    flagged_codes: list[str] = Field(default_factory=list)
    adequacy_status: Literal["ADEQUATE", "CAVEATS_DETECTED", "HIGH_RISK_BLIND_SPOTS"] = "ADEQUATE"
    deterministic_forensic_flags: list[DeterministicForensicFlag] = Field(default_factory=list)


class PanTumorBiomarkerEntry(BaseModel):
    """Single row in the 9-biomarker pan-tumor / tissue-agnostic completeness matrix."""

    biomarker_id: str
    biomarker_name: str
    status: PanTumorBiomarkerStatus
    assay_used: Optional[str] = None
    observed_value: Optional[str] = None
    evidence_summary: str
    histology_and_assay_caveats: list[str] = Field(default_factory=list)
    therapeutic_context: str
    discussion_cue: str


class PanTumorBiomarkerMatrix(BaseModel):
    """Complete 9-biomarker pan-tumor / tissue-agnostic biomarker completeness matrix."""

    tumor_type: Optional[str] = None
    entries: list[PanTumorBiomarkerEntry] = Field(default_factory=list)
    summary_counts: dict[str, int] = Field(default_factory=dict)
    missing_or_inadequate_biomarkers: list[str] = Field(default_factory=list)


class Wave1OmicsBiomarkerReport(BaseModel):
    """Aggregated Wave 1 omics forensics & pan-tumor biomarker completeness report."""

    chip_flags: list[DeterministicForensicFlag] = Field(default_factory=list)
    germline_conversion_triage: GermlineConversionTriageReport = Field(
        default_factory=GermlineConversionTriageReport
    )
    preanalytical_adequacy: PreAnalyticalAdequacyReport = Field(
        default_factory=PreAnalyticalAdequacyReport
    )
    pan_tumor_biomarker_matrix: PanTumorBiomarkerMatrix = Field(
        default_factory=PanTumorBiomarkerMatrix
    )
    all_deterministic_flags: list[DeterministicForensicFlag] = Field(default_factory=list)
    summary_counts: dict[str, int] = Field(default_factory=dict)
    clinical_discussion_cues: list[str] = Field(default_factory=list)

    def to_json_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-serializable summary dict for pipeline wiring."""
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Wave 1 Shared Normalization & Parsing Helpers
# ---------------------------------------------------------------------------


def _safe_finite_float(val: Any) -> Optional[float]:
    """Parse a finite float while rejecting booleans, NaN, and +/-Inf."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            fval = float(s)
        except ValueError:
            return None
        return fval if math.isfinite(fval) else None
    return None


def _safe_nonneg_int(val: Any) -> Optional[int]:
    """Parse a non-negative integer while rejecting booleans and non-finite values."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float):
        if math.isfinite(val) and val >= 0 and val.is_integer():
            return int(val)
        return None
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
    return None


def _parse_vaf_fraction(
    raw_vaf: Any = None,
    *,
    raw_vaf_pct: Any = None,
    alt_dp: Optional[tuple[int, int]] = None,
) -> Optional[float]:
    """Normalize variant allele fraction strictly into [0.0, 1.0] (fail-closed -> None)."""
    if isinstance(raw_vaf, str):
        s = raw_vaf.strip()
        if s.endswith("%"):
            num = _safe_finite_float(s[:-1])
            if num is not None and 0.0 <= num <= 100.0:
                return num / 100.0
            return None
    fv = _safe_finite_float(raw_vaf)
    if fv is not None:
        if 0.0 <= fv <= 1.0:
            return fv
        return None

    fp = _safe_finite_float(raw_vaf_pct)
    if fp is not None and 0.0 <= fp <= 100.0:
        return fp / 100.0

    if alt_dp is not None and len(alt_dp) == 2:
        alt_r = _safe_nonneg_int(alt_dp[0])
        dp_r = _safe_nonneg_int(alt_dp[1])
        if alt_r is not None and dp_r is not None and dp_r > 0 and alt_r <= dp_r:
            return alt_r / float(dp_r)
    return None


def _normalize_assay_type(raw_assay: Optional[str]) -> str:
    """Classify free-text assay labels into canonical assay categories."""
    s = re.sub(r"[\s\-/]+", "_", (raw_assay or "").strip().lower())
    if not s:
        return "unknown"
    if any(
        tok in s
        for tok in (
            "germline_blood",
            "germline_saliva",
            "constitutional_germline",
            "hereditary_panel",
            "germline_panel",
        )
    ):
        return "germline_blood"
    if any(
        tok in s
        for tok in (
            "without_matched_normal",
            "no_matched_normal",
            "non_matched_normal",
            "unmatched_normal",
            "matched_normal_not_performed",
            "matched_normal_unavailable",
            "unmatched_tumor",
            "tumor_only",
        )
    ):
        return "tumor_only"
    if any(
        tok in s
        for tok in (
            "tumor_normal",
            "matched_normal",
            "paired_normal",
            "paired_tumor",
            "tumor_plus_normal",
            "wbc_matched",
            "pbmc_matched",
        )
    ):
        return "tumor_normal"
    if any(
        tok in s
        for tok in (
            "ctdna",
            "cfdna",
            "liquid",
            "plasma",
            "circulating_tumor",
        )
    ):
        return "ctdna"
    if any(
        tok in s
        for tok in (
            "tumor_only",
            "unmatched_tumor",
            "unmatched",
            "somatic_only",
            "tissue_ngs",
            "solid_tumor_panel",
        )
    ):
        return "tumor_only"
    return s


def _parse_iso_or_us_date(raw: Optional[date | datetime | str]) -> Optional[date]:
    """Parse date / datetime / YYYY-MM-DD / YYYY/MM/DD / MM/DD/YYYY / YYYY-MM offline."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    # Strip ISO timestamp suffix if present
    iso_part = s.split("T", 1)[0].split(" ", 1)[0]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%Y-%m"):
        try:
            parsed = datetime.strptime(iso_part, fmt).date()
            return parsed
        except ValueError:
            continue
    return None


_NEGATION_PIVOT_RE = re.compile(r"\b(?:but|however|although|yet|whereas|instead|except)\b|[,.;:!?]", re.IGNORECASE)
_NEGATION_CUE_RE = re.compile(
    r"\b(?:no|not|without|never|absent|none|denied|denies|negative\s+for|ruled\s+out|"
    r"declined|omitted|unperformed|unreviewed|non-?)\s*$",
    re.IGNORECASE,
)
_NEGATION_WINDOW_RE = re.compile(
    r"\b(?:no|not|without|never|absent|negative\s+for|ruled\s+out|declined|failed\s+to|"
    r"did\s+not|was\s+not|were\s+not|has\s+not|have\s+not|not\s+yet|pending)\b",
    re.IGNORECASE,
)


def _is_phrase_negated(text: str, match_start: int, *, lookback_chars: int = 55) -> bool:
    """Return True if a matched phrase in clinical text is negated within its immediate clause."""
    pre_raw = text[max(0, match_start - lookback_chars) : match_start]
    # Split on clause/sentence/contrastive pivots so "No prior biopsy, bone biopsy obtained" is NOT negated
    clause = _NEGATION_PIVOT_RE.split(pre_raw)[-1]
    if _NEGATION_CUE_RE.search(clause.strip()):
        return True
    if _NEGATION_WINDOW_RE.search(clause):
        return True
    return False


def _has_positive_regex_hit(text: str, pattern: re.Pattern[str]) -> Optional[re.Match[str]]:
    """Return the first non-negated regex match in `text`, or None."""
    if not text:
        return None
    for m in pattern.finditer(text):
        if not _is_phrase_negated(text, m.start()):
            return m
    return None


_BIOMARKER_SENT_BOUNDARY_RE = re.compile(r"(?:\r?\n|(?<!\d)[.!?;](?=\s|$)|(?<=\d)[!?;](?=\s|$))")
_BIOMARKER_CONTRAST_PIVOT_RE = re.compile(r"\b(?:but|however|although|yet|whereas|instead|except)\b", re.IGNORECASE)
_BIOMARKER_BOILERPLATE_SENTENCE_RE = re.compile(
    r"(?:"
    r"\bfda[- ]?approved\s+for\b|"
    r"\bapproved\s+by\s+the\s+fda\s+for\b|"
    r"\bfda\s+(?:has\s+)?approved\b|"
    r"\bfor\s+the\s+treatment\s+of\s+(?:patients?\s+with\s+)?[^.\n]{0,70}\b(?:solid\s+tumors?|cancers?|malignancies|tumors?)\b|"
    r"\bindicated\s+for\s+the\s+treatment\s+of\b|"
    r"\b(?:are|is)\s+(?:rare|uncommon|common)\s*\([^)\n]{0,40}\b(?:incidence|prevalence|%|percent)\b|"
    r"\bis\s+(?:detected|observed|present|found|seen|reported)\s+in\s+(?:~|approximately\s+|about\s+)?\d+(?:\.\d+)?\s*%|"
    r"\bgenes?\s+encode\b|\bencode[sd]?\s+(?:protein\s+)?kinases?\b|"
    r"\bdefines?\s+a\s+(?:subset|subgroup|phenotype|molecular)\b|"
    r"\bhave\s+shown\s+(?:enhanced|improved|favorable|durable|clinical)\s+responses?\b|"
    r"\bcompared\s+to\s+a\s+cohort\s+of\s+patients\b|"
    r"\bbiallelic\s+inactivation\s+of\s+hrd[- ]?related\s+genes\b|"
    r"\b(?:the\s+following\s+)?genes\s+are\s+(?:being\s+)?assessed\b|"
    r"\bindication\s+of\s+hrd\s*(?:>=|>|≥)\s*\d+|"
    r"\bpatients?\s+with\s+(?:msi[- ]?h|dmmr|tmb[- ]?h|ntrk|ret|nrg1|hrd|braf)[^.\n]{0,80}\b(?:may\s+benefit|are\s+eligible|respond\s+to|sensitivity\s+to|therapy\s+options?|approved\s+for)\b|"
    r"\bsolid\s+tumors?\s+harboring[^.\n]{0,60}\b(?:may\s+benefit|approved|eligible|respond)\b|"
    r"\b(?:biomarker\s+description|clinical\s+significance\s+overview|assay\s+limitations?\s*:)\b"
    r")",
    re.IGNORECASE,
)
_BIOMARKER_PRE_LIST_NEGATION_RE = re.compile(
    r"\b(?:"
    r"negative\s+results?\s+for|"
    r"negative\s+for|"
    r"no\s+evidence\s+(?:of|for)|"
    r"relevant\s+genes?\s+without|"
    r"genes?\s+without\s+(?:oncogenic|pathogenic|reportable|clinically\s+significant)?\s*(?:alterations?|mutations?|variants?|fusions?)|"
    r"no\s+(?:reportable\s+|clinically\s+significant\s+|actionable\s+|oncogenic\s+)?(?:fusions?|rearrangements?|mutations?|variants?|alterations?)\s+(?:were\s+)?(?:detected|identified|observed|found)(?:\s+in)?|"
    r"absence\s+of|"
    r"wild[- ]?type\s+(?:for|in)|"
    r"not\s+detected\s+in|"
    r"none\s+detected\s*[:\-]"
    r")\b",
    re.IGNORECASE,
)
_BIOMARKER_POST_NEGATION_RE = re.compile(
    r"^\s*(?:[:=\-–—|]\s*)?(?:is\s+)?(?:negative|not\s+detected|none\s+detected|absent|wild[- ]?type|no\s+evidence|normal\b|unremarkable\b)",
    re.IGNORECASE,
)
_BIOMARKER_GENERIC_FUSION_HEADER_RE = re.compile(
    r"^(?:ntrk\s*1(?:/2(?:/3)?)?|ret|nrg1)\s+fusions?$",
    re.IGNORECASE,
)
_BIOMARKER_POSITIVE_CUE_RE = re.compile(
    r"\b(?:positive|detected|identified|present|found|confirmed|observed|harbor(?:s|ing)?|express(?:ed|ing)|rearranged)\b",
    re.IGNORECASE,
)


def _extract_biomarker_sentence_context(text: str, start: int, end: int) -> tuple[str, str, str]:
    """Return `(sentence, pre_match_in_sentence, post_match_in_sentence)` around a regex span."""
    seg_start = 0
    for bm in _BIOMARKER_SENT_BOUNDARY_RE.finditer(text, 0, start):
        seg_start = bm.end()
    m_end = _BIOMARKER_SENT_BOUNDARY_RE.search(text, end)
    seg_end = m_end.start() if m_end else len(text)
    return text[seg_start:seg_end], text[seg_start:start], text[end:seg_end]


def _has_biomarker_positive_hit(
    text: str,
    pattern: re.Pattern[str],
    *,
    require_cue_for_generic_fusion_header: bool = False,
) -> Optional[re.Match[str]]:
    """Return the first clinical positive biomarker match in `text`, excluding boilerplate and negated lists."""
    if not text:
        return None
    for m in pattern.finditer(text):
        if _is_phrase_negated(text, m.start()):
            continue
        sent, pre_sent, post_sent = _extract_biomarker_sentence_context(text, m.start(), m.end())
        if _BIOMARKER_BOILERPLATE_SENTENCE_RE.search(sent):
            continue
        pre_clause = _BIOMARKER_CONTRAST_PIVOT_RE.split(pre_sent)[-1]
        if _BIOMARKER_PRE_LIST_NEGATION_RE.search(pre_clause):
            continue
        if _BIOMARKER_POST_NEGATION_RE.search(post_sent[:60]):
            continue
        if require_cue_for_generic_fusion_header and _BIOMARKER_GENERIC_FUSION_HEADER_RE.fullmatch(m.group(0).strip()):
            # Generic class labels like "NTRK1/2/3 fusions" in headings/tables need an affirmative finding cue
            # on the same line (not just a section header or assay panel label).
            if not _BIOMARKER_POSITIVE_CUE_RE.search(sent):
                continue
        return m
    return None


def _has_biomarker_pre_list_negative_hit(
    text: str,
    entity_pattern: re.Pattern[str],
) -> Optional[re.Match[str]]:
    """Return a match when `entity_pattern` appears inside an explicit negative list/clause in `text`."""
    if not text:
        return None
    for m in entity_pattern.finditer(text):
        sent, pre_sent, post_sent = _extract_biomarker_sentence_context(text, m.start(), m.end())
        if _BIOMARKER_BOILERPLATE_SENTENCE_RE.search(sent):
            continue
        pre_clause = _BIOMARKER_CONTRAST_PIVOT_RE.split(pre_sent)[-1]
        if _BIOMARKER_PRE_LIST_NEGATION_RE.search(pre_clause):
            return m
        if _BIOMARKER_POST_NEGATION_RE.search(post_sent[:45]):
            return m
    return None


def _extract_codon_number(hgvs_p: Optional[str]) -> Optional[int]:
    """Extract 1-based amino acid position from HGVS protein notation (e.g., p.Arg286His, p.P286R, V600E)."""
    if not hgvs_p:
        return None
    m = re.search(
        r"(?:p\.|\b)(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val|[ACDEFGHIKLMNPQRSTVWY])"
        r"(\d+)"
        r"(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val|[ACDEFGHIKLMNPQRSTVWY*X]|Ter|fs|del|ins|dup)",
        hgvs_p.strip(),
    )
    if not m:
        return None
    return int(m.group(1))


_TRUNCATING_HGVS_P_RE = re.compile(
    r"(?:p\.|\b)(?:[A-Z][a-z]{2}|[A-Z])\d+(?:[A-Z][a-z]{2}|[A-Z])?(?:\*|Ter\b|X\b|fs(?:Ter|\*|X|\d|$))",
    re.IGNORECASE,
)
_CANONICAL_SPLICE_HGVS_C_RE = re.compile(r"\bc\.\d+[+-][12](?:[ACGT]>[ACGT]|del|ins|dup|\b)", re.IGNORECASE)
_TRUNCATING_CONSEQUENCE_TOKENS: tuple[str, ...] = (
    "nonsense",
    "stop_gained",
    "frameshift",
    "splice_donor",
    "splice_acceptor",
    "canonical_splice",
    "start_lost",
    "truncat",
    "loss_of_function",
    "lof",
)


def _is_truncating_variant(
    *,
    hgvs_c: Optional[str] = None,
    hgvs_p: Optional[str] = None,
    variant: str = "",
    consequence: Optional[str] = None,
    explicit_is_truncating: Optional[bool] = None,
) -> bool:
    """Return True if a variant represents a truncating/canonical splice loss-of-function alteration."""
    if explicit_is_truncating is not None:
        return bool(explicit_is_truncating)
    cons_low = (consequence or "").strip().lower()
    if cons_low and any(tok in cons_low for tok in _TRUNCATING_CONSEQUENCE_TOKENS):
        return True
    p_str = " ".join(x for x in (hgvs_p or "", variant or "") if x)
    if p_str and _TRUNCATING_HGVS_P_RE.search(p_str):
        return True
    c_str = " ".join(x for x in (hgvs_c or "", variant or "") if x)
    if c_str and _CANONICAL_SPLICE_HGVS_C_RE.search(c_str):
        return True
    return False


def _is_esmo_canonical_hotspot(gene_u: str, hgvs_p: Optional[str], variant: str = "") -> bool:
    """Return True if variant hits a canonical pathogenic predisposition hotspot codon in a high-GCR gene."""
    hotspots = _ESMO_CANONICAL_HOTSPOT_CODONS.get(gene_u)
    if not hotspots:
        return False
    pos = _extract_codon_number(hgvs_p or variant)
    return pos is not None and pos in hotspots


def _is_explicitly_non_pathogenic_sig(sig: Optional[str]) -> bool:
    """Return True when clinical significance explicitly states Benign, Likely benign, VUS, or Conflicting."""
    s = (sig or "").strip().lower()
    if not s:
        return False
    if _is_clinvar_benign_sig(s):
        return True
    return any(
        tok in s
        for tok in (
            "uncertain",
            "vus",
            "conflicting",
            "not pathogenic",
            "non-pathogenic",
            "nonpathogenic",
            "neutral",
        )
    )


def _is_pathogenic_or_oncogenic_sig(sig: Optional[str]) -> bool:
    """Return True strictly for Pathogenic / Likely pathogenic / Oncogenic / Likely oncogenic annotations."""
    s = (sig or "").strip().lower()
    if not s or _is_explicitly_non_pathogenic_sig(s):
        return False
    if _is_clinvar_pathogenic_sig(s):
        return True
    if s in {"p", "lp", "p/lp", "likely_pathogenic", "oncogenic", "likely oncogenic", "likely_oncogenic"}:
        return True
    return bool(re.search(r"\b(?:likely\s+)?oncogenic\b", s))


def _coerce_variant_fields(
    item: ChipVariantInput | GermlineTriageVariantInput | VariantAuditCandidate | VerifiedVariant | Mapping[str, Any],
) -> dict[str, Any]:
    """Extract normalized variant dictionary from Pydantic models or plain dicts."""
    if isinstance(item, Mapping):
        raw = dict(item)
    elif isinstance(item, BaseModel):
        raw = item.model_dump()
    else:
        raise TypeError(f"Unsupported variant input type: {type(item).__name__}")

    gene = str(raw.get("gene") or "").strip()
    hgvs_c = str(raw.get("hgvs_c") or "").strip() or None
    hgvs_p = str(raw.get("hgvs_p") or "").strip() or None
    variant = str(raw.get("variant") or raw.get("locus_or_variant") or hgvs_p or hgvs_c or "").strip()

    t_alt_dp = raw.get("bam_dna_t_alt_dp")
    if isinstance(t_alt_dp, (list, tuple)) and len(t_alt_dp) == 2:
        t_a = _safe_nonneg_int(t_alt_dp[0])
        t_d = _safe_nonneg_int(t_alt_dp[1])
        t_pair: Optional[tuple[int, int]] = (t_a, t_d) if (t_a is not None and t_d is not None) else None
    else:
        t_pair = None

    n_alt_dp = raw.get("bam_dna_n_alt_dp")
    if isinstance(n_alt_dp, (list, tuple)) and len(n_alt_dp) == 2:
        n_a = _safe_nonneg_int(n_alt_dp[0])
        n_d = _safe_nonneg_int(n_alt_dp[1])
        n_pair: Optional[tuple[int, int]] = (n_a, n_d) if (n_a is not None and n_d is not None) else None
    else:
        n_pair = None

    vaf = _parse_vaf_fraction(
        raw.get("vaf") if raw.get("vaf") is not None else raw.get("allele_fraction"),
        raw_vaf_pct=raw.get("vaf_pct") if raw.get("vaf_pct") is not None else raw.get("vaf_percent"),
        alt_dp=t_pair,
    )

    n_alt = _safe_nonneg_int(raw.get("matched_normal_alt_reads"))
    n_dp = _safe_nonneg_int(raw.get("matched_normal_depth"))
    if n_pair is not None:
        if n_alt is None:
            n_alt = _safe_nonneg_int(n_pair[0])
        if n_dp is None:
            n_dp = _safe_nonneg_int(n_pair[1])

    n_vaf = _parse_vaf_fraction(
        raw.get("matched_normal_vaf") if raw.get("matched_normal_vaf") is not None else raw.get("normal_vaf"),
        alt_dp=(n_alt, n_dp) if (n_alt is not None and n_dp is not None and n_dp > 0) else None,
    )

    return {
        "gene": gene,
        "gene_u": gene.upper(),
        "hgvs_c": hgvs_c,
        "hgvs_p": hgvs_p,
        "variant": variant,
        "vaf": vaf,
        "assay_type": _normalize_assay_type(raw.get("assay_type")),
        "matched_normal_sequenced": raw.get("matched_normal_sequenced"),
        "matched_normal_alt_reads": n_alt,
        "matched_normal_depth": n_dp,
        "matched_normal_vaf": n_vaf,
        "matched_normal_cleared": raw.get("matched_normal_cleared"),
        "detected_in_wbc": raw.get("detected_in_wbc"),
        "caller_filter": str(raw.get("caller_filter") or "PASS").strip(),
        "origin": str(raw.get("origin") or "somatic").strip().lower(),
        "verdict": str(raw.get("verdict") or "").strip(),
        "clinvar_sig": raw.get("clinvar_sig"),
        "pathogenicity": raw.get("pathogenicity") or raw.get("classification") or raw.get("oncogenicity"),
        "consequence": raw.get("consequence") or raw.get("variant_type") or raw.get("effect"),
        "is_truncating": raw.get("is_truncating"),
        "is_canonical_hotspot": bool(raw.get("is_canonical_hotspot", False)),
        "patient_age_years": _safe_finite_float(
            raw.get("patient_age_years") if raw.get("patient_age_years") is not None else raw.get("age_years")
        ),
        "hereditary_or_lfs_context": raw.get("hereditary_or_lfs_context"),
        "tumor_type": str(raw.get("tumor_type") or "").strip() or None,
        "tumor_purity": _parse_vaf_fraction(
            raw.get("tumor_purity"),
            raw_vaf_pct=raw.get("tumor_cellularity_pct"),
        ),
        "ctdna_max_somatic_driver_vaf": _parse_vaf_fraction(raw.get("ctdna_max_somatic_driver_vaf")),
        "ctdna_tumor_fraction": _parse_vaf_fraction(raw.get("ctdna_tumor_fraction")),
    }


_HEMATOLOGIC_MALIGNANCY_RE = re.compile(
    r"\b(?:aml|mds|mpn|cmml|cml|all\b|cll\b|myeloid|leukemia|leukaemia|myelodysplas\w*|"
    r"myeloproliferat\w*|myelofibrosis|polycythemia\s+vera|essential\s+thrombocythemia|"
    r"lymphoma|myeloma)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. CHIP (Clonal Hematopoiesis of Indeterminate Potential) Detector
# ---------------------------------------------------------------------------


def detect_suspected_chip_variant(
    variant: ChipVariantInput | VariantAuditCandidate | VerifiedVariant | Mapping[str, Any],
    *,
    default_assay_type: str = "unknown",
    default_matched_normal_sequenced: Optional[bool] = None,
    default_tumor_type: Optional[str] = None,
    default_tumor_purity: Optional[float] = None,
    default_ctdna_max_somatic_driver_vaf: Optional[float] = None,
    default_ctdna_tumor_fraction: Optional[float] = None,
    low_vaf_threshold: float = 0.10,
    solid_high_purity_vaf_cap: float = 0.15,
    ctdna_high_vaf_cap: float = 0.35,
    constitutional_normal_vaf_cutoff: float = 0.35,
    min_matched_normal_depth: int = 30,
) -> Optional[DeterministicForensicFlag]:
    """Deterministically evaluate a single variant for suspected Clonal Hematopoiesis (CHIP)."""
    rec = _coerce_variant_fields(variant)
    gene_u = rec["gene_u"]
    if not gene_u:
        return None

    eff_tumor_type = rec["tumor_type"] or default_tumor_type
    if eff_tumor_type and _HEMATOLOGIC_MALIGNANCY_RE.search(eff_tumor_type):
        return None

    assay_type = rec["assay_type"]
    if assay_type == "unknown" and default_assay_type:
        assay_type = _normalize_assay_type(default_assay_type)

    # Dedicated constitutional germline blood/saliva assays are outside somatic ctDNA/tumor-only CHIP triage
    if assay_type == "germline_blood":
        return None

    is_canonical_chip = gene_u in CANONICAL_CHIP_GENES
    is_low_vaf_confounder = gene_u in LOW_VAF_CHIP_CONFOUNDER_GENES
    is_ctdna_extended_chip = assay_type == "ctdna" and gene_u in CTDNA_EXTENDED_CHIP_GENES
    if not (is_canonical_chip or is_low_vaf_confounder or is_ctdna_extended_chip):
        return None

    # Ignore non-detected zero-VAF records (variant absent from sample)
    vaf = rec["vaf"]
    if vaf is not None and vaf <= 0.0:
        return None

    # Skip quarantined false-positive sequencing artifacts or non-PASS caller filters
    flt_up = rec["caller_filter"].strip().upper()
    if (
        rec["verdict"] == "FALSE_POSITIVE_ARTIFACT"
        or has_artifact_filter_token(rec["caller_filter"])
        or (flt_up and flt_up not in {"PASS", "NO_CALL_BAM_FALLBACK", "BAM_RESCUED"})
    ):
        return None

    matched_seq = rec["matched_normal_sequenced"]
    if matched_seq is None:
        if assay_type == "tumor_normal" or rec["matched_normal_depth"] is not None or rec["matched_normal_vaf"] is not None:
            matched_seq = True
        elif default_matched_normal_sequenced is not None:
            matched_seq = default_matched_normal_sequenced
        elif assay_type in {"ctdna", "tumor_only"}:
            matched_seq = False

    n_vaf = rec["matched_normal_vaf"]
    n_alt = rec["matched_normal_alt_reads"]
    n_dp = rec["matched_normal_depth"]
    n_cleared_flag = rec["matched_normal_cleared"]
    detected_in_wbc = bool(rec["detected_in_wbc"])

    # Constitutional germline guard: a ~50% / homozygous variant in WBC normal (>= 35% VAF)
    # is a constitutional germline allele rather than somatic clonal hematopoiesis!
    if n_vaf is not None and n_vaf >= constitutional_normal_vaf_cutoff and (n_dp is None or n_dp >= 20):
        return None

    # Confirm whether matched WBC/PBMC normal detected the variant at sub-germline CHIP VAF
    observed_in_normal = (
        detected_in_wbc
        or (n_alt is not None and n_alt > 0)
        or (n_vaf is not None and n_vaf > 0.0)
    )

    # Confirm whether matched WBC/PBMC normal explicitly CLEARED the variant as tumor-specific
    adequate_normal_depth = n_dp is not None and n_dp >= min_matched_normal_depth
    normal_zero = (n_alt is not None and n_alt == 0) or (n_vaf is not None and n_vaf == 0.0)

    is_tumor_specific_cleared = False
    if not observed_in_normal:
        if normal_zero and adequate_normal_depth and n_cleared_flag is not False:
            is_tumor_specific_cleared = True
        elif n_cleared_flag is True and (n_dp is None or adequate_normal_depth):
            is_tumor_specific_cleared = True

    if is_tumor_specific_cleared:
        return None

    eff_purity = rec["tumor_purity"] if rec["tumor_purity"] is not None else default_tumor_purity
    eff_ctdna_driver_vaf = (
        rec["ctdna_max_somatic_driver_vaf"]
        if rec["ctdna_max_somatic_driver_vaf"] is not None
        else default_ctdna_max_somatic_driver_vaf
    )
    eff_ctdna_tf = (
        rec["ctdna_tumor_fraction"]
        if rec["ctdna_tumor_fraction"] is not None
        else default_ctdna_tumor_fraction
    )

    # Solid-tissue high-purity VAF cap: in high-purity (>=40%) solid-tumor tissue without WBC observation,
    # high-VAF (>15%) variants reflect tumor-clonal or germline alleles rather than trace infiltrating WBCs.
    if (
        assay_type == "tumor_only"
        and not observed_in_normal
        and eff_purity is not None
        and eff_purity >= 0.40
        and vaf is not None
        and vaf > solid_high_purity_vaf_cap
    ):
        return None

    # Apply gene-specific trigger criteria
    if is_low_vaf_confounder or is_ctdna_extended_chip:
        if not observed_in_normal:
            if vaf is None:
                return None
            if vaf > low_vaf_threshold:
                # On ctDNA, aging/post-chemotherapy CHIP clones in TP53/ATM/CHEK2/IDH1/2/U2AF1/GNAS
                # frequently reach 10-35% cfDNA VAF and outstrip true tumor-derived ctDNA shed!
                ctdna_exceeds_shed = (
                    assay_type == "ctdna"
                    and vaf <= ctdna_high_vaf_cap
                    and (
                        (eff_ctdna_driver_vaf is not None and vaf > max(low_vaf_threshold, 2.0 * eff_ctdna_driver_vaf))
                        or (eff_ctdna_tf is not None and eff_ctdna_tf < 0.02)
                    )
                )
                if not ctdna_exceeds_shed:
                    return None

    chip_category = (
        "canonical_chip_gene"
        if is_canonical_chip
        else ("ctdna_extended_chip_confounder" if is_ctdna_extended_chip else "low_vaf_ddr_tp53_chip_confounder")
    )
    is_parp_confounder = gene_u in PARP_CHIP_SENSITIVE_GENES
    is_ctdna = assay_type == "ctdna"

    vaf_str = f"VAF {vaf:.1%}" if vaf is not None else "VAF unspecified"
    assay_label = (
        "ctDNA liquid biopsy"
        if is_ctdna
        else ("unmatched tumor-only panel" if assay_type in {"tumor_only", "unknown"} else assay_type)
    )
    normal_note = ""
    if observed_in_normal:
        n_vaf_disp = f" (normal/WBC VAF {n_vaf:.1%})" if n_vaf is not None else ""
        normal_note = f"; variant also observed in matched WBC/normal sequencing{n_vaf_disp}"
    elif matched_seq and normal_zero and n_dp is not None and n_dp < min_matched_normal_depth:
        normal_note = (
            f"; matched normal depth ({n_dp}x) is below the {min_matched_normal_depth}x "
            f"threshold needed to exclude low-VAF CHIP"
        )
    elif not matched_seq:
        normal_note = " without matched WBC/PBMC normal subtraction"

    var_label = rec["variant"] or "unspecified variant"
    if is_canonical_chip:
        summary = (
            f"Suspected Clonal Hematopoiesis (CHIP) artifact in canonical CHIP gene "
            f"{rec['gene']} ({var_label}, {vaf_str}) on {assay_label}{normal_note}."
        )
    else:
        summary = (
            f"Suspected Clonal Hematopoiesis (CHIP) confounder in {rec['gene']} "
            f"({var_label}, {vaf_str} <= {low_vaf_threshold:.0%} threshold) on {assay_label}{normal_note}."
        )

    if is_parp_confounder:
        recommended_action = (
            f"Discuss matched peripheral blood mononuclear cell (WBC/PBMC) normal adjudication or "
            f"orthogonal tumor-tissue confirmation with molecular pathology and the oncology care team "
            f"before relying on this {assay_label} {rec['gene']} call for PARP inhibitor or targeted "
            f"therapy selection."
        )
    else:
        recommended_action = (
            f"Discuss matched WBC/PBMC normal sequencing adjudication with molecular pathology and "
            f"the oncology care team to distinguish clonal hematopoiesis (CHIP) from a true "
            f"tumor-derived alteration before incorporating this {rec['gene']} call into therapeutic decisions."
        )

    severity: Literal["HIGH", "MEDIUM", "INFO"] = (
        "HIGH" if (is_canonical_chip or is_ctdna or is_parp_confounder or observed_in_normal) else "MEDIUM"
    )

    return DeterministicForensicFlag(
        flag_code="SUSPECTED_CHIP_ARTIFACT",
        gene=rec["gene"],
        locus_or_variant=rec["variant"],
        severity=severity,
        summary=summary,
        metrics={
            "gene": gene_u,
            "variant": rec["variant"],
            "vaf": round(vaf, 6) if vaf is not None else None,
            "assay_type": assay_type,
            "chip_category": chip_category,
            "low_vaf_threshold": low_vaf_threshold,
            "matched_normal_sequenced": bool(matched_seq) if matched_seq is not None else False,
            "matched_normal_vaf": round(n_vaf, 6) if n_vaf is not None else None,
            "matched_normal_depth": n_dp,
            "min_matched_normal_depth": min_matched_normal_depth,
            "observed_in_wbc_normal": observed_in_normal,
            "parp_selection_confounder": is_parp_confounder,
        },
        recommended_action=recommended_action,
    )


def detect_suspected_chip_variants(
    variants: Sequence[ChipVariantInput | VariantAuditCandidate | VerifiedVariant | Mapping[str, Any]],
    *,
    default_assay_type: str = "unknown",
    default_matched_normal_sequenced: Optional[bool] = None,
    default_tumor_type: Optional[str] = None,
    default_tumor_purity: Optional[float] = None,
    default_ctdna_max_somatic_driver_vaf: Optional[float] = None,
    default_ctdna_tumor_fraction: Optional[float] = None,
    low_vaf_threshold: float = 0.10,
    min_matched_normal_depth: int = 30,
) -> list[DeterministicForensicFlag]:
    """Screen a batch of variants for suspected Clonal Hematopoiesis (`SUSPECTED_CHIP_ARTIFACT`)."""
    flags: list[DeterministicForensicFlag] = []
    seen: set[tuple[str, str, str]] = set()
    for item in variants:
        flg = detect_suspected_chip_variant(
            item,
            default_assay_type=default_assay_type,
            default_matched_normal_sequenced=default_matched_normal_sequenced,
            default_tumor_type=default_tumor_type,
            default_tumor_purity=default_tumor_purity,
            default_ctdna_max_somatic_driver_vaf=default_ctdna_max_somatic_driver_vaf,
            default_ctdna_tumor_fraction=default_ctdna_tumor_fraction,
            low_vaf_threshold=low_vaf_threshold,
            min_matched_normal_depth=min_matched_normal_depth,
        )
        if flg is None:
            continue
        key = (flg.flag_code, flg.gene.upper(), flg.locus_or_variant)
        if key not in seen:
            seen.add(key)
            flags.append(flg)
    return flags


# ---------------------------------------------------------------------------
# 2. Tumor-Only Somatic -> Germline Conversion Triage (ESMO PMWG)
# ---------------------------------------------------------------------------

_LFS_CONTEXT_RE = re.compile(
    r"\b(?:li[- ]?fraumeni|lfs\b|chompret|hereditary\s+cancer\s+syndrome|"
    r"strong\s+family\s+history\s+of\s+(?:sarcoma|early[- ]onset|breast|brain|adrenocortical)|"
    r"adrenocortical\s+carcinoma|choroid\s+plexus\s+carcinoma)\b",
    re.IGNORECASE,
)


_SYNDROMIC_POLYPOSIS_OR_PHAKOMATOSIS_RE = re.compile(
    r"\b(?:polyposis|fap\b|peutz[- ]?jeghers|pjs\b|cowden|neurofibromatosis|retinoblastoma|"
    r"familial\s+melanoma|multiple\s+endocrine\s+neoplasia|men1\b|men2\b|ppap\b)\b",
    re.IGNORECASE,
)


def _is_founder_germline_allele(gene_u: str, *texts: Optional[str]) -> bool:
    pat = FOUNDER_GERMLINE_ALLELE_PATTERNS.get(gene_u)
    if pat is None:
        return False
    blob = " ".join(t for t in texts if t)
    return bool(blob and pat.search(blob))


def triage_tumor_only_germline_conversion(
    variants: Sequence[GermlineTriageVariantInput | VariantAuditCandidate | VerifiedVariant | Mapping[str, Any]],
    *,
    patient_age_years: Optional[float] = None,
    hereditary_or_lfs_context: bool = False,
    clinical_notes_text: str = "",
    matched_normal_sequenced: bool = False,
    min_germline_vaf: float = 0.30,
    min_germline_indel_vaf: float = 0.20,
    loh_vaf_threshold: float = 0.70,
    tp53_age_cutoff_years: float = 45.0,
    early_onset_age_cutoff_years: float = 30.0,
) -> GermlineConversionTriageReport:
    """Apply ESMO PMWG tumor-only somatic->germline conversion triage."""
    notes_lfs = bool(_has_positive_regex_hit(clinical_notes_text, _LFS_CONTEXT_RE))
    notes_syndromic = bool(_has_positive_regex_hit(clinical_notes_text, _SYNDROMIC_POLYPOSIS_OR_PHAKOMATOSIS_RE))
    default_age = _safe_finite_float(patient_age_years)
    default_lfs = bool(hereditary_or_lfs_context or notes_lfs)
    default_syndromic = bool(hereditary_or_lfs_context or notes_syndromic)

    flags: list[DeterministicForensicFlag] = []
    suppressed: list[GermlineTriageDecision] = []
    evaluated: list[GermlineTriageDecision] = []
    seen_flags: set[tuple[str, str]] = set()

    for item in variants:
        rec = _coerce_variant_fields(item)
        gene_u = rec["gene_u"]
        if not gene_u:
            continue

        var_label = rec["variant"] or "unspecified variant"
        age_y = rec["patient_age_years"] if rec["patient_age_years"] is not None else default_age
        lfs_ctx = (
            bool(rec["hereditary_or_lfs_context"])
            if rec["hereditary_or_lfs_context"] is not None
            else default_lfs
        )
        vaf = rec["vaf"]

        # Skip non-PASS / quarantined artifacts (fail-closed)
        flt_up = rec["caller_filter"].strip().upper()
        if (
            rec["verdict"] == "FALSE_POSITIVE_ARTIFACT"
            or has_artifact_filter_token(rec["caller_filter"])
            or (flt_up and flt_up not in {"PASS", "NO_CALL_BAM_FALLBACK", "BAM_RESCUED"})
        ):
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_NON_PASS_ARTIFACT",
                vaf=vaf,
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Suppressed germline referral for {rec['gene']} {var_label}: variant failed raw "
                    f"caller quality filter ('{rec['caller_filter']}') or was quarantined as an artifact."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        # Skip somatic gene fusions/rearrangements (e.g., KIF5B-RET) — fusions are somatic, not germline predisposition alleles
        if _is_fusion_variant_record(rec):
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_SOMATIC_FUSION_NOT_GERMLINE",
                vaf=vaf,
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Germline confirmation NOT indicated for {rec['gene']} {var_label}: chromosomal "
                    f"gene fusions/rearrangements are somatic structural events rather than constitutional "
                    f"hereditary predisposition mutations."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        # Check whether matched normal / constitutional testing was already performed
        assay_type = rec["assay_type"]
        item_matched_normal = (
            rec["matched_normal_sequenced"]
            if rec["matched_normal_sequenced"] is not None
            else (
                True
                if (assay_type == "tumor_normal" or rec["matched_normal_cleared"] is True)
                else matched_normal_sequenced
            )
        )
        if assay_type == "germline_blood":
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_ALREADY_CONSTITUTIONAL_ASSAY",
                vaf=vaf,
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Tumor-only germline conversion triage not applicable for {rec['gene']} {var_label}: "
                    f"variant was already evaluated on a constitutional germline assay."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        if item_matched_normal:
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_MATCHED_NORMAL_PRESENT",
                vaf=vaf,
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Tumor-only germline conversion triage suppressed for {rec['gene']} {var_label}: "
                    f"matched normal sequencing is already documented."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        is_founder = _is_founder_germline_allele(gene_u, rec["hgvs_c"], rec["hgvs_p"], rec["variant"])
        syndromic_ctx = bool(rec["hereditary_or_lfs_context"]) if rec["hereditary_or_lfs_context"] is not None else default_syndromic
        early_onset_trigger = (age_y is not None and age_y < early_onset_age_cutoff_years) or syndromic_ctx

        # Low-GCR predominantly somatic genes (APC, STK11): suppress in adults >=30y without syndromic context,
        # but trigger germline confirmation under ESMO PMWG early-onset (<30y) or polyposis/Peutz-Jeghers context!
        if gene_u in ESMO_LOW_GCR_SOMATIC_SUPPRESSED_GENES and not early_onset_trigger:
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_LOW_GCR_SOMATIC_GENE",
                vaf=vaf,
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Germline confirmation NOT routinely indicated for tumor-only {rec['gene']} {var_label} "
                    f"per ESMO PMWG: {gene_u} has a low germline conversion rate because tumor-only alterations "
                    f"are predominantly somatic; germline testing is generally reserved for patients aged "
                    f"< {early_onset_age_cutoff_years:g} years or with a matching syndromic clinical phenotype "
                    f"(e.g., polyposis or Peutz-Jeghers features) or suggestive family history."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        # Early-onset (<30y) / syndromic ESMO PMWG genes (PTEN, RB1, NF1, CDKN2A)
        if gene_u in ESMO_EARLY_ONSET_OR_SYNDROMIC_GCR_GENES and not early_onset_trigger:
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_AGE_OR_SYNDROMIC_CRITERIA_NOT_MET",
                vaf=vaf,
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Germline confirmation NOT routinely auto-triggered for tumor-only {rec['gene']} {var_label} "
                    f"without early-onset (< {early_onset_age_cutoff_years:g} years) or syndromic/hereditary features per ESMO PMWG."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        # Age-conditional ESMO PMWG gate for TP53 (Brazilian/European founder p.R337H bypasses older-adult suppression)
        if gene_u in ESMO_AGE_CONDITIONAL_GCR_GENES and not is_founder:
            if not lfs_ctx:
                if age_y is not None and age_y >= tp53_age_cutoff_years:
                    dec = GermlineTriageDecision(
                        gene=rec["gene"],
                        variant=rec["variant"],
                        status="SUPPRESSED",
                        reason_code="SUPPRESSED_TP53_OLDER_ADULT_NO_LFS",
                        vaf=vaf,
                        patient_age_years=age_y,
                        hereditary_or_lfs_context=False,
                        rationale=(
                            f"Germline confirmation NOT routinely indicated for tumor-only TP53 {var_label} "
                            f"at age {age_y:g} years (>= {tp53_age_cutoff_years:g} years) without Li-Fraumeni "
                            f"Syndrome (LFS) or hereditary cancer context per ESMO PMWG: somatic TP53 mutations "
                            f"are highly prevalent in adult solid tumors with a very low germline conversion rate."
                        ),
                    )
                    suppressed.append(dec)
                    evaluated.append(dec)
                    continue
                if age_y is None:
                    dec = GermlineTriageDecision(
                        gene=rec["gene"],
                        variant=rec["variant"],
                        status="SUPPRESSED",
                        reason_code="SUPPRESSED_TP53_AGE_AND_LFS_UNKNOWN",
                        vaf=vaf,
                        patient_age_years=None,
                        hereditary_or_lfs_context=False,
                        rationale=(
                            f"Germline confirmation deferred/not auto-triggered for tumor-only TP53 {var_label}: "
                            f"per ESMO PMWG, TP53 germline follow-up is indicated specifically for patients aged "
                            f"< {tp53_age_cutoff_years:g} years or with Li-Fraumeni Syndrome (LFS) / hereditary "
                            f"history; confirm patient age and family history before referral."
                        ),
                    )
                    suppressed.append(dec)
                    evaluated.append(dec)
                    continue

        # POLE / POLD1 exonuclease-domain PPAP check
        is_pole_pold1_edm = False
        if gene_u in {"POLE", "POLD1"}:
            codon_p = _extract_codon_number(f"{rec['hgvs_p'] or ''} {rec['variant']}")
            lo_p, hi_p = POLE_EXONUCLEASE_DOMAIN_RANGE if gene_u == "POLE" else POLD1_EXONUCLEASE_DOMAIN_RANGE
            is_pole_pold1_edm = codon_p is not None and (lo_p <= codon_p <= hi_p)

        # Non-high-GCR genes are not referred unless founder allele (e.g., CHEK2 c.1100delC), early-onset/syndromic, or POLE/POLD1 EDM
        if (
            gene_u not in ESMO_HIGH_GCR_GENES
            and gene_u not in ESMO_AGE_CONDITIONAL_GCR_GENES
            and gene_u not in ESMO_EARLY_ONSET_OR_SYNDROMIC_GCR_GENES
            and gene_u not in ESMO_LOW_GCR_SOMATIC_SUPPRESSED_GENES
            and not is_founder
            and not is_pole_pold1_edm
        ):
            continue

        # Pathogenicity gate: require P/LP, truncating, founder allele, POLE/POLD1 EDM, or canonical hotspot
        sig_text = rec["clinvar_sig"] or rec["pathogenicity"]
        if _is_explicitly_non_pathogenic_sig(sig_text):
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_NON_PATHOGENIC",
                vaf=vaf,
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Germline confirmation NOT indicated for {rec['gene']} {var_label}: reported "
                    f"significance ('{sig_text}') is not Pathogenic/Likely Pathogenic."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        is_plp = _is_pathogenic_or_oncogenic_sig(sig_text)
        is_trunc = _is_truncating_variant(
            hgvs_c=rec["hgvs_c"],
            hgvs_p=rec["hgvs_p"],
            variant=rec["variant"],
            consequence=rec["consequence"],
            explicit_is_truncating=rec["is_truncating"],
        )
        is_indel_var = is_trunc or _looks_like_indel_or_frameshift(
            " ".join(x for x in (rec["hgvs_c"] or "", rec["hgvs_p"] or "", rec["variant"]) if x)
        )
        is_hotspot = (
            rec["is_canonical_hotspot"]
            or _is_esmo_canonical_hotspot(gene_u, rec["hgvs_p"], rec["variant"])
            or is_founder
            or is_pole_pold1_edm
        )
        if not (is_plp or is_trunc or is_hotspot):
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_UNVERIFIED_PATHOGENICITY",
                vaf=vaf,
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Germline confirmation NOT triggered for {rec['gene']} {var_label}: variant lacks "
                    f"Pathogenic/Likely Pathogenic, truncating, founder, or canonical hotspot evidence."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        # ESMO PMWG VAF cutoff: 20% for indels/truncating calls (accounting for short-read indel alignment ref-bias),
        # 30% for missense SNVs.
        effective_min_vaf = min(min_germline_vaf, min_germline_indel_vaf) if is_indel_var else min_germline_vaf
        if vaf is not None and vaf < effective_min_vaf:
            dec = GermlineTriageDecision(
                gene=rec["gene"],
                variant=rec["variant"],
                status="SUPPRESSED",
                reason_code="SUPPRESSED_LOW_VAF",
                vaf=round(vaf, 6),
                vaf_regime="below_germline_threshold",
                patient_age_years=age_y,
                hereditary_or_lfs_context=lfs_ctx,
                rationale=(
                    f"Germline confirmation suppressed for tumor-only {rec['gene']} {var_label}: "
                    f"VAF {vaf:.1%} is below the germline-compatible threshold (>= {effective_min_vaf:.0%}), "
                    f"favoring a subclonal somatic alteration or CHIP (confirm if personal/family history "
                    f"or unusual copy-number dilution independently warrants clinical genetics review)."
                ),
            )
            suppressed.append(dec)
            evaluated.append(dec)
            continue

        if vaf is None:
            vaf_regime = "vaf_missing_verify"
            reason_code = "HIGH_GCR_MISSING_VAF_VERIFY"
            vaf_desc = (
                "VAF not reported on tumor-only sequencing (verify reported allele fraction and germline status)"
            )
            recommended_action = (
                f"Verify the reported variant allele fraction (VAF) on the tumor-only report for "
                f"{rec['gene']} {var_label}, and discuss confirmatory constitutional germline testing "
                f"(peripheral blood or saliva assay) plus clinical cancer genetics counseling with the "
                f"oncology care team."
            )
            severity: Literal["HIGH", "MEDIUM", "INFO"] = "MEDIUM"
        elif vaf > loh_vaf_threshold:
            vaf_regime = "germline_loh_compatible"
            reason_code = (
                "TP53_EARLY_ONSET_OR_LFS"
                if gene_u == "TP53"
                else "HIGH_GCR_LOH_COMPATIBLE_VAF"
            )
            vaf_desc = f"VAF {vaf:.1%} (> {loh_vaf_threshold:.0%}, compatible with germline carrier plus tumor LOH)"
            recommended_action = (
                f"Discuss confirmatory constitutional germline testing (dedicated peripheral blood or "
                f"saliva assay) and referral for clinical cancer genetics counseling with the oncology "
                f"care team to determine whether tumor-only {rec['gene']} {var_label} reflects an "
                f"inherited predisposition variant with tumor LOH."
            )
            severity = "HIGH"
        else:
            vaf_regime = "germline_heterozygous_range"
            reason_code = (
                "TP53_EARLY_ONSET_OR_LFS"
                if gene_u == "TP53"
                else "HIGH_GCR_GERMLINE_COMPATIBLE_VAF"
            )
            vaf_desc = (
                f"VAF {vaf:.1%} (within {min_germline_vaf:.0%}-{loh_vaf_threshold:.0%} germline-compatible range)"
            )
            recommended_action = (
                f"Discuss confirmatory constitutional germline testing (dedicated peripheral blood or "
                f"saliva assay) and referral for clinical cancer genetics counseling with the oncology "
                f"care team to determine whether tumor-only {rec['gene']} {var_label} is constitutional."
            )
            severity = "HIGH"

        age_context_note = ""
        if gene_u == "TP53":
            ctx_bits = []
            if age_y is not None and age_y < tp53_age_cutoff_years:
                ctx_bits.append(f"patient age {age_y:g}y < {tp53_age_cutoff_years:g}y")
            if lfs_ctx:
                ctx_bits.append("Li-Fraumeni / hereditary cancer context")
            age_context_note = f" ({', '.join(ctx_bits)})" if ctx_bits else ""

        ev_basis = (
            f"ClinVar/pathogenicity '{sig_text}'"
            if is_plp
            else ("truncating/canonical-splice alteration" if is_trunc else "canonical predisposition hotspot")
        )
        summary = (
            f"ESMO PMWG germline confirmation indicated for tumor-only {rec['gene']} {var_label}"
            f"{age_context_note}: high-GCR gene with {ev_basis} and {vaf_desc} in the absence of "
            f"matched normal sequencing."
        )

        dec = GermlineTriageDecision(
            gene=rec["gene"],
            variant=rec["variant"],
            status="INDICATED",
            flag_code="GERMLINE_CONFIRMATION_INDICATED",
            reason_code=reason_code,
            vaf=round(vaf, 6) if vaf is not None else None,
            vaf_regime=vaf_regime,
            patient_age_years=age_y,
            hereditary_or_lfs_context=lfs_ctx,
            rationale=summary,
            recommended_action=recommended_action,
        )
        evaluated.append(dec)

        fkey = (gene_u, rec["variant"])
        if fkey not in seen_flags:
            seen_flags.add(fkey)
            flags.append(
                DeterministicForensicFlag(
                    flag_code="GERMLINE_CONFIRMATION_INDICATED",
                    gene=rec["gene"],
                    locus_or_variant=rec["variant"],
                    severity=severity,
                    summary=summary,
                    metrics={
                        "gene": gene_u,
                        "variant": rec["variant"],
                        "vaf": round(vaf, 6) if vaf is not None else None,
                        "vaf_regime": vaf_regime,
                        "reason_code": reason_code,
                        "evidence_basis": ev_basis,
                        "patient_age_years": age_y,
                        "hereditary_or_lfs_context": lfs_ctx,
                        "matched_normal_sequenced": False,
                        "verify_vaf_required": vaf is None,
                    },
                    recommended_action=recommended_action,
                )
            )

    return GermlineConversionTriageReport(
        flags=flags,
        suppressed_decisions=suppressed,
        evaluated_decisions=evaluated,
    )


# ---------------------------------------------------------------------------
# 3. Pre-Analytical Tissue & Assay Adequacy Auditor (5 NCI-CCC Blind Spots)
# ---------------------------------------------------------------------------

_CELLULARITY_FWD_RE = re.compile(
    r"(?:tumor\s+(?:cellularity|purity|content|nuclei|fraction|percentage)|"
    r"estimated\s+tumor(?:\s+cell)?\s+(?:content|percentage|cellularity|purity))"
    r"(?:\s*(?:is|was|of|:|=|approx\.?|approximately|~))?\s*"
    r"(?P<comp><=|>=|<|>|less\s+than|at\s+least|minimum\s+of|greater\s+than)?\s*"
    r"(?P<low>\d+(?:\.\d+)?)(?:\s*[-–to]+\s*(?P<high>\d+(?:\.\d+)?))?\s*%",
    re.IGNORECASE,
)
_CELLULARITY_REV_RE = re.compile(
    r"(?P<comp><=|>=|<|>|less\s+than|at\s+least|greater\s+than)?\s*"
    r"(?P<low>\d+(?:\.\d+)?)(?:\s*[-–]\s*(?P<high>\d+(?:\.\d+)?))?\s*%\s+"
    r"(?:estimated\s+)?tumor\s+(?:cellularity|purity|content|nuclei|fraction)",
    re.IGNORECASE,
)
_LOW_CELLULARITY_QUAL_RE = re.compile(
    r"\b(?:low\s+tumor\s+(?:cellularity|purity|content)|scant\s+tumor\s+(?:cellularity|cells)|"
    r"paucicellular\s+tumor|insufficient\s+tumor\s+(?:cellularity|nuclei))\b",
    re.IGNORECASE,
)

_BONE_SITE_RE = re.compile(
    r"\b(?:bone\s+(?:biopsy|core|lesion|metastas[ie]s|met\b|specimen|tissue|resection|marrow\s+(?:core|trephine|biopsy))|"
    r"osseous\s+(?:biopsy|lesion|metastas[ie]s|specimen|tissue)|"
    r"skeletal\s+(?:biopsy|lesion|metastas[ie]s|specimen)|"
    r"iliac\s+(?:crest|bone|wing)|"
    r"vertebral\s+(?:body|biopsy|lesion|metastas[ie]s)|"
    r"(?:thoracic|lumbar|cervical|sacral)\s+spine\s+(?:biopsy|lesion|metastas[ie]s)|"
    r"femur|femoral\s+(?:bone|lesion|biopsy|neck|shaft)|"
    r"humerus|humeral\s+(?:bone|lesion|biopsy)|"
    r"pelvic\s+bone|sacrum|sacral\s+bone|sternum|sternal\s+(?:biopsy|lesion)|"
    r"rib\s+(?:biopsy|lesion|metastas[ie]s|resection)|calvarium|decalcif(?:ied|ication))\b",
    re.IGNORECASE,
)
_EDTA_DECALC_RE = re.compile(
    r"\b(?:edta(?:\s+decalcif\w*)?|ethylenediaminetetraacetic\s+acid|non-?acid\s+decalcif\w*|"
    r"undecalcified|non-?decalcified|no\s+decalcification\s+(?:was\s+)?(?:performed|used|required))\b",
    re.IGNORECASE,
)
_ACID_DECALC_RE = re.compile(
    r"\b(?:(?:strong[- ]?)?acid\s+decalcif\w*|hydrochloric\s+acid|\bhcl\b\s+decalcif\w*|"
    r"formic\s+acid|nitric\s+acid|rdo\s+decalcif\w*|decalcified\s+in\s+(?:acid|hcl|formic|nitric))\b",
    re.IGNORECASE,
)

_DNA_ONLY_PANEL_RE = re.compile(
    r"\b(?:dna[- ]only\s+(?:ngs|panel|sequencing|assay)|dna[- ]based\s+(?:ngs|panel)\s+without\s+rna|"
    r"foundationone\s*(?:cdx|liquid(?:\s*cdx)?)|msk[- ]?impact(?!\s*(?:heme|with\s+rna|\+\s*rna))|"
    r"guardant\s*360|tempus\s*xt\s+without\s+rna|"
    r"rna\s+(?:fusion\s+)?(?:testing|sequencing|panel|analysis)\s+"
    r"(?:(?:was|were|has|have)\s+)?(?:not\s+(?:yet\s+)?(?:been\s+)?(?:performed|done|completed|run|obtained)|"
    r"omitted|failed|insufficient|unavailable|pending)|"
    r"no\s+rna\s+(?:fusion|sequencing|panel))\b",
    re.IGNORECASE,
)
_NAMED_DNA_ONLY_PANEL_RE = re.compile(
    r"\b(?:foundationone\s*(?:cdx|liquid(?:\s*cdx)?)|msk[- ]?impact|guardant\s*360|pgdx\s+elio)\b",
    re.IGNORECASE,
)
_FUSION_ENRICHED_HISTOLOGY_RE = re.compile(
    r"\b(?:nsclc|non[- ]small\s+cell\s+lung|lung\s+adenocarcinoma|cholangiocarcinoma|biliary|"
    r"pancrea\w*|pdac|sarcoma|salivary|secretory\s+carcinoma|thyroid|glioma|astrocytoma|glioblastoma)\b",
    re.IGNORECASE,
)
_CTDNA_LOW_TF_TEXT_RE = re.compile(
    r"\b(?:ctdna\s+tumor\s+fraction\s*(?:<|<=|of|:)?\s*0?\.\d+\s*%|"
    r"low\s+(?:ctdna|cfdna)\s+(?:shed(?:ding)?|tumor\s+fraction)|"
    r"insufficient\s+ctdna\s+shed(?:ding)?)\b",
    re.IGNORECASE,
)
_FFPE_DEAMINATION_TEXT_RE = re.compile(
    r"\b(?:ffpe\s+deamination|cytosine\s+deamination\s+artifact|"
    r"elevated\s+low[- ]vaf\s+c>t\s+deamination)\b",
    re.IGNORECASE,
)
_RNA_FUSION_DONE_RE = re.compile(
    r"\b(?:rna[- ]?(?:seq|based\s+fusion|fusion\s+(?:panel|testing|sequencing|assay|analysis))|"
    r"whole[- ]?transcriptome\s+(?:rna|sequencing)|anchored\s+multiplex\s+pcr|fusionplex)\b",
    re.IGNORECASE,
)
_RNA_FAILED_RE = re.compile(
    r"\brna\b[^.;\n]{0,55}\b(?:failed|insufficient|"
    r"not\s+(?:yet\s+)?(?:been\s+)?(?:performed|done|completed|run|obtained)|"
    r"unavailable|quantity\s+not\s+sufficient|qns|omitted|pending)\b",
    re.IGNORECASE,
)
_DRIVER_NEGATIVE_RE = re.compile(
    r"\b(?:driver[- ]negative|pan[- ]negative|no\s+(?:actionable|canonical|oncogenic)\s+(?:driver|alteration|mutation)s?|"
    r"egfr[/,\s]+alk[/,\s]+ros1\s+negative|wild[- ]type\s+for\s+(?:egfr|kras|alk|ros1))\b",
    re.IGNORECASE,
)

_PROGRESSION_TEXT_RE = re.compile(
    r"\b(?:disease\s+progression|progressive\s+disease|progressed\s+on|at\s+progression|"
    r"post[- ]progression|recurrence|recurrent\s+disease|relapsed|acquired\s+resistance)\b",
    re.IGNORECASE,
)
_ARCHIVAL_PRIOR_TX_RE = re.compile(
    r"\b(?:archival\s+(?:biopsy|tissue|specimen|block|resection)|"
    r"original\s+(?:biopsy|resection|diagnostic\s+specimen)|"
    r"baseline\s+biopsy\s+prior\s+to|"
    r"obtained\s+prior\s+to\s+(?:targeted|endocrine|hormonal|tki|cdk4/6|anti-?her2))\b",
    re.IGNORECASE,
)
_PRIOR_TARGETED_OR_ENDOCRINE_RE = re.compile(
    r"\b(?:targeted\s+therapy|endocrine\s+therapy|hormonal\s+therapy|aromatase\s+inhibitor|"
    r"cdk4/6\s+inhibitor|egfr\s+tki|alk\s+tki|anti-?her2|"
    r"osimertinib|erlotinib|gefitinib|alectinib|lorlatinib|sotorasib|adagrasib|dabrafenib|encorafenib|"
    r"letrozole|anastrozole|exemestane|tamoxifen|fulvestrant|elacestrant|palbociclib|ribociclib|abemaciclib|"
    r"trastuzumab|enzalutamide|abiraterone)\b",
    re.IGNORECASE,
)
_FRESH_REBIOPSY_DONE_RE = re.compile(
    r"\b(?:fresh\s+(?:re-?biopsy|biopsy|tissue)\s+(?:was\s+|has\s+been\s+)?(?:performed|obtained|completed|collected)|"
    r"repeat\s+biopsy\s+(?:at\s+progression\s+)?(?:was\s+|has\s+been\s+)?(?:performed|obtained|completed)|"
    r"post[- ]progression\s+(?:re-?)?biopsy\s+(?:was\s+|has\s+been\s+)?(?:performed|obtained|completed))\b",
    re.IGNORECASE,
)
_FRESH_REBIOPSY_NOT_DONE_RE = re.compile(
    r"\b(?:(?:fresh|repeat|post[- ]progression)\s+(?:re-?)?biopsy\s+"
    r"(?:(?:was|were|has|have)\s+)?(?:not\s+(?:yet\s+)?(?:been\s+)?(?:performed|done|obtained|completed|collected)|"
    r"declined|deferred|not\s+feasible|pending)|"
    r"(?:no|without)\s+(?:fresh|repeat|post[- ]progression)\s+(?:re-?)?biopsy)\b",
    re.IGNORECASE,
)
_SPECIMEN_AGE_MONTHS_RE = re.compile(
    r"(?:archival\s+)?(?:biopsy|specimen|tissue|resection|block)[^.;\n]{0,45}?"
    r"(?:(\d+(?:\.\d+)?)\s*(months?|mos?|years?|yrs?)\s*(?:old|ago|prior))",
    re.IGNORECASE,
)

_OUTSIDE_PATH_RE = re.compile(
    r"\b(?:outside\s+(?:community\s+)?(?:pathology|hospital|institution|lab|laboratory|biopsy\s+report|slides?)|"
    r"community\s+(?:hospital|pathology|lab|laboratory)|"
    r"external\s+(?:pathology|lab|laboratory))\b",
    re.IGNORECASE,
)
_ACADEMIC_REREVIEW_RE = re.compile(
    r"\b(?:(?:subspecialty|academic|nci[- ]?ccc|expert|central|tertiary|institutional|internal|second[- ]opinion)\s+"
    r"(?:pathology|neuropathology|hematopathology|soft[- ]tissue\s+pathology)\s+"
    r"(?:re-?review|review|consult(?:ation)?|confirmation)|"
    r"outside\s+(?:pathology\s+)?slides?\s+(?:were\s+)?(?:reviewed|re-?reviewed)\s+by\s+"
    r"(?:subspecialty|academic|expert|nci[- ]?ccc|institutional|neuropatholog\w*|hematopatholog\w*)|"
    r"pathology\s+re-?review\s+(?:completed|concordant|confirmed))\b",
    re.IGNORECASE,
)
_REREVIEW_NOT_DONE_RE = re.compile(
    r"\b(?:(?:subspecialty|academic|nci[- ]?ccc|outside|central|expert|pathology)\s+"
    r"(?:(?:pathology|slide)\s+)?(?:re-?review|review)\s+"
    r"(?:(?:was|were|has|have)\s+)?(?:not\s+(?:yet\s+)?(?:been\s+)?(?:performed|done|completed|documented|obtained)|"
    r"pending|unavailable|omitted)|"
    r"without\s+(?:subspecialty|academic|nci[- ]?ccc)\s+(?:pathology\s+)?re-?review|"
    r"slides?\s+(?:were\s+|have\s+)?not\s+(?:yet\s+)?(?:been\s+)?(?:re-?)?reviewed)\b",
    re.IGNORECASE,
)


def _coerce_specimen_metadata(
    raw: SpecimenAssayMetadata | Mapping[str, Any],
) -> SpecimenAssayMetadata:
    if isinstance(raw, SpecimenAssayMetadata):
        return raw
    if isinstance(raw, Mapping):
        return SpecimenAssayMetadata(**dict(raw))
    raise TypeError(f"Unsupported specimen metadata type: {type(raw).__name__}")


def _extract_cellularity_pct_from_text(text: str) -> tuple[Optional[float], bool]:
    """Return `(lowest_parsed_pct, qualitative_low_flag)` from clinical notes text."""
    if not text:
        return None, False
    found_vals: list[float] = []
    for rx in (_CELLULARITY_FWD_RE, _CELLULARITY_REV_RE):
        for m in rx.finditer(text):
            if _is_phrase_negated(text, m.start()):
                continue
            comp = (m.group("comp") or "").strip().lower()
            # Ignore minimum-requirement statements such as ">= 20% minimum required"
            if comp in {">=", ">", "at least", "minimum of", "greater than"}:
                continue
            # Also ignore text immediately followed by "minimum" / "threshold" / "cutoff" / "required"
            tail = text[m.end() : min(len(text), m.end() + 30)].lower()
            if re.match(r"\s*(?:minimum|threshold|cutoff|required|cutoff\s+for)", tail):
                continue
            low_v = _safe_finite_float(m.group("low"))
            high_v = _safe_finite_float(m.group("high"))
            if low_v is None:
                continue
            if comp in {"<", "less than"}:
                # "< 20%" means strictly below 20% (use low_v - 0.1 strictly below threshold)
                found_vals.append(max(0.0, low_v - 0.1))
            elif high_v is not None:
                # Range e.g. "10-15%": use upper bound if both <20, else midpoint
                found_vals.append(high_v if high_v < 20.0 else (low_v + high_v) / 2.0)
            else:
                found_vals.append(low_v)
    qual_low = _has_positive_regex_hit(text, _LOW_CELLULARITY_QUAL_RE) is not None
    return (min(found_vals) if found_vals else None), qual_low


def _extract_specimen_age_months_from_text(text: str) -> Optional[float]:
    if not text:
        return None
    ages: list[float] = []
    for m in _SPECIMEN_AGE_MONTHS_RE.finditer(text):
        val = _safe_finite_float(m.group(1))
        unit = (m.group(2) or "").lower()
        if val is None or val < 0:
            continue
        ages.append(val * 12.0 if unit.startswith("y") else val)
    return max(ages) if ages else None


def audit_preanalytical_tissue_and_assay_adequacy(
    specimen: Optional[SpecimenAssayMetadata | Mapping[str, Any]] = None,
    *,
    specimens: Sequence[SpecimenAssayMetadata | Mapping[str, Any]] = (),
    clinical_notes_text: str = "",
    clinical_texts: Sequence[str] = (),
    reference_date: Optional[date | str] = None,
    min_tumor_cellularity_pct: float = 20.0,
    stale_biopsy_months_threshold: float = 12.0,
    archival_unprogressed_months_threshold: float = 24.0,
) -> PreAnalyticalAdequacyReport:
    """Deterministically audit specimen/assay metadata and clinical notes for 5 NCI-CCC blind spots:

      (a) Low tumor cellularity / purity (< 20%) -> false-negative CNV/deletion/fusion risk
      (b) Bone-site biopsy without documented EDTA decalcification -> acid degradation risk
      (c) DNA-only NGS panel without RNA fusion testing in driver-negative solid tumors
      (d) Stale archival biopsy at progression (> 12-24 months or prior to targeted/endocrine progression)
      (e) Unreviewed outside community pathology without subspecialty NCI-CCC/academic re-review
    """
    spec_list: list[SpecimenAssayMetadata] = []
    if specimen is not None:
        spec_list.append(_coerce_specimen_metadata(specimen))
    for sp in specimens:
        spec_list.append(_coerce_specimen_metadata(sp))
    if not spec_list:
        spec_list.append(SpecimenAssayMetadata(specimen_id="clinical_record"))

    shared_text_parts = [t.strip() for t in (clinical_notes_text, *clinical_texts) if isinstance(t, str) and t.strip()]
    shared_text = "\n".join(shared_text_parts)
    ref_d = _parse_iso_or_us_date(reference_date)

    findings: list[PreAnalyticalAdequacyFinding] = []
    forensic_flags: list[DeterministicForensicFlag] = []
    seen_finding_keys: set[tuple[str, str]] = set()

    def _record(
        flag_code: Literal[
            "LOW_TUMOR_CELLULARITY_PURITY",
            "BONE_BIOPSY_ACID_DECALCIFICATION_RISK",
            "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT",
            "STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION",
            "UNREVIEWED_OUTSIDE_PATHOLOGY",
            "CTDNA_LOW_TUMOR_FRACTION_RISK",
            "FFPE_DEAMINATION_CT_ARTIFACT_RISK",
        ],
        category: str,
        specimen_id: str,
        severity: Literal["HIGH", "MEDIUM", "INFO"],
        summary: str,
        metrics: dict[str, Any],
        recommended_action: str,
    ) -> None:
        key = (flag_code, specimen_id)
        if key in seen_finding_keys:
            return
        seen_finding_keys.add(key)
        findings.append(
            PreAnalyticalAdequacyFinding(
                flag_code=flag_code,
                category=category,
                specimen_id=specimen_id,
                severity=severity,
                summary=summary,
                metrics=metrics,
                recommended_action=recommended_action,
            )
        )
        forensic_flags.append(
            DeterministicForensicFlag(
                flag_code=flag_code,
                gene="PREANALYTICAL_SPECIMEN",
                locus_or_variant=specimen_id,
                severity=severity,
                summary=summary,
                metrics=metrics,
                recommended_action=recommended_action,
            )
        )

    for sp in spec_list:
        combined_text = "\n".join(p for p in (sp.notes.strip(), shared_text) if p)
        sp_id = sp.specimen_id or "primary_specimen"

        # ------------------------------------------------------------------
        # (a) Low tumor cellularity / purity (< 20%)
        # ------------------------------------------------------------------
        cell_pct = _safe_finite_float(sp.tumor_cellularity_pct)
        if cell_pct is None and sp.tumor_purity is not None:
            purity_v = _safe_finite_float(sp.tumor_purity)
            if purity_v is not None and 0.0 <= purity_v <= 1.0:
                cell_pct = purity_v * 100.0
            elif purity_v is not None and 1.0 < purity_v <= 100.0:
                cell_pct = purity_v
        text_cell_pct, qual_low_cell = _extract_cellularity_pct_from_text(combined_text)
        effective_cell_pct = cell_pct if cell_pct is not None else text_cell_pct

        if (effective_cell_pct is not None and effective_cell_pct < min_tumor_cellularity_pct) or (
            effective_cell_pct is None and qual_low_cell
        ):
            pct_desc = (
                f"{effective_cell_pct:g}% (< {min_tumor_cellularity_pct:g}% threshold)"
                if effective_cell_pct is not None
                else f"qualitatively scant/paucicellular (< {min_tumor_cellularity_pct:g}% adequacy threshold)"
            )
            _record(
                flag_code="LOW_TUMOR_CELLULARITY_PURITY",
                category="tumor_cellularity",
                specimen_id=sp_id,
                severity="HIGH",
                summary=(
                    f"Low tumor cellularity/purity in {sp_id} ({pct_desc}): elevated false-negative risk "
                    f"for copy-number alterations (CNVs/amplifications/homozygous deletions), structural "
                    f"fusions, low-VAF driver mutations, and TMB/MSI underestimation."
                ),
                metrics={
                    "tumor_cellularity_pct": round(effective_cell_pct, 2) if effective_cell_pct is not None else None,
                    "min_tumor_cellularity_pct": min_tumor_cellularity_pct,
                    "qualitative_low_cellularity": qual_low_cell,
                },
                recommended_action=(
                    "Discuss specimen tumor cellularity and potential false-negative CNV, deletion, or "
                    "fusion risk with molecular pathology and the oncology care team; consider "
                    "macrodissection of a higher-cellularity block, repeat biopsy, or complementary ctDNA "
                    "testing if expected drivers or copy-number events were not detected."
                ),
            )

        # ------------------------------------------------------------------
        # (b) Bone-site biopsy without documented EDTA decalcification
        # ------------------------------------------------------------------
        site_text = (sp.specimen_site or "").strip()
        decalc_text = (sp.decalcification_method or "").strip()
        is_bone_from_site = bool(site_text and _has_positive_regex_hit(site_text, _BONE_SITE_RE))
        is_bone_from_text = bool(_has_positive_regex_hit(combined_text, _BONE_SITE_RE))
        is_bone = (
            bool(sp.is_bone_specimen)
            if sp.is_bone_specimen is not None
            else (is_bone_from_site or is_bone_from_text)
        )

        # Acid decalcification check (explicit strong-acid overrides vague notes, negation-aware)
        explicit_acid = bool(
            (decalc_text and _has_positive_regex_hit(decalc_text, _ACID_DECALC_RE))
            or (decalc_text.lower() in {"acid", "hcl", "formic", "nitric", "strong_acid", "rdo"})
            or _has_positive_regex_hit(combined_text, _ACID_DECALC_RE)
        )
        edta_from_field = (
            sp.edta_decalcification_documented is True
            or bool(decalc_text and _has_positive_regex_hit(decalc_text, _EDTA_DECALC_RE))
        )
        edta_from_text = bool(_has_positive_regex_hit(combined_text, _EDTA_DECALC_RE))
        edta_cleared = (edta_from_field or edta_from_text) and not explicit_acid and (
            sp.edta_decalcification_documented is not False
        )

        if is_bone and not edta_cleared:
            decalc_desc = (
                "strong-acid decalcification documented"
                if explicit_acid
                else "no documented EDTA (non-acid) decalcification protocol"
            )
            _record(
                flag_code="BONE_BIOPSY_ACID_DECALCIFICATION_RISK",
                category="bone_decalcification",
                specimen_id=sp_id,
                severity="HIGH",
                summary=(
                    f"Bone-site specimen ({site_text or sp_id}) with {decalc_desc}: strong-acid "
                    f"decalcification degrades nucleic acids (DNA/RNA) and protein antigens, creating "
                    f"substantial false-negative risk across NGS, FISH, and IHC assays."
                ),
                metrics={
                    "specimen_site": site_text or None,
                    "decalcification_method": decalc_text or None,
                    "explicit_acid_decalcification": explicit_acid,
                    "edta_decalcification_documented": False,
                },
                recommended_action=(
                    "Discuss decalcification protocol verification with pathology (confirming EDTA vs. "
                    "strong-acid processing) and discuss testing an undecalcified soft-tissue lesion or "
                    "complementary liquid biopsy with the oncology care team if IHC, FISH, or NGS results "
                    "are unexpectedly negative or degraded."
                ),
            )

        # ------------------------------------------------------------------
        # (c) DNA-only NGS panel without RNA fusion testing in driver-negative solid tumors
        # ------------------------------------------------------------------
        panel_low = (sp.sequencing_panel_type or "").strip().lower()
        named_dna_only = (
            _NAMED_DNA_ONLY_PANEL_RE.search(panel_low) is not None
            or _has_positive_regex_hit(combined_text, _NAMED_DNA_ONLY_PANEL_RE) is not None
        )
        text_dna_only = _has_positive_regex_hit(combined_text, _DNA_ONLY_PANEL_RE) is not None or named_dna_only
        text_rna_failed = _has_positive_regex_hit(combined_text, _RNA_FAILED_RE) is not None
        text_rna_done = (
            _has_positive_regex_hit(combined_text, _RNA_FUSION_DONE_RE) is not None and not text_rna_failed
        )

        dna_performed = (
            sp.dna_ngs_performed
            if sp.dna_ngs_performed is not None
            else (
                True
                if (
                    "dna" in panel_low
                    or "ngs" in panel_low
                    or "ctdna" in panel_low
                    or named_dna_only
                    or text_dna_only
                )
                else None
            )
        )
        if sp.rna_fusion_testing_performed is not None:
            rna_performed = bool(sp.rna_fusion_testing_performed)
        elif _has_rna_token(panel_low) or text_rna_done:
            rna_performed = True
        elif panel_low in {"dna_only", "ctdna_dna_only", "dna_ngs_only"} or text_dna_only or text_rna_failed:
            rna_performed = False
        else:
            rna_performed = False

        # Determine driver-negative / fusion-enriched status
        has_canonical_driver = False
        for drv in sp.detected_drivers:
            drv_toks = re.split(r"[\s:/_-]+", str(drv).strip().upper())
            if any(t in _CANONICAL_SOLID_TUMOR_DRIVER_GENES for t in drv_toks):
                has_canonical_driver = True
                break

        fusion_enriched_hist = bool(
            _FUSION_ENRICHED_HISTOLOGY_RE.search(f"{sp.tumor_type or ''} {combined_text}")
        )
        if sp.is_driver_negative is not None:
            driver_neg = bool(sp.is_driver_negative)
        elif has_canonical_driver:
            driver_neg = False
        elif _has_positive_regex_hit(combined_text, _DRIVER_NEGATIVE_RE) is not None:
            driver_neg = True
        else:
            # Fail-closed when DNA-only panel is used without any detected canonical driver
            driver_neg = bool(dna_performed and not rna_performed and (not sp.detected_drivers or fusion_enriched_hist))

        if dna_performed and not rna_performed and driver_neg:
            targets_str = ", ".join(RNA_FUSION_BLIND_SPOT_TARGETS)
            _record(
                flag_code="DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT",
                category="rna_fusion_blind_spot",
                specimen_id=sp_id,
                severity="HIGH",
                summary=(
                    f"DNA-only NGS panel without RNA fusion testing in a driver-negative solid tumor "
                    f"({sp.tumor_type or sp_id}): RNA fusion blind spot risks missing actionable "
                    f"rearrangements and splice-site events including {targets_str}."
                ),
                metrics={
                    "dna_ngs_performed": True,
                    "rna_fusion_testing_performed": False,
                    "is_driver_negative": True,
                    "tumor_type": sp.tumor_type,
                    "rna_fusion_blind_spot_targets": list(RNA_FUSION_BLIND_SPOT_TARGETS),
                },
                recommended_action=(
                    f"Discuss dedicated RNA-based fusion sequencing (e.g., anchored multiplex PCR or "
                    f"whole-transcriptome RNA-seq) with molecular pathology and the oncology care team "
                    f"to evaluate actionable fusions and splice variants ({targets_str}) that DNA-only "
                    f"panels can miss."
                ),
            )

        # ------------------------------------------------------------------
        # (d) Stale archival biopsy at progression (> 12-24 months or prior to targeted/endocrine progression)
        # ------------------------------------------------------------------
        fresh_not_done_text = _has_positive_regex_hit(combined_text, _FRESH_REBIOPSY_NOT_DONE_RE) is not None
        fresh_done = (
            bool(sp.fresh_rebiopsy_performed)
            if sp.fresh_rebiopsy_performed is not None
            else (
                _has_positive_regex_hit(combined_text, _FRESH_REBIOPSY_DONE_RE) is not None
                and not fresh_not_done_text
            )
        )
        age_months = _safe_finite_float(sp.specimen_age_months)
        if age_months is None:
            coll_d = _parse_iso_or_us_date(sp.specimen_collection_date)
            if coll_d is not None and ref_d is not None and ref_d >= coll_d:
                age_months = (ref_d - coll_d).days / 30.4375
        if age_months is None:
            age_months = _extract_specimen_age_months_from_text(combined_text)

        progression_doc = (
            sp.disease_progression_documented
            if sp.disease_progression_documented is not None
            else (_has_positive_regex_hit(combined_text, _PROGRESSION_TEXT_RE) is not None or None)
        )
        prior_tx_doc = (
            sp.prior_targeted_or_endocrine_therapy
            if sp.prior_targeted_or_endocrine_therapy is not None
            else (_has_positive_regex_hit(combined_text, _PRIOR_TARGETED_OR_ENDOCRINE_RE) is not None)
        )
        prior_to_prog = (
            bool(sp.obtained_prior_to_targeted_or_endocrine_progression)
            if sp.obtained_prior_to_targeted_or_endocrine_progression is not None
            else (
                bool(progression_doc)
                and bool(prior_tx_doc)
                and (
                    _has_positive_regex_hit(combined_text, _ARCHIVAL_PRIOR_TX_RE) is not None
                    or (age_months is not None and age_months > 0.0)
                    or sp.prior_targeted_or_endocrine_therapy is True
                )
            )
        )

        stale_triggered = False
        stale_reasons: list[str] = []
        stale_sev: Literal["HIGH", "MEDIUM", "INFO"] = "MEDIUM"
        if not fresh_done:
            if prior_to_prog:
                stale_triggered = True
                stale_sev = "HIGH"
                stale_reasons.append(
                    "specimen obtained prior to progression on targeted or endocrine therapy"
                )
            if age_months is not None:
                if progression_doc is True and age_months > stale_biopsy_months_threshold:
                    stale_triggered = True
                    if age_months > archival_unprogressed_months_threshold:
                        stale_sev = "HIGH"
                    stale_reasons.append(
                        f"archival specimen is ~{age_months:.1f} months old at disease progression "
                        f"(> {stale_biopsy_months_threshold:g} months)"
                    )
                elif progression_doc is None and age_months > archival_unprogressed_months_threshold:
                    stale_triggered = True
                    stale_reasons.append(
                        f"archival specimen is ~{age_months:.1f} months old "
                        f"(> {archival_unprogressed_months_threshold:g} months)"
                    )

        if stale_triggered:
            _record(
                flag_code="STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION",
                category="stale_archival_biopsy",
                specimen_id=sp_id,
                severity=stale_sev,
                summary=(
                    f"Stale archival biopsy caveat for {sp_id} ({'; '.join(stale_reasons)}): "
                    f"archival tissue may not reflect clonal evolution, acquired resistance mutations, "
                    f"histologic transformation (e.g., SCLC/neuroendocrine transformation), or receptor "
                    f"conversion (ER/PR/HER2)."
                ),
                metrics={
                    "specimen_age_months": round(age_months, 1) if age_months is not None else None,
                    "disease_progression_documented": progression_doc,
                    "prior_targeted_or_endocrine_therapy": prior_tx_doc,
                    "obtained_prior_to_targeted_or_endocrine_progression": prior_to_prog,
                    "fresh_rebiopsy_performed": False,
                },
                recommended_action=(
                    "Discuss whether a fresh progression re-biopsy (and/or paired ctDNA assessment) "
                    "with the oncology care team is appropriate to evaluate for histologic transformation "
                    "(e.g., small-cell/neuroendocrine transformation), ER/PR/HER2 receptor conversion, or "
                    "acquired resistance alterations."
                ),
            )

        # ------------------------------------------------------------------
        # (e) Unreviewed outside community pathology
        # ------------------------------------------------------------------
        origin_low = (sp.pathology_origin or "").strip().lower()
        outside_from_origin = any(
            tok in origin_low for tok in ("outside", "community", "external", "regional", "non_academic")
        )
        academic_origin = any(
            tok in origin_low for tok in ("nci", "academic", "subspecialty", "in_house", "tertiary", "comprehensive")
        )
        outside_from_text = _has_positive_regex_hit(combined_text, _OUTSIDE_PATH_RE) is not None
        is_outside = (
            bool(sp.is_outside_community_pathology)
            if sp.is_outside_community_pathology is not None
            else (outside_from_origin or (outside_from_text and not academic_origin))
        )

        rereview_explicit_missing = _has_positive_regex_hit(combined_text, _REREVIEW_NOT_DONE_RE) is not None
        rereview_from_text = (
            _has_positive_regex_hit(combined_text, _ACADEMIC_REREVIEW_RE) is not None
            and not rereview_explicit_missing
        )
        rereview_documented = (
            bool(sp.academic_or_subspecialty_rereview_documented)
            if sp.academic_or_subspecialty_rereview_documented is not None
            else rereview_from_text
        )

        if is_outside and not rereview_documented:
            hist_str = f"{sp.tumor_type or ''} {combined_text}".lower()
            high_disc_matches = [
                h for h in HIGH_DISCORDANCE_PATHOLOGY_HISTOLOGIES if re.search(rf"\b{re.escape(h)}\b", hist_str)
            ]
            sev_path: Literal["HIGH", "MEDIUM", "INFO"] = "HIGH" if high_disc_matches else "MEDIUM"
            hist_note = (
                f" (elevated risk histology noted: {', '.join(dict.fromkeys(high_disc_matches))})"
                if high_disc_matches
                else ""
            )
            _record(
                flag_code="UNREVIEWED_OUTSIDE_PATHOLOGY",
                category="outside_pathology_rereview",
                specimen_id=sp_id,
                severity=sev_path,
                summary=(
                    f"Outside/community pathology ({sp_id}) without documented subspecialty NCI-CCC or "
                    f"academic pathology re-review{hist_note}: outside pathology carries a reported "
                    f"15-25% major diagnostic discordance risk, particularly in sarcoma, glioma, "
                    f"lymphoma, and carcinoma of unknown primary (CUP)."
                ),
                metrics={
                    "pathology_origin": sp.pathology_origin or "outside_community",
                    "academic_or_subspecialty_rereview_documented": False,
                    "high_discordance_histology_matches": list(dict.fromkeys(high_disc_matches)),
                },
                recommended_action=(
                    "Discuss requesting outside H&E slide and paraffin block transfer for subspecialty "
                    "NCI-CCC / academic pathology re-review with the oncology care team prior to "
                    "finalizing diagnosis-dependent systemic or surgical treatment plans."
                ),
            )

        # ------------------------------------------------------------------
        # (f) ctDNA low tumor fraction (< 1%) / low-shedding false-negative risk
        # ------------------------------------------------------------------
        ctdna_tf = _parse_vaf_fraction(sp.ctdna_tumor_fraction)
        ctdna_max_vaf = _parse_vaf_fraction(sp.ctdna_max_somatic_vaf)
        low_tf_text = _has_positive_regex_hit(combined_text, _CTDNA_LOW_TF_TEXT_RE) is not None
        if (
            (ctdna_tf is not None and ctdna_tf < 0.01)
            or (ctdna_max_vaf is not None and ctdna_max_vaf < 0.005)
            or low_tf_text
        ):
            tf_desc = (
                f"ctDNA tumor fraction {ctdna_tf:.2%} (< 1.0%)"
                if ctdna_tf is not None
                else (
                    f"maximum somatic ctDNA VAF {ctdna_max_vaf:.2%} (< 0.5%)"
                    if ctdna_max_vaf is not None
                    else "low ctDNA shedding documented"
                )
            )
            _record(
                flag_code="CTDNA_LOW_TUMOR_FRACTION_RISK",
                category="ctdna_low_tumor_fraction",
                specimen_id=sp_id,
                severity="HIGH",
                summary=(
                    f"Low ctDNA tumor fraction / low shedding in {sp_id} ({tf_desc}): negative liquid "
                    f"biopsy results at <1% tumor fraction cannot reliably exclude somatic mutations, "
                    f"amplifications, homozygous deletions, or gene fusions (especially in CNS, mucinous, "
                    f"renal, or low-volume intrathoracic disease)."
                ),
                metrics={
                    "ctdna_tumor_fraction": round(ctdna_tf, 6) if ctdna_tf is not None else None,
                    "ctdna_max_somatic_vaf": round(ctdna_max_vaf, 6) if ctdna_max_vaf is not None else None,
                },
                recommended_action=(
                    "Discuss tumor-tissue NGS/RNA confirmation with the oncology care team rather than "
                    "interpreting a low-tumor-fraction ctDNA report as definitive wild-type clearance."
                ),
            )

        # ------------------------------------------------------------------
        # (g) FFPE low-VAF C>T / G>A cytosine deamination artifact screen
        # ------------------------------------------------------------------
        ffpe_snv_n = _safe_nonneg_int(sp.ffpe_low_vaf_snv_count)
        ffpe_ct_frac = _safe_finite_float(sp.ffpe_low_vaf_ct_ga_fraction)
        ffpe_text = _has_positive_regex_hit(combined_text, _FFPE_DEAMINATION_TEXT_RE) is not None
        if (
            (ffpe_ct_frac is not None and ffpe_ct_frac >= 0.75 and (ffpe_snv_n is None or ffpe_snv_n >= 8))
            or ffpe_text
        ):
            ct_desc = (
                f"{ffpe_ct_frac:.0%} C>T/G>A transitions across {ffpe_snv_n or 'low-VAF'} low-VAF (<5%) SNVs"
                if ffpe_ct_frac is not None
                else "FFPE cytosine deamination signature documented"
            )
            _record(
                flag_code="FFPE_DEAMINATION_CT_ARTIFACT_RISK",
                category="ffpe_deamination_artifact",
                specimen_id=sp_id,
                severity="MEDIUM",
                summary=(
                    f"Suspected archival FFPE cytosine deamination signature in {sp_id} ({ct_desc}): "
                    f"formalin-induced C>T / G>A transitions at low VAF (<5%) can artificially inflate "
                    f"TMB and generate false-positive subclonal SNV calls."
                ),
                metrics={
                    "ffpe_low_vaf_snv_count": ffpe_snv_n,
                    "ffpe_low_vaf_ct_ga_fraction": round(ffpe_ct_frac, 4) if ffpe_ct_frac is not None else None,
                },
                recommended_action=(
                    "Discuss UDG-treated library preparation, duplex UMI confirmation, or fresh tissue / "
                    "ctDNA verification with molecular pathology before acting on low-VAF C>T calls or borderline TMB-H."
                ),
            )

    flagged_codes = list(dict.fromkeys(f.flag_code for f in findings))
    passed_checks = [c for c in PREANALYTICAL_CHECK_CODES if c not in flagged_codes]
    if any(f.severity == "HIGH" for f in findings):
        adequacy_status: Literal["ADEQUATE", "CAVEATS_DETECTED", "HIGH_RISK_BLIND_SPOTS"] = (
            "HIGH_RISK_BLIND_SPOTS"
        )
    elif findings:
        adequacy_status = "CAVEATS_DETECTED"
    else:
        adequacy_status = "ADEQUATE"

    return PreAnalyticalAdequacyReport(
        findings=findings,
        checks_evaluated=list(PREANALYTICAL_CHECK_CODES),
        passed_checks=passed_checks,
        flagged_codes=flagged_codes,
        adequacy_status=adequacy_status,
        deterministic_forensic_flags=forensic_flags,
    )


# ---------------------------------------------------------------------------
# 4. Pan-Tumor / Tissue-Agnostic Biomarker Completeness Matrix (9 Biomarkers)
# ---------------------------------------------------------------------------

_BIOMARKER_KEY_ALIASES: dict[str, str] = {
    "msi": "MSI_H_DMMR",
    "msi_h": "MSI_H_DMMR",
    "msi_h_dmmr": "MSI_H_DMMR",
    "dmmr": "MSI_H_DMMR",
    "mmr": "MSI_H_DMMR",
    "microsatellite_instability": "MSI_H_DMMR",
    "tmb": "TMB_H",
    "tmb_h": "TMB_H",
    "tumor_mutational_burden": "TMB_H",
    "her2": "HER2_IHC_3PLUS",
    "her2_ihc": "HER2_IHC_3PLUS",
    "her2_ihc_3plus": "HER2_IHC_3PLUS",
    "her2_ihc_3+": "HER2_IHC_3PLUS",
    "erbb2": "HER2_IHC_3PLUS",
    "erbb2_cnv": "HER2_IHC_3PLUS",
    "ntrk": "NTRK_FUSIONS",
    "ntrk1": "NTRK_FUSIONS",
    "ntrk2": "NTRK_FUSIONS",
    "ntrk3": "NTRK_FUSIONS",
    "ntrk1_2_3": "NTRK_FUSIONS",
    "ntrk_fusions": "NTRK_FUSIONS",
    "ntrk1_2_3_fusions": "NTRK_FUSIONS",
    "ret": "RET_FUSIONS",
    "ret_fusion": "RET_FUSIONS",
    "ret_fusions": "RET_FUSIONS",
    "braf": "BRAF_V600E",
    "braf_v600e": "BRAF_V600E",
    "nrg1": "NRG1_FUSIONS",
    "nrg1_fusion": "NRG1_FUSIONS",
    "nrg1_fusions": "NRG1_FUSIONS",
    "hrd": "HRD_BRCA1_2",
    "brca": "HRD_BRCA1_2",
    "brca1_2": "HRD_BRCA1_2",
    "hrd_brca1_2": "HRD_BRCA1_2",
    "hrd_brca": "HRD_BRCA1_2",
    "pole": "POLE_POLD1",
    "pold1": "POLE_POLD1",
    "pole_pold1": "POLE_POLD1",
}


def _canonicalize_biomarker_key(raw_key: str) -> Optional[str]:
    norm = re.sub(r"[^a-z0-9+]+", "_", (raw_key or "").strip().lower()).strip("_")
    if norm in _BIOMARKER_KEY_ALIASES:
        return _BIOMARKER_KEY_ALIASES[norm]
    if "msi" in norm or "mmr" in norm:
        return "MSI_H_DMMR"
    if "tmb" in norm or "mutational_burden" in norm:
        return "TMB_H"
    if "her2" in norm or "erbb2" in norm:
        return "HER2_IHC_3PLUS"
    if "ntrk" in norm:
        return "NTRK_FUSIONS"
    if "ret" in norm and "fusion" in norm:
        return "RET_FUSIONS"
    if norm == "ret":
        return "RET_FUSIONS"
    if "braf" in norm:
        return "BRAF_V600E"
    if "nrg1" in norm:
        return "NRG1_FUSIONS"
    if "hrd" in norm or "brca" in norm:
        return "HRD_BRCA1_2"
    if "pole" in norm or "pold1" in norm:
        return "POLE_POLD1"
    return None


def _normalize_biomarker_inputs(
    biomarker_results: Optional[Mapping[str, Any] | Sequence[Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Normalize dict or list-of-dict biomarker inputs into `{canonical_id: record_dict}`."""
    out: dict[str, dict[str, Any]] = {}
    if biomarker_results is None:
        return out
    items: list[tuple[str, Any]] = []
    if isinstance(biomarker_results, Mapping):
        items = [(str(k), v) for k, v in biomarker_results.items()]
    else:
        for entry in biomarker_results:
            if not isinstance(entry, Mapping):
                continue
            key_raw = str(entry.get("biomarker_id") or entry.get("biomarker") or entry.get("name") or "")
            items.append((key_raw, entry))

    def _biomarker_entry_priority(cid: str, rec: Mapping[str, Any]) -> tuple[int, int]:
        raw_val = str(rec.get("status") or rec.get("result") or rec.get("value") or "").strip()
        raw_k = str(rec.get("raw_key") or "").lower()
        assay_s = str(rec.get("assay") or "")
        is_adeq = 1
        if cid == "HER2_IHC_3PLUS":
            if _assay_is_ihc(assay_s) or "ihc" in raw_k or re.search(r"\bihc\b", raw_val, re.IGNORECASE):
                is_adeq = 2
            elif _assay_is_dna_only(assay_s) or "cnv" in raw_k or "erbb2" in raw_k:
                is_adeq = 0
        elif _is_explicit_inadequate_result(raw_val) or _is_explicit_not_tested_result(raw_val):
            is_adeq = 0
        is_pos = 1 if (raw_val.upper() == "TESTED_POSITIVE" or _is_explicit_positive_result(raw_val)) else 0
        if cid == "POLE_POLD1":
            if re.search(r"\b(?:p286r|v411l|s297f|a456p|s478n|l424v)\b", raw_val, re.IGNORECASE) and not re.search(
                r"\b(?:negative|not\s+detected|absent|wild[- ]?type)\b", raw_val, re.IGNORECASE
            ):
                is_pos = 2
        return (is_adeq, is_pos)

    for raw_k, raw_v in items:
        cid = _canonicalize_biomarker_key(raw_k)
        if cid is None:
            continue
        if isinstance(raw_v, Mapping):
            rec = dict(raw_v)
            rec.setdefault("raw_key", raw_k)
        else:
            rec = {"value": raw_v, "result": raw_v, "raw_key": raw_k}
        prev = out.get(cid)
        if prev is None or _biomarker_entry_priority(cid, rec) >= _biomarker_entry_priority(cid, prev):
            out[cid] = rec
    return out


_NEGATED_RNA_RE = re.compile(
    r"(?:\b(?:no|without|non|lacks?|missing)[_\s-]+rna\b|\brna[_\s-]+(?:failed|pending|omitted|insufficient|qns|not[_\s]+performed)\b)",
    re.IGNORECASE,
)


def _has_rna_token(text: str) -> bool:
    s = (text or "").strip().lower()
    if not s or _NEGATED_RNA_RE.search(s):
        return False
    return bool(re.search(r"(?<![a-z])rna(?![a-z])", s))


def _assay_is_dna_only(assay_str: Optional[str]) -> bool:
    s = (assay_str or "").strip().lower()
    if not s:
        return False
    has_rna = _has_rna_token(s) or any(tok in s for tok in ("transcriptome", "amp_pcr", "anchored", "fusionplex"))
    has_fish = bool(re.search(r"\b(?:fish|ish)\b", s))
    if has_rna or has_fish:
        return False
    return any(tok in s for tok in ("dna", "cnv", "ngs", "ctdna", "wes", "wgs", "exome", "panel"))


def _assay_has_rna_or_fish(assay_str: Optional[str]) -> bool:
    s = (assay_str or "").strip().lower()
    if not s:
        return False
    if _NEGATED_RNA_RE.search(s):
        return False
    return _has_rna_token(s) or any(tok in s for tok in ("transcriptome", "anchored", "fusionplex", "rt-pcr", "rtpcr")) or bool(
        re.search(r"\bfish\b", s)
    )


def _assay_is_ihc(assay_str: Optional[str]) -> bool:
    s = (assay_str or "").strip().lower()
    return bool(re.search(r"\bihc\b|immunohistochem", s))


def _is_explicit_inadequate_result(text: str) -> bool:
    s = (text or "").strip().lower()
    return any(
        tok in s
        for tok in (
            "inadequate",
            "indeterminate",
            "cannot be determined",
            "failed qc",
            "qc fail",
            "insufficient",
            "qns",
            "unassessable",
            "equivocal",
        )
    )


def _is_explicit_not_tested_result(text: str) -> bool:
    s = (text or "").strip().lower()
    return s in {"not_tested", "not tested", "untested", "none", "unknown", "pending", "n/a", "na", ""}


def _is_explicit_negative_result(text: str) -> bool:
    s = (text or "").strip().lower()
    if not s or _is_explicit_not_tested_result(s) or _is_explicit_inadequate_result(s):
        return False
    # MMR protein loss/absence denotes dMMR (positive), never pMMR/negative
    if re.search(r"\b(?:mlh1|msh2|msh6|pms2|mmr)\b[^.;\n]{0,30}\b(?:absent|lost|loss|deficient)\b", s):
        return False
    return bool(
        re.search(
            r"(?<!\w)(?:negative|not\s+detected|none\s+detected|absent|wild[- ]?type|wt|"
            r"mss|msi[- ]?(?:stable|low)|pmmr|mmr[- ]?proficient|intact|retained|"
            r"no\s+(?:fusion|alteration|mutation|amplification|rearrangement)s?|"
            r"hrp|hr[- ]?proficient|tmb[- ]?low|tmb[- ]?l|non[- ]?amplified|ihc\s*0|ihc\s*1\+|ihc\s*2\+)(?!\w)",
            s,
        )
    )


def _is_explicit_positive_result(text: str) -> bool:
    s = (text or "").strip().lower()
    if not s or _is_explicit_negative_result(s) or _is_explicit_not_tested_result(s) or _is_explicit_inadequate_result(s):
        return False
    if re.search(r"\b(?:mlh1|msh2|msh6|pms2|mmr)\b[^.;\n]{0,30}\b(?:absent|lost|loss|deficient)\b", s):
        return True
    if re.search(r"\b(?:not|no|negative(?:\s+for)?|absent|ruled\s+out)\b[^.;\n]{0,15}(?:ihc\s*)?3\+", s):
        return False
    return bool(
        re.search(
            r"(?<!\w)(?:positive|detected|present|msi[- ]?h(?:igh)?|dmmr|mmr[- ]?deficient|"
            r"tmb[- ]?h(?:igh)?|hrd[- ]?positive|hr[- ]?deficient|v600e|fusion|rearrangement|"
            r"ihc\s*3\+|3\+|ultramutator)(?!\w)",
            s,
        )
    )


def _is_verified_variant_usable(rec: Mapping[str, Any]) -> bool:
    """Return True if a variant record is not a quarantined artifact or benign filter hit."""
    if rec.get("verdict") in {"FALSE_POSITIVE_ARTIFACT", "FALSE_ALARM_CLEARANCE", "BENIGN_OR_PARALOG_FILTERED"}:
        return False
    flt_raw = str(rec.get("caller_filter") or "PASS").strip()
    flt_up = flt_raw.upper()
    if has_artifact_filter_token(flt_raw) or (
        flt_up and flt_up not in {"PASS", "NO_CALL_BAM_FALLBACK", "BAM_RESCUED"}
    ):
        return False
    if _is_clinvar_benign_sig(rec.get("clinvar_sig")):
        return False
    return True


_NON_FUSION_HYPHEN_SUFFIXES: frozenset[str] = frozenset(
    {
        "DEL",
        "DUP",
        "INS",
        "INDEL",
        "MUT",
        "AMP",
        "GAIN",
        "LOSS",
        "CNV",
        "IHC",
        "NGS",
        "PCR",
        "FISH",
        "ISH",
        "VUS",
        "WT",
        "POS",
        "NEG",
        "LOW",
        "HIGH",
        "EXON",
        "PROM",
        "METH",
        "LOH",
    }
)


def _is_fusion_variant_record(rec: Mapping[str, Any]) -> bool:
    """Return True if a variant record represents a gene fusion / structural rearrangement."""
    blob = " ".join(
        str(rec.get(k) or "") for k in ("variant", "hgvs_c", "hgvs_p", "consequence")
    )
    if re.search(r"\b(?:fusion|rearrangement|translocation)\b|::", blob, re.IGNORECASE):
        return True
    for field_val in (rec.get("variant"), rec.get("consequence")):
        tok = str(field_val or "").strip()
        fm = re.fullmatch(r"([A-Z][A-Z0-9]{1,9})-([A-Z][A-Z0-9]{1,9})", tok)
        if fm:
            left, right = fm.group(1), fm.group(2)
            if left not in {"HLA"} and right not in _NON_FUSION_HYPHEN_SUFFIXES and not re.match(r"^[ACDEFGHIKLMNPQRSTVWY]\d+", right):
                return True
    return False


def _tumor_is_crc(tumor_type: Optional[str]) -> bool:
    s = (tumor_type or "").lower()
    return bool(re.search(r"\b(?:crc|colorectal|colon|rectal|rectum)\b", s))


def _tumor_is_glioma(tumor_type: Optional[str]) -> bool:
    s = (tumor_type or "").lower()
    return bool(re.search(r"\b(?:glioma|glioblastoma|gbm|astrocytoma|oligodendroglioma)\b", s))


def _tumor_is_nrg1_enriched(tumor_type: Optional[str]) -> bool:
    s = (tumor_type or "").lower()
    return bool(
        re.search(
            r"\b(?:nsclc|non[- ]small\s+cell\s+lung|lung\s+adenocarcinoma|pdac|pancrea\w*|"
            r"cholangiocarcinoma|biliary|ima\b|invasive\s+mucinous)\b",
            s,
        )
    )


def build_pan_tumor_biomarker_matrix(
    *,
    biomarker_results: Optional[Mapping[str, Any] | Sequence[Mapping[str, Any]]] = None,
    variants: Sequence[VariantAuditCandidate | VerifiedVariant | Mapping[str, Any]] = (),
    cnv_inputs: Sequence[CnvExpressionInput | Mapping[str, Any]] = (),
    specimen_metadata: Optional[SpecimenAssayMetadata | Mapping[str, Any]] = None,
    tumor_type: Optional[str] = None,
    clinical_notes_text: str = "",
) -> PanTumorBiomarkerMatrix:
    """Build the 9-biomarker pan-tumor / tissue-agnostic completeness matrix with explicit
    `TESTED_POSITIVE` / `TESTED_NEGATIVE` / `NOT_TESTED` / `INADEQUATE_ASSAY` statuses and
    histology/assay-specific NCI-CCC caveats.
    """
    sp = _coerce_specimen_metadata(specimen_metadata) if specimen_metadata is not None else SpecimenAssayMetadata()
    resolved_tumor_type = (tumor_type or sp.tumor_type or "").strip() or None
    bm_map = _normalize_biomarker_inputs(biomarker_results)
    notes = "\n".join(p for p in (clinical_notes_text.strip(), sp.notes.strip()) if p)

    usable_variants = [_coerce_variant_fields(v) for v in variants]
    usable_variants = [v for v in usable_variants if _is_verified_variant_usable(v)]

    # Assay context from specimen metadata + notes
    panel_low = (sp.sequencing_panel_type or "").strip().lower()
    dna_ngs_done = bool(
        sp.dna_ngs_performed
        or ("dna" in panel_low)
        or ("ngs" in panel_low)
        or ("ctdna" in panel_low)
        or bool(usable_variants)
    )
    rna_failed_notes = _has_positive_regex_hit(notes, _RNA_FAILED_RE) is not None
    rna_fusion_done = (
        bool(sp.rna_fusion_testing_performed)
        if sp.rna_fusion_testing_performed is not None
        else (
            _has_rna_token(panel_low)
            or (_has_positive_regex_hit(notes, _RNA_FUSION_DONE_RE) is not None and not rna_failed_notes)
        )
    )
    panel_genes_upper = {g.strip().upper() for g in sp.panel_genes if str(g).strip()}

    # Helper to check ERBB2 CNV from cnv_inputs or variants
    erbb2_cnv_detected: Optional[str] = None
    for cnv in cnv_inputs:
        c_dict = cnv.model_dump() if isinstance(cnv, BaseModel) else (dict(cnv) if isinstance(cnv, Mapping) else {})
        if str(c_dict.get("gene") or "").strip().upper() in {"ERBB2", "HER2"}:
            cn_val = _safe_finite_float(c_dict.get("copy_number"))
            call_t = str(c_dict.get("call_type") or "CNV").upper()
            erbb2_cnv_detected = f"ERBB2 {call_t}" + (f" (CN={cn_val:g})" if cn_val is not None else "")
            break
    if erbb2_cnv_detected is None:
        for v in usable_variants:
            if v["gene_u"] in {"ERBB2", "HER2"} and re.search(
                r"\b(?:amp|amplification|cnv|copy\s+number|gain|cn=)\b",
                f"{v['variant']} {v['consequence'] or ''}",
                re.IGNORECASE,
            ):
                erbb2_cnv_detected = f"ERBB2 {v['variant']}"
                break

    entries: list[PanTumorBiomarkerEntry] = []

    # ------------------------------------------------------------------
    # 1. MSI-H/dMMR
    # ------------------------------------------------------------------
    msi_rec = bm_map.get("MSI_H_DMMR")
    msi_status: PanTumorBiomarkerStatus = "NOT_TESTED"
    msi_assay = str(msi_rec.get("assay") or "") if msi_rec else None
    msi_obs: Optional[str] = None
    msi_ev = "No MSI PCR/NGS or 4-protein MMR IHC result documented."

    if msi_rec is not None:
        raw_val = str(msi_rec.get("status") or msi_rec.get("result") or msi_rec.get("value") or "").strip()
        msi_obs = raw_val or None
        if raw_val.upper() in {"TESTED_POSITIVE", "TESTED_NEGATIVE", "NOT_TESTED", "INADEQUATE_ASSAY"}:
            msi_status = raw_val.upper()  # type: ignore[assignment]
            msi_ev = f"MSI/MMR status documented as {msi_status} ({msi_assay or 'assay unspecified'})."
        elif _is_explicit_inadequate_result(raw_val):
            msi_status = "INADEQUATE_ASSAY"
            msi_ev = f"MSI/MMR result reported as {raw_val} ({msi_assay or 'assay unspecified'})."
        elif _is_explicit_positive_result(raw_val):
            msi_status = "TESTED_POSITIVE"
            msi_ev = f"MSI-H/dMMR positive ({raw_val}; {msi_assay or 'assay unspecified'})."
        elif _is_explicit_negative_result(raw_val):
            msi_status = "TESTED_NEGATIVE"
            msi_ev = f"MSS/pMMR documented ({raw_val}; {msi_assay or 'assay unspecified'})."
        else:
            msi_status = "NOT_TESTED"
    elif notes:
        msi_indet_re = re.compile(r"\b(?:msi\s+(?:indeterminate|cannot\s+be\s+determined|equivocal))\b", re.IGNORECASE)
        msi_neg_re = re.compile(
            r"\b(?:mss\b|msi[- ]?stable|microsatellite\s+stable|pmmr|mmr[- ]?proficient|mmr\s+intact|"
            r"no\s+evidence\s+(?:of|for)\s+(?:msi|microsatellite\s+instability)|"
            r"(?:msi[- ]?h(?:igh)?|dmmr)\s*(?:is\s+|:\s*)?(?:negative|not\s+detected|absent))\b",
            re.IGNORECASE,
        )
        msi_pos_re = re.compile(
            r"\b(?:msi[- ]?h(?:igh)?|dmmr|mmr[- ]?deficient)\b(?!\s*(?:is\s+|:\s*)?(?:negative|not\s+detected|absent))",
            re.IGNORECASE,
        )
        msi_direct_pos_re = re.compile(
            r"\b(?:msi(?:\s+status)?\s*[:=]\s*msi[- ]?h(?:igh)?|"
            r"(?:msi[- ]?h(?:igh)?|dmmr|mmr[- ]?deficient)\s+(?:detected|present|positive|confirmed)|"
            r"(?:mlh1|msh2|msh6|pms2)\s+(?:loss|absent|deficient))\b",
            re.IGNORECASE,
        )
        msi_neg_hit = _has_positive_regex_hit(notes, msi_neg_re)
        msi_pos_hit = _has_biomarker_positive_hit(notes, msi_pos_re)
        if _has_biomarker_positive_hit(notes, msi_indet_re):
            msi_status = "INADEQUATE_ASSAY"
            msi_obs = "MSI indeterminate (notes)"
            msi_ev = "MSI reported as indeterminate/unassessable in clinical notes."
        elif msi_neg_hit and not _has_biomarker_positive_hit(notes, msi_direct_pos_re):
            msi_status = "TESTED_NEGATIVE"
            msi_obs = "MSS/pMMR (notes)"
            msi_ev = "MSS or pMMR documented in clinical notes."
        elif msi_pos_hit:
            msi_status = "TESTED_POSITIVE"
            msi_obs = "MSI-H/dMMR (notes)"
            msi_ev = "MSI-H or dMMR documented in clinical notes."
        elif msi_neg_hit:
            msi_status = "TESTED_NEGATIVE"
            msi_obs = "MSS/pMMR (notes)"
            msi_ev = "MSS or pMMR documented in clinical notes."

    msi_caveats = [
        "NGS MSI calling can yield indeterminate or false-negative results at low tumor cellularity (<20%); 4-protein MMR IHC (MLH1/MSH2/MSH6/PMS2) or PCR provides orthogonal verification.",
        "If dMMR/MSI-H is present, discuss Lynch syndrome germline evaluation (and MLH1 promoter hypermethylation / BRAF V600E reflex testing where relevant).",
    ]
    if _tumor_is_glioma(resolved_tumor_type):
        msi_caveats.insert(
            0,
            "HISTOLOGY MATCH — Post-temozolomide glioma MSH6/MMR loss caveat: acquired somatic MMR deficiency (frequently MSH6 loss after alkylator therapy) in diffuse glioma often manifests subclonal hypermutation without microsatellite instability on PCR and shows low clinical response rates to single-agent PD-1 blockade.",
        )

    entries.append(
        PanTumorBiomarkerEntry(
            biomarker_id="MSI_H_DMMR",
            biomarker_name="MSI-H/dMMR",
            status=msi_status,
            assay_used=msi_assay or None,
            observed_value=msi_obs,
            evidence_summary=msi_ev,
            histology_and_assay_caveats=msi_caveats,
            therapeutic_context="FDA tissue-agnostic immune checkpoint inhibitor biomarker (pembrolizumab for MSI-H/dMMR solid tumors; dostarlimab-gxly for dMMR solid tumors).",
            discussion_cue=(
                "Discuss universal MSI/MMR testing (4-protein IHC and/or validated NGS/PCR) with the oncology care team."
                if msi_status in {"NOT_TESTED", "INADEQUATE_ASSAY"}
                else "Review documented MSI/MMR status with the oncology care team in the context of tumor histology and Lynch screening."
            ),
        )
    )

    # ------------------------------------------------------------------
    # 2. TMB-H (>=10 mut/Mb)
    # ------------------------------------------------------------------
    tmb_rec = bm_map.get("TMB_H")
    tmb_status: PanTumorBiomarkerStatus = "NOT_TESTED"
    tmb_assay = str(tmb_rec.get("assay") or "") if tmb_rec else None
    tmb_obs: Optional[str] = None
    tmb_ev = "No quantitative tumor mutational burden (TMB) result documented."
    tmb_num: Optional[float] = None
    rec_panel_mb = _safe_finite_float(tmb_rec.get("panel_size_mb")) if tmb_rec else None
    tmb_panel_mb = rec_panel_mb if rec_panel_mb is not None else _safe_finite_float(sp.tmb_panel_size_mb)
    tmb_assay_low = f"{tmb_assay or ''} {panel_low}".lower()
    is_btmb_ctdna_only = bool(
        re.search(r"\b(?:btmb|blood\s+tmb|ctdna|cfdna|liquid|plasma|guardant)\b", tmb_assay_low)
        and "tissue" not in tmb_assay_low
    )

    if tmb_rec is not None:
        raw_val = tmb_rec.get("value") if tmb_rec.get("value") is not None else tmb_rec.get("result")
        raw_str = str(tmb_rec.get("status") or raw_val or "").strip()
        tmb_lt_cutoff = False
        tmb_num = _safe_finite_float(raw_val)
        if tmb_num is None and isinstance(raw_val, str):
            m_tmb = re.search(
                r"(?P<op><=|<|>=|>)?\s*(?P<num>\d+(?:\.\d+)?)\s*(?:mut(?:ations)?\s*/\s*mb|mut/mb)",
                raw_val,
                re.IGNORECASE,
            )
            if not m_tmb:
                m_tmb = re.fullmatch(r"\s*(?P<op><=|<|>=|>)?\s*(?P<num>\d+(?:\.\d+)?)\s*", raw_val)
            if m_tmb:
                tmb_num = _safe_finite_float(m_tmb.group("num"))
                tmb_lt_cutoff = m_tmb.group("op") == "<"
        if raw_str.upper() in {"TESTED_POSITIVE", "TESTED_NEGATIVE", "NOT_TESTED", "INADEQUATE_ASSAY"}:
            if is_btmb_ctdna_only and raw_str.upper() in {"TESTED_POSITIVE", "TESTED_NEGATIVE"}:
                tmb_status = "INADEQUATE_ASSAY"
                tmb_obs = raw_str
                tmb_ev = (
                    f"Plasma blood-TMB (bTMB) reported ({raw_str}); FDA pan-tumor pembrolizumab TMB >= 10 mut/Mb "
                    f"companion diagnostic approval is calibrated for tumor tissue rather than ctDNA bTMB."
                )
            else:
                tmb_status = raw_str.upper()  # type: ignore[assignment]
                tmb_obs = raw_str
                tmb_ev = f"TMB status documented as {tmb_status}."
        elif _is_explicit_inadequate_result(raw_str) or (tmb_panel_mb is not None and tmb_panel_mb < 0.8) or is_btmb_ctdna_only:
            tmb_status = "INADEQUATE_ASSAY"
            tmb_obs = f"{tmb_num:g} mut/Mb" if tmb_num is not None else (raw_str or "small/unassessable panel")
            if is_btmb_ctdna_only:
                tmb_ev = (
                    f"ctDNA blood-TMB (bTMB) reported ({tmb_obs}); plasma bTMB is subject to CHIP inflation "
                    f"or low-shed underestimation and is not an FDA-approved tissue TMB >= 10 mut/Mb companion diagnostic."
                )
            elif tmb_panel_mb is not None and tmb_panel_mb < 0.8:
                tmb_ev = f"TMB assay inadequate ({tmb_obs}; panel coding footprint {tmb_panel_mb:g} Mb < 0.8 Mb minimum calibration footprint)."
            else:
                tmb_ev = f"TMB reported as {raw_str} ({tmb_assay or 'assay unspecified'})."
        elif tmb_num is not None and tmb_num >= 0.0:
            tmb_obs = f"<{tmb_num:g} mut/Mb" if tmb_lt_cutoff else f"{tmb_num:g} mut/Mb"
            if tmb_lt_cutoff and tmb_num <= 10.0:
                tmb_status = "TESTED_NEGATIVE"
                tmb_ev = f"TMB reported below 10 mut/Mb threshold (<{tmb_num:g} mut/Mb)."
            elif tmb_num >= 10.0:
                tmb_status = "TESTED_POSITIVE"
                tmb_ev = f"TMB-High documented at {tmb_num:g} mut/Mb (>= 10 mut/Mb cutoff)."
            else:
                tmb_status = "TESTED_NEGATIVE"
                tmb_ev = f"TMB below 10 mut/Mb threshold ({tmb_num:g} mut/Mb)."
        elif _is_explicit_positive_result(raw_str):
            tmb_status = "TESTED_POSITIVE"
            tmb_obs = raw_str
            tmb_ev = f"TMB-H documented ({raw_str})."
        elif _is_explicit_negative_result(raw_str):
            tmb_status = "TESTED_NEGATIVE"
            tmb_obs = raw_str
            tmb_ev = f"TMB-Low/Non-High documented ({raw_str})."
    elif notes:
        m_tmb_txt = _has_biomarker_positive_hit(
            notes,
            re.compile(
                r"\btmb\b[^.;\n]{0,20}?(?P<op><=|<|>=|>)?\s*(?P<num>\d+(?:\.\d+)?)\s*(?:mut(?:ations)?\s*/\s*mb|mut/mb)",
                re.IGNORECASE,
            ),
        )
        if m_tmb_txt:
            tmb_num = _safe_finite_float(m_tmb_txt.group("num"))
            tmb_lt_cutoff = m_tmb_txt.group("op") == "<"
            if tmb_num is not None:
                tmb_obs = f"<{tmb_num:g} mut/Mb" if tmb_lt_cutoff else f"{tmb_num:g} mut/Mb"
                if (tmb_panel_mb is not None and tmb_panel_mb < 0.8) or is_btmb_ctdna_only:
                    tmb_status = "INADEQUATE_ASSAY"
                    tmb_ev = (
                        f"ctDNA bTMB ({tmb_obs}) requires tissue TMB confirmation."
                        if is_btmb_ctdna_only
                        else f"TMB assay inadequate ({tmb_obs}; panel coding footprint {tmb_panel_mb:g} Mb < 0.8 Mb)."
                    )
                elif tmb_lt_cutoff and tmb_num <= 10.0:
                    tmb_status = "TESTED_NEGATIVE"
                    tmb_ev = f"TMB <{tmb_num:g} mut/Mb documented in clinical notes."
                else:
                    tmb_status = "TESTED_POSITIVE" if tmb_num >= 10.0 else "TESTED_NEGATIVE"
                    tmb_ev = f"TMB {tmb_num:g} mut/Mb documented in clinical notes."
        elif _has_biomarker_positive_hit(notes, re.compile(r"\btmb\s+(?:indeterminate|cannot\s+be\s+determined|unassessable)\b", re.IGNORECASE)):
            tmb_status = "INADEQUATE_ASSAY"
            tmb_obs = "TMB indeterminate (notes)"
            tmb_ev = "TMB reported as indeterminate in clinical notes."
        elif _has_positive_regex_hit(notes, re.compile(r"\btmb[- ]?l(?:ow)?\b", re.IGNORECASE)):
            tmb_status = "TESTED_NEGATIVE"
            tmb_obs = "TMB-Low (notes)"
            tmb_ev = "TMB-Low documented in clinical notes."
        elif _has_biomarker_positive_hit(notes, re.compile(r"\btmb[- ]?h(?:igh)?\b", re.IGNORECASE)):
            tmb_status = "TESTED_POSITIVE"
            tmb_obs = "TMB-H (notes)"
            tmb_ev = "TMB-H documented in clinical notes."

    tmb_caveats: list[str] = []
    if _tumor_is_glioma(resolved_tumor_type):
        tmb_caveats.append(
            "HISTOLOGY MATCH — Hypermutated glioma caveat: despite FDA pan-tumor pembrolizumab approval for "
            "TMB >= 10 mut/Mb, temozolomide-induced/acquired hypermutated gliomas typically show limited "
            "single-agent immune checkpoint inhibitor benefit; evaluate mutational etiology (e.g., TMZ/MMR vs. constitutional MMR/POLE)."
        )
    elif _tumor_is_crc(resolved_tumor_type):
        tmb_caveats.append(
            "HISTOLOGY MATCH — MSS CRC caveat: despite FDA pan-tumor pembrolizumab approval for TMB >= 10 mut/Mb, "
            "microsatellite-stable colorectal cancer (MSS CRC) with TMB-H in the absence of a pathogenic "
            "POLE/POLD1 exonuclease domain ultramutator mutation shows reduced ICI benefit."
        )
    tmb_caveats.extend(
        [
            "Histology-specific TMB-H caveat: FDA pan-tumor pembrolizumab approval (>=10 mut/Mb by FoundationOne CDx) "
            "does not guarantee uniform ICI efficacy across all histologies — reduced benefit is documented in "
            "hypermutated glioma and MSS CRC without pathogenic POLE/POLD1 exonuclease domain mutations (and TMB "
            "scores can vary across panels and tumor purity).",
            "Assay & ancestry calibration caveat: tumor-only TMB panels (>=0.8-1.0 Mb coding footprint recommended) can "
            "overestimate TMB by ~1.5-3 mut/Mb in patients of underrepresented genetic ancestries when rare germline "
            "variants are incompletely filtered without matched normal subtraction; plasma ctDNA bTMB uses distinct cutoffs.",
        ]
    )
    entries.append(
        PanTumorBiomarkerEntry(
            biomarker_id="TMB_H",
            biomarker_name="TMB-H (>=10 mut/Mb)",
            status=tmb_status,
            assay_used=tmb_assay or ("DNA NGS" if tmb_status != "NOT_TESTED" else None),
            observed_value=tmb_obs,
            evidence_summary=tmb_ev,
            histology_and_assay_caveats=tmb_caveats,
            therapeutic_context="FDA tissue-agnostic approval for pembrolizumab at TMB >= 10 mut/Mb (companion diagnostic validated), subject to histology-specific efficacy caveats.",
            discussion_cue=(
                "Discuss comprehensive tissue NGS TMB quantification (>=0.8-1.0 Mb coding footprint) with the oncology care team."
                if tmb_status in {"NOT_TESTED", "INADEQUATE_ASSAY"}
                else "Review TMB score with the oncology care team alongside tumor histology, matched-normal calibration, MSI/MMR, and POLE/POLD1 status."
            ),
        )
    )

    # ------------------------------------------------------------------
    # 3. HER2 IHC 3+ (MUST mark INADEQUATE_ASSAY if ONLY DNA CNV/NGS checked without HER2 IHC!)
    # ------------------------------------------------------------------
    her2_rec = bm_map.get("HER2_IHC_3PLUS")
    her2_status: PanTumorBiomarkerStatus = "NOT_TESTED"
    her2_assay: Optional[str] = str(her2_rec.get("assay") or "") if her2_rec else None
    her2_obs: Optional[str] = None
    her2_ev = "No HER2 IHC testing documented."

    ihc_from_notes_pos = None
    if notes:
        for hm in re.finditer(
            r"\bher2\b([^.;\n]{0,25}?)\bihc\s*3\+(?!\s*(?:negative|absent|not\s+detected))",
            notes,
            re.IGNORECASE,
        ):
            if _is_phrase_negated(notes, hm.start()):
                continue
            if re.search(r"\b(?:negative(?:\s+for)?|not|no|without|absent|ruled\s+out)\b", hm.group(1), re.IGNORECASE):
                continue
            sent, pre_sent, post_sent = _extract_biomarker_sentence_context(notes, hm.start(), hm.end())
            if _BIOMARKER_BOILERPLATE_SENTENCE_RE.search(sent):
                continue
            if _BIOMARKER_PRE_LIST_NEGATION_RE.search(_BIOMARKER_CONTRAST_PIVOT_RE.split(pre_sent)[-1]):
                continue
            if _BIOMARKER_POST_NEGATION_RE.search(post_sent[:60]):
                continue
            ihc_from_notes_pos = hm
            break
    ihc_from_notes_neg = _has_positive_regex_hit(
        notes,
        re.compile(
            r"\bher2\b[^.;\n]{0,25}?\bihc\s*(?:0|1\+|2\+|negative)(?!\w)",
            re.IGNORECASE,
        ),
    )
    erbb2_dna_notes = _has_positive_regex_hit(
        notes,
        re.compile(
            r"\berbb2\s+(?:amplif\w*|copy\s+number|cnv|non-?amplified|no\s+amplification|cn\s*=)|"
            r"\bher2\s+(?:amplif\w*|copy\s+number|cnv)\s+(?:by|on)\s+(?:dna|ngs)\b",
            re.IGNORECASE,
        ),
    )

    if her2_rec is not None:
        raw_val = str(her2_rec.get("status") or her2_rec.get("result") or her2_rec.get("value") or "").strip()
        raw_key_low = str(her2_rec.get("raw_key") or "").lower()
        her2_obs = raw_val or None
        rec_assay = str(her2_rec.get("assay") or "")
        rec_is_explicit_dna_cnv = (
            _assay_is_dna_only(rec_assay)
            or "cnv" in raw_key_low
            or "erbb2" in raw_key_low
            or bool(re.search(r"\b(?:cnv|copy\s+number|dna|ngs|cn=|fish|ish|amplif)\b", f"{rec_assay} {raw_val}", re.IGNORECASE))
        )
        is_ihc_explicit = (
            _assay_is_ihc(rec_assay)
            or ("ihc" in raw_key_low)
            or bool(re.search(r"\bihc\b", raw_val, re.IGNORECASE))
            or (sp.her2_ihc_performed is True and not rec_is_explicit_dna_cnv)
        )
        is_dna_or_cnv_only = (
            not is_ihc_explicit
            and (rec_is_explicit_dna_cnv or sp.her2_ihc_performed is False)
        )
        if raw_val.upper() in {"TESTED_POSITIVE", "TESTED_NEGATIVE", "NOT_TESTED", "INADEQUATE_ASSAY"}:
            if is_dna_or_cnv_only and raw_val.upper() != "NOT_TESTED":
                her2_status = "INADEQUATE_ASSAY"
                her2_ev = (
                    f"ONLY DNA CNV/NGS (ERBB2 copy number) checked without HER2 IHC ({raw_val}); "
                    f"inadequate assay for tissue-agnostic HER2 IHC 3+ assessment."
                )
            else:
                her2_status = raw_val.upper()  # type: ignore[assignment]
                her2_ev = f"HER2 IHC 3+ status documented as {her2_status}."
        elif is_dna_or_cnv_only:
            her2_status = "INADEQUATE_ASSAY"
            her2_assay = rec_assay or "DNA NGS/CNV (ERBB2 copy number only)"
            her2_ev = (
                f"ONLY DNA CNV/NGS ERBB2 copy-number testing documented ({raw_val or 'checked'}) without "
                f"HER2 IHC; DNA copy number is an inadequate surrogate for HER2 IHC 3+ protein expression."
            )
        elif _is_explicit_inadequate_result(raw_val):
            her2_status = "INADEQUATE_ASSAY"
            her2_ev = f"HER2 IHC reported as {raw_val} (inadequate/equivocal)."
        elif (
            re.search(r"(?<!\w)(?:ihc\s*)?3\+(?!\w)", raw_val, re.IGNORECASE)
            and not re.search(r"\b(?:not|no|negative(?:\s+for)?|absent|ruled\s+out)\b[^.;\n]{0,15}3\+", raw_val, re.IGNORECASE)
        ) or (
            is_ihc_explicit and _is_explicit_positive_result(raw_val)
        ):
            her2_status = "TESTED_POSITIVE"
            her2_assay = rec_assay or "HER2 IHC"
            her2_ev = f"HER2 IHC 3+ overexpression documented ({raw_val})."
        elif (
            re.search(r"(?<!\w)(?:ihc\s*)?(?:0|1\+|2\+)(?!\w)", raw_val, re.IGNORECASE)
            or re.search(r"\b(?:not|no|negative(?:\s+for)?)\s+(?:ihc\s*)?3\+", raw_val, re.IGNORECASE)
            or _is_explicit_negative_result(raw_val)
        ):
            her2_status = "TESTED_NEGATIVE"
            her2_assay = rec_assay or "HER2 IHC"
            her2_ev = f"HER2 IHC is not 3+ ({raw_val}; negative for tissue-agnostic IHC 3+ criterion)."
        elif _is_explicit_not_tested_result(raw_val):
            her2_status = "NOT_TESTED"
    elif ihc_from_notes_pos:
        her2_status = "TESTED_POSITIVE"
        her2_assay = "HER2 IHC"
        her2_obs = ihc_from_notes_pos.group(0)
        her2_ev = f"HER2 IHC 3+ documented in clinical notes ({her2_obs})."
    elif ihc_from_notes_neg:
        her2_status = "TESTED_NEGATIVE"
        her2_assay = "HER2 IHC"
        her2_obs = ihc_from_notes_neg.group(0)
        her2_ev = f"HER2 IHC non-3+ documented in clinical notes ({her2_obs})."
    elif (
        sp.her2_ihc_performed is not True
        and (
            sp.erbb2_dna_cnv_checked is True
            or erbb2_cnv_detected is not None
            or erbb2_dna_notes is not None
            or (sp.her2_ihc_performed is False and dna_ngs_done)
        )
    ):
        her2_status = "INADEQUATE_ASSAY"
        her2_assay = "DNA NGS/CNV (ERBB2 copy number only)"
        her2_obs = erbb2_cnv_detected or (erbb2_dna_notes.group(0) if erbb2_dna_notes else "ERBB2 DNA CNV only")
        her2_ev = (
            f"ONLY DNA CNV/NGS ERBB2 copy-number evaluation documented ({her2_obs}) without HER2 IHC; "
            f"inadequate assay to establish or rule out HER2 IHC 3+ protein expression."
        )

    is_breast_hist = bool(re.search(r"\b(?:breast|mammary)\b", (resolved_tumor_type or ""), re.IGNORECASE))
    is_nsclc_hist = bool(re.search(r"\b(?:nsclc|non[- ]small\s+cell\s+lung|lung\s+adenocarcinoma)\b", (resolved_tumor_type or ""), re.IGNORECASE))
    erbb2_act_mut = next(
        (
            v
            for v in usable_variants
            if v["gene_u"] in {"ERBB2", "HER2"}
            and not re.search(r"\b(?:amp|amplification|cnv|copy\s+number|gain|cn=)\b", f"{v['variant']} {v['consequence'] or ''}", re.IGNORECASE)
        ),
        None,
    )
    her2_low_detected = bool(
        her2_obs and re.search(r"(?:(?<!\w)(?:1\+|2\+)|her2[- ]?(?:low|ultralow)\b)", her2_obs, re.IGNORECASE)
    )
    her2_caveats = [
        "FDA tissue-agnostic approval of trastuzumab deruxtecan (T-DXd) requires HER2 protein overexpression by IHC (3+); DNA NGS/CNV ERBB2 copy-number testing alone is NOT an adequate substitute and cannot rule out or confirm IHC 3+ status.",
        "In breast cancer (DESTINY-Breast04 / DESTINY-Breast06), HER2-low (IHC 1+ or IHC 2+/ISH-) and HR+ HER2-ultralow status confer FDA-approved T-DXd eligibility even when pan-tumor IHC 3+ is negative; in NSCLC, activating ERBB2 mutations confer FDA-approved T-DXd eligibility regardless of HER2 IHC score.",
    ]
    if is_breast_hist and her2_low_detected:
        her2_ev = (
            f"{her2_ev} BREAST HISTOLOGY NOTE: {her2_obs} qualifies as HER2-low / HER2-ultralow for "
            f"indication-specific trastuzumab deruxtecan (T-DXd) evaluation despite not meeting pan-tumor IHC 3+."
        )
    if is_nsclc_hist and erbb2_act_mut is not None:
        her2_ev = (
            f"{her2_ev} NSCLC ERBB2-MUTANT NOTE: activating ERBB2 alteration ({erbb2_act_mut['variant']}) "
            f"supports FDA-approved trastuzumab deruxtecan (T-DXd) evaluation independent of HER2 IHC 3+ status."
        )
    if _tumor_is_glioma(resolved_tumor_type):
        her2_caveats.insert(
            0,
            "PRIMARY CNS / GLIOMA TISSUE-CONSERVATION CAVEAT: HER2 IHC 3+ overexpression is exceptionally rare in diffuse IDH-mutant/wild-type gliomas; preserve scarce stereotactic brain FFPE tissue for higher-yield CNS molecular assays unless systemic metastatic solid tumor or trial screening specifically requires HER2 IHC.",
        )

    her2_cue = (
        (
            "In primary CNS glioma, routine HER2 IHC 3+ testing is low-yield and tissue-conserving prioritization is favored unless required for a specific CNS-penetrant clinical trial."
            if (_tumor_is_glioma(resolved_tumor_type) and sp.suppress_primary_cns_her2_tissue_wasting_gap)
            else "Discuss dedicated HER2 immunohistochemistry (IHC) testing with pathology and the oncology care team rather than relying on DNA ERBB2 copy-number calls alone."
        )
        if her2_status in {"NOT_TESTED", "INADEQUATE_ASSAY"}
        else (
            "Discuss breast HER2-low / HER2-ultralow trastuzumab deruxtecan (T-DXd) eligibility with the oncology care team."
            if (is_breast_hist and her2_low_detected)
            else (
                "Discuss NSCLC activating ERBB2-mutant trastuzumab deruxtecan (T-DXd) eligibility with the oncology care team."
                if (is_nsclc_hist and erbb2_act_mut is not None)
                else "Review documented HER2 IHC score (including gastric/biliary vs. breast scoring criteria) with pathology and the oncology care team."
            )
        )
    )

    entries.append(
        PanTumorBiomarkerEntry(
            biomarker_id="HER2_IHC_3PLUS",
            biomarker_name="HER2 IHC 3+",
            status=her2_status,
            assay_used=her2_assay or None,
            observed_value=her2_obs,
            evidence_summary=her2_ev,
            histology_and_assay_caveats=her2_caveats,
            therapeutic_context="FDA tissue-agnostic approval for fam-trastuzumab deruxtecan-nxki (T-DXd) in unresectable/metastatic HER2-positive (IHC 3+) solid tumors (plus breast HER2-low/ultralow and NSCLC ERBB2-mutant indications).",
            discussion_cue=her2_cue,
        )
    )

    # ------------------------------------------------------------------
    # Helper for RNA-dependent fusion biomarkers (4. NTRK1/2/3, 5. RET, 7. NRG1)
    # ------------------------------------------------------------------
    def _evaluate_fusion_biomarker(
        *,
        biomarker_id: str,
        biomarker_name: str,
        genes: frozenset[str],
        notes_pos_re: re.Pattern[str],
        notes_neg_re: re.Pattern[str],
        caveats: list[str],
        therapeutic_context: str,
        discussion_missing: str,
        discussion_done: str,
    ) -> PanTumorBiomarkerEntry:
        rec = bm_map.get(biomarker_id)
        f_status: PanTumorBiomarkerStatus = "NOT_TESTED"
        f_assay: Optional[str] = str(rec.get("assay") or "") if rec else None
        f_obs: Optional[str] = None
        f_ev = f"No RNA-based {biomarker_name} testing documented."

        # Check verified variants for actual fusion call
        var_fusion_hit = next(
            (v for v in usable_variants if v["gene_u"] in genes and _is_fusion_variant_record(v)),
            None,
        )
        if var_fusion_hit is not None:
            f_status = "TESTED_POSITIVE"
            f_obs = f"{var_fusion_hit['gene']} {var_fusion_hit['variant']}"
            f_assay = f_assay or ("RNA/DNA NGS" if rna_fusion_done else "DNA NGS")
            f_ev = f"Verified {biomarker_name} detected ({f_obs})."
        elif rec is not None:
            raw_val = str(rec.get("status") or rec.get("result") or rec.get("value") or "").strip()
            f_obs = raw_val or None
            rec_assay = str(rec.get("assay") or "")
            rec_has_rna_or_fish = _assay_has_rna_or_fish(rec_assay) or (not _assay_is_dna_only(rec_assay) and rna_fusion_done)
            rec_is_dna_only = _assay_is_dna_only(rec_assay) or (not rec_has_rna_or_fish and dna_ngs_done and not rna_fusion_done)
            if raw_val.upper() in {"TESTED_POSITIVE", "TESTED_NEGATIVE", "NOT_TESTED", "INADEQUATE_ASSAY"}:
                if raw_val.upper() == "TESTED_NEGATIVE" and rec_is_dna_only:
                    f_status = "INADEQUATE_ASSAY"
                    f_assay = rec_assay or "DNA-only NGS (no RNA fusion coverage)"
                    f_ev = f"{biomarker_name} checked only via DNA-only panel without RNA fusion coverage (inadequate to exclude fusions)."
                else:
                    f_status = raw_val.upper()  # type: ignore[assignment]
                    f_ev = f"{biomarker_name} status documented as {f_status}."
            elif _is_explicit_inadequate_result(raw_val):
                f_status = "INADEQUATE_ASSAY"
                f_ev = f"{biomarker_name} assay reported as {raw_val}."
            elif _is_explicit_positive_result(raw_val) and not re.search(r"\b(?:point\s+mutation|missense|m918t|c634)\b", raw_val, re.IGNORECASE):
                f_status = "TESTED_POSITIVE"
                f_assay = rec_assay or ("RNA fusion panel" if rna_fusion_done else "NGS/FISH")
                f_ev = f"{biomarker_name} positive ({raw_val})."
            elif _is_explicit_negative_result(raw_val):
                if rec_has_rna_or_fish:
                    f_status = "TESTED_NEGATIVE"
                    f_assay = rec_assay or "RNA fusion panel"
                    f_ev = f"{biomarker_name} negative on RNA/FISH-capable assay ({raw_val})."
                else:
                    f_status = "INADEQUATE_ASSAY"
                    f_assay = rec_assay or "DNA-only NGS (no RNA fusion coverage)"
                    f_ev = (
                        f"{biomarker_name} reported negative on DNA-only assay without RNA fusion coverage "
                        f"({raw_val}); DNA-only sequencing is inadequate to reliably exclude fusions."
                    )
            elif _is_explicit_not_tested_result(raw_val):
                f_status = "INADEQUATE_ASSAY" if (dna_ngs_done and not rna_fusion_done and _assay_is_dna_only(rec_assay)) else "NOT_TESTED"
        elif notes and (
            (m_n := _has_positive_regex_hit(notes, notes_neg_re)) is not None
            or (
                m_n := _has_biomarker_pre_list_negative_hit(
                    notes,
                    re.compile(
                        r"\b(?:" + "|".join(sorted(re.escape(g) for g in genes)) + r"|ntrk\s*1(?:/2(?:/3)?)?)\b"
                        if "NTRK1" in genes
                        else r"\b(?:" + "|".join(sorted(re.escape(g) for g in genes)) + r")\b",
                        re.IGNORECASE,
                    ),
                )
            )
            is not None
        ):
            f_obs = m_n.group(0) if m_n else "negative (notes)"
            if rna_fusion_done:
                f_status = "TESTED_NEGATIVE"
                f_assay = "RNA fusion panel"
                f_ev = f"{biomarker_name} negative with RNA fusion coverage ({f_obs})."
            else:
                f_status = "INADEQUATE_ASSAY"
                f_assay = "DNA-only NGS (no RNA fusion coverage)"
                f_ev = f"{biomarker_name} noted negative without documented RNA fusion coverage ({f_obs})."
        elif notes and (
            m_p := _has_biomarker_positive_hit(
                notes,
                notes_pos_re,
                require_cue_for_generic_fusion_header=True,
            )
        ) is not None:
            f_status = "TESTED_POSITIVE"
            f_obs = m_p.group(0) if m_p else "positive (notes)"
            f_ev = f"{biomarker_name} positive documented in clinical notes ({f_obs})."
        elif dna_ngs_done and not rna_fusion_done:
            f_status = "INADEQUATE_ASSAY"
            f_assay = "DNA-only NGS (no RNA fusion coverage)"
            f_ev = (
                f"Only DNA-only NGS panel documented without RNA fusion testing; inadequate assay to "
                f"reliably exclude {biomarker_name}."
            )
        elif rna_fusion_done:
            f_status = "TESTED_NEGATIVE"
            f_assay = "RNA fusion panel"
            f_ev = f"RNA fusion sequencing performed with no {biomarker_name} reported."

        return PanTumorBiomarkerEntry(
            biomarker_id=biomarker_id,
            biomarker_name=biomarker_name,
            status=f_status,
            assay_used=f_assay or None,
            observed_value=f_obs,
            evidence_summary=f_ev,
            histology_and_assay_caveats=caveats,
            therapeutic_context=therapeutic_context,
            discussion_cue=discussion_missing if f_status in {"NOT_TESTED", "INADEQUATE_ASSAY"} else discussion_done,
        )

    # ------------------------------------------------------------------
    # 4. NTRK1/2/3 fusions
    # ------------------------------------------------------------------
    entries.append(
        _evaluate_fusion_biomarker(
            biomarker_id="NTRK_FUSIONS",
            biomarker_name="NTRK1/2/3 fusions",
            genes=frozenset({"NTRK1", "NTRK2", "NTRK3"}),
            notes_pos_re=re.compile(
                r"\b(?:ntrk[123]?\s*(?:fusion|rearrangement|translocation)|(?:etv6|lmna|tpm3|tpr)[-/::]+ntrk[123])\b"
                r"(?!\s*(?:is\s+|:\s*)?(?:negative|not\s+detected|absent))",
                re.IGNORECASE,
            ),
            notes_neg_re=re.compile(r"\bntrk[123]?\s*(?:fusions?\s+)?(?:negative|not\s+detected|absent)\b", re.IGNORECASE),
            caveats=[
                "DNA-only NGS panels frequently miss NTRK2 and NTRK3 (and some NTRK1) fusions due to large repetitive intronic regions; RNA-based fusion sequencing is required to reliably exclude NTRK1/2/3 fusions.",
                "Pan-TRK IHC has reduced sensitivity for NTRK3 fusions and physiologic staining in CNS/smooth-muscle/neuroendocrine tissues; confirm positive IHC with RNA NGS.",
            ],
            therapeutic_context="FDA tissue-agnostic approvals for TRK inhibitors (larotrectinib, entrectinib, repotrectinib) in NTRK1/2/3 fusion-positive solid tumors.",
            discussion_missing="Discuss RNA-based fusion sequencing (anchored multiplex PCR or whole-transcriptome RNA-seq) with molecular pathology and the oncology care team to exclude NTRK1/2/3 fusions.",
            discussion_done="Review NTRK1/2/3 fusion results with the oncology care team (confirming RNA fusion coverage and partner/reading-frame annotation).",
        )
    )

    # ------------------------------------------------------------------
    # 5. RET fusions
    # ------------------------------------------------------------------
    entries.append(
        _evaluate_fusion_biomarker(
            biomarker_id="RET_FUSIONS",
            biomarker_name="RET fusions",
            genes=frozenset({"RET"}),
            notes_pos_re=re.compile(
                r"\b(?:ret\s*(?:fusion|rearrangement|translocation)|(?:kif5b|ccdc6|ncoa4|trim33)[-/::]+ret)\b"
                r"(?!\s*(?:is\s+|:\s*)?(?:negative|not\s+detected|absent))",
                re.IGNORECASE,
            ),
            notes_neg_re=re.compile(r"\bret\s*(?:fusions?\s+)?(?:negative|not\s+detected|absent)\b", re.IGNORECASE),
            caveats=[
                "DNA-only NGS panels can miss RET rearrangements with atypical intronic breakpoints; RNA-based fusion sequencing is recommended for reliable RET fusion exclusion.",
                "Distinguish RET fusions (tissue-agnostic solid-tumor biomarker) from RET activating point mutations (e.g., M918T in medullary thyroid carcinoma, which also warrants germline MEN2 evaluation).",
            ],
            therapeutic_context="FDA tissue-agnostic approval for selpercatinib in RET gene fusion-positive locally advanced or metastatic solid tumors.",
            discussion_missing="Discuss RNA-based fusion sequencing with molecular pathology and the oncology care team to evaluate RET fusions.",
            discussion_done="Review RET fusion status with the oncology care team.",
        )
    )

    # ------------------------------------------------------------------
    # 6. BRAF V600E (MUST include CRC non-agnostic combination exception!)
    # ------------------------------------------------------------------
    braf_rec = bm_map.get("BRAF_V600E")
    braf_status: PanTumorBiomarkerStatus = "NOT_TESTED"
    braf_assay: Optional[str] = str(braf_rec.get("assay") or "") if braf_rec else None
    braf_obs: Optional[str] = None
    braf_ev = "No BRAF V600E testing documented."

    braf_v600e_var = next(
        (
            v
            for v in usable_variants
            if v["gene_u"] == "BRAF"
            and re.search(
                r"\b(?:p\.?v600e|val600glu|c\.1799t>a)\b",
                f"{v['variant']} {v['hgvs_p'] or ''} {v['hgvs_c'] or ''}",
                re.IGNORECASE,
            )
        ),
        None,
    )
    braf_other_var = next((v for v in usable_variants if v["gene_u"] == "BRAF"), None)

    if braf_v600e_var is not None:
        braf_status = "TESTED_POSITIVE"
        braf_obs = f"BRAF {braf_v600e_var['variant']}"
        braf_assay = braf_assay or "DNA NGS"
        braf_ev = f"Verified BRAF V600E alteration detected ({braf_obs})."
    elif braf_rec is not None:
        raw_val = str(braf_rec.get("status") or braf_rec.get("result") or braf_rec.get("value") or "").strip()
        braf_obs = raw_val or None
        if raw_val.upper() in {"TESTED_POSITIVE", "TESTED_NEGATIVE", "NOT_TESTED", "INADEQUATE_ASSAY"}:
            braf_status = raw_val.upper()  # type: ignore[assignment]
            braf_ev = f"BRAF V600E status documented as {braf_status}."
        elif _is_explicit_inadequate_result(raw_val):
            braf_status = "INADEQUATE_ASSAY"
            braf_ev = f"BRAF V600E assay reported as {raw_val}."
        elif _is_explicit_positive_result(raw_val) and not re.search(r"\b(?:v600k|v600r|v600d|non[- ]?v600)\b", raw_val, re.IGNORECASE):
            braf_status = "TESTED_POSITIVE"
            braf_ev = f"BRAF V600E positive documented ({raw_val})."
        elif _is_explicit_negative_result(raw_val) or re.search(r"\b(?:v600k|v600r|v600d|non[- ]?v600|g469|d594|k601)\b", raw_val, re.IGNORECASE):
            braf_status = "TESTED_NEGATIVE"
            braf_ev = f"BRAF V600E negative ({raw_val})."
    elif notes and (
        _has_positive_regex_hit(notes, re.compile(r"\bbraf\s*(?:(?:p\.)?(?:v600e|val600glu)\s+)?(?:is\s+|:\s*)?(?:negative|wild[- ]?type|not\s+detected|absent)\b", re.IGNORECASE))
        or _has_biomarker_pre_list_negative_hit(notes, re.compile(r"\bbraf(?:\s*(?:p\.)?(?:v600e|val600glu))?\b", re.IGNORECASE))
    ):
        braf_status = "TESTED_NEGATIVE"
        braf_obs = "BRAF V600E negative (notes)"
        braf_ev = "BRAF V600E negative / wild-type documented in clinical notes."
    elif notes and _has_biomarker_positive_hit(notes, re.compile(r"\bbraf\s*(?:p\.)?(?:v600e|val600glu)\b(?!\s*(?:is\s+|:\s*)?(?:negative|wild[- ]?type|not\s+detected|absent))", re.IGNORECASE)):
        braf_status = "TESTED_POSITIVE"
        braf_obs = "BRAF V600E (notes)"
        braf_ev = "BRAF V600E documented in clinical notes."
    elif braf_other_var is not None:
        braf_status = "TESTED_NEGATIVE"
        braf_assay = "DNA NGS"
        braf_obs = f"Non-V600E BRAF ({braf_other_var['variant']})"
        braf_ev = f"Non-V600E BRAF alteration ({braf_other_var['variant']}) detected; negative for BRAF V600E."
    elif dna_ngs_done and (not panel_genes_upper or "BRAF" in panel_genes_upper):
        braf_status = "TESTED_NEGATIVE"
        braf_assay = "DNA NGS"
        braf_ev = "BRAF covered by DNA NGS panel with no BRAF V600E mutation reported."

    braf_caveats: list[str] = []
    if _tumor_is_crc(resolved_tumor_type):
        braf_caveats.append(
            "CRC NON-AGNOSTIC COMBINATION EXCEPTION (ACTIVE HISTOLOGY MATCH): The FDA tissue-agnostic "
            "approval of dabrafenib + trametinib for BRAF V600E solid tumors explicitly EXCLUDES "
            "colorectal cancer (CRC) due to adaptive EGFR feedback reactivation; BRAF V600E-mutant CRC "
            "is instead evaluated with BRAF + anti-EGFR regimens (e.g., encorafenib + cetuximab/panitumumab, "
            "with or without chemotherapy per BEACON / BREAKWATER)."
        )
    braf_caveats.append(
        "CRC non-agnostic combination exception: FDA tissue-agnostic dabrafenib + trametinib approval for "
        "BRAF V600E solid tumors explicitly excludes colorectal cancer (CRC), where EGFR-feedback resistance "
        "requires BRAF + anti-EGFR combination therapy (e.g., encorafenib + cetuximab/panitumumab)."
    )
    entries.append(
        PanTumorBiomarkerEntry(
            biomarker_id="BRAF_V600E",
            biomarker_name="BRAF V600E",
            status=braf_status,
            assay_used=braf_assay or None,
            observed_value=braf_obs,
            evidence_summary=braf_ev,
            histology_and_assay_caveats=braf_caveats,
            therapeutic_context=(
                "FDA tissue-agnostic dabrafenib + trametinib approval for BRAF V600E solid tumors "
                "(excluding CRC; CRC uses encorafenib + anti-EGFR combination strategies)."
            ),
            discussion_cue=(
                "Discuss BRAF V600E testing via validated DNA NGS or PCR with the oncology care team."
                if braf_status in {"NOT_TESTED", "INADEQUATE_ASSAY"}
                else (
                    "Discuss CRC-specific BRAF + anti-EGFR combination strategy (e.g., encorafenib + anti-EGFR, noting the dabrafenib + trametinib CRC exclusion) with the oncology care team."
                    if (_tumor_is_crc(resolved_tumor_type) and braf_status == "TESTED_POSITIVE")
                    else "Review BRAF V600E status with the oncology care team in the context of tumor histology."
                )
            ),
        )
    )

    # ------------------------------------------------------------------
    # 7. NRG1 fusions (zenocutuzumab relevance + RNA fusion requirement)
    # ------------------------------------------------------------------
    nrg1_caveats: list[str] = []
    if _tumor_is_nrg1_enriched(resolved_tumor_type):
        nrg1_caveats.append(
            f"HISTOLOGY MATCH ({resolved_tumor_type}): NRG1 fusions are enriched in KRAS-wild-type "
            f"PDAC, invasive mucinous NSCLC, and cholangiocarcinoma — RNA-based fusion testing is "
            f"especially high-yield given zenocutuzumab therapeutic relevance."
        )
    nrg1_caveats.extend(
        [
            "Zenocutuzumab indication scope: zenocutuzumab-zbco (HER2xHER3 bispecific antibody) holds histology-specific FDA accelerated approval for NRG1 fusion-positive NSCLC and pancreatic adenocarcinoma (PDAC), rather than a pan-tumor tissue-agnostic label (off-label / clinical trial activity is reported in cholangiocarcinoma and other solid tumors).",
            "Strict RNA fusion requirement: NRG1 spans >1 Mb of intronic DNA; DNA-only NGS panels routinely miss NRG1 fusions, so RNA-based fusion sequencing is required to exclude NRG1 rearrangements.",
        ]
    )
    entries.append(
        _evaluate_fusion_biomarker(
            biomarker_id="NRG1_FUSIONS",
            biomarker_name="NRG1 fusions",
            genes=frozenset({"NRG1"}),
            notes_pos_re=re.compile(
                r"\b(?:nrg1\s*(?:fusion|rearrangement|translocation)|(?:cd74|slc3a2|atp1b1|sdc4)[-/::]+nrg1)\b"
                r"(?!\s*(?:is\s+|:\s*)?(?:negative|not\s+detected|absent))",
                re.IGNORECASE,
            ),
            notes_neg_re=re.compile(r"\bnrg1\s*(?:fusions?\s+)?(?:negative|not\s+detected|absent)\b", re.IGNORECASE),
            caveats=nrg1_caveats,
            therapeutic_context="Zenocutuzumab (HER2xHER3 bispecific antibody) approved for NRG1 fusion-positive NSCLC and PDAC, with clinical relevance in cholangiocarcinoma and other solid tumors.",
            discussion_missing="Discuss RNA-based fusion sequencing with molecular pathology and the oncology care team to evaluate NRG1 fusions (given zenocutuzumab relevance in NSCLC, PDAC, and cholangiocarcinoma).",
            discussion_done="Review NRG1 fusion results with the oncology care team in the context of zenocutuzumab eligibility and RNA fusion assay coverage.",
        )
    )

    # ------------------------------------------------------------------
    # 8. HRD / BRCA1/2
    # ------------------------------------------------------------------
    hrd_rec = bm_map.get("HRD_BRCA1_2")
    hrd_status: PanTumorBiomarkerStatus = "NOT_TESTED"
    hrd_assay: Optional[str] = str(hrd_rec.get("assay") or "") if hrd_rec else None
    hrd_obs: Optional[str] = None
    hrd_ev = "No HRD genomic scar or BRCA1/2 testing documented."

    is_ovarian_hist = bool(
        re.search(r"\b(?:ovarian|ovary|fallopian\s+tube|primary\s+peritoneal)\b", (resolved_tumor_type or ""), re.IGNORECASE)
    )
    brca_plp_var = next(
        (
            v
            for v in usable_variants
            if v["gene_u"] in {"BRCA1", "BRCA2", "PALB2", "RAD51C", "RAD51D"}
            and (
                _is_pathogenic_or_oncogenic_sig(v["clinvar_sig"] or v["pathogenicity"])
                or _is_truncating_variant(
                    hgvs_c=v["hgvs_c"],
                    hgvs_p=v["hgvs_p"],
                    variant=v["variant"],
                    consequence=v["consequence"],
                    explicit_is_truncating=v["is_truncating"],
                )
            )
        ),
        None,
    )

    if brca_plp_var is not None:
        hrd_status = "TESTED_POSITIVE"
        hrd_obs = f"{brca_plp_var['gene']} {brca_plp_var['variant']}"
        hrd_assay = hrd_assay or "NGS/Germline HRR (BRCA1/2/PALB2/RAD51C/D)"
        hrd_ev = f"Verified pathogenic/truncating homologous-recombination {hrd_obs} alteration detected."
    elif hrd_rec is not None:
        raw_val = str(hrd_rec.get("status") or hrd_rec.get("result") or hrd_rec.get("value") or "").strip()
        hrd_obs = raw_val or None
        gis_val = _safe_finite_float(hrd_rec.get("gis_score"))
        loh_pct_val = _safe_finite_float(
            hrd_rec.get("loh_score") if hrd_rec.get("loh_score") is not None else hrd_rec.get("loh_pct")
        )
        if raw_val.upper() in {"TESTED_POSITIVE", "TESTED_NEGATIVE", "NOT_TESTED", "INADEQUATE_ASSAY"}:
            hrd_status = raw_val.upper()  # type: ignore[assignment]
            hrd_ev = f"HRD / BRCA1/2 status documented as {hrd_status}."
        elif _is_explicit_inadequate_result(raw_val):
            hrd_status = "INADEQUATE_ASSAY"
            hrd_ev = f"HRD / BRCA1/2 assay reported as {raw_val}."
        elif (
            (gis_val is not None and gis_val >= 42.0)
            or (loh_pct_val is not None and loh_pct_val >= 16.0)
            or _is_explicit_positive_result(raw_val)
        ):
            hrd_status = "TESTED_POSITIVE"
            scar_lbl = (
                f"GIS {gis_val:g}"
                if (gis_val is not None and gis_val >= 42.0)
                else (f"gLOH {loh_pct_val:g}%" if (loh_pct_val is not None and loh_pct_val >= 16.0) else raw_val)
            )
            hrd_ev = f"HRD / BRCA1/2 positive ({raw_val or scar_lbl})."
        elif (
            (gis_val is not None and gis_val < 42.0)
            or (loh_pct_val is not None and loh_pct_val < 16.0)
            or _is_explicit_negative_result(raw_val)
        ):
            hrd_status = "TESTED_NEGATIVE"
            scar_lbl = (
                f"GIS {gis_val:g}"
                if gis_val is not None
                else (f"gLOH {loh_pct_val:g}%" if loh_pct_val is not None else raw_val)
            )
            hrd_ev = f"HRD / BRCA1/2 negative/proficient ({raw_val or scar_lbl})."
    elif notes and _has_positive_regex_hit(
        notes, re.compile(r"\b(?:hrd\s+(?:indeterminate|failed|insufficient))\b", re.IGNORECASE)
    ):
        hrd_status = "INADEQUATE_ASSAY"
        hrd_obs = "HRD indeterminate (notes)"
        hrd_ev = "HRD assay reported as indeterminate/failed in clinical notes."
    elif notes and (
        _has_positive_regex_hit(
            notes,
            re.compile(
                r"\b(?:hrd[- ]?negative|hr[- ]?proficient|"
                r"no\s+evidence\s+(?:of|for)\s+(?:hrd|homologous\s+recombination\s+deficien\w*)|"
                r"brca(?:1/2|[12])\s+(?:(?:mutations?\s+)?(?:is\s+|:\s*)?(?:negative|wild[- ]?type|not\s+detected|absent)))\b",
                re.IGNORECASE,
            ),
        )
        or _has_biomarker_pre_list_negative_hit(
            notes,
            re.compile(r"\b(?:hrd|homologous\s+recombination\s+deficien\w*|brca(?:1/2|[12]))\b", re.IGNORECASE),
        )
    ):
        hrd_only_brca_wt_in_ovarian = (
            is_ovarian_hist
            and not re.search(r"\b(?:hrd|gis|loh|homologous\s+recombination)\b", notes, re.IGNORECASE)
        )
        if hrd_only_brca_wt_in_ovarian:
            hrd_status = "INADEQUATE_ASSAY"
            hrd_obs = "BRCA1/2 wild-type without genomic-scar HRD (ovarian)"
            hrd_ev = (
                "BRCA1/2 wild-type documented in ovarian/peritoneal/fallopian carcinoma without a "
                "genomic-scar HRD (GIS >= 42 or gLOH >= 16%) assay; BRCA1/2 sequencing alone misses ~50% of HRD-positive ovarian tumors."
            )
        else:
            hrd_status = "TESTED_NEGATIVE"
            hrd_obs = "HRD/BRCA negative (notes)"
            hrd_ev = "HRD-negative / BRCA1/2 negative documented in clinical notes."
    elif notes and _has_biomarker_positive_hit(
        notes,
        re.compile(
            r"\b(?:hrd[- ]?positive|homologous\s+recombination\s+deficien\w*|"
            r"(?:brca(?:1/2|[12])|palb2|rad51[cd])\s+(?:pathogenic|mutant|mutation|positive))"
            r"(?!\s*(?:is\s+|:\s*)?(?:negative|not\s+detected|absent))\b",
            re.IGNORECASE,
        ),
    ):
        hrd_status = "TESTED_POSITIVE"
        hrd_obs = "HRD/BRCA positive (notes)"
        hrd_ev = "HRD-positive or pathogenic BRCA1/2/PALB2/RAD51C/D documented in clinical notes."
    elif dna_ngs_done and (not panel_genes_upper or {"BRCA1", "BRCA2"}.issubset(panel_genes_upper)):
        if is_ovarian_hist:
            hrd_status = "INADEQUATE_ASSAY"
            hrd_assay = "DNA NGS (BRCA1/2 WT; genomic-scar HRD GIS/LOH required in ovarian cancer)"
            hrd_ev = (
                "BRCA1/2 covered on DNA NGS with no pathogenic mutation reported, but separate tissue "
                "genomic-scar HRD (GIS/gLOH) testing is not documented in ovarian/peritoneal carcinoma."
            )
        else:
            hrd_status = "TESTED_NEGATIVE"
            hrd_assay = "DNA NGS (BRCA1/2 sequenced; genomic-scar HRD not separately documented)"
            hrd_ev = "BRCA1/2 covered on DNA NGS with no pathogenic mutation reported; separate genomic-scar HRD assay not documented."

    entries.append(
        PanTumorBiomarkerEntry(
            biomarker_id="HRD_BRCA1_2",
            biomarker_name="HRD / BRCA1/2",
            status=hrd_status,
            assay_used=hrd_assay or None,
            observed_value=hrd_obs,
            evidence_summary=hrd_ev,
            histology_and_assay_caveats=[
                "Somatic DNA panels do not replace constitutional germline BRCA1/2 testing (which also detects large genomic rearrangements/exon deletions); tumor-only P/LP BRCA1/2 warrants ESMO PMWG germline confirmation.",
                "Tissue genomic-scar HRD assays (e.g., GIS/LOH) require adequate tumor cellularity (>=20-30%) and cannot be reliably inferred from ctDNA alone; PARP inhibitor benefit is strongest in BRCA1/2-associated and HRD-positive ovarian, breast, pancreatic, and prostate cancers.",
            ],
            therapeutic_context="Platinum sensitivity and PARP inhibitor eligibility biomarker across BRCA1/2-mutant and HRD-positive solid tumors (ovarian, breast, pancreatic, prostate, and biomarker-selected trials).",
            discussion_cue=(
                "Discuss germline + somatic BRCA1/2 and (where histologically relevant) tissue HRD genomic-scar testing with the oncology care team."
                if hrd_status in {"NOT_TESTED", "INADEQUATE_ASSAY"}
                else "Review BRCA1/2 and HRD findings with the oncology care team, confirming whether both germline and genomic-scar HRD assessments were completed where relevant."
            ),
        )
    )

    # ------------------------------------------------------------------
    # 9. POLE / POLD1 (exonuclease domain ultramutator check)
    # ------------------------------------------------------------------
    pole_rec = bm_map.get("POLE_POLD1")
    pole_status: PanTumorBiomarkerStatus = "NOT_TESTED"
    pole_assay: Optional[str] = str(pole_rec.get("assay") or "") if pole_rec else None
    pole_obs: Optional[str] = None
    pole_ev = "No POLE / POLD1 exonuclease-domain testing documented."
    non_edm_note: Optional[str] = None

    ultramutator_tmb_supported = (tmb_num is not None and tmb_num >= 25.0) or bool(
        re.search(r"\b(?:ultramutator|sbs10[ab]?)\b", notes, re.IGNORECASE)
    )

    def _classify_pole_pold1_variant(v: Mapping[str, Any]) -> tuple[bool, str]:
        g_u = v["gene_u"]
        var_s = f"{v['hgvs_p'] or ''} {v['variant']}"
        pos = _extract_codon_number(var_s)
        is_trunc = _is_truncating_variant(
            hgvs_c=v["hgvs_c"],
            hgvs_p=v["hgvs_p"],
            variant=v["variant"],
            consequence=v["consequence"],
            explicit_is_truncating=v["is_truncating"],
        )
        is_synon = bool(
            re.search(
                r"(?:p\.|\b)(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val|[ACDEFGHIKLMNPQRSTVWY])\d+\1(?![A-Za-z*])",
                str(v["hgvs_p"] or v["variant"] or ""),
            )
        )
        is_plp_edm = _is_pathogenic_or_oncogenic_sig(v["clinvar_sig"] or v["pathogenicity"])
        lo, hi = POLE_EXONUCLEASE_DOMAIN_RANGE if g_u == "POLE" else POLD1_EXONUCLEASE_DOMAIN_RANGE
        hotspots = _POLE_HOTSPOT_CODONS if g_u == "POLE" else _POLD1_HOTSPOT_CODONS
        if pos is not None and lo <= pos <= hi and not is_trunc and not is_synon:
            if pos in hotspots or is_plp_edm or ultramutator_tmb_supported:
                hot_tag = (
                    "canonical ultramutator hotspot"
                    if pos in hotspots
                    else f"exonuclease domain aa {lo}-{hi} with ultramutator/pathogenic support"
                )
                return True, f"{g_u} {v['variant']} ({hot_tag})"
            return (
                False,
                f"{g_u} {v['variant']} (non-hotspot exonuclease-domain VUS at codon {pos} without TMB >= 25 mut/Mb or SBS10 ultramutator confirmation)",
            )
        if pos is not None:
            return False, f"{g_u} {v['variant']} (codon {pos} outside proofreading exonuclease domain aa {lo}-{hi} or truncating)"
        if is_plp_edm and re.search(
            r"\b(?:exonuclease|edm|proofreading|ultramutator)\b",
            f"{v['variant']} {v['consequence'] or ''}",
            re.IGNORECASE,
        ):
            return True, f"{g_u} {v['variant']} (pathogenic exonuclease domain)"
        return False, f"{g_u} {v['variant']} (unverified exonuclease domain status)"

    pole_vars = [v for v in usable_variants if v["gene_u"] in {"POLE", "POLD1"}]
    edm_hits = []
    non_edm_hits = []
    for pv in pole_vars:
        is_edm, desc = _classify_pole_pold1_variant(pv)
        if is_edm:
            edm_hits.append(desc)
        else:
            non_edm_hits.append(desc)

    if edm_hits:
        pole_status = "TESTED_POSITIVE"
        pole_obs = "; ".join(edm_hits)
        pole_assay = pole_assay or "DNA NGS (exonuclease domain)"
        pole_ev = f"Pathogenic/proofreading exonuclease-domain ultramutator candidate detected: {pole_obs}."
    elif pole_rec is not None:
        raw_val = str(pole_rec.get("status") or pole_rec.get("result") or pole_rec.get("value") or "").strip()
        pole_obs = raw_val or None
        if raw_val.upper() in {"TESTED_POSITIVE", "TESTED_NEGATIVE", "NOT_TESTED", "INADEQUATE_ASSAY"}:
            pole_status = raw_val.upper()  # type: ignore[assignment]
            pole_ev = f"POLE / POLD1 status documented as {pole_status}."
        elif _is_explicit_inadequate_result(raw_val):
            pole_status = "INADEQUATE_ASSAY"
            pole_ev = f"POLE / POLD1 assay reported as {raw_val}."
        else:
            # Check if raw_val names a specific POLE/POLD1 protein change to verify exonuclease domain!
            raw_key_up = str(pole_rec.get("raw_key") or "").strip().upper()
            probe_val = raw_val
            if not re.search(r"\b(?:POLE/POLD1|POLD1|POLE)\b", probe_val, re.IGNORECASE):
                if raw_key_up in {"POLE", "POLD1"}:
                    probe_val = f"{raw_key_up} {raw_val}"
                elif raw_key_up in {"POLE/POLD1", "POLE_POLD1"}:
                    probe_val = f"POLE/POLD1 {raw_val}"
            m_gene_var = re.search(
                r"\b(POLE/POLD1|POLD1|POLE)\b([^.;\n]*?)((?:p\.)?[A-Z][a-z]{0,2}\d+(?:[A-Z][a-z]{0,2}|\*|fs[A-Za-z0-9*]*))",
                probe_val,
                re.IGNORECASE,
            )
            if m_gene_var and not re.search(
                r"\b(?:negative(?:\s+for)?|not\s+detected|not|absent|ruled\s+out|wild[- ]?type)\b",
                m_gene_var.group(2),
                re.IGNORECASE,
            ):
                g_raw = m_gene_var.group(1).upper()
                v_m = m_gene_var.group(3)
                pos_m = _extract_codon_number(v_m)
                is_trunc_m = _is_truncating_variant(hgvs_p=v_m, variant=v_m)
                is_syn_m = bool(
                    re.fullmatch(
                        r"(?:p\.)?(Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val|[ACDEFGHIKLMNPQRSTVWY])\d+\1",
                        v_m,
                        re.IGNORECASE,
                    )
                )
                if g_raw == "POLE/POLD1" and pos_m is not None:
                    if POLD1_EXONUCLEASE_DOMAIN_RANGE[0] <= pos_m <= POLD1_EXONUCLEASE_DOMAIN_RANGE[1] and not (
                        POLE_EXONUCLEASE_DOMAIN_RANGE[0] <= pos_m <= POLE_EXONUCLEASE_DOMAIN_RANGE[1]
                    ):
                        g_m = "POLD1"
                    else:
                        g_m = "POLE"
                else:
                    g_m = "POLD1" if g_raw == "POLD1" else "POLE"
                lo, hi = POLE_EXONUCLEASE_DOMAIN_RANGE if g_m == "POLE" else POLD1_EXONUCLEASE_DOMAIN_RANGE
                hotspots_m = _POLE_HOTSPOT_CODONS if g_m == "POLE" else _POLD1_HOTSPOT_CODONS
                if (
                    pos_m is not None
                    and lo <= pos_m <= hi
                    and not is_trunc_m
                    and not is_syn_m
                    and (pos_m in hotspots_m or ultramutator_tmb_supported or re.search(r"\b(?:pathogenic|ultramutator)\b", raw_val, re.IGNORECASE))
                ):
                    pole_status = "TESTED_POSITIVE"
                    pole_ev = f"{g_m} {v_m} falls within proofreading exonuclease domain (aa {lo}-{hi}) with ultramutator support."
                elif pos_m is not None and lo <= pos_m <= hi and not is_trunc_m and not is_syn_m:
                    pole_status = "TESTED_NEGATIVE"
                    non_edm_note = (
                        f"Observed {g_m} {v_m} is a non-hotspot exonuclease-domain missense VUS (aa {lo}-{hi}) "
                        f"without documented hypermutation (TMB >= 25 mut/Mb or SBS10); non-hotspot EDM VUSs in "
                        f"TMB-low tumors do not confer ultramutator ICI sensitivity."
                    )
                    pole_ev = f"Non-hotspot POLE/POLD1 exonuclease-domain VUS without ultramutator hypermutation ({non_edm_note})."
                else:
                    pole_status = "TESTED_NEGATIVE"
                    non_edm_note = (
                        f"Observed {g_m} {v_m} lies outside the proofreading exonuclease domain "
                        f"(aa {lo}-{hi}), is synonymous, or is truncating; non-EDM variants are typically passenger/VUS calls "
                        f"rather than ultramutator drivers."
                    )
                    pole_ev = f"No pathogenic POLE/POLD1 exonuclease-domain ultramutator mutation ({non_edm_note})."
            elif _is_explicit_positive_result(raw_val):
                pole_status = "TESTED_POSITIVE"
                pole_ev = f"POLE / POLD1 exonuclease-domain alteration positive ({raw_val})."
            elif _is_explicit_negative_result(raw_val):
                pole_status = "TESTED_NEGATIVE"
                pole_ev = f"POLE / POLD1 exonuclease domain negative ({raw_val})."
    elif non_edm_hits:
        pole_status = "TESTED_NEGATIVE"
        pole_assay = "DNA NGS"
        pole_obs = "; ".join(non_edm_hits)
        non_edm_note = (
            f"Observed variant(s) ({pole_obs}) fall outside the proofreading exonuclease domain "
            f"(POLE aa 268-471 / POLD1 aa 304-533) and do not establish an ultramutator phenotype."
        )
        pole_ev = f"No pathogenic POLE/POLD1 exonuclease-domain ultramutator mutation detected; {non_edm_note}"
    elif notes and _has_positive_regex_hit(
        notes,
        re.compile(
            r"\b(?:pole(?:/pold1)?|pold1)\s+(?:(?:exonuclease\s+domain\s+)?(?:mutations?\s+)?"
            r"(?:is\s+|:\s*)?(?:negative|wild[- ]?type|not\s+detected|absent))\b",
            re.IGNORECASE,
        ),
    ):
        pole_status = "TESTED_NEGATIVE"
        pole_obs = "POLE/POLD1 negative (notes)"
        pole_ev = "POLE/POLD1 negative documented in clinical notes."
    elif notes and (
        m_pe := next(
            (
                pm
                for pm in re.finditer(
                    r"\b(?:pole|pold1)\b([^.;\n]{0,30}?)(?:p286r|v411l|s297f|a456p|s478n|l424v|exonuclease\s+domain\s+mut\w*)"
                    r"(?!\s*(?:is\s+|:\s*)?(?:negative|not\s+detected|absent))",
                    notes,
                    re.IGNORECASE,
                )
                if not _is_phrase_negated(notes, pm.start())
                and not re.search(r"\b(?:negative(?:\s+for)?|not|no|without|absent|ruled\s+out)\b", pm.group(1), re.IGNORECASE)
                and not _BIOMARKER_BOILERPLATE_SENTENCE_RE.search(
                    _extract_biomarker_sentence_context(notes, pm.start(), pm.end())[0]
                )
                and not _BIOMARKER_PRE_LIST_NEGATION_RE.search(
                    _BIOMARKER_CONTRAST_PIVOT_RE.split(
                        _extract_biomarker_sentence_context(notes, pm.start(), pm.end())[1]
                    )[-1]
                )
            ),
            None,
        )
    ):
        pole_status = "TESTED_POSITIVE"
        pole_obs = m_pe.group(0)
        pole_ev = f"POLE/POLD1 exonuclease-domain mutation documented in clinical notes ({pole_obs})."
    elif sp.pole_pold1_covered is False:
        pole_status = "INADEQUATE_ASSAY" if dna_ngs_done else "NOT_TESTED"
        pole_assay = "DNA NGS (POLE/POLD1 exonuclease domain not covered)" if dna_ngs_done else None
        pole_ev = "Sequencing panel did not cover POLE/POLD1 exonuclease domains."
    elif dna_ngs_done and (
        sp.pole_pold1_covered is True
        or (panel_genes_upper and bool({"POLE", "POLD1"} & panel_genes_upper))
    ):
        pole_status = "TESTED_NEGATIVE"
        pole_assay = "DNA NGS"
        pole_ev = "POLE/POLD1 covered on DNA NGS with no exonuclease-domain ultramutator mutation detected."
    elif dna_ngs_done and panel_genes_upper and not ({"POLE", "POLD1"} & panel_genes_upper):
        pole_status = "NOT_TESTED"
        pole_ev = "DNA NGS panel gene list did not include POLE or POLD1."

    pole_caveats = [
        "Exonuclease domain specificity: only pathogenic proofreading exonuclease-domain missense mutations (POLE aa 268-471, e.g. P286R/V411L/S297F/A456P; POLD1 aa 304-533, e.g. S478N) drive the ultramutator phenotype (often TMB >> 50-100 mut/Mb with SBS10 signature) and strong ICI sensitivity even in MSS tumors; non-EDM variants are commonly benign passengers.",
        "If an exonuclease-domain POLE/POLD1 mutation is detected at germline-compatible VAF (e.g., POLE L424V or POLD1 S478N), discuss polymerase proofreading-associated polyposis (PPAP) germline counseling.",
    ]
    if non_edm_note:
        pole_caveats.insert(0, non_edm_note)

    entries.append(
        PanTumorBiomarkerEntry(
            biomarker_id="POLE_POLD1",
            biomarker_name="POLE / POLD1",
            status=pole_status,
            assay_used=pole_assay or None,
            observed_value=pole_obs,
            evidence_summary=pole_ev,
            histology_and_assay_caveats=pole_caveats,
            therapeutic_context="Ultramutator biomarker associated with exceptional immune checkpoint inhibitor responsiveness across MSS colorectal, endometrial, and other solid tumors.",
            discussion_cue=(
                "Discuss ensuring POLE/POLD1 exonuclease-domain coverage (especially in TMB-H or MSS CRC/endometrial tumors) with molecular pathology and the oncology care team."
                if pole_status in {"NOT_TESTED", "INADEQUATE_ASSAY"}
                else "Review POLE/POLD1 domain localization (exonuclease domain vs. passenger) and TMB/mutational signature concordance with the oncology care team."
            ),
        )
    )

    counts: dict[str, int] = {
        "TESTED_POSITIVE": 0,
        "TESTED_NEGATIVE": 0,
        "NOT_TESTED": 0,
        "INADEQUATE_ASSAY": 0,
    }
    missing_or_inadequate: list[str] = []
    for e in entries:
        counts[e.status] = counts.get(e.status, 0) + 1
        if e.status in {"NOT_TESTED", "INADEQUATE_ASSAY"}:
            missing_or_inadequate.append(e.biomarker_name)

    if sp.suppress_primary_cns_her2_tissue_wasting_gap and _tumor_is_glioma(resolved_tumor_type):
        missing_or_inadequate = [m for m in missing_or_inadequate if m != "HER2 IHC 3+"]

    return PanTumorBiomarkerMatrix(
        tumor_type=resolved_tumor_type,
        entries=entries,
        summary_counts=counts,
        missing_or_inadequate_biomarkers=missing_or_inadequate,
    )


# ---------------------------------------------------------------------------
# 5. Top-Level Wave 1 Aggregator (for clean Wave 1B wiring into pipeline.py)
# ---------------------------------------------------------------------------


def build_wave1_omics_and_biomarker_report(
    *,
    variants: Sequence[
        ChipVariantInput | GermlineTriageVariantInput | VariantAuditCandidate | VerifiedVariant | Mapping[str, Any]
    ] = (),
    cnv_inputs: Sequence[CnvExpressionInput | Mapping[str, Any]] = (),
    specimen_metadata: Optional[SpecimenAssayMetadata | Mapping[str, Any]] = None,
    specimens: Sequence[SpecimenAssayMetadata | Mapping[str, Any]] = (),
    biomarker_results: Optional[Mapping[str, Any] | Sequence[Mapping[str, Any]]] = None,
    tumor_type: Optional[str] = None,
    patient_age_years: Optional[float] = None,
    hereditary_or_lfs_context: bool = False,
    clinical_notes_text: str = "",
    clinical_texts: Sequence[str] = (),
    default_assay_type: str = "unknown",
    matched_normal_sequenced: bool = False,
    reference_date: Optional[date | str] = None,
    chip_low_vaf_threshold: float = 0.10,
    chip_min_normal_depth: int = 30,
    germline_min_vaf: float = 0.30,
    min_tumor_cellularity_pct: float = 20.0,
) -> Wave1OmicsBiomarkerReport:
    """Run all 4 Wave 1 NCI-CCC omics forensics & pan-tumor biomarker modules and return a typed report."""
    combined_notes = "\n".join(
        t.strip() for t in (clinical_notes_text, *clinical_texts) if isinstance(t, str) and t.strip()
    )

    chip_flags = detect_suspected_chip_variants(
        variants,
        default_assay_type=default_assay_type,
        default_matched_normal_sequenced=True if matched_normal_sequenced else None,
        default_tumor_type=tumor_type,
        low_vaf_threshold=chip_low_vaf_threshold,
        min_matched_normal_depth=chip_min_normal_depth,
    )

    germline_triage = triage_tumor_only_germline_conversion(
        variants,
        patient_age_years=patient_age_years,
        hereditary_or_lfs_context=hereditary_or_lfs_context,
        clinical_notes_text=combined_notes,
        matched_normal_sequenced=matched_normal_sequenced,
        min_germline_vaf=germline_min_vaf,
    )

    primary_spec = specimen_metadata
    if primary_spec is None and specimens:
        primary_spec = specimens[0]
        extra_specs = specimens[1:]
    else:
        extra_specs = specimens

    preanalytical = audit_preanalytical_tissue_and_assay_adequacy(
        primary_spec,
        specimens=extra_specs,
        clinical_notes_text=combined_notes,
        reference_date=reference_date,
        min_tumor_cellularity_pct=min_tumor_cellularity_pct,
    )

    matrix = build_pan_tumor_biomarker_matrix(
        biomarker_results=biomarker_results,
        variants=variants,
        cnv_inputs=cnv_inputs,
        specimen_metadata=primary_spec,
        tumor_type=tumor_type,
        clinical_notes_text=combined_notes,
    )

    all_flags: list[DeterministicForensicFlag] = []
    seen_flag_keys: set[tuple[str, str, str]] = set()
    for flg in (*chip_flags, *germline_triage.flags, *preanalytical.deterministic_forensic_flags):
        k = (flg.flag_code, flg.gene.upper(), flg.locus_or_variant)
        if k not in seen_flag_keys:
            seen_flag_keys.add(k)
            all_flags.append(flg)

    cues: list[str] = []
    seen_cues: set[str] = set()
    for cue in (
        *(f.recommended_action for f in all_flags),
        *(e.discussion_cue for e in matrix.entries if e.status in {"NOT_TESTED", "INADEQUATE_ASSAY", "TESTED_POSITIVE"}),
    ):
        c_clean = cue.strip()
        if c_clean and c_clean not in seen_cues:
            seen_cues.add(c_clean)
            cues.append(c_clean)

    summary_counts = {
        "chip_flag_count": len(chip_flags),
        "germline_confirmation_count": len(germline_triage.flags),
        "germline_suppressed_count": len(germline_triage.suppressed_decisions),
        "preanalytical_finding_count": len(preanalytical.findings),
        "biomarkers_tested_positive": matrix.summary_counts.get("TESTED_POSITIVE", 0),
        "biomarkers_tested_negative": matrix.summary_counts.get("TESTED_NEGATIVE", 0),
        "biomarkers_not_tested": matrix.summary_counts.get("NOT_TESTED", 0),
        "biomarkers_inadequate_assay": matrix.summary_counts.get("INADEQUATE_ASSAY", 0),
        "total_flag_count": len(all_flags),
    }

    return Wave1OmicsBiomarkerReport(
        chip_flags=chip_flags,
        germline_conversion_triage=germline_triage,
        preanalytical_adequacy=preanalytical,
        pan_tumor_biomarker_matrix=matrix,
        all_deterministic_flags=all_flags,
        summary_counts=summary_counts,
        clinical_discussion_cues=cues,
    )


def run_wave1_omics_and_biomarker_forensics(
    *,
    variants: Sequence[
        ChipVariantInput | GermlineTriageVariantInput | VariantAuditCandidate | VerifiedVariant | Mapping[str, Any]
    ] = (),
    cnv_inputs: Sequence[CnvExpressionInput | Mapping[str, Any]] = (),
    specimen_metadata: Optional[SpecimenAssayMetadata | Mapping[str, Any]] = None,
    specimens: Sequence[SpecimenAssayMetadata | Mapping[str, Any]] = (),
    biomarker_results: Optional[Mapping[str, Any] | Sequence[Mapping[str, Any]]] = None,
    tumor_type: Optional[str] = None,
    patient_age_years: Optional[float] = None,
    hereditary_or_lfs_context: bool = False,
    clinical_notes_text: str = "",
    clinical_texts: Sequence[str] = (),
    default_assay_type: str = "unknown",
    matched_normal_sequenced: bool = False,
    reference_date: Optional[date | str] = None,
    chip_low_vaf_threshold: float = 0.10,
    chip_min_normal_depth: int = 30,
    germline_min_vaf: float = 0.30,
    min_tumor_cellularity_pct: float = 20.0,
) -> dict[str, Any]:
    """Top-level Wave 1 aggregator returning a JSON-serializable summary dict for pipeline.py wiring."""
    report = build_wave1_omics_and_biomarker_report(
        variants=variants,
        cnv_inputs=cnv_inputs,
        specimen_metadata=specimen_metadata,
        specimens=specimens,
        biomarker_results=biomarker_results,
        tumor_type=tumor_type,
        patient_age_years=patient_age_years,
        hereditary_or_lfs_context=hereditary_or_lfs_context,
        clinical_notes_text=clinical_notes_text,
        clinical_texts=clinical_texts,
        default_assay_type=default_assay_type,
        matched_normal_sequenced=matched_normal_sequenced,
        reference_date=reference_date,
        chip_low_vaf_threshold=chip_low_vaf_threshold,
        chip_min_normal_depth=chip_min_normal_depth,
        germline_min_vaf=germline_min_vaf,
        min_tumor_cellularity_pct=min_tumor_cellularity_pct,
    )
    return report.to_json_dict()

