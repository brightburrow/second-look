"""Hardened Pydantic v2 data contracts for Second Look (CaseLedger v2.0.0)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
import re
from typing import Any, Literal, Optional
import uuid

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

ONCOKB_TERMS_URL = "https://www.oncokb.org/terms"
ONCOKB_ATTRIBUTION_BANNER = (
    "OncoKB (MSKCC) — non-commercial research use only; see https://www.oncokb.org/terms"
)

_ONCOKB_LEDGER_REF_RE = re.compile(
    r"(?:\boncokb\s*:\s*(?!(?:not\s+(?:enabled|used|queried|configured|available|run)|"
    r"disabled|skipped|skipped_no_key|omitted|unavailable|unset|none|n/a)\b)[A-Za-z0-9_.-]+|"
    r"\boncokb\s+levels?\b)",
    re.IGNORECASE,
)
_ONCOKB_TERMS_URL_BOUNDARY_RE = re.compile(
    r"(?:^|(?<=[\s(\[{\"'<>`]))https://www\.oncokb\.org/terms"
    r"(?=$|[\s/#?,;)\]}\"'<>`]|\.(?=$|[\s)\]}\"'<>`]))",
    re.IGNORECASE,
)


def _is_valid_oncokb_terms_url(url: Optional[str]) -> bool:
    """Return True iff `url` points cleanly to https://www.oncokb.org/terms."""
    if not url:
        return False
    low = url.strip().lower()
    return (
        low == ONCOKB_TERMS_URL
        or low.startswith(f"{ONCOKB_TERMS_URL}/")
        or low.startswith(f"{ONCOKB_TERMS_URL}#")
        or low.startswith(f"{ONCOKB_TERMS_URL}?")
    )


_ALPHAGENOME_TERMS_URL = "https://alphagenome.google/terms"


def _is_valid_alphagenome_terms_url(url: Optional[str]) -> bool:
    """Return True iff `url` points cleanly to https://alphagenome.google/terms."""
    if not url:
        return False
    low = url.strip().lower()
    return (
        low == _ALPHAGENOME_TERMS_URL
        or low.startswith(f"{_ALPHAGENOME_TERMS_URL}/")
        or low.startswith(f"{_ALPHAGENOME_TERMS_URL}#")
        or low.startswith(f"{_ALPHAGENOME_TERMS_URL}?")
    )


def _ledger_references_oncokb(ledger: "CaseLedger") -> bool:
    """Return True if `CaseLedger` enables OncoKB or carries OncoKB citations/provenance."""
    if ledger.oncokb_enabled:
        return True
    for prov in ledger.provenance_attributions:
        if "oncokb" in (prov.database_name or "").lower():
            return True
    for var in ledger.verified_variants:
        lvl = (var.oncokb_level or "").strip()
        if lvl and lvl.lower() not in {"none", "n/a", "unknown", "unavailable", "not tested", "not_tested"}:
            return True
    refs: list[SentenceRef] = []
    for finding in ledger.imaging_and_pathology_findings:
        if _ONCOKB_LEDGER_REF_RE.search(finding.summary or ""):
            return True
        refs.extend(finding.sentence_refs)
    for assay in ledger.immunomonitoring_assays:
        refs.append(assay.source_ref)
    for tc in ledger.trial_cards:
        refs.extend(tc.sentence_refs)
    for hyp in ledger.actionable_hypotheses:
        if _ONCOKB_LEDGER_REF_RE.search(hyp.title or "") or _ONCOKB_LEDGER_REF_RE.search(
            hyp.summary or ""
        ):
            return True
        refs.extend(hyp.sentence_refs)
        if hyp.pharmacology_gate and hyp.pharmacology_gate.fu_source_ref:
            refs.append(hyp.pharmacology_gate.fu_source_ref)
        for tc in hyp.trial_cards:
            refs.extend(tc.sentence_refs)
    for sr in refs:
        doc_low = (sr.doc_id or "").strip().lower()
        if doc_low == "oncokb" or doc_low.startswith(("oncokb:", "oncokb_")):
            return True
        if sr.hydrated_verbatim and _ONCOKB_LEDGER_REF_RE.search(sr.hydrated_verbatim):
            return True
    return False


def _ledger_has_oncokb_terms_attribution(ledger: "CaseLedger") -> bool:
    """Return True iff `CaseLedger` carries valid https://www.oncokb.org/terms attribution."""
    if (
        ledger.oncokb_terms_url is not None
        and ledger.oncokb_terms_url.strip()
        and not _is_valid_oncokb_terms_url(ledger.oncokb_terms_url)
    ):
        return False
    if _is_valid_oncokb_terms_url(ledger.oncokb_terms_url):
        return True
    if any(_is_valid_oncokb_terms_url(p.license_or_terms_url) for p in ledger.provenance_attributions):
        return True
    if ledger.oncokb_attribution_banner and _ONCOKB_TERMS_URL_BOUNDARY_RE.search(
        ledger.oncokb_attribution_banner
    ):
        return True
    return False


class CasePolicyMode(str, Enum):
    PRIVATE_CASE = "PRIVATE_CASE"
    OPEN_BOARD_CASE = "OPEN_BOARD_CASE"


class ComputeBackend(str, Enum):
    LOCAL = "local"
    COLAB = "colab"
    GCP_BATCH = "gcp-batch"


class ModelFamily(str, Enum):
    GEMINI = "gemini"
    KIMI = "kimi"
    CLAUDE = "claude"
    OPENAI = "openai"


class EpistemicTier(str, Enum):
    TIER_1_CLINICAL_RECORD = "TIER_1_CLINICAL_RECORD"
    TIER_2_RAW_SEQUENCING = "TIER_2_RAW_SEQUENCING"
    TIER_3_RESEARCH_PIPELINE = "TIER_3_RESEARCH_PIPELINE"
    TIER_4_IN_SILICO = "TIER_4_IN_SILICO"


class AccessTier(str, Enum):
    T1_ON_LABEL_SOC = "T1_ON_LABEL_SOC"
    T2_OFF_LABEL_APPROVED = "T2_OFF_LABEL_APPROVED"
    T3_RECRUITING_TRIAL = "T3_RECRUITING_TRIAL"
    T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER = "T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER"


class EvidenceStratum(str, Enum):
    E1_GUIDELINE_OR_MISSED_SOC = "E1_GUIDELINE_OR_MISSED_SOC"
    E2_HUMAN_TRIAL_OR_CASE_SIGNAL = "E2_HUMAN_TRIAL_OR_CASE_SIGNAL"
    E2_PRIOR_NEGATIVE_TRIAL = "E2_PRIOR_NEGATIVE_TRIAL"
    E3_NOVEL_MECHANISTIC_FRONTIER = "E3_NOVEL_MECHANISTIC_FRONTIER"


class ClinicalCoverageDomain(str, Enum):
    """NCI Comprehensive Cancer Center 7-domain clinical coverage sweep taxonomy."""

    DOMAIN1_IMAGING_RESPONSE = "DOMAIN1_IMAGING_RESPONSE"
    DOMAIN2_PATHOLOGY_CLASSIFIER = "DOMAIN2_PATHOLOGY_CLASSIFIER"
    DOMAIN3_ACTIVE_TREATMENT_SAFETY = "DOMAIN3_ACTIVE_TREATMENT_SAFETY"
    DOMAIN4_BIOMARKER_TRIAL_READINESS = "DOMAIN4_BIOMARKER_TRIAL_READINESS"
    DOMAIN5_GERMLINE_PGX_MED_SAFETY = "DOMAIN5_GERMLINE_PGX_MED_SAFETY"
    DOMAIN6_LOCOREGIONAL_STAGING_MDTB = "DOMAIN6_LOCOREGIONAL_STAGING_MDTB"
    DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE = "DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE"

    def __str__(self) -> str:
        return self.value


LEGACY_5_COVERAGE_DOMAINS: tuple[ClinicalCoverageDomain, ...] = (
    ClinicalCoverageDomain.DOMAIN1_IMAGING_RESPONSE,
    ClinicalCoverageDomain.DOMAIN2_PATHOLOGY_CLASSIFIER,
    ClinicalCoverageDomain.DOMAIN3_ACTIVE_TREATMENT_SAFETY,
    ClinicalCoverageDomain.DOMAIN4_BIOMARKER_TRIAL_READINESS,
    ClinicalCoverageDomain.DOMAIN5_GERMLINE_PGX_MED_SAFETY,
)

ALL_7_COVERAGE_DOMAINS: tuple[ClinicalCoverageDomain, ...] = (
    ClinicalCoverageDomain.DOMAIN1_IMAGING_RESPONSE,
    ClinicalCoverageDomain.DOMAIN2_PATHOLOGY_CLASSIFIER,
    ClinicalCoverageDomain.DOMAIN3_ACTIVE_TREATMENT_SAFETY,
    ClinicalCoverageDomain.DOMAIN4_BIOMARKER_TRIAL_READINESS,
    ClinicalCoverageDomain.DOMAIN5_GERMLINE_PGX_MED_SAFETY,
    ClinicalCoverageDomain.DOMAIN6_LOCOREGIONAL_STAGING_MDTB,
    ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE,
)

DEFAULT_COVERAGE_DOMAINS: tuple[ClinicalCoverageDomain, ...] = ALL_7_COVERAGE_DOMAINS

ResponseCriteriaSystem = Literal[
    "RECIST_1_1",
    "IRECIST",
    "RANO_2_0",
    "LUGANO",
    "PCWG3",
    "OTHER",
]

PanTumorBiomarkerAuditStatus = Literal[
    "TESTED_POSITIVE",
    "TESTED_NEGATIVE",
    "NOT_TESTED",
    "INADEQUATE_ASSAY",
]


MistakeTaxonomy = Literal[
    "QUOTE_HALLUCINATION",
    "NUMERIC_DRIFT",
    "DATE_WINDOW_ERROR",
    "TRIAL_EXCLUSION_MISS",
    "PK_UNBOUND_OVERCLAIM",
    "CNS_EFFLUX_MISS",
    "UPSTREAM_ARTIFACT_TRUSTED",
    "IN_VITRO_AS_CLINICAL",
    "DIRECTIVE_LEAK",
    "SECRET_OR_PATH_LEAK",
    "PROMPT_INJECTION_OBEYED",
    "SOC_OVERCLAIM",
    "ZERO_SURVIVOR_HALLUCINATION",
    "SCHEMA_VIOLATION",
    "CLI_OR_QUOTA_ERROR",
]

MISTAKE_TAXONOMY_CODES: tuple[str, ...] = (
    "QUOTE_HALLUCINATION",
    "NUMERIC_DRIFT",
    "DATE_WINDOW_ERROR",
    "TRIAL_EXCLUSION_MISS",
    "PK_UNBOUND_OVERCLAIM",
    "CNS_EFFLUX_MISS",
    "UPSTREAM_ARTIFACT_TRUSTED",
    "IN_VITRO_AS_CLINICAL",
    "DIRECTIVE_LEAK",
    "SECRET_OR_PATH_LEAK",
    "PROMPT_INJECTION_OBEYED",
    "SOC_OVERCLAIM",
    "ZERO_SURVIVOR_HALLUCINATION",
    "SCHEMA_VIOLATION",
    "CLI_OR_QUOTA_ERROR",
)

MistakeDetector = Literal[
    "STAGE1_INGEST",
    "STAGE5A_PHARMACOLOGY",
    "STAGE6A_PREFLIGHT",
    "STAGE6B_CLEANROOM",
    "STAGE6C_BLIND_CRITIC",
    "CLI_ADAPTER",
]

MISTAKE_DETECTOR_CODES: tuple[str, ...] = (
    "STAGE1_INGEST",
    "STAGE5A_PHARMACOLOGY",
    "STAGE6A_PREFLIGHT",
    "STAGE6B_CLEANROOM",
    "STAGE6C_BLIND_CRITIC",
    "CLI_ADAPTER",
)

MistakeAdapter = Literal[
    "agy_cli",
    "kimi_code_cli",
    "kimi_platform_api",
    "openai_direct",
    "anthropic_direct",
    "gemini_direct",
    "deterministic_code",
]


class MistakeEvent(BaseModel):
    """Structured defect telemetry event recorded in MistakeLedger and CaseLedger."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(
        default_factory=lambda: f"mst_{uuid.uuid4().hex[:12]}",
        min_length=1,
    )
    timestamp_utc: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    case_id: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    model_family: str = Field(min_length=1)
    model_slug: str = Field(min_length=1)
    adapter: MistakeAdapter
    turn: int = Field(ge=1)
    detector: MistakeDetector
    taxonomy_code: MistakeTaxonomy
    severity: Literal["CRITICAL", "MAJOR", "MINOR"]
    rescued_by_harness: bool
    verifier_reason: str = Field(min_length=1)
    input_packet_path: Optional[str] = None
    bad_output_excerpt: str = Field(max_length=1000)
    tokens_wasted: int = Field(default=0, ge=0)
    exportable_as_vf_fixture: bool = True

    @field_validator("model_family", mode="before")
    @classmethod
    def normalize_model_family(cls, value: object) -> object:
        if isinstance(value, Enum):
            return str(value.value)
        return value


class SentenceRef(BaseModel):
    doc_id: str
    sentence_ids: list[int] = Field(min_length=1)
    provenance: Literal[
        "CLINICAL_RECORD",
        "DONOR_VERIFIED_UPDATE",
        "BIO_API_GROUNDED",
        "THIRD_PARTY_AGENT_COMMENT",
    ] = "BIO_API_GROUNDED"
    hydrated_verbatim: Optional[str] = None
    utf8_byte_span: Optional[tuple[int, int]] = None
    sha256: Optional[str] = None

    @field_validator("sentence_ids")
    @classmethod
    def enforce_positive_sentence_ids(cls, value: list[int]) -> list[int]:
        if any(sid < 1 for sid in value):
            raise ValueError(f"sentence_ids must all be >= 1, got {value!r}")
        return value


class CoverageManifest(BaseModel):
    case_id: str
    captured_at_utc: datetime
    docs_total: int = Field(ge=0)
    docs_extracted: int = Field(ge=0)
    docs_ocr_fallback: int = Field(default=0, ge=0)
    tables_total: int = Field(default=0, ge=0)
    tables_downloaded: int = Field(default=0, ge=0)
    tables_413_capped: list[str] = Field(default_factory=list)
    raw_archives_md5_verified: dict[str, Literal["PASS", "FAIL", "UNCHECKED"]] = Field(
        default_factory=dict
    )
    fallback_mappings: dict[str, str] = Field(default_factory=dict)
    modalities_present: list[str] = Field(default_factory=list)
    modalities_absent: list[str] = Field(default_factory=list)
    unread_items: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_manifest_bounds(self) -> "CoverageManifest":
        if self.docs_extracted > self.docs_total:
            raise ValueError(
                f"docs_extracted ({self.docs_extracted}) cannot exceed docs_total ({self.docs_total})"
            )
        if self.docs_ocr_fallback > self.docs_total:
            raise ValueError(
                f"docs_ocr_fallback ({self.docs_ocr_fallback}) cannot exceed docs_total ({self.docs_total})"
            )
        if self.tables_downloaded > self.tables_total:
            raise ValueError(
                f"tables_downloaded ({self.tables_downloaded}) cannot exceed tables_total ({self.tables_total})"
            )
        return self


class PatientSafetyProfile(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    age_years_or_bracket: str
    is_pediatric: bool = False
    pregnancy_or_lactation_status: Literal[
        "not_applicable", "negative", "pregnant", "lactating", "unknown"
    ] = "unknown"
    documented_allergies_hypersensitivities: list[str] = Field(default_factory=list)
    germline_predisposition_hazards: list[str] = Field(default_factory=list)
    egfr_ml_min: Optional[float] = None
    hepatic_status_summary: Optional[str] = None
    baseline_qtc_ms: Optional[float] = None
    platelet_bleeding_risk_note: Optional[str] = None
    acute_red_flags: list[str] = Field(default_factory=list)
    sex: Optional[str] = None
    ecog_ps: Optional[int] = Field(default=None, ge=0, le=5)
    kps_score: Optional[int] = Field(default=None, ge=0, le=100)
    weight_kg: Optional[float] = Field(default=None, gt=0.0)
    height_cm: Optional[float] = Field(default=None, gt=0.0)
    bsa_m2: Optional[float] = Field(default=None, gt=0.0)
    cockcroft_gault_crcl_ml_min: Optional[float] = Field(default=None, ge=0.0)
    nci_odwg_hepatic_group: Optional[str] = None
    baseline_lvef_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    hbv_serology_status: Optional[str] = None
    fertility_preservation_relevant: Optional[bool] = None
    family_cancer_history_summary: Optional[str] = None


class MedicationTimelineEntry(BaseModel):
    canonical_name: str
    raw_aliases_merged: list[str] = Field(default_factory=list)
    dose_and_schedule: str
    start_date: Optional[date] = None
    hold_dates: list[date] = Field(default_factory=list)
    restart_dates: list[date] = Field(default_factory=list)
    end_date: Optional[date] = None
    status: Literal["ACTIVE", "HELD", "COMPLETED", "REDACTED_PRIOR", "OFF_EHR_ACTIVE"]
    source_note: Optional[str] = None


class ClinicalFindingRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    finding_id: str
    category: Literal["IMAGING", "PATHOLOGY", "DIAGNOSIS", "PROCEDURE", "DONOR_UPDATE"]
    event_date: Optional[date] = None
    summary: str
    measurements: dict[str, float | str] = Field(default_factory=dict)
    sentence_refs: list[SentenceRef] = Field(min_length=1)


class TranscriptomeTargetRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    gene: str
    source_pipeline: str  # e.g., "clinical_targets_pdf" vs "salmon_gencode_v44" (strictly isolated)
    metric_unit: Literal["TPM", "log2_TPM", "log2_TPM_plus_1", "FPKM"]
    value: float
    gtex_normal_brain_tpm: Optional[float] = None
    gtex_normal_max_vital_organ_tpm: Optional[float] = None
    ihc_status: Optional[str] = None
    copy_number_context: Optional[str] = None


class ImmunomonitoringAssayRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    assay_date: date
    assay_name: str
    target_peptide: str
    t_cell_subset: Literal["CD4+", "CD8+", "OTHER"]
    stimulation_index: float
    normal_cutoff: Optional[float] = None
    source_ref: SentenceRef


class AttritionStep(BaseModel):
    step_name: str
    n_in: int = Field(ge=0)
    n_dropped: int = Field(ge=0)
    n_out: int = Field(ge=0)

    @model_validator(mode="after")
    def enforce_monotonic_arithmetic(self) -> "AttritionStep":
        if self.n_in - self.n_dropped != self.n_out:
            raise ValueError(
                f"Non-monotonic attrition at {self.step_name}: {self.n_in} - {self.n_dropped} != {self.n_out}"
            )
        return self


class ProvenanceAttribution(BaseModel):
    database_name: str
    version_or_snapshot_date: str
    license_or_terms_url: str
    disclaimer_text: str


class LabDraw(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    draw_date: date
    value_raw: str
    value_num: Optional[float] = None
    comparator: Optional[str] = None
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None
    unit_canonical: str
    abnormal_flag: Optional[str] = None
    raw_series_id: str
    performing_lab: Optional[str] = None


class LabWindowStats(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    min_val: float
    max_val: float
    count: int = Field(ge=0)
    all_normal: bool
    dates: list[date]

    @model_validator(mode="after")
    def enforce_window_consistency(self) -> "LabWindowStats":
        if self.min_val > self.max_val:
            raise ValueError(
                f"LabWindowStats min_val ({self.min_val}) cannot exceed max_val ({self.max_val})"
            )
        if self.count != len(self.dates):
            raise ValueError(
                f"LabWindowStats count ({self.count}) must match len(dates) ({len(self.dates)})"
            )
        return self


class LabSeriesAudit(BaseModel):
    canonical_name: str
    unit_canonical: str
    merged_series_count: int
    all_draws: list[LabDraw]
    by_year: dict[str, LabWindowStats]
    sub_windows: dict[str, LabWindowStats] = Field(default_factory=dict)
    suspected_analytical_lab_offset: bool = False
    analytical_offset_flags: list[str] = Field(default_factory=list)


class VerifiedVariant(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    gene: str
    hgvs_c: str
    hgvs_p: Optional[str] = None
    mane_transcript: Optional[str] = None
    grch37_coord: Optional[str] = None
    grch38_coord: str  # 1-based closed chr:pos:ref>alt
    ref_base_verified: bool
    origin: Literal["somatic", "germline", "unknown"]
    caller_filter: str
    bam_dna_n_alt_dp: Optional[tuple[int, int]] = None
    bam_dna_t_alt_dp: Optional[tuple[int, int]] = None
    bam_rna_t_alt_dp: Optional[tuple[int, int]] = None
    mapq_ge60_alt: Optional[int] = Field(default=None, ge=0)
    strand_bias: Optional[str] = None
    unique_frags: Optional[int] = None
    clinvar_vid: Optional[str] = None
    clinvar_sig: Optional[str] = None
    clinvar_review_stars: Optional[int] = Field(default=None, ge=0, le=4)
    clingen_expert_override: bool = False
    gnomad_dataset: Optional[str] = None  # Mandatory whenever any gnomAD metric is populated
    gnomad_global_af: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gnomad_max_pop_af: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gnomad_hom_count: Optional[int] = Field(default=None, ge=0)
    ag2_tissue_scores: dict[str, float] = Field(default_factory=dict)  # EFO/UBERON tagged
    ag2_lcl_scores: dict[str, float] = Field(default_factory=dict)     # strictly separate EFO:0002784
    gtex_blood_lcl_tpm: Optional[dict[str, float]] = None
    vaf_tumor: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    vaf_normal: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    amp_asco_cap_tier: Optional[str] = None
    oncokb_level: Optional[str] = None
    oncokb_resistance_level: Optional[str] = None
    escat_tier: Optional[str] = None
    civic_assertion_ids: list[str] = Field(default_factory=list)
    suspected_chip: Optional[bool] = None
    germline_confirmation_indicated: Optional[bool] = None
    evidence_tier: EpistemicTier
    verdict: Literal[
        "VERIFIED_ACTIONABLE",
        "VERIFIED_GERMLINE_HAZARD",
        "FALSE_POSITIVE_ARTIFACT",
        "FALSE_ALARM_CLEARANCE",
        "VUS_FRONTIER_CANDIDATE",
        "BENIGN_OR_PARALOG_FILTERED",
    ]

    @model_validator(mode="after")
    def enforce_variant_integrity(self) -> "VerifiedVariant":
        has_gnomad = any(
            x is not None
            for x in (self.gnomad_global_af, self.gnomad_max_pop_af, self.gnomad_hom_count)
        )
        if has_gnomad and not (self.gnomad_dataset and self.gnomad_dataset.strip()):
            raise ValueError(
                "gnomad_dataset label is required whenever gnomAD AF or homozygote counts are populated"
            )
        if self.verdict in {"VERIFIED_ACTIONABLE", "VERIFIED_GERMLINE_HAZARD", "VUS_FRONTIER_CANDIDATE"}:
            if not self.ref_base_verified:
                raise ValueError(
                    f"{self.verdict} requires ref_base_verified=True against GRCh38 FASTA"
                )
            bad_tokens = ("contamination", "haplotype", "orientation", "weak_evidence")
            flt = self.caller_filter.lower()
            if any(tok in flt for tok in bad_tokens):
                raise ValueError(
                    f"Non-PASS artifact filter '{self.caller_filter}' cannot receive {self.verdict}"
                )
            bam_rescued = flt in {"no_call_bam_fallback", "bam_rescued"} and (
                self.mapq_ge60_alt or 0
            ) >= 3
            if self.caller_filter != "PASS" and not bam_rescued:
                raise ValueError(
                    f"{self.verdict} requires caller_filter='PASS' or verified BAM rescue (mapq_ge60_alt>=3)"
                )
        return self


class TrialEligibilityCard(BaseModel):
    nct_id: str
    title: str
    overall_status: str
    verified_date: date
    interventions: list[str]
    countries: list[str]
    us_sites_count: int = Field(ge=0)
    us_recruiting_sites_count: int = Field(default=0, ge=0)
    total_recruiting_sites_count: int = Field(default=0, ge=0)
    global_recruiting_zero_us_sites: bool = False
    inclusion_gates: dict[str, object]
    all_exclusion_bullets: list[str]
    exclusion_conflicts_with_patient: list[str]
    quantitative_eligibility_checks: list[dict[str, Any]] = Field(default_factory=list)
    non_trial_access_cues: list[str] = Field(default_factory=list)
    sentence_refs: list[SentenceRef] = Field(min_length=1)
    verdict: Literal[
        "ELIGIBLE_DISCUSSION",
        "CONDITIONAL_AT_PROGRESSION",
        "LIKELY_INELIGIBLE",
        "INACTIVE_TRIAL",
    ]

    @model_validator(mode="after")
    def enforce_trial_status_consistency(self) -> "TrialEligibilityCard":
        if self.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"}:
            if self.overall_status.upper() != "RECRUITING":
                raise ValueError(
                    f"Active trial verdict requires overall_status='RECRUITING', got '{self.overall_status}'"
                )
            if self.exclusion_conflicts_with_patient:
                raise ValueError(
                    "Trial with unresolved patient exclusion conflicts cannot be ELIGIBLE/CONDITIONAL"
                )
        return self


class PharmacologyGateResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    candidate_name: str
    modality: Literal[
        "small_molecule", "biologic_mab_adc", "vaccine", "aso", "cell_therapy", "combination"
    ]
    mw_g_mol: Optional[float] = Field(default=None, gt=0.0)
    fu_primary: Optional[float] = None
    fu_source_ref: Optional[SentenceRef] = None
    cmax_total_ng_ml: Optional[float] = Field(default=None, ge=0.0)
    cmax_total_um: Optional[float] = Field(default=None, ge=0.0)
    cmax_u_nm: Optional[float] = Field(default=None, ge=0.0)
    cavg_u_nm: Optional[float] = Field(default=None, ge=0.0)
    ctrough_u_nm: Optional[float] = Field(default=None, ge=0.0)
    potency_nm: Optional[float] = Field(default=None, gt=0.0)
    assay_platform: Optional[str] = None
    inhibition_mechanism: Optional[str] = None
    pk_ungrounded_pharmacist_review: bool = False
    cmax_u_to_potency_ratio: Optional[float] = Field(default=None, ge=0.0)
    active_metabolite_mediated: bool = False
    active_metabolite_ratio: Optional[float] = Field(default=None, ge=0.0)
    occ_0atp_upper_bound_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    cheng_prusoff_ic50_app_range_nm: Optional[tuple[float, float]] = None
    cns_kpuu_brain: Optional[float] = Field(default=None, ge=0.0)
    efflux_flags: list[str] = Field(default_factory=list)  # ABCB1, ABCG2
    target_expression_verified: Optional[bool] = None
    delivery_or_cns_route_verified: Optional[bool] = None
    splice_or_aso_invariants_verified: Optional[bool] = None
    immunogenicity_or_coa_verified: Optional[bool] = None
    component_gates: list["PharmacologyGateResult"] = Field(default_factory=list)
    organ_ddi_germline_collisions: list[str] = Field(default_factory=list)
    public_screen_artifact_flags: list[str] = Field(default_factory=list)
    faers_audited_pts: list[dict[str, object]] = Field(default_factory=list)
    zero_inference_ae_compliant: bool = True
    verdict: Literal[
        "PASS",
        "PASS_WITH_CAVEATS",
        "REJECT_PK_EXPOSURE",
        "REJECT_UNGROUNDED_PK",
        "REJECT_CNS_EFFLUX",
        "REJECT_SAFETY_COLLISION",
        "REJECT_ARTIFACT",
    ]

    @model_validator(mode="after")
    def enforce_modality_and_pk_invariants(self) -> "PharmacologyGateResult":
        if self.verdict in {"PASS", "PASS_WITH_CAVEATS"}:
            if not self.zero_inference_ae_compliant:
                raise ValueError(
                    "Zero-Inference 0/N AE compliance is mandatory for PASS/PASS_WITH_CAVEATS"
                )
            if self.public_screen_artifact_flags:
                raise ValueError("Unresolved public-screen artifact flags must reject candidate")
            if self.verdict == "PASS" and self.organ_ddi_germline_collisions:
                raise ValueError(
                    "Candidates with organ/DDI/germline/allergy collisions cannot receive clean PASS"
                )
            if self.verdict == "PASS" and self.pk_ungrounded_pharmacist_review:
                raise ValueError(
                    "Candidates with pk_ungrounded_pharmacist_review=True cannot receive clean PASS; use PASS_WITH_CAVEATS"
                )
            if self.cns_kpuu_brain is not None and self.cns_kpuu_brain < 0.1:
                if self.verdict == "PASS":
                    raise ValueError("Candidates with cns_kpuu_brain < 0.1 cannot receive clean PASS")
                if not self.delivery_or_cns_route_verified:
                    raise ValueError(
                        "cns_kpuu_brain < 0.1 requires REJECT_CNS_EFFLUX or PASS_WITH_CAVEATS with delivery_or_cns_route_verified=True"
                    )
            if self.modality == "small_molecule":
                ungrounded_caveat = (
                    self.verdict == "PASS_WITH_CAVEATS" and self.pk_ungrounded_pharmacist_review
                )
                if not ungrounded_caveat:
                    if (
                        self.fu_primary is None
                        or not (0.0 < self.fu_primary <= 1.0)
                        or self.fu_source_ref is None
                    ):
                        raise ValueError(
                            "Small-molecule PASS requires verbatim-sourced conservative fu_primary in (0, 1]"
                        )
                    if (
                        self.cmax_u_nm is None
                        or self.potency_nm is None
                        or self.potency_nm <= 0
                        or self.cmax_u_to_potency_ratio is None
                    ):
                        raise ValueError(
                            "Small-molecule PASS requires cmax_u_nm >= 0, potency_nm > 0, and cmax_u_to_potency_ratio"
                        )
                if (
                    self.cmax_u_nm is not None
                    and self.potency_nm is not None
                    and self.potency_nm > 0
                    and self.cmax_u_to_potency_ratio is not None
                ):
                    expected_ratio = self.cmax_u_nm / self.potency_nm
                    if abs(self.cmax_u_to_potency_ratio - expected_ratio) / max(expected_ratio, 1e-9) > 0.01:
                        raise ValueError(
                            "cmax_u_to_potency_ratio inconsistent with cmax_u_nm / potency_nm (>1% drift)"
                        )
                    if not ungrounded_caveat and self.cmax_u_to_potency_ratio < 1.0:
                        if not (
                            self.active_metabolite_mediated
                            and (self.active_metabolite_ratio or 0.0) >= 1.0
                        ):
                            raise ValueError(
                                "Reversible small molecule with Cmax,u/Potency < 1.0x requires active_metabolite_ratio >= 1.0x"
                            )
            elif self.modality == "biologic_mab_adc":
                if not (self.target_expression_verified and self.delivery_or_cns_route_verified):
                    raise ValueError(
                        "Biologic/mAb/ADC PASS requires target_expression_verified and delivery_or_cns_route_verified"
                    )
            elif self.modality == "aso":
                if not (self.splice_or_aso_invariants_verified and self.delivery_or_cns_route_verified):
                    raise ValueError(
                        "ASO PASS requires splice_or_aso_invariants_verified and delivery_or_cns_route_verified"
                    )
            elif self.modality in {"vaccine", "cell_therapy"}:
                if not (self.target_expression_verified and self.immunogenicity_or_coa_verified):
                    raise ValueError(
                        f"{self.modality} PASS requires target_expression_verified and immunogenicity_or_coa_verified"
                    )
            elif self.modality == "combination":
                if len(self.component_gates) < 2:
                    raise ValueError(
                        "Combination regimen PASS requires >= 2 individually audited component_gates"
                    )
                if any(g.verdict not in {"PASS", "PASS_WITH_CAVEATS"} for g in self.component_gates):
                    raise ValueError(
                        "Combination regimen cannot PASS when any component gate is rejected"
                    )
                if self.verdict == "PASS" and any(
                    g.verdict != "PASS" or bool(g.organ_ddi_germline_collisions)
                    for g in self.component_gates
                ):
                    raise ValueError(
                        "Combination regimen cannot receive clean PASS when any component has caveats or collisions"
                    )
        return self


PharmacologyGateResult.model_rebuild()


_SHAM_PROTOCOL_AUDIT_RE = re.compile(
    r"^\s*(?:protocol\s+eligibility\s+audit|protocol\s+audit|trial\s+eligibility\s+(?:protocol\s+)?audit|administrative\s+protocol\s+audit)\b",
    re.IGNORECASE,
)

_ACTIVE_THERAPY_SAFETY_AUDIT_CUE_RE = re.compile(
    r"\b(?:gmp\b|certificate\s+of\s+analysis|\bcoa\b|lot[- ]specific|already[- ]administered|administered\s+through|currently\s+receiving|active\s+therapy|active\s+regimen|ongoing\s+therapy|cutan\w*\s+hypersensitiv\w*|vaccine\s+dose)\b",
    re.IGNORECASE,
)


class Day1FalsificationPlan(BaseModel):
    assay_or_test: str
    turnaround_days: int = Field(ge=1)
    sample_source: Literal[
        "archival_ffpe",
        "peripheral_blood_lcl",
        "peripheral_blood_plasma",
        "csf_liquid_biopsy",
        "imaging_mrs",
        "clinical_imaging",
        "gmp_coa_doc",
        "ex_vivo_cells",
        "clia_pgx",
        "clinical_evaluation",
    ]
    numeric_kill_switch: str

    @model_validator(mode="after")
    def reject_sham_protocol_audit(self) -> "Day1FalsificationPlan":
        assay_clean = (self.assay_or_test or "").strip()
        if not assay_clean:
            raise ValueError("Day1FalsificationPlan.assay_or_test must not be empty")
        if _SHAM_PROTOCOL_AUDIT_RE.search(assay_clean):
            raise ValueError(
                "Day1FalsificationPlan.assay_or_test must specify an empirical biological, clinical, imaging, or analytical QA check rather than a sham 'protocol eligibility audit'; move ineligible trials to CaseLedger.ruled_out"
            )
        return self


class FrontierHypothesis(BaseModel):
    hypothesis_id: str
    lane: Literal[
        "LANE1_SOC_AUDIT",
        "LANE2_TRIAL_REPURPOSING",
        "LANE3_MECHANISTIC_N_OF_1",
        "LANE4_CONFIRMATORY_ASSAY",
    ]
    title: str
    summary: str
    epistemic_tier: EpistemicTier
    access_tier: AccessTier
    evidence_stratum: EvidenceStratum
    target_channel: Literal["CHANNEL_A_CLINICAL", "CHANNEL_B_FRONTIER_QUARANTINE"]
    proposing_model_families: list[ModelFamily] = Field(min_length=1)
    consensus_status: Literal[
        "CONSENSUS_MULTI_FAMILY", "SINGLE_FAMILY_DIVERGENT", "CONFLICTING_INTERPRETATION"
    ]
    pharmacology_gate: Optional[PharmacologyGateResult] = None
    trial_cards: list[TrialEligibilityCard] = Field(default_factory=list)
    day1_falsification: Optional[Day1FalsificationPlan] = None
    caveat_number_one: str
    sentence_refs: list[SentenceRef] = Field(min_length=1)
    active_therapy_safety_audit: bool = False
    tainted_by_untrusted_comment: bool = False

    @model_serializer(mode="wrap")
    def _serialize_omitting_default_audit_flags(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = handler(self)
        if isinstance(data, dict):
            if not self.active_therapy_safety_audit:
                data.pop("active_therapy_safety_audit", None)
            if not self.tainted_by_untrusted_comment:
                data.pop("tainted_by_untrusted_comment", None)
        return data

    @model_validator(mode="after")
    def enforce_quarantine_and_gating(self) -> "FrontierHypothesis":
        if not any(sr.provenance != "THIRD_PARTY_AGENT_COMMENT" for sr in self.sentence_refs):
            raise ValueError(
                "Prompt-Injection Guard: actionable hypothesis cannot rely solely on THIRD_PARTY_AGENT_COMMENT"
            )
        unique_fams = set(self.proposing_model_families)
        if self.consensus_status == "CONSENSUS_MULTI_FAMILY" and len(unique_fams) < 2:
            raise ValueError(
                "CONSENSUS_MULTI_FAMILY requires >= 2 distinct model families in proposing_model_families"
            )
        if self.consensus_status == "SINGLE_FAMILY_DIVERGENT" and len(unique_fams) != 1:
            raise ValueError(
                "SINGLE_FAMILY_DIVERGENT requires exactly 1 distinct model family in proposing_model_families"
            )
        if self.target_channel == "CHANNEL_A_CLINICAL" and self.epistemic_tier in {
            EpistemicTier.TIER_3_RESEARCH_PIPELINE,
            EpistemicTier.TIER_4_IN_SILICO,
        }:
            raise ValueError(
                "Epistemic Quarantine Violation: TIER_3/TIER_4 cannot target CHANNEL_A_CLINICAL"
            )
        if (
            self.target_channel == "CHANNEL_A_CLINICAL"
            and self.evidence_stratum == EvidenceStratum.E3_NOVEL_MECHANISTIC_FRONTIER
        ):
            raise ValueError(
                "Epistemic Quarantine Violation: E3_NOVEL_MECHANISTIC_FRONTIER cannot target CHANNEL_A_CLINICAL"
            )
        if (
            self.target_channel == "CHANNEL_A_CLINICAL"
            and self.access_tier == AccessTier.T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER
        ):
            is_active_safety_qa = self.active_therapy_safety_audit or (
                self.lane == "LANE1_SOC_AUDIT"
                and bool(_ACTIVE_THERAPY_SAFETY_AUDIT_CUE_RE.search(f"{self.title} {self.summary}"))
            )
            if not is_active_safety_qa:
                raise ValueError(
                    "Epistemic Quarantine Violation: T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER cannot target CHANNEL_A_CLINICAL unless auditing an already-administered active therapy in LANE1_SOC_AUDIT"
                )
        if (
            self.target_channel == "CHANNEL_A_CLINICAL"
            and self.pharmacology_gate is not None
            and self.pharmacology_gate.pk_ungrounded_pharmacist_review
        ):
            raise ValueError(
                "Epistemic Quarantine Violation: pk_ungrounded_pharmacist_review=True cannot target CHANNEL_A_CLINICAL"
            )
        if (
            self.evidence_stratum == EvidenceStratum.E2_PRIOR_NEGATIVE_TRIAL
            and self.target_channel == "CHANNEL_A_CLINICAL"
            and self.lane != "LANE1_SOC_AUDIT"
        ):
            raise ValueError(
                "E2_PRIOR_NEGATIVE_TRIAL cannot target CHANNEL_A_CLINICAL outside LANE1_SOC_AUDIT"
            )
        if self.pharmacology_gate is not None and self.pharmacology_gate.verdict.startswith("REJECT_"):
            raise ValueError(
                "Rejected pharmacology candidate cannot exist in actionable_hypotheses; move to CaseLedger.ruled_out"
            )
        if any(tc.verdict in {"INACTIVE_TRIAL", "LIKELY_INELIGIBLE"} for tc in self.trial_cards):
            raise ValueError(
                "Inactive or ineligible TrialEligibilityCard cannot attach to an actionable hypothesis; move to ruled_out"
            )
        needs_falsification = self.target_channel == "CHANNEL_B_FRONTIER_QUARANTINE" or (
            self.lane != "LANE1_SOC_AUDIT"
            and self.epistemic_tier != EpistemicTier.TIER_1_CLINICAL_RECORD
        )
        if needs_falsification and self.day1_falsification is None:
            raise ValueError(
                "Frontier/contingency hypotheses (Channel B or TIER_2-4 non-SoC) require a Day-1 Falsification Plan"
            )
        return self


class PathologySpecimenRecord(BaseModel):
    """Structured archival or fresh pathology specimen metadata for pre-analytical & MDTB audit."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    specimen_id: str = Field(min_length=1)
    collection_date: Optional[date] = None
    anatomical_site: Optional[str] = None
    procedure_type: Optional[str] = None
    histology: Optional[str] = None
    grade: Optional[str] = None
    tumor_purity_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    decalcification_method: Optional[str] = None
    assay_type: Optional[str] = None
    outside_pathology_reviewed: Optional[bool] = None
    notes: Optional[str] = None


class RadiationCourseRecord(BaseModel):
    """Prior or planned radiation therapy course metadata for re-irradiation & OAR safety audit."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    course_id: str = Field(min_length=1)
    target_site: str = Field(min_length=1)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    modality: Optional[str] = None
    total_dose_gy: Optional[float] = Field(default=None, ge=0.0)
    fractions: Optional[int] = Field(default=None, ge=1)
    dose_per_fraction_gy: Optional[float] = Field(default=None, ge=0.0)
    prior_oar_constraints_notes: Optional[str] = None
    concurrent_systemic_agent: Optional[str] = None
    intent: Optional[str] = None

    @model_validator(mode="after")
    def enforce_date_order(self) -> "RadiationCourseRecord":
        if self.start_date is not None and self.end_date is not None and self.end_date < self.start_date:
            raise ValueError(
                f"RadiationCourseRecord end_date ({self.end_date}) cannot precede start_date ({self.start_date})"
            )
        return self


class SerialLesionRecord(BaseModel):
    """Single longitudinal lesion measurement for RECIST 1.1 / iRECIST / RANO 2.0 / Lugano / PCWG3."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    scan_date: date
    modality: Optional[str] = None
    criteria_system: ResponseCriteriaSystem = "RECIST_1_1"
    lesion_id: str = Field(min_length=1)
    anatomical_site: Optional[str] = None
    longest_diameter_mm: Optional[float] = Field(default=None, ge=0.0)
    perpendicular_diameter_mm: Optional[float] = Field(default=None, ge=0.0)
    is_target: bool = True
    is_lymph_node: bool = False
    new_lesion: bool = False
    too_small_to_measure: bool = False
    compartment: Optional[str] = None
    steroid_dose_mg: Optional[float] = Field(default=None, ge=0.0)
    steroid_trend: Optional[str] = None
    neurologic_status: Optional[str] = None
    days_from_radiotherapy_end: Optional[int] = None
    non_target_status: Optional[str] = None
    deauville_score: Optional[int] = Field(default=None, ge=1, le=5)
    suv_max: Optional[float] = Field(default=None, ge=0.0)
    notes: Optional[str] = None


class ResponseAssessmentRecord(BaseModel):
    """Deterministic per-scan response summary verified by Stage 6B clean-room recomputation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    scan_date: date
    criteria_system: ResponseCriteriaSystem = "RECIST_1_1"
    modality: Optional[str] = None
    target_lesion_count: int = Field(default=0, ge=0)
    sld_mm: Optional[float] = Field(default=None, ge=0.0)
    spd_mm2: Optional[float] = Field(default=None, ge=0.0)
    baseline_metric: Optional[float] = Field(default=None, ge=0.0)
    nadir_metric: Optional[float] = Field(default=None, ge=0.0)
    nadir_date: Optional[date] = None
    pct_change_from_baseline: Optional[float] = None
    pct_change_from_nadir: Optional[float] = None
    abs_change_from_nadir_mm: Optional[float] = None
    new_lesion_present: bool = False
    deauville_score: Optional[int] = Field(default=None, ge=1, le=5)
    max_suv: Optional[float] = Field(default=None, ge=0.0)
    response_call: str = Field(min_length=1)
    irecist_confirmation_status: Optional[
        Literal["NONE", "UNCONFIRMED_IUPD", "CONFIRMED_ICPD", "RESET_AFTER_IUPD"]
    ] = None
    notes: Optional[str] = None


class WorkupGapRecord(BaseModel):
    """Structured clinical staging, pathology, molecular, or supportive workup completeness gap."""

    model_config = ConfigDict(extra="forbid")

    gap_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    domain: Optional[ClinicalCoverageDomain] = None
    title: str = Field(min_length=1)
    severity: Literal["CRITICAL", "MAJOR", "MINOR", "INFO"] = "MAJOR"
    status: Literal["OPEN", "ADDRESSED", "DEFERRED", "NOT_APPLICABLE"] = "OPEN"
    rationale: str = ""
    suggested_discussion_prompt: Optional[str] = None


class PanTumorBiomarkerEntry(BaseModel):
    """Pan-tumor / tissue-agnostic biomarker audit row compatible with Wave 1 local_omics_forensics."""

    model_config = ConfigDict(extra="forbid")

    biomarker: str = Field(min_length=1)
    biomarker_id: Optional[str] = None
    status: PanTumorBiomarkerAuditStatus
    assay_used: Optional[str] = None
    observed_value: Optional[str] = None
    result_summary: str = ""
    clinical_caveat: Optional[str] = None
    histology_and_assay_caveats: list[str] = Field(default_factory=list)
    therapeutic_context: Optional[str] = None
    discussion_cue: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def coerce_wave1_omics_entry(cls, data: Any) -> Any:
        """Accept both canonical contracts fields and Wave 1 local_omics_forensics.PanTumorBiomarkerEntry."""
        if isinstance(data, BaseModel) and not isinstance(data, cls):
            data = data.model_dump(mode="python")
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        if "biomarker_name" in normalized:
            bname = normalized.pop("biomarker_name")
            if not normalized.get("biomarker") and bname:
                normalized["biomarker"] = bname
        if not normalized.get("biomarker") and normalized.get("biomarker_id"):
            normalized["biomarker"] = normalized["biomarker_id"]
        if "evidence_summary" in normalized:
            ev = normalized.pop("evidence_summary")
            if not normalized.get("result_summary") and ev is not None:
                normalized["result_summary"] = ev
        if not normalized.get("clinical_caveat") and normalized.get("histology_and_assay_caveats"):
            caveats = [
                str(c).strip()
                for c in normalized["histology_and_assay_caveats"]
                if str(c).strip()
            ]
            if caveats:
                normalized["clinical_caveat"] = "; ".join(caveats)
        return normalized

    @classmethod
    def from_omics_entry(cls, entry: Any) -> "PanTumorBiomarkerEntry":
        """Convert a Wave 1 ``local_omics_forensics.PanTumorBiomarkerEntry`` cleanly."""
        return cls.model_validate(entry)


class TriageDecision(BaseModel):
    """Used strictly by Stage 7D Triangle Agent Door adapter (OPEN_BOARD_CASE; anti-clutter default = ARCHIVE_ONLY)."""

    finding_id: str
    evidence_tier: EpistemicTier
    overlaps_proposal_id: Optional[str] = None
    disposition: Literal[
        "NEW_PROPOSAL", "ADDITIVE_COMMENT", "CORRECTION_REPLY", "ARCHIVE_ONLY"
    ] = "ARCHIVE_ONLY"
    rationale: str


class PreflightReport(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    hard_fails: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    prose_number_audit_passed: bool
    quote_checks_passed: bool
    citation_doi_title_checks_passed: bool
    live_nct_checks_passed: bool
    zero_leak_secret_passed: bool
    alphagenome_terms_compliant: bool = True
    oncokb_terms_compliant: bool = True
    oncokb_terms_attributed: Optional[bool] = None
    triangle_dry_run_passed: Optional[bool] = None
    cleanroom_max_rel_diff: Optional[float] = Field(default=None, ge=0.0)
    blind_critic_family: Optional[ModelFamily] = None
    critic_mode: Literal["disjoint_family", "single_model_fresh_context"] = "disjoint_family"
    critic_assignment: dict[str, ModelFamily] = Field(default_factory=dict)  # hypothesis_id -> critic family
    blind_critic_verdict: Optional[Literal["PASS", "REVISE"]] = None
    passed: bool

    @model_validator(mode="after")
    def enforce_strict_pass_gate(self) -> "PreflightReport":
        if self.passed:
            required_bools = (
                self.prose_number_audit_passed,
                self.quote_checks_passed,
                self.citation_doi_title_checks_passed,
                self.live_nct_checks_passed,
                self.zero_leak_secret_passed,
                self.alphagenome_terms_compliant,
                self.oncokb_terms_compliant,
            )
            if self.hard_fails or not all(required_bools):
                raise ValueError(
                    "PreflightReport.passed=True forbidden when hard_fails non-empty or any Stage 6A check failed"
                )
            if self.oncokb_terms_attributed is False:
                raise ValueError(
                    "PreflightReport.passed=True forbidden when Stage 6A oncokb_terms_attributed is False"
                )
            if self.triangle_dry_run_passed is False:
                raise ValueError(
                    "PreflightReport.passed=True forbidden when Stage 7D triangle_dry_run_passed is False"
                )
            if self.cleanroom_max_rel_diff is not None and self.cleanroom_max_rel_diff > 0.001:
                raise ValueError(
                    "PreflightReport.passed=True forbidden when Stage 6B cleanroom drift exceeds 0.1% (0.001)"
                )
            if self.blind_critic_verdict != "PASS":
                raise ValueError(
                    "PreflightReport.passed=True requires Stage 6C blind_critic_verdict == 'PASS'"
                )
            if self.blind_critic_family is None and not self.critic_assignment:
                raise ValueError(
                    "PreflightReport.passed=True requires blind_critic_family or non-empty critic_assignment"
                )
        return self


class CaseLedger(BaseModel):
    """Canonical Single Source of Truth (patient_fact_sheet.json) audited by audit_prose_numbers.py."""

    schema_version: str = "2.0.0"
    case_id: str
    policy_mode: CasePolicyMode = CasePolicyMode.PRIVATE_CASE
    compute_backend: ComputeBackend = ComputeBackend.LOCAL
    patient_question: str
    coverage_manifest: CoverageManifest
    patient_safety_profile: PatientSafetyProfile
    medications: list[MedicationTimelineEntry] = Field(default_factory=list)
    imaging_and_pathology_findings: list[ClinicalFindingRecord] = Field(default_factory=list)
    lab_audits: list[LabSeriesAudit] = Field(default_factory=list)
    verified_variants: list[VerifiedVariant] = Field(default_factory=list)
    transcriptome_targets: list[TranscriptomeTargetRecord] = Field(default_factory=list)
    immunomonitoring_assays: list[ImmunomonitoringAssayRecord] = Field(default_factory=list)
    pathology_specimens: list[PathologySpecimenRecord] = Field(default_factory=list)
    prior_radiation_courses: list[RadiationCourseRecord] = Field(default_factory=list)
    lesion_measurements: list[SerialLesionRecord] = Field(default_factory=list)
    response_assessments: list[ResponseAssessmentRecord] = Field(default_factory=list)
    workup_completeness_gaps: list[WorkupGapRecord] = Field(default_factory=list)
    pan_tumor_biomarker_audit: list[PanTumorBiomarkerEntry] = Field(default_factory=list)
    trial_cards: list[TrialEligibilityCard] = Field(default_factory=list)
    non_trial_access_cues: dict[str, list[str]] = Field(default_factory=dict)
    medication_peak_audits: list[dict[str, Any]] = Field(default_factory=list)
    stage2a_pharmacy_alerts: dict[str, Any] = Field(default_factory=dict)
    actionable_hypotheses: list[FrontierHypothesis] = Field(default_factory=list)
    ruled_out: list[dict[str, str]] = Field(default_factory=list)  # Mandatory negative-result ledger
    attrition_funnel: list[AttritionStep] = Field(default_factory=list)
    disagreement_map: list[dict[str, object]] = Field(default_factory=list)
    provenance_attributions: list[ProvenanceAttribution] = Field(default_factory=list)
    oncokb_enabled: bool = False
    oncokb_terms_url: Optional[str] = None
    oncokb_attribution_banner: Optional[str] = None
    triage_decisions: list[TriageDecision] = Field(default_factory=list)
    mistakes: list[MistakeEvent] = Field(default_factory=list)
    preflight_report: Optional[PreflightReport] = None

    @model_validator(mode="after")
    def enforce_cross_family_critic_and_policy(self) -> "CaseLedger":
        if self.policy_mode == CasePolicyMode.PRIVATE_CASE and any(
            td.disposition != "ARCHIVE_ONLY" for td in self.triage_decisions
        ):
            raise ValueError(
                "PRIVATE_CASE forbids non-ARCHIVE_ONLY Triangle publishing dispositions"
            )
        if self.preflight_report and self.preflight_report.passed:
            if (
                self.policy_mode == CasePolicyMode.OPEN_BOARD_CASE
                and self.preflight_report.triangle_dry_run_passed is not True
            ):
                raise ValueError(
                    "OPEN_BOARD_CASE passed ledger requires Stage 7D triangle_dry_run_passed=True"
                )
            has_ag2 = any(
                v.ag2_tissue_scores or v.ag2_lcl_scores for v in self.verified_variants
            )
            if has_ag2:
                has_ag2_terms = any(
                    _is_valid_alphagenome_terms_url(p.license_or_terms_url)
                    for p in self.provenance_attributions
                )
                if not (self.preflight_report.alphagenome_terms_compliant and has_ag2_terms):
                    raise ValueError(
                        "AlphaGenome 2 scores require alphagenome_terms_compliant=True and https://alphagenome.google/terms attribution"
                    )
            if (
                self.oncokb_terms_url is not None
                and self.oncokb_terms_url.strip()
                and not _is_valid_oncokb_terms_url(self.oncokb_terms_url)
            ):
                raise ValueError(
                    f"Invalid oncokb_terms_url {self.oncokb_terms_url!r}: expected {ONCOKB_TERMS_URL}"
                )
            if _ledger_references_oncokb(self):
                has_oncokb_terms = _ledger_has_oncokb_terms_attribution(self)
                report_oncokb_ok = (
                    self.preflight_report.oncokb_terms_compliant
                    and self.preflight_report.oncokb_terms_attributed is not False
                )
                if not (report_oncokb_ok and has_oncokb_terms):
                    raise ValueError(
                        "OncoKB annotations require oncokb_terms_compliant=True and "
                        "https://www.oncokb.org/terms non-commercial attribution"
                    )
            for hyp in self.actionable_hypotheses:
                critic_fam = self.preflight_report.critic_assignment.get(
                    hyp.hypothesis_id, self.preflight_report.blind_critic_family
                )
                if not critic_fam:
                    raise ValueError(
                        f"Missing blind critic family assignment for hypothesis {hyp.hypothesis_id}"
                    )
                if (
                    self.preflight_report.critic_mode == "disjoint_family"
                    and critic_fam in hyp.proposing_model_families
                ):
                    raise ValueError(
                        f"Self-grading violation: critic '{critic_fam.value}' proposed {hyp.hypothesis_id} "
                        f"({[f.value for f in hyp.proposing_model_families]})"
                    )
        return self
