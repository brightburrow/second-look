"""Unified Stage 0 -> 7D-dry-run resumable pipeline orchestrator for Second Look."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Callable, Literal, Mapping, Optional, Sequence
from urllib.parse import urlparse
import uuid

import yaml
from pydantic import BaseModel, ConfigDict, Field

from patient_harness.bio_apis.clinical_trials import (
    PatientTrialContext,
    _is_antineoplastic_therapy_entry,
    attach_non_trial_access_cues_to_cards,
    build_trial_eligibility_card,
    evaluate_cohort_non_trial_access,
)
from patient_harness.bio_apis.literature_and_fda import (
    FdaDdiSeparationResult,
    audit_faers_panel,
    parse_fda_label_ddi,
)
from patient_harness.bio_apis.openalex_and_alphagenome import (
    ALPHAGENOME_LCL_ONTOLOGY_ID,
    ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
    ALPHAGENOME_TERMS_URL,
    parse_grch38_variant,
    reconstruct_abstract_from_inverted_index,
)
from patient_harness.bio_apis.precision_oncology import (
    CPIC_LEVEL_A_FALLBACK_TABLE,
    EnsemblRestClient,
    apply_cyp2d6_phenoconversion,
    make_ensembl_assembly_mapper,
    make_ensembl_sequence_fetcher,
    nci_trial_to_eligibility_card,
    translate_pgx_diplotype_to_phenotype,
)
from patient_harness.bio_apis.rate_limiter import BioApiClient, BioApiError
from patient_harness.builders.figure_builder import build_swimmer_timeline_figure
from patient_harness.builders.render_deliverables import (
    DraftBundle,
    SealedDelivery,
    deduplicate_and_reconcile_ruled_out,
    render_draft_deliverables,
    seal_verified_deliverables,
)
from patient_harness.compute.backends import (
    discover_raw_sequencing_files,
    dispatch_stage2c_compute,
)
from patient_harness.compute.bam_forensics import BamLocusQuery
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.io_utils import (
    atomic_write_json,
    workspace_lock,
)
from patient_harness.core.log_redactor import redact_obj, redact_text
from patient_harness.core.phi_redactor import (
    contains_residual_hipaa_phi,
    derive_case_date_offset_days,
    redact_clinical_phi,
    redact_clinical_phi_obj,
    restore_shifted_dates,
    shift_dates_preserving_intervals,
)
from patient_harness.core.policy import (
    assert_private_case_cloud_transmission_allowed,
    assert_triangle_publish_allowed,
    check_local_disk_preflight,
    parse_policy_mode,
    validate_compute_backend,
    wrap_untrusted_source,
)
from patient_harness.core.run_state import RunState, RunStateManager, RunStatus
from patient_harness.forensics.alphagenome_runner import (
    AlphaGenomeFunnelReport,
    run_alphagenome_vus_funnel,
)
from patient_harness.forensics.lab_forensics import (
    run_lab_forensics,
    run_oncology_pharmacy_and_calculator_forensics,
)
from patient_harness.forensics.local_omics_forensics import (
    CnvExpressionInput,
    VaccinePeptideCandidate,
    VariantAuditCandidate,
    audit_variant_candidate,
    candidate_from_vcf_record,
    candidates_from_vcf_record,
    run_local_omics_forensics,
    run_wave1_omics_and_biomarker_forensics,
    scan_bam_locus_forensic_flags,
)
from patient_harness.forensics.response_criteria import compute_serial_response_assessments
from patient_harness.gates.artifact_forensics import (
    audit_zero_ae_claim,
    run_all_artifact_detectors,
)
from patient_harness.gates.pharmacology_gate import (
    evaluate_aso_gate,
    evaluate_biologic_mab_adc_gate,
    evaluate_combination_gate,
    evaluate_small_molecule_gate,
    evaluate_ungrounded_pk_candidate,
    evaluate_vaccine_or_cell_therapy_gate,
)
from patient_harness.grounding.bibtex_builder import (
    BibEntry,
    BibTeXBuilder,
    make_cite_key,
    parse_bibtex,
    render_bibtex,
)
from patient_harness.grounding.ontology_tables import (
    CLINICAL_PARALOG_WATCHLIST,
    CPIC_PGX_TABLE,
    resolve_oncotree_code,
)
from patient_harness.grounding.sentence_index import SentenceIndex
from patient_harness.ideation.divergent_engine import (
    ALL_7_CLINICAL_COVERAGE_DOMAINS,
    ALL_IDEATION_LANES,
    STAGE4_GROUNDED_MAX_PACKET_BYTES,
    ArtifactVetoEntry,
    DivergentIdeationEngine,
    IdeationLane,
    PacketSizeExceededError,
    RawModelProposal,
    build_family_system_prompt,
    build_single_model_system_prompt,
)
from patient_harness.ideation.reconciler import (
    normalize_board_comment_sentences,
    reconcile_hypotheses,
)
from patient_harness.ideation.surgical_patch import (
    PatchDiagnostic,
    SurgicalPatchEngine,
    extract_hypothesis_semantic_anchors,
    sync_disagreement_map_channels,
    verify_hypothesis_semantic_anchors,
)
from patient_harness.ingest.clinical_folder_adapter import ingest_clinical_folder
from patient_harness.ingest.genomics_archive_adapter import (
    ParsedCnvRecord,
    liftover_coordinate,
    pair_cnv_records_with_rna,
    parse_vcf_file,
    parse_vcf_text,
    scan_genomics_archive,
)
from patient_harness.ingest.lab_normalizer import (
    LabNormalizer,
    NormalizedLabBundle,
    normalize_medications,
    normalize_unit_and_value,
    parse_lab_date,
)
from patient_harness.ingest.triangle_adapter import parse_triangle_public_json
from patient_harness.ingest.universal_loader import (
    UniversalIngestResult,
    detect_input_source,
    load_patient_input,
    parse_join_txt,
)
from patient_harness.models.base import (
    FailClosedAdapterError,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
    TokenUsage,
)
from patient_harness.models.router import ModelRouter, RoleBinding
from patient_harness.schemas.contracts import (
    ONCOKB_ATTRIBUTION_BANNER,
    ONCOKB_TERMS_URL,
    AttritionStep,
    CaseLedger,
    CasePolicyMode,
    ClinicalCoverageDomain,
    ComputeBackend,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    LabDraw,
    MistakeTaxonomy,
    ModelFamily,
    PanTumorBiomarkerEntry,
    PathologySpecimenRecord,
    PatientSafetyProfile,
    PharmacologyGateResult,
    PreflightReport,
    ProvenanceAttribution,
    RadiationCourseRecord,
    ResponseAssessmentRecord,
    SentenceRef,
    SerialLesionRecord,
    TranscriptomeTargetRecord,
    TrialEligibilityCard,
    TriageDecision,
    VerifiedVariant,
    WorkupGapRecord,
)
from patient_harness.submitter.transactional_poster import (
    LiveSubmissionReport,
    TriangleDryRunResult,
    TriangleWriteClient,
    _URL_RE as _TRIANGLE_URL_RE,
    run_triangle_dry_run,
)
from patient_harness.verifiers.blind_critic import (
    MAX_CRITIC_REVISION_CYCLES,
    BlindCriticResult,
    has_multiple_model_families,
    run_blind_critic,
)
from patient_harness.verifiers.cleanroom_recompute import (
    CleanRoomReport,
    run_cleanroom_recomputation,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger
from patient_harness.verifiers.preflight_gate import run_preflight_gate, stage6a_passed

logger = logging.getLogger(__name__)
_VALID_TRIANGLE_PROPOSAL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass
class PipelineHooks:
    """Optional callable hooks allowing custom stage injection, live modules, or test doubles."""

    stage1_ingest: Optional[Callable[[dict[str, Any], dict[str, Any]], CaseLedger]] = None
    stage2a_lab_forensics: Optional[Callable[[CaseLedger, dict[str, Any]], CaseLedger]] = None
    stage2b_vcf_forensics: Optional[Callable[[CaseLedger, dict[str, Any]], CaseLedger]] = None
    stage3a_molecular_grounding: Optional[Callable[[CaseLedger, dict[str, Any]], CaseLedger]] = None
    stage3b_literature_trials: Optional[Callable[[CaseLedger, dict[str, Any]], CaseLedger]] = None
    stage4_ideation: Optional[Callable[[CaseLedger, ModelRouter, dict[str, Any]], CaseLedger]] = None
    stage5a_pharmacology: Optional[Callable[[CaseLedger, dict[str, Any]], CaseLedger]] = None
    stage6_repair: Optional[Callable[[CaseLedger, list[str], int], CaseLedger]] = None


@dataclass
class _PipelineRuntimeContext:
    """Transient cross-stage runtime artifacts wired cleanly across Stages 1 -> 6C."""

    normalized_labs: Optional[NormalizedLabBundle] = None
    raw_labs: list[dict[str, Any]] = field(default_factory=list)
    raw_medications: list[dict[str, Any]] = field(default_factory=list)
    clinical_docs: list[tuple[str, str, str]] = field(default_factory=list)
    scanned_vcf_records: list[Any] = field(default_factory=list)
    untrusted_comments: list[str] = field(default_factory=list)
    sentence_index: SentenceIndex = field(default_factory=SentenceIndex)
    audited_faers: list[Any] = field(default_factory=list)
    faers_drug_names: list[str] = field(default_factory=list)
    fda_ddi_results: list[Any] = field(default_factory=list)
    bibtex_text: Optional[str] = None
    source_sentences: dict[str, dict[int, str]] = field(default_factory=dict)
    live_bio_pull: bool = False
    live_fetcher: Optional[Any] = None
    live_bio_audit: dict[str, Any] = field(default_factory=dict)
    analysis_tables_summary: dict[str, Any] = field(default_factory=dict)
    raw_bam_metrics_neutral: Optional[dict[str, Any]] = None
    raw_drive_manifest: Optional[dict[str, Any]] = None
    bio_cache_dir: Optional[Path] = None
    bib_entries: list[BibEntry] = field(default_factory=list)
    primary_condition: str = ""
    genetic_markers: list[str] = field(default_factory=list)
    queried_bio_keys: set[tuple[str, str]] = field(default_factory=set)
    deterministic_forensic_flags: list[dict[str, Any]] = field(default_factory=list)
    existing_board_proposals: list[dict[str, str]] = field(default_factory=list)
    donor_qa_metadata: list[dict[str, Any]] = field(default_factory=list)
    timeline_entry_dates: list[tuple[str, str]] = field(default_factory=list)
    peptide_audits: list[dict[str, Any]] = field(default_factory=list)
    stage4_telemetry: dict[str, Any] = field(default_factory=dict)
    stage4_treatment_votes: list[dict[str, str]] = field(default_factory=list)
    tool_assisted_stage4: bool = False
    scoped_dataset_dir: Optional[Path] = None
    harness_bin: Optional[str] = None
    stage4_tool_adapters: Optional[dict[str, Any]] = None
    ocr_applied_files: list[str] = field(default_factory=list)
    alphagenome_funnel_report: Optional[dict[str, Any]] = None
    stage2a_pharmacy_calculators: Optional[dict[str, Any]] = None
    stage2b_omics_biomarkers: Optional[dict[str, Any]] = None
    non_trial_access_cues: dict[str, list[str]] = field(default_factory=dict)
    ccda_files_parsed: int = 0
    docx_files_parsed: int = 0
    xlsx_files_parsed: int = 0
    dicom_headers_parsed: int = 0
    ngs_pdf_metadata_extracted: int = 0
    ccda_problems_loaded: int = 0
    ccda_allergies_loaded: int = 0
    ccda_procedures_loaded: int = 0
    ccda_vitals_loaded: int = 0
    imaging_timeline: list[dict[str, Any]] = field(default_factory=list)
    imaging_comparability_hints: list[dict[str, Any]] = field(default_factory=list)
    ngs_pdf_metadata: list[dict[str, Any]] = field(default_factory=list)
    vitals_summary: dict[str, Any] = field(default_factory=dict)
    ingested_allergies: list[dict[str, Any]] = field(default_factory=list)
    ingested_procedures: list[dict[str, Any]] = field(default_factory=list)
    ingested_patient_demographics: dict[str, Any] = field(default_factory=dict)
    structured_genetic_results: list[dict[str, Any]] = field(default_factory=list)
    scanned_cnv_records: list[Any] = field(default_factory=list)
    known_phi_names: list[str] = field(default_factory=list)
    preprint_doc_ids: set[str] = field(default_factory=set)
    policy_mode: Optional[CasePolicyMode] = None
    hipaa_baa_confirmed: bool = False
    deidentify_cloud_prompts: bool = False
    tokens_in: int = 0
    tokens_out: int = 0

    @property
    def fda_ddi_reports(self) -> list[Any]:
        """Alias for `fda_ddi_results` populated by openFDA DDI separation."""
        return self.fda_ddi_results

    @fda_ddi_reports.setter
    def fda_ddi_reports(self, value: list[Any]) -> None:
        self.fda_ddi_results = value


class PipelineResult(BaseModel):
    """Structured outcome returned by `run_pipeline`."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    run_id: str
    policy_mode: CasePolicyMode
    compute_backend: ComputeBackend
    status: RunStatus
    run_dir: str
    draft_dir: Optional[str] = None
    final_dir: Optional[str] = None
    sha256sums_path: Optional[str] = None
    stage7d_dry_run_path: Optional[str] = None
    stage7d_live_submission_path: Optional[str] = None
    mistakes_ledger_path: Optional[str] = None
    preflight_passed: bool = False
    cleanroom_max_rel_diff: Optional[float] = None
    blind_critic_verdict: Optional[str] = None
    paused_stage: Optional[str] = None
    paused_reason: Optional[str] = None
    error_message: Optional[str] = None
    stages_summary: dict[str, str] = Field(default_factory=dict)
    ingestion_summary: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0


class _FailClosedNoNetworkAdapter:
    """Fails closed immediately under NO_NETWORK=1 instead of hanging on live LLM CLIs."""

    def __init__(self, adapter_name: str, supported_families: tuple[ModelFamily, ...]) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = (model_slug or "").strip().lower()
        if low.startswith("claude-"):
            return ModelFamily.CLAUDE
        if low.startswith("kimi") or low.startswith("k3") or low.startswith("moonshot"):
            return ModelFamily.KIMI
        if re.match(r"^(?:gpt-|chatgpt-|o[134](?:$|[-._]))", low):
            return ModelFamily.OPENAI
        return ModelFamily.GEMINI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        raise FailClosedAdapterError(
            f"NO_NETWORK=1 forbids spawning live LLM adapter '{self.adapter_name}' "
            f"for model '{request.model_slug}' (stage={request.stage or 'unknown'}). "
            "Supply deterministic offline_model_responses / blind_critic_response inside "
            "--offline-bundle JSON or inject a ModelRouter.",
            reason_code="no_network_live_cli_blocked",
            adapter=self.adapter_name,
            model_slug=request.model_slug,
        )


class _OfflineReplayAdapter:
    """In-process deterministic model replay adapter for --offline-bundle CLI runs.

    Executes real ModelRouter disjoint-family validation, real Stage 6C scoped_ro_dir
    staging, verdict parsing, and MistakeLedger recording with ZERO live CLI/network calls.
    """

    def __init__(
        self,
        adapter_name: str,
        supported_families: tuple[ModelFamily, ...],
        replay_config: Mapping[str, Any],
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families
        self._lock = threading.Lock()
        self._queues: dict[str, list[Any]] = {}
        self._lane_responses: dict[str, dict[str, Any]] = {}

        def _push(key: str, val: Any) -> None:
            norm = key.strip().lower()
            bucket = self._queues.setdefault(norm, [])
            if isinstance(val, list):
                bucket.extend(val)
            else:
                bucket.append(val)

        if "blind_critic_response" in replay_config and replay_config["blind_critic_response"] is not None:
            _push("stage6c", replay_config["blind_critic_response"])
        if "blind_critic_responses" in replay_config and isinstance(replay_config["blind_critic_responses"], list):
            _push("stage6c", replay_config["blind_critic_responses"])
        if "repair_patch_responses" in replay_config and isinstance(replay_config["repair_patch_responses"], list):
            _push("stage6_repair", replay_config["repair_patch_responses"])

        ideation = replay_config.get("ideation_responses")
        if isinstance(ideation, Mapping):
            for k, v in ideation.items():
                k_str = str(k).strip()
                if k_str in ALL_IDEATION_LANES and isinstance(v, Mapping):
                    self._lane_responses[k_str] = {str(fk).lower(): fv for fk, fv in v.items()}
                else:
                    _push(f"stage4_{k_str.lower()}", v)

        generic = replay_config.get("offline_model_responses")
        if isinstance(generic, Mapping):
            for k, v in generic.items():
                k_str = str(k).strip()
                if k_str in ALL_IDEATION_LANES and isinstance(v, Mapping):
                    self._lane_responses[k_str] = {str(fk).lower(): fv for fk, fv in v.items()}
                else:
                    _push(k_str, v)

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = (model_slug or "").strip().lower()
        if low.startswith("claude-"):
            return ModelFamily.CLAUDE
        if low.startswith("kimi") or low.startswith("k3") or low.startswith("moonshot"):
            return ModelFamily.KIMI
        if re.match(r"^(?:gpt-|chatgpt-|o[134](?:$|[-._]))", low):
            return ModelFamily.OPENAI
        return ModelFamily.GEMINI

    def _dequeue(self, keys: Sequence[str]) -> tuple[bool, Any]:
        for raw_key in keys:
            k = raw_key.strip().lower()
            q = self._queues.get(k)
            if q:
                return True, q.pop(0)
        return False, None

    def invoke(self, request: ModelRequest) -> ModelResponse:
        family = self.infer_family(request.model_slug)
        stage_low = (request.stage or "").strip().lower()

        with self._lock:
            found = False
            payload: Any = None

            # Check per-lane Stage 4 ideation replay responses first when lane name appears in prompt
            if stage_low.startswith("stage4") or "stage4" in stage_low or "ideat" in stage_low:
                for lane_name, fam_map in self._lane_responses.items():
                    if lane_name in request.prompt and (
                        family.value in fam_map or "single_model" in fam_map
                    ):
                        entry = fam_map[family.value] if family.value in fam_map else fam_map["single_model"]
                        if isinstance(entry, list):
                            if entry:
                                found, payload = True, entry.pop(0)
                        else:
                            found, payload = True, entry
                        break

            if not found:
                candidate_keys: list[str] = []
                if stage_low:
                    candidate_keys.append(f"{stage_low}_{family.value}")
                    candidate_keys.append(stage_low)
                if "repair" in stage_low:
                    candidate_keys.append("stage6_repair")
                candidate_keys.append(request.model_slug)
                candidate_keys.append(family.value)
                found, payload = self._dequeue(candidate_keys)

        if not found:
            raise FailClosedAdapterError(
                f"Offline replay adapter '{self.adapter_name}' has no replay response for "
                f"stage='{request.stage}', model='{request.model_slug}', family='{family.value}'.",
                reason_code="offline_replay_missing",
                adapter=self.adapter_name,
                model_slug=request.model_slug,
            )

        if isinstance(payload, Mapping) and payload.get("quota_pause"):
            qp = payload["quota_pause"]
            msg = str(qp.get("message") if isinstance(qp, Mapping) else qp)
            reset_t = str(qp.get("reset_time")) if isinstance(qp, Mapping) and qp.get("reset_time") else None
            raise QuotaPauseError(
                msg,
                policy="no_downgrade_pause",
                reset_time=reset_t,
                adapter=self.adapter_name,
                model_slug=request.model_slug,
            )

        text_out = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        structured_out = payload if isinstance(payload, (dict, list)) else None
        return ModelResponse(
            text=text_out,
            structured_output=structured_out,
            model_family=family,
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=320, output_tokens=140, total_tokens=460, num_turns=1),
        )


def _has_offline_replay_config(bundle: Mapping[str, Any]) -> bool:
    return any(
        bundle.get(k) is not None
        for k in (
            "offline_model_responses",
            "blind_critic_response",
            "blind_critic_responses",
            "ideation_responses",
            "repair_patch_responses",
        )
    )


def _is_no_network_mode() -> bool:
    return os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"}


def _load_yaml_config(path: Path | str) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Case configuration YAML not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")
    return dict(raw)


def _load_offline_bundle(path: Optional[Path | str]) -> dict[str, Any]:
    if path is None:
        return {}
    bundle_path = Path(path)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Offline bundle JSON not found: {bundle_path}")
    raw = json.loads(bundle_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in offline bundle {bundle_path}")
    return dict(raw)


def _resolve_oncology_config_path(
    case_cfg: Mapping[str, Any],
    repo_root: Optional[Path],
) -> Optional[Path]:
    raw = case_cfg.get("oncology_config")
    if isinstance(raw, str) and raw.strip():
        candidate = Path(raw)
        if not candidate.is_absolute() and repo_root is not None:
            candidate = (repo_root / candidate).resolve()
        if candidate.is_file():
            return candidate
    if repo_root is not None:
        default_cfg = repo_root / "config" / "oncology_multiomic.yaml"
        if default_cfg.is_file():
            return default_cfg
    return None


def _resolve_router(
    case_cfg: Mapping[str, Any],
    bundle: Mapping[str, Any],
    *,
    models_config_path: Optional[Path | str] = None,
    repo_root: Optional[Path] = None,
) -> ModelRouter:
    adapters: Optional[dict[str, Any]] = None
    if _has_offline_replay_config(bundle):
        adapters = {
            "agy_cli": _OfflineReplayAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), bundle),
            "kimi_code_cli": _OfflineReplayAdapter("kimi_code_cli", (ModelFamily.KIMI,), bundle),
            "kimi_platform_api": _OfflineReplayAdapter("kimi_platform_api", (ModelFamily.KIMI,), bundle),
            "openai_direct": _OfflineReplayAdapter("openai_direct", (ModelFamily.OPENAI,), bundle),
            "anthropic_direct": _OfflineReplayAdapter("anthropic_direct", (ModelFamily.CLAUDE,), bundle),
            "gemini_direct": _OfflineReplayAdapter("gemini_direct", (ModelFamily.GEMINI,), bundle),
        }
    elif _is_no_network_mode():
        adapters = {
            "agy_cli": _FailClosedNoNetworkAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE)),
            "kimi_code_cli": _FailClosedNoNetworkAdapter("kimi_code_cli", (ModelFamily.KIMI,)),
            "kimi_platform_api": _FailClosedNoNetworkAdapter("kimi_platform_api", (ModelFamily.KIMI,)),
            "openai_direct": _FailClosedNoNetworkAdapter("openai_direct", (ModelFamily.OPENAI,)),
            "anthropic_direct": _FailClosedNoNetworkAdapter("anthropic_direct", (ModelFamily.CLAUDE,)),
            "gemini_direct": _FailClosedNoNetworkAdapter("gemini_direct", (ModelFamily.GEMINI,)),
        }

    if models_config_path is not None:
        return ModelRouter.from_yaml(models_config_path, adapters=adapters, repo_root=repo_root)
    cfg_models = case_cfg.get("models_config")
    if isinstance(cfg_models, str) and cfg_models.strip():
        candidate = Path(cfg_models)
        if not candidate.is_absolute() and repo_root is not None:
            candidate = (repo_root / candidate).resolve()
        if candidate.is_file():
            return ModelRouter.from_yaml(candidate, adapters=adapters, repo_root=repo_root)
    return ModelRouter(adapters=adapters, repo_root=repo_root)


def _ledger_from_bundle_or_defaults(
    case_cfg: Mapping[str, Any],
    bundle: Mapping[str, Any],
    *,
    case_id: str,
    policy_mode: CasePolicyMode,
    compute_backend: ComputeBackend,
) -> CaseLedger:
    """Hydrate a canonical CaseLedger from an offline bundle or case YAML defaults."""
    if "case_ledger" in bundle and isinstance(bundle["case_ledger"], Mapping):
        raw_ledger = dict(bundle["case_ledger"])
        raw_ledger.setdefault("case_id", case_id)
        raw_ledger.setdefault("policy_mode", policy_mode.value)
        raw_ledger.setdefault("compute_backend", compute_backend.value)
        return CaseLedger.model_validate(raw_ledger)

    # Support direct CaseLedger JSON passed as offline bundle
    if "coverage_manifest" in bundle and "patient_safety_profile" in bundle:
        raw_ledger = dict(bundle)
        raw_ledger.setdefault("case_id", case_id)
        raw_ledger.setdefault("policy_mode", policy_mode.value)
        raw_ledger.setdefault("compute_backend", compute_backend.value)
        return CaseLedger.model_validate(raw_ledger)

    patient_ctx = case_cfg.get("patient_context") if isinstance(case_cfg.get("patient_context"), Mapping) else {}
    question = str(
        bundle.get("patient_question")
        or patient_ctx.get("patient_question")
        or "What are the verified clinical and contingency options for this case?"
    )
    raw_profile = bundle.get("patient_safety_profile")
    if isinstance(raw_profile, Mapping):
        safety_profile = PatientSafetyProfile.model_validate(raw_profile)
    else:
        safety_profile = PatientSafetyProfile(
            age_years_or_bracket=str(bundle.get("age_years_or_bracket", "unknown")),
        )

    triage_raw = bundle.get("triage_decisions") or []
    return CaseLedger(
        case_id=case_id,
        policy_mode=policy_mode,
        compute_backend=compute_backend,
        patient_question=question,
        coverage_manifest=CoverageManifest(
            case_id=case_id,
            captured_at_utc=datetime.now(timezone.utc),
            docs_total=int(bundle.get("docs_total", 0)),
            docs_extracted=int(bundle.get("docs_extracted", 0)),
        ),
        patient_safety_profile=safety_profile,
        triage_decisions=triage_raw,
    )


def _merge_coverage_manifests(base: CoverageManifest, incoming: CoverageManifest) -> CoverageManifest:
    merged_md5 = dict(base.raw_archives_md5_verified)
    merged_md5.update(incoming.raw_archives_md5_verified)
    merged_fallbacks = dict(base.fallback_mappings)
    merged_fallbacks.update(incoming.fallback_mappings)
    docs_total = max(base.docs_total, incoming.docs_total)
    docs_extracted = min(docs_total, max(base.docs_extracted, incoming.docs_extracted))
    docs_ocr = min(docs_total, max(base.docs_ocr_fallback, incoming.docs_ocr_fallback))
    tables_total = max(base.tables_total, incoming.tables_total)
    tables_downloaded = min(tables_total, max(base.tables_downloaded, incoming.tables_downloaded))
    return CoverageManifest(
        case_id=base.case_id,
        captured_at_utc=base.captured_at_utc,
        docs_total=docs_total,
        docs_extracted=docs_extracted,
        docs_ocr_fallback=docs_ocr,
        tables_total=tables_total,
        tables_downloaded=tables_downloaded,
        tables_413_capped=sorted(set(base.tables_413_capped) | set(incoming.tables_413_capped)),
        raw_archives_md5_verified=merged_md5,
        fallback_mappings=merged_fallbacks,
        modalities_present=sorted(set(base.modalities_present) | set(incoming.modalities_present)),
        modalities_absent=sorted(set(base.modalities_absent) - set(incoming.modalities_present)),
        unread_items=sorted(set(base.unread_items) | set(incoming.unread_items)),
    )


_NCT_ID_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_GENE_LOG2_TPM_RE = re.compile(
    r"^\s*([A-Z][A-Z0-9-]{1,14})\s+(\d+(?:\.\d+)?)\s+TPM\s*\(log2\)",
    re.IGNORECASE,
)
_GENE_SYMBOL_PREFIX_RE = re.compile(r"^\s*([A-Z][A-Z0-9-]{1,12})\b")
_NONCODING_HGVS_RE = re.compile(
    r"(?:[+-]\d|\*\d|n\.|utr|splice|intron|promoter|intergenic|5'|3')",
    re.IGNORECASE,
)
def _load_lcl_score_markers() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Load LCL ontology ID markers from config/calibration_thresholds.json (with safe defaults)."""
    default_ids = ("efo:0002784", "efo:0000572")
    cfg_ids: list[str] = []
    cal_path = Path(__file__).resolve().parents[2] / "config" / "calibration_thresholds.json"
    try:
        raw_cal = json.loads(cal_path.read_text(encoding="utf-8"))
        if isinstance(raw_cal, Mapping) and isinstance(raw_cal.get("lcl_ontology_ids"), list):
            for item in raw_cal["lcl_ontology_ids"]:
                s = str(item or "").strip().lower()
                if s:
                    cfg_ids.append(s)
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    ont_markers: list[str] = []
    for oid in (cfg_ids or list(default_ids)):
        for variant in (oid, oid.replace(":", "_")):
            if variant not in ont_markers:
                ont_markers.append(variant)
    all_markers = list(ont_markers)
    for kw in ("lymphoblastoid", "ebv-transformed", "gm12878", "lcl"):
        if kw not in all_markers:
            all_markers.append(kw)
    return tuple(ont_markers), tuple(all_markers)


_LCL_ONTOLOGY_MARKERS, _LCL_SCORE_MARKERS = _load_lcl_score_markers()
_CNS_ALPHAGENOME_ONTOLOGY_TERMS: tuple[str, ...] = (
    "UBERON:0000955",
    "UBERON:0001870",
)
_DEFAULT_ALPHAGENOME_ONTOLOGY_TERMS: tuple[str, ...] = _CNS_ALPHAGENOME_ONTOLOGY_TERMS
_DIAGNOSIS_AG2_UBERON_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("glioma", "glioblastoma", "gbm", "astrocytoma", "oligodendroglioma", "ependymoma", "medulloblastoma", "meningioma", "brain", "cns"), ("UBERON:0000955", "UBERON:0001870")),
    (("lung", "nsclc", "sclc", "bronch", "pulmonary", "mesothelioma"), ("UBERON:0002048",)),
    (("breast", "tnbc", "ductal carcinoma", "lobular carcinoma"), ("UBERON:0000310",)),
    (("colon", "rectal", "colorectal", "crc", "appendiceal"), ("UBERON:0001155", "UBERON:0000160")),
    (("pancrea", "pdac"), ("UBERON:0001264",)),
    (("hepat", "liver", "hcc", "cholangio", "biliary", "gallbladder"), ("UBERON:0002107",)),
    (("ovari", "fallopian", "hgsoc", "peritoneal"), ("UBERON:0000992",)),
    (("uter", "endometr", "cervic"), ("UBERON:0000995",)),
    (("prostat",), ("UBERON:0002367",)),
    (("melanoma", "skin", "cutaneous", "merkel"), ("UBERON:0002097",)),
    (("renal", "kidney", "rcc"), ("UBERON:0002113",)),
    (("bladder", "urothelial"), ("UBERON:0001255",)),
    (("gastric", "stomach", "esophag", "gastroesophageal"), ("UBERON:0000945",)),
    (("thyroid",), ("UBERON:0002046",)),
    (("leukemia", "aml", "all", "cml", "cll", "mds", "myeloma", "lymphoma", "dlbcl", "hodgkin"), ("UBERON:0000178", "UBERON:0002371")),
    (("sarcoma", "gist", "osteosarcoma"), ("UBERON:0001134", "UBERON:0002384")),
)


def _resolve_alphagenome_ontology_terms(diagnosis: Optional[str]) -> list[str]:
    """Select diagnosis-matched UBERON ontology terms for AlphaGenome tissue tracks (never brain-only on non-CNS tumors)."""
    low = (diagnosis or "").strip().lower()
    if low:
        for keywords, terms in _DIAGNOSIS_AG2_UBERON_RULES:
            if any(kw in low for kw in keywords):
                return list(terms)
        return ["UBERON:0002048", "UBERON:0002107"]
    return list(_DEFAULT_ALPHAGENOME_ONTOLOGY_TERMS)


def _is_primary_cns_tumor(diagnosis: Optional[str]) -> bool:
    low = (diagnosis or "").strip().lower()
    if not low:
        return False
    if "metastas" in low and not any(k in low for k in ("glioma", "glioblastoma", "astrocytoma", "oligodendroglioma", "ependymoma", "medulloblastoma")):
        return False
    return any(
        kw in low
        for kw in (
            "glioma",
            "glioblastoma",
            "gbm",
            "astrocytoma",
            "oligodendroglioma",
            "ependymoma",
            "medulloblastoma",
            "diffuse midline glioma",
            "primary cns",
        )
    )
_ALLOWED_AG2_TISSUE_PREFIXES: tuple[str, ...] = (
    "uberon:",
    "efo:",
    "consensus:",
)
_DISALLOWED_CURIE_RE = re.compile(r"\b(?:CL|NTR|CLO|BTO):\d+\b", re.IGNORECASE)
_ANATOMICAL_QUALIFIER_RE = re.compile(
    r"\b(?:left|right|bilateral|unilateral|frontal|temporal|parietal|occipital|"
    r"cerebellar|brainstem|anterior|posterior|midline|lobe|hemisphere|hemispheric|"
    r"supratentorial|infratentorial|superior|inferior|medial|lateral|gyrus|cortex|cortical)\b",
    re.IGNORECASE,
)
_TRIANGLE_LAB_ALIAS_MAP: dict[str, str] = {
    "ast (aspartate aminotransferase)": "AST",
    "aspartate aminotransferase (ast)": "AST",
    "alanine aminotransferase (alt)": "ALT",
    "alt (alanine aminotransferase)": "ALT",
    "alkaline phosphatase (alp)": "ALP",
    "alp (alkaline phosphatase)": "ALP",
    "a/g ratio (albumin/globulin)": "A/G Ratio",
    "albumin/globulin ratio (a/g)": "A/G Ratio",
    "total globulin": "Globulin",
    "protein total": "Total Protein",
    "wbc count": "WBC",
    "hemoglobin whole blood": "Hemoglobin",
    "whole blood hemoglobin": "Hemoglobin",
    "absolute neutrophils": "ANC",
    "absolute neutrophils auto": "ANC",
    "absolute neutrophils, automated": "ANC",
    "neutrophils absolute": "ANC",
    "egfr (creatinine-based)": "eGFR",
    "egfr (estimated gfr)": "eGFR",
    "egfr refit without race (2021)": "eGFR",
    "egfrcr": "eGFR",
}
_CORE_CANONICAL_LAB_NAMES: frozenset[str] = frozenset(
    {
        "ALT",
        "AST",
        "ALP",
        "GGT",
        "TOTAL_BILIRUBIN",
        "DIRECT_BILIRUBIN",
        "ALBUMIN",
        "TOTAL_PROTEIN",
        "GLOBULIN",
        "AG_RATIO",
        "HEMOGLOBIN",
        "WBC",
        "ANC",
        "ALC",
        "PLATELETS",
        "CREATININE",
        "EGFR",
        "POTASSIUM",
        "SODIUM",
        "CALCIUM",
        "IONIZED_CALCIUM",
        "MAGNESIUM",
        "PHOSPHATE",
        "PHOSPHORUS",
        "GLUCOSE",
        "URIC_ACID",
        "LIPASE",
        "TROPONIN",
        "TSH",
        "FREE_T4",
        "CORTISOL",
        "INR",
        "LDH",
    }
)
_INN_DRUG_STEM_RE = re.compile(
    r"\b((?!intercept\b)(?=[a-z0-9-]{8,35}\b)[a-z][a-z0-9-]{2,28}(?:nib|mab|tamig|tinib|fenib|sidenib|ciclib|parib|"
    r"toclax|platin|taxel|tecan|zomib|citabine|mustine|statin|prazole|tacept|ercept|acept))\b",
    re.IGNORECASE,
)
_DEFAULT_EXPLICIT_ONCO_DRUG_NAMES: frozenset[str] = frozenset(
    {
        "vorasidenib",
        "ivosidenib",
        "olutasidenib",
        "safusidenib",
        "tarlatamab",
        "obrixtamig",
        "gocatamig",
        "temozolomide",
        "lomustine",
        "decitabine",
        "cedazuridine",
        "capmatinib",
        "tepotinib",
        "savolitinib",
        "teriflunomide",
        "bevacizumab",
        "pembrolizumab",
        "nivolumab",
        "ipilimumab",
        "atezolizumab",
        "durvalumab",
        "irinotecan",
        "rezatapopt",
        "eprenetapopt",
        "imatinib",
        "osimertinib",
        "erlotinib",
        "alectinib",
        "lorlatinib",
        "crizotinib",
        "cabozantinib",
        "lenvatinib",
        "sorafenib",
        "sunitinib",
        "pazopanib",
        "regorafenib",
        "dabrafenib",
        "trametinib",
        "sotorasib",
        "adagrasib",
        "trastuzumab",
        "pertuzumab",
        "tucatinib",
        "olaparib",
        "niraparib",
        "rucaparib",
        "palbociclib",
        "ribociclib",
        "abemaciclib",
        "alpelisib",
        "venetoclax",
        "ibrutinib",
        "enzalutamide",
        "abiraterone",
        "tamoxifen",
        "cisplatin",
        "carboplatin",
        "oxaliplatin",
        "paclitaxel",
        "docetaxel",
        "doxorubicin",
        "cyclophosphamide",
        "methotrexate",
        "fluorouracil",
        "capecitabine",
        "gemcitabine",
        "etoposide",
        "efavirenz",
        "clopidogrel",
        "omeprazole",
        "lamotrigine",
        "levetiracetam",
        "dexamethasone",
    }
)
_DEFAULT_NON_FDA_MED_TOKENS: tuple[str, ...] = (
    "[not shared]",
    "redacted",
    "vaccine",
    "personalized peptide",
    "neoantigen",
    "compassionate",
    "investigational",
    "placebo",
)
_DEFAULT_INVESTIGATIONAL_VACCINE_TOKENS: tuple[str, ...] = (
    "vaccine",
    "neoantigen",
    "peptide vaccine",
    "personalized vaccine",
    "personalized peptide",
    "dendritic cell",
    "mrna vaccine",
    "peptide",
)


def _load_oncology_vocab_from_yaml(
    config_path: Optional[Path | str] = None,
) -> tuple[frozenset[str], tuple[str, ...], tuple[str, ...]]:
    """Load explicit oncology drug names, non-FDA tokens, and investigational vaccine tokens from YAML."""
    drugs = set(_DEFAULT_EXPLICIT_ONCO_DRUG_NAMES)
    non_fda = list(_DEFAULT_NON_FDA_MED_TOKENS)
    vaccines = list(_DEFAULT_INVESTIGATIONAL_VACCINE_TOKENS)

    path = (
        Path(config_path)
        if config_path is not None
        else (Path(__file__).resolve().parents[2] / "config" / "oncology_multiomic.yaml")
    )
    if path.is_file():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            loaded = None
        if isinstance(loaded, Mapping):
            raw_drugs = loaded.get("explicit_oncology_drug_names")
            if isinstance(raw_drugs, list):
                drugs.update(str(d).strip().lower() for d in raw_drugs if str(d).strip())
            raw_non_fda = loaded.get("non_fda_medication_tokens")
            if isinstance(raw_non_fda, list):
                non_fda = list(
                    dict.fromkeys([*non_fda, *(str(t).strip().lower() for t in raw_non_fda if str(t).strip())])
                )
            raw_vaccines = loaded.get("investigational_vaccine_tokens")
            if isinstance(raw_vaccines, list):
                vaccines = list(
                    dict.fromkeys([*vaccines, *(str(t).strip().lower() for t in raw_vaccines if str(t).strip())])
                )
    return frozenset(drugs), tuple(non_fda), tuple(vaccines)


(
    _EXPLICIT_ONCO_DRUG_NAMES,
    _NON_FDA_MED_TOKENS,
    _INVESTIGATIONAL_VACCINE_TOKENS,
) = _load_oncology_vocab_from_yaml()


def _slugify_id(text: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (text or "").strip()).strip("._-").lower()
    return (cleaned or "item")[:max_len]


def _ensure_sentence_period(text: str) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return ""
    if not cleaned.endswith((".", "!", "?")):
        cleaned = cleaned + "."
    return cleaned


def _apply_model_slug_override(
    router: ModelRouter,
    model_slug_override: Optional[str],
) -> None:
    """Apply an explicit model_slug override to the matching family role(s) while preserving 3-family disjointness."""
    slug = (model_slug_override or "").strip()
    if not slug:
        return
    low = slug.lower()
    if low.startswith("gemini") or "gemini" in low:
        for role_key in ("stage4_gemini", "stage_4_ideator_a"):
            binding = router.roles.get(role_key)
            if binding is not None and binding.family == ModelFamily.GEMINI:
                router.roles[role_key] = binding.model_copy(update={"model_slug": slug})
    elif low.startswith("kimi") or low.startswith("k3") or "moonshot" in low:
        for role_key in ("stage4_kimi", "stage_4_ideator_b", "stage4_kimi_batch"):
            binding = router.roles.get(role_key)
            if binding is not None and binding.family == ModelFamily.KIMI:
                if role_key == "stage4_kimi_batch" and slug.startswith("kimi-code/"):
                    continue
                router.roles[role_key] = binding.model_copy(update={"model_slug": slug})
    elif low.startswith("claude") or "claude" in low:
        for role_key in ("stage6c_critic", "stage_6c_blind_critic"):
            binding = router.roles.get(role_key)
            if binding is not None and binding.family == ModelFamily.CLAUDE:
                router.roles[role_key] = binding.model_copy(update={"model_slug": slug})
    elif low.startswith(("gpt-", "gpt4", "o1", "o3", "o4", "chatgpt")) or "openai" in low:
        matched_openai = False
        for role_key, binding in list(router.roles.items()):
            if binding is not None and binding.family == ModelFamily.OPENAI:
                router.roles[role_key] = binding.model_copy(update={"model_slug": slug})
                matched_openai = True
        if not matched_openai:
            logger.warning(
                "Model slug override %r matched OpenAI family, but no OpenAI role is configured in multi-model router.roles.",
                slug,
            )


def _count_authenticated_families_for_pipeline(cred_store: Optional[CredentialStore] = None) -> int:
    """Count distinct model families authenticated via CredentialStore keys or live local CLIs."""
    store = cred_store or CredentialStore()
    families: set[str] = set()
    if store.get_key("GEMINI_API_KEY") or store.get_key("GOOGLE_API_KEY"):
        families.add("gemini")
    if store.get_key("MOONSHOT_API_KEY") or store.get_key("KIMI_API_KEY"):
        families.add("kimi")
    if store.get_key("ANTHROPIC_API_KEY"):
        families.add("claude")
    if store.get_key("OPENAI_API_KEY"):
        families.add("openai")
    if not _is_no_network_mode():
        if shutil.which("agy"):
            families.add("gemini")
            families.add("claude")
        if shutil.which("kimi"):
            families.add("kimi")
    return len(families)


def _sanitize_structured_bio_query(
    query: str,
    *,
    known_names: Sequence[str] = (),
) -> tuple[Optional[str], Optional[str]]:
    """Ensure outgoing `--live-bio-pull` queries contain ONLY structured gene/variant/condition/drug tokens."""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return None, "empty_query"
    phi_categories = contains_residual_hipaa_phi(
        cleaned,
        known_names=known_names,
        allow_public_board_event_dates=False,
        preserve_terms_urls=False,
    )
    if phi_categories:
        scrubbed = redact_clinical_phi(
            cleaned,
            known_names=known_names,
            date_mode="redact",
            preserve_terms_urls=False,
        )
        scrubbed = re.sub(r"\[REDACTED_[A-Z0-9_]+\]", " ", scrubbed)
        scrubbed = " ".join(scrubbed.split()).strip(" ,;:-")
        if not scrubbed or contains_residual_hipaa_phi(
            scrubbed,
            known_names=known_names,
            allow_public_board_event_dates=False,
            preserve_terms_urls=False,
        ):
            return None, f"blocked_residual_hipaa_phi:{','.join(phi_categories)}"
        cleaned = scrubbed
    words = cleaned.split()
    if len(cleaned) > 160 or len(words) > 16:
        return None, "blocked_unstructured_patient_prose_query"
    return cleaned, None


def _resolve_live_bio_fetcher(
    ctx: _PipelineRuntimeContext,
    run_dir: Optional[Path] = None,
) -> Optional[Any]:
    """Return active LiveBioEvidenceFetcher (or injected mock), honoring NO_NETWORK=1 and PRIVATE_CASE BAA gates."""
    if not ctx.live_bio_pull:
        return None
    if ctx.live_fetcher is not None:
        return ctx.live_fetcher
    if _is_no_network_mode():
        ctx.live_bio_audit["offline_skipped"] = True
        ctx.live_bio_audit["offline_skip_reason"] = (
            "NO_NETWORK=1 active without injected live_fetcher; skipped live bio-API network calls."
        )
        return None

    if ctx.policy_mode is not None:
        assert_private_case_cloud_transmission_allowed(
            ctx.policy_mode,
            hipaa_baa_confirmed=ctx.hipaa_baa_confirmed,
            target="live_bio_pull",
            payload_deidentified=ctx.deidentify_cloud_prompts,
        )

    from patient_harness.bio_apis.live_fetcher import LiveBioEvidenceFetcher

    cache_dir = (run_dir / "bio_cache") if run_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    ctx.live_fetcher = LiveBioEvidenceFetcher(cache_dir=cache_dir, offline_only=False)
    return ctx.live_fetcher


def _safe_bio_query(
    fetcher: Any,
    ctx: _PipelineRuntimeContext,
    source: str,
    query: str,
    *,
    limit: int = 5,
    stage: str = "",
    force: bool = False,
    **kwargs: Any,
) -> Optional[dict[str, Any]]:
    """Invoke `fetcher.query(source, query, limit=limit, **kwargs)` with PHI token guard, dedup, and redacted error handling."""
    src = source.strip().lower()
    q_safe, block_reason = _sanitize_structured_bio_query(
        query,
        known_names=ctx.known_phi_names,
    )
    if not q_safe:
        if block_reason and block_reason != "empty_query":
            ctx.live_bio_audit.setdefault("blocked_phi_bio_queries", []).append(
                {"stage": stage or "live_bio", "source": src, "reason": block_reason}
            )
        return None
    q = q_safe
    cache_key = (src, q.lower())
    if not force and cache_key in ctx.queried_bio_keys:
        return None
    ctx.queried_bio_keys.add(cache_key)

    sources_set = set(ctx.live_bio_audit.get("sources_invoked") or [])
    sources_set.add(src)
    ctx.live_bio_audit["sources_invoked"] = sorted(sources_set)

    if stage:
        stage_log = ctx.live_bio_audit.setdefault("queries_by_stage", {})
        stage_list = stage_log.setdefault(stage, [])
        stage_list.append({"source": src, "query": q})

    try:
        raw = fetcher.query(src, q, limit=limit, **kwargs)
    except Exception as exc:
        errs = ctx.live_bio_audit.setdefault("errors", [])
        errs.append({"stage": stage or "live_bio", "source": src, "query": q, "error": redact_text(str(exc))[:240]})
        return None

    if isinstance(raw, Mapping):
        return redact_obj(dict(raw))
    return None


def _ingest_analysis_tables_dir(
    tables_dir: Path,
    manifest: CoverageManifest,
    ctx: _PipelineRuntimeContext,
    *,
    extract_targets: bool,
) -> tuple[CoverageManifest, list[TranscriptomeTargetRecord]]:
    """Ingest packaged `analysis_tables/` directory cleanly into CoverageManifest and runtime summary."""
    junk_names = {".ds_store", "thumbs.db", "desktop.ini"}
    all_files = [
        p for p in sorted(tables_dir.iterdir())
        if p.is_file() and p.name.lower() not in junk_names and not p.name.startswith("._")
    ]
    downloaded_names = {p.name for p in all_files if p.name != "analysis_index.json"}

    indexed_rows: list[tuple[str, set[str]]] = []

    def _register_index_row(row: Mapping[str, Any]) -> None:
        fname = str(row.get("filename") or "").strip()
        rid = str(row.get("id") or "").strip()
        rkey = str(row.get("key") or "").strip()
        canonical_tid = fname or rid or rkey
        if not canonical_tid:
            return
        candidates: set[str] = set()
        for tok in (fname, rid, rkey):
            if tok:
                candidates.add(tok)
                candidates.add(f"{tok}-json")
                candidates.add(f"{tok}.json")
        indexed_rows.append((canonical_tid, candidates))

    index_path = tables_dir / "analysis_index.json"
    if index_path.is_file():
        try:
            raw_idx = json.loads(index_path.read_text(encoding="utf-8"))
        except ValueError:
            raw_idx = None
        if isinstance(raw_idx, list):
            for row in raw_idx:
                if isinstance(row, Mapping):
                    _register_index_row(row)
        elif isinstance(raw_idx, Mapping):
            analysis_block = raw_idx.get("analysis") if isinstance(raw_idx.get("analysis"), Mapping) else raw_idx
            diag = str((analysis_block or {}).get("diagnosis") or "").strip()
            if diag and not ctx.primary_condition:
                ctx.primary_condition = diag
            tables_list = (analysis_block or {}).get("tables")
            if isinstance(tables_list, list):
                for row in tables_list:
                    if isinstance(row, Mapping):
                        _register_index_row(row)

    capped_413 = sorted(
        {
            tid
            for tid, candidates in indexed_rows
            if tid and not (candidates & downloaded_names)
        }
    )
    tables_downloaded = len(downloaded_names)
    tables_total = max(len(indexed_rows), tables_downloaded + len(capped_413))

    summary_table_names = (
        "biomarkers-biomarkers-summary-json",
        "cnv-cnv-summary-json",
        "germline-germline-summary-json",
        "pgx-pgx-summary-json",
        "rna-tumor-subtype-json",
        "hla-loh-hla-loh-summary-json",
        "triangle-finalize-antigen-presentation-status-json",
        "triangle-finalize-mgmt-methylation-proxy-json",
    )
    loaded_summaries: dict[str, Any] = {}
    for fname in summary_table_names:
        fpath = tables_dir / fname
        if fpath.is_file() and fpath.stat().st_size <= 262_144:
            try:
                loaded_summaries[fname] = json.loads(fpath.read_text(encoding="utf-8"))
            except ValueError:
                continue

    ctx.analysis_tables_summary["tables_total"] = tables_total
    ctx.analysis_tables_summary["tables_downloaded"] = tables_downloaded
    ctx.analysis_tables_summary["tables_413_capped"] = capped_413
    ctx.analysis_tables_summary["table_keys"] = sorted(downloaded_names)
    if loaded_summaries:
        ctx.analysis_tables_summary["loaded_summaries"] = loaded_summaries

    extracted_tx: list[TranscriptomeTargetRecord] = []
    if extract_targets:
        rna_summary_path = tables_dir / "rna-rna-summary-json"
        if rna_summary_path.is_file() and rna_summary_path.stat().st_size <= 524_288:
            try:
                rna_obj = json.loads(rna_summary_path.read_text(encoding="utf-8"))
            except ValueError:
                rna_obj = None
            if isinstance(rna_obj, Mapping):
                for list_key in ("top_expressed", "targets", "genes", "expression_targets"):
                    items = rna_obj.get(list_key)
                    if not isinstance(items, list):
                        continue
                    for item in items[:25]:
                        if not isinstance(item, Mapping):
                            continue
                        gene = str(item.get("gene") or item.get("symbol") or "").strip().upper()
                        raw_val = item.get("tpm", item.get("value"))
                        if gene and isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                            extracted_tx.append(
                                TranscriptomeTargetRecord(
                                    gene=gene,
                                    source_pipeline="analysis_tables_rna_summary",
                                    metric_unit="TPM",
                                    value=float(raw_val),
                                )
                            )

    incoming_manifest = CoverageManifest(
        case_id=manifest.case_id,
        captured_at_utc=manifest.captured_at_utc,
        docs_total=manifest.docs_total,
        docs_extracted=manifest.docs_extracted,
        tables_total=tables_total,
        tables_downloaded=tables_downloaded,
        tables_413_capped=capped_413,
        modalities_present=["analysis_tables"],
    )
    return _merge_coverage_manifests(manifest, incoming_manifest), extracted_tx


def _ingest_raw_bam_or_drive(
    bundle: Mapping[str, Any],
    manifest: CoverageManifest,
    ctx: _PipelineRuntimeContext,
) -> CoverageManifest:
    """Ingest `raw_bam_metrics_neutral` or `raw_drive_manifest` cleanly into Stage 1 context & manifest."""
    extra_modalities: list[str] = []

    raw_bam = bundle.get("raw_bam_metrics_neutral")
    if isinstance(raw_bam, (str, Path)) and Path(raw_bam).is_file():
        try:
            raw_bam = json.loads(Path(raw_bam).read_text(encoding="utf-8"))
        except ValueError:
            raw_bam = None
    if isinstance(raw_bam, Mapping):
        ctx.raw_bam_metrics_neutral = dict(raw_bam)
        extra_modalities.append("raw_bam_metrics_neutral")
        loci = raw_bam.get("loci") if isinstance(raw_bam.get("loci"), Mapping) else {}
        loci_keys = sorted(str(k) for k in loci.keys())
        ctx.analysis_tables_summary["raw_bam_loci"] = loci_keys
        for lk in loci_keys:
            clean_gene = lk.replace("_", "-").upper()
            if clean_gene not in ctx.genetic_markers and len(clean_gene) <= 12:
                ctx.genetic_markers.append(clean_gene)
        align_qc = raw_bam.get("alignment_qc") if isinstance(raw_bam.get("alignment_qc"), Mapping) else {}
        ref_asm = str((align_qc or {}).get("reference_assembly") or "unspecified")
        summary_sentence = _ensure_sentence_period(
            f"Raw BAM neutral metrics cover reference assembly {ref_asm} across {len(loci_keys)} measured loci "
            f"({', '.join(loci_keys[:12]) if loci_keys else 'summary only'})"
        )
        if summary_sentence:
            ctx.clinical_docs.append(("raw_bam_metrics_neutral", summary_sentence, "CLINICAL_RECORD"))

    raw_drive = bundle.get("raw_drive_manifest")
    if isinstance(raw_drive, (str, Path)) and Path(raw_drive).is_file():
        try:
            raw_drive = json.loads(Path(raw_drive).read_text(encoding="utf-8"))
        except ValueError:
            raw_drive = None
    if isinstance(raw_drive, Mapping):
        ctx.raw_drive_manifest = dict(raw_drive)
        extra_modalities.append("raw_drive_manifest")
        ctx.analysis_tables_summary["raw_drive_manifest_keys"] = sorted(str(k) for k in raw_drive.keys())

    if not extra_modalities:
        return manifest

    incoming = CoverageManifest(
        case_id=manifest.case_id,
        captured_at_utc=manifest.captured_at_utc,
        docs_total=manifest.docs_total,
        docs_extracted=manifest.docs_extracted,
        modalities_present=extra_modalities,
    )
    return _merge_coverage_manifests(manifest, incoming)


def _canonicalize_triangle_lab_name(raw_name: str) -> str:
    """Canonicalize Triangle EHR lab alias names so fragmented series merge cleanly in LabNormalizer."""
    cleaned = re.sub(r"\s+", " ", (raw_name or "").strip())
    if not cleaned:
        return ""
    mapped = _TRIANGLE_LAB_ALIAS_MAP.get(cleaned.lower())
    return mapped if mapped is not None else cleaned


_PROTECTED_CLINICAL_LAB_SUBTYPE_RE = re.compile(
    r"\b(?:ionized|direct|indirect|conjugated|unconjugated|fasting|random|urine|urinary|"
    r"free|total|corrected|troponin|lipase|phosphorus|phosphate|magnesium|uric\s+acid)\b",
    re.IGNORECASE,
)


def _filter_colliding_noncore_lab_audits(audits: Sequence[Any]) -> list[Any]:
    """Drop non-core subset lab audits whose label collides as a whole-word superstring of another lab audit.

    Prevents derived/flow-cytometry subset headers (e.g. `% CD19+ Lymphocytes`, `Hemoglobin A1c`,
    `BUN/Creatinine Ratio`) from triggering false `DATE_WINDOW_ERROR` regex hits against core/parent labs
    in Stage 6A prose auditing while preserving 100% of core clinical panels, clinical subtypes
    (`Ionized Calcium`, `Direct Bilirubin`, `Fasting Glucose`, `Free T4`, `Urine Creatinine`), and offset-flagged series.
    """
    if len(audits) <= 1:
        return list(audits)

    all_names = [a.canonical_name for a in audits]
    kept: list[Any] = []
    for audit in audits:
        name = audit.canonical_name
        name_up = name.upper()
        name_norm = re.sub(r"[\s-]+", "_", name_up)
        if (
            name_up in _CORE_CANONICAL_LAB_NAMES
            or name_norm in _CORE_CANONICAL_LAB_NAMES
            or audit.suspected_analytical_lab_offset
            or (
                _PROTECTED_CLINICAL_LAB_SUBTYPE_RE.search(name)
                and "%" not in name
                and "ratio" not in name.lower()
                and "a1c" not in name.lower()
            )
        ):
            kept.append(audit)
            continue

        collides = False
        for other in all_names:
            other_up = other.upper()
            if other_up == name_up or len(other.strip()) < 3:
                continue
            # If another lab's canonical name appears as a whole word inside this non-core label
            # (e.g. "Lymphocytes" inside "% CD19+ Lymphocytes" or "Hemoglobin" inside "Hemoglobin A1c"),
            # exclude the derived subset from Channel A lab audit headings.
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(other)}(?![A-Za-z0-9_])", name, re.IGNORECASE):
                collides = True
                break
            other_spaced = other.replace("_", " ")
            if other_spaced != other and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(other_spaced)}(?![A-Za-z0-9_])", name, re.IGNORECASE
            ):
                collides = True
                break
        if not collides:
            kept.append(audit)
    return kept


def _run_default_stage1_ingest(
    case_cfg: Mapping[str, Any],
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    *,
    case_id: str,
    policy_mode: CasePolicyMode,
    compute_backend: ComputeBackend,
    oncology_cfg_path: Optional[Path],
    enable_ocr: bool = True,
    ocr_backend: Optional[Any] = None,
) -> CaseLedger:
    """Real Stage 1 ingestion invoking ingest/* modules when raw inputs exist alongside pre-built ledgers."""
    ledger = _ledger_from_bundle_or_defaults(
        case_cfg,
        bundle,
        case_id=case_id,
        policy_mode=policy_mode,
        compute_backend=compute_backend,
    )
    manifest = ledger.coverage_manifest
    patient_question = ledger.patient_question
    tx_targets = list(ledger.transcriptome_targets)
    has_prebuilt_ledger = bool(bundle.get("case_ledger")) or (
        "coverage_manifest" in bundle and "patient_safety_profile" in bundle
    )

    patient_ctx_cfg = case_cfg.get("patient_context") if isinstance(case_cfg.get("patient_context"), Mapping) else {}
    if isinstance(patient_ctx_cfg.get("diagnosis_summary"), str) and patient_ctx_cfg["diagnosis_summary"].strip():
        ctx.primary_condition = patient_ctx_cfg["diagnosis_summary"].strip()

    # 1a. Triangle Open Data public JSON parser
    tri_raw = bundle.get("triangle_public_json")
    if isinstance(tri_raw, Mapping):
        tri_bundle = parse_triangle_public_json(
            tri_raw,
            case_id=case_id,
            board_comments=bundle.get("board_comments") or (),
            donor_author_ids=bundle.get("donor_author_ids") or (),
        )
        manifest = _merge_coverage_manifests(manifest, tri_bundle.coverage_manifest)
        if (
            tri_bundle.patient_question
            and not bundle.get("case_ledger")
            and not str(bundle.get("patient_question") or "").strip()
        ):
            patient_question = tri_bundle.patient_question

        # Extract primary condition from Triangle conditions if available
        for cond in tri_bundle.conditions:
            if isinstance(cond, Mapping):
                c_text = str(cond.get("text") or cond.get("name") or "").strip()
                if c_text:
                    ctx.primary_condition = c_text
                    break

        # Flatten Triangle nested lab series ({name, unit, points: [{at, value, number, flag}]}) and flat rows.
        # Harmonize punctuation-only spelling variants (e.g. "1p/19q Co-deletion" vs "1p/19q Codeletion")
        # cleanly so Stage 1 LabNormalizer, Stage 2A LabForensics, and Stage 6B CleanRoom share one canonical key.
        punct_canon_by_alnum: dict[str, str] = {}

        def _harmonize_tri_series_name(raw_name: str) -> str:
            canon = _canonicalize_triangle_lab_name(raw_name)
            alnum_key = re.sub(r"[^a-z0-9]+", "", canon.lower())
            if alnum_key:
                return punct_canon_by_alnum.setdefault(alnum_key, canon)
            return canon

        for r in tri_bundle.results:
            if not isinstance(r, Mapping):
                continue
            pts = r.get("points")
            if isinstance(pts, list) and r.get("name"):
                raw_series_name = str(r.get("name") or "").strip()
                series_name = _harmonize_tri_series_name(raw_series_name)
                series_unit = str(r.get("unit") or "").strip()
                series_id = str(r.get("id") or raw_series_name).strip()
                for pt in pts:
                    if not isinstance(pt, Mapping) or not pt.get("at"):
                        continue
                    ctx.raw_labs.append(
                        {
                            "test_name": series_name,
                            "raw_series_id": series_id,
                            "draw_date": pt.get("at"),
                            "value": pt.get("value") if pt.get("value") is not None else pt.get("number"),
                            "value_num": pt.get("number"),
                            "unit": series_unit,
                            "flag": pt.get("flag"),
                            "low": pt.get("low"),
                            "high": pt.get("high"),
                        }
                    )
            else:
                flat_row = dict(r)
                for name_key in ("test_name", "name", "test", "label"):
                    if isinstance(flat_row.get(name_key), str) and flat_row[name_key].strip():
                        flat_row[name_key] = _harmonize_tri_series_name(flat_row[name_key])
                        break
                ctx.raw_labs.append(flat_row)

        # Normalize Triangle medications (`text` fallback to `name`) and treatments
        for m in tri_bundle.medications:
            if not isinstance(m, Mapping):
                continue
            med_row = dict(m)
            if not (med_row.get("name") or med_row.get("canonical_name") or med_row.get("medication")):
                if med_row.get("text"):
                    med_row["name"] = str(med_row["text"])
            ctx.raw_medications.append(med_row)
        raw_treatments = tri_raw.get("treatments")
        if isinstance(raw_treatments, list):
            _tx_status_map = {
                "ACTIVE": "ACTIVE",
                "ONGOING": "ACTIVE",
                "CURRENT": "ACTIVE",
                "HELD": "HELD",
                "HOLD": "HELD",
                "ON_HOLD": "HELD",
                "PAUSED": "HELD",
                "COMPLETED": "COMPLETED",
                "STOPPED": "COMPLETED",
                "DISCONTINUED": "COMPLETED",
                "PRIOR": "COMPLETED",
                "ENDED": "COMPLETED",
                "FINISHED": "COMPLETED",
                "INACTIVE": "COMPLETED",
                "REDACTED_PRIOR": "REDACTED_PRIOR",
                "OFF_EHR_ACTIVE": "OFF_EHR_ACTIVE",
            }
            for tx_item in raw_treatments:
                if isinstance(tx_item, Mapping) and (tx_item.get("name") or tx_item.get("text")):
                    raw_st = str(tx_item.get("status") or "").strip().upper().replace(" ", "_")
                    norm_st = _tx_status_map.get(raw_st, "ACTIVE")
                    tx_row: dict[str, Any] = {
                        "name": str(tx_item.get("name") or tx_item.get("text")),
                        "status": norm_st,
                        "source_note": "Clinical treatment record",
                    }
                    for opt_key in ("dose", "dose_and_schedule", "start_date", "end_date"):
                        if tx_item.get(opt_key):
                            tx_row[opt_key] = tx_item[opt_key]
                    ctx.raw_medications.append(tx_row)

        # Extract genetic markers and log2 TPM targets from geneticResults
        seen_tx_keys = {(t.gene.upper(), t.source_pipeline, t.metric_unit) for t in tx_targets}
        for gr in tri_bundle.genetic_results:
            if not isinstance(gr, Mapping):
                continue
            g_text = str(gr.get("text") or gr.get("gene") or "").strip()
            if not g_text:
                continue
            m_log2 = _GENE_LOG2_TPM_RE.match(g_text)
            if m_log2:
                gene = m_log2.group(1).upper()
                val = float(m_log2.group(2))
                if not has_prebuilt_ledger:
                    tk = (gene, "triangle_genetic_results", "log2_TPM")
                    if tk not in seen_tx_keys:
                        tx_targets.append(
                            TranscriptomeTargetRecord(
                                gene=gene,
                                source_pipeline="triangle_genetic_results",
                                metric_unit="log2_TPM",
                                value=val,
                            )
                        )
                        seen_tx_keys.add(tk)
            else:
                ctx.structured_genetic_results.append(dict(gr))
                m_gene = _GENE_SYMBOL_PREFIX_RE.match(g_text)
                if m_gene:
                    gene = m_gene.group(1).upper()
                    if (
                        not re.match(r"^\d+[pq]$", gene, re.IGNORECASE)
                        and gene not in ctx.genetic_markers
                    ):
                        ctx.genetic_markers.append(gene)

        for idx, doc in enumerate(tri_bundle.documents, start=1):
            doc_id = str(doc.get("id") or doc.get("title") or f"triangle_doc_{idx}")
            text = str(doc.get("text") or doc.get("content") or doc.get("summary") or "").strip()
            if text:
                ctx.clinical_docs.append((doc_id, text, "CLINICAL_RECORD"))
        for idx, qa in enumerate(tri_raw.get("donor_qa") or (), start=1):
            if isinstance(qa, Mapping):
                ans = str(qa.get("donor_answer") or "").strip()
                q_txt = str(qa.get("question") or "").strip()
                if ans:
                    qa_seq = qa.get("question_seq") or idx
                    doc_id_qa = f"donor_qa_{qa_seq}"
                    # Store raw verbatim substrings directly from source JSON (NO synthetic "Donor Q# (...):" wrapper!)
                    # Blank-line separation keeps question and donor_answer as distinct exact-verbatim [S#] records.
                    raw_qa_doc = f"{q_txt}\n\n{ans}" if q_txt else ans
                    ctx.clinical_docs.append(
                        (
                            doc_id_qa,
                            raw_qa_doc,
                            "DONOR_VERIFIED_UPDATE",
                        )
                    )
                    ctx.donor_qa_metadata.append(
                        {
                            "doc_id": doc_id_qa,
                            "question_seq": qa_seq,
                            "question": q_txt,
                            "donor_answer": ans,
                        }
                    )
        # Extract pre-existing board proposals generically so Stage 4 avoids duplicating them
        for b_idx, board_item in enumerate(tri_raw.get("board") or (), start=1):
            if not isinstance(board_item, Mapping):
                continue
            pid = str(board_item.get("proposalId") or board_item.get("id") or f"board_{b_idx}").strip()
            prop_obj = board_item.get("proposal") if isinstance(board_item.get("proposal"), Mapping) else {}
            rec_raw = prop_obj.get("recommendation")
            if isinstance(rec_raw, Mapping):
                rec_text = str(rec_raw.get("name") or rec_raw.get("title") or rec_raw.get("text") or "").strip()
            else:
                rec_text = str(
                    rec_raw
                    or prop_obj.get("name")
                    or prop_obj.get("title")
                    or prop_obj.get("benefit")
                    or ""
                ).strip()
            author = str(board_item.get("author") or "board_author").strip()
            if pid and rec_text:
                ctx.existing_board_proposals.append(
                    {
                        "proposal_id": pid,
                        "short_id": pid[:8],
                        "author": author,
                        "recommendation": rec_text[:300],
                    }
                )
        # Index deduplicated clinical timeline milestones into SentenceIndex using raw verbatim substrings
        # (keep dates strictly in ctx.timeline_entry_dates metadata, NEVER prefixed onto SentenceIndex .text!)
        timeline_lines: list[str] = []
        seen_tl: set[tuple[str, str]] = set()
        for tl in tri_bundle.timeline:
            if not isinstance(tl, Mapping):
                continue
            at_str = str(tl.get("at") or tl.get("date") or "").strip()
            raw_words = str(tl.get("words") or tl.get("text") or tl.get("summary") or "").strip()
            if not raw_words:
                continue
            sig = (at_str, " ".join(raw_words.split()).lower())
            if sig in seen_tl:
                continue
            seen_tl.add(sig)
            timeline_lines.append(raw_words)
            ctx.timeline_entry_dates.append((at_str, raw_words))
        if timeline_lines:
            ctx.clinical_docs.append(("clinical_timeline", "\n\n".join(timeline_lines), "CLINICAL_RECORD"))
        for upd in tri_bundle.donor_updates:
            if upd.raw_text.strip():
                ctx.clinical_docs.append((upd.comment_id, upd.raw_text.strip(), "DONOR_VERIFIED_UPDATE"))
        for cmt in tri_bundle.third_party_comments:
            if cmt.safe_text.strip():
                ctx.untrusted_comments.append(cmt.safe_text.strip())
                ctx.clinical_docs.append((cmt.comment_id, cmt.raw_text.strip(), "THIRD_PARTY_AGENT_COMMENT"))

    # 1a-bis. Honor explicit primary_condition / diagnosis_summary / FHIR conditions from universal bundle
    raw_primary_cond = bundle.get("primary_condition")
    if isinstance(raw_primary_cond, str) and raw_primary_cond.strip():
        ctx.primary_condition = raw_primary_cond.strip()
    elif not ctx.primary_condition:
        raw_diag_sum = bundle.get("diagnosis_summary")
        if isinstance(raw_diag_sum, str) and raw_diag_sum.strip():
            ctx.primary_condition = raw_diag_sum.strip()
        elif isinstance(bundle.get("conditions"), list):
            for cond_item in bundle["conditions"]:
                if isinstance(cond_item, Mapping):
                    c_txt = str(cond_item.get("text") or cond_item.get("name") or "").strip()
                    if c_txt:
                        ctx.primary_condition = c_txt
                        break

    # 1b. Local clinical folder, pre-extracted clinical_docs, untrusted_web_sources & join_txt_notes
    seen_doc_ids: set[str] = {doc_id for doc_id, _, _ in ctx.clinical_docs}

    def _append_clinical_doc(doc_id: str, text: str, provenance: str = "CLINICAL_RECORD") -> None:
        clean_id = (doc_id or "").strip() or f"clinical_doc_{len(ctx.clinical_docs) + 1}"
        clean_txt = (text or "").strip()
        if not clean_txt or clean_id in seen_doc_ids:
            return
        seen_doc_ids.add(clean_id)
        prov_val = (
            provenance
            if provenance
            in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE", "BIO_API_GROUNDED", "THIRD_PARTY_AGENT_COMMENT"}
            else "CLINICAL_RECORD"
        )
        ctx.clinical_docs.append((clean_id, clean_txt, prov_val))

    has_universal_summary = isinstance(bundle.get("ingestion_summary"), Mapping)
    if not has_universal_summary:
        clinical_folder = bundle.get("clinical_folder")
        if isinstance(clinical_folder, (str, Path)) and Path(clinical_folder).is_dir():
            folder_res = ingest_clinical_folder(
                clinical_folder,
                case_id=case_id,
                enable_ocr=enable_ocr,
                ocr_backend=ocr_backend,
            )
            manifest = _merge_coverage_manifests(manifest, folder_res.coverage_manifest)
            for ocr_rel in folder_res.ocr_applied_files:
                if ocr_rel not in ctx.ocr_applied_files:
                    ctx.ocr_applied_files.append(ocr_rel)
            for doc in folder_res.documents:
                _append_clinical_doc(doc.doc_id, doc.text, "CLINICAL_RECORD")
            ctx.ccda_files_parsed += int(folder_res.ccda_files_parsed or 0)
            ctx.docx_files_parsed += int(folder_res.docx_files_parsed or 0)
            ctx.xlsx_files_parsed += int(folder_res.xlsx_files_parsed or 0)
            ctx.dicom_headers_parsed += int(folder_res.dicom_headers_parsed or 0)
            ctx.ngs_pdf_metadata_extracted += int(folder_res.ngs_pdf_metadata_extracted or 0)
            ctx.ccda_problems_loaded += len(folder_res.ccda_problems)
            ctx.ccda_allergies_loaded += len(folder_res.ccda_allergies)
            ctx.ccda_procedures_loaded += len(folder_res.ccda_procedures)
            ctx.ccda_vitals_loaded += len(folder_res.ccda_vitals)
            for lab_row in folder_res.ccda_lab_rows:
                if isinstance(lab_row, Mapping):
                    ctx.raw_labs.append(dict(lab_row))
            for med_row in folder_res.ccda_medications:
                if isinstance(med_row, Mapping):
                    ctx.raw_medications.append(dict(med_row))
            if not ctx.primary_condition:
                for prob in folder_res.ccda_problems:
                    if isinstance(prob, Mapping):
                        p_txt = str(prob.get("text") or "").strip()
                        if p_txt:
                            ctx.primary_condition = p_txt
                            break
            for alg in folder_res.ccda_allergies:
                if isinstance(alg, Mapping):
                    ctx.ingested_allergies.append(dict(alg))
            for proc in folder_res.ccda_procedures:
                if isinstance(proc, Mapping):
                    ctx.ingested_procedures.append(dict(proc))
            for vk, vv in (folder_res.latest_vitals or {}).items():
                if vv is not None:
                    ctx.vitals_summary[str(vk)] = vv
            for tl_item in folder_res.dicom_imaging_timeline:
                if isinstance(tl_item, Mapping):
                    ctx.imaging_timeline.append(dict(tl_item))
            for hint_item in folder_res.dicom_comparability_hints:
                if isinstance(hint_item, Mapping):
                    ctx.imaging_comparability_hints.append(dict(hint_item))
            for ngs_item in folder_res.ngs_pdf_metadata:
                if isinstance(ngs_item, Mapping):
                    ctx.ngs_pdf_metadata.append(dict(ngs_item))
            if isinstance(getattr(folder_res, "ccda_patient_demographics", None), Mapping):
                for dk, dv in folder_res.ccda_patient_demographics.items():
                    if dv is not None and str(dk) not in ctx.ingested_patient_demographics:
                        ctx.ingested_patient_demographics[str(dk)] = dv
    else:
        uni_sum = bundle["ingestion_summary"]
        for ocr_rel in uni_sum.get("ocr_applied_files") or ():
            ocr_str = str(ocr_rel).strip()
            if ocr_str and ocr_str not in ctx.ocr_applied_files:
                ctx.ocr_applied_files.append(ocr_str)
        ctx.ccda_files_parsed = max(ctx.ccda_files_parsed, int(uni_sum.get("ccda_files_parsed", 0) or 0))
        ctx.docx_files_parsed = max(ctx.docx_files_parsed, int(uni_sum.get("docx_files_parsed", 0) or 0))
        ctx.xlsx_files_parsed = max(ctx.xlsx_files_parsed, int(uni_sum.get("xlsx_files_parsed", 0) or 0))
        ctx.dicom_headers_parsed = max(ctx.dicom_headers_parsed, int(uni_sum.get("dicom_headers_parsed", 0) or 0))
        ctx.ngs_pdf_metadata_extracted = max(
            ctx.ngs_pdf_metadata_extracted,
            int(uni_sum.get("ngs_pdf_metadata_extracted", 0) or 0),
        )
        ctx.ccda_problems_loaded = max(ctx.ccda_problems_loaded, int(uni_sum.get("ccda_problems_loaded", 0) or 0))
        ctx.ccda_allergies_loaded = max(ctx.ccda_allergies_loaded, int(uni_sum.get("ccda_allergies_loaded", 0) or 0))
        ctx.ccda_procedures_loaded = max(ctx.ccda_procedures_loaded, int(uni_sum.get("ccda_procedures_loaded", 0) or 0))
        ctx.ccda_vitals_loaded = max(ctx.ccda_vitals_loaded, int(uni_sum.get("ccda_vitals_loaded", 0) or 0))
        if isinstance(uni_sum.get("vitals_summary"), Mapping):
            for vk, vv in uni_sum["vitals_summary"].items():
                if vv is not None and str(vk) not in ctx.vitals_summary:
                    ctx.vitals_summary[str(vk)] = vv
        docs_list = bundle.get("clinical_docs") if isinstance(bundle.get("clinical_docs"), list) else []
        ocr_needed = max(0, int(uni_sum.get("pdfs_needing_ocr", 0) or 0))
        docs_extracted_n = max(len(docs_list), int(uni_sum.get("pdfs_extracted", 0) or 0))
        docs_total_n = max(docs_extracted_n, ocr_needed)
        uni_modalities: list[str] = []
        if docs_list:
            uni_modalities.append("clinical_documents")
        if int(uni_sum.get("pdfs_extracted", 0) or 0) > 0:
            uni_modalities.append("pdf")
        if int(uni_sum.get("ccda_files_parsed", 0) or 0) > 0:
            uni_modalities.append("ccda_xml")
        if int(uni_sum.get("docx_files_parsed", 0) or 0) > 0:
            uni_modalities.append("clinical_docx")
        if int(uni_sum.get("xlsx_files_parsed", 0) or 0) > 0:
            uni_modalities.append("tabular_xlsx")
        if int(uni_sum.get("dicom_headers_parsed", 0) or 0) > 0:
            uni_modalities.append("dicom_imaging_metadata")
        if int(uni_sum.get("ngs_pdf_metadata_extracted", 0) or 0) > 0:
            uni_modalities.append("ngs_pdf_metadata")
        if int(uni_sum.get("lab_rows_loaded", 0) or 0) > 0:
            uni_modalities.append("labs")
        if int(uni_sum.get("medications_loaded", 0) or 0) > 0:
            uni_modalities.append("medications")
        if int(uni_sum.get("web_pages_fetched", 0) or 0) > 0:
            uni_modalities.append("web_source")
        incoming_uni_manifest = CoverageManifest(
            case_id=manifest.case_id,
            captured_at_utc=manifest.captured_at_utc,
            docs_total=docs_total_n,
            docs_extracted=docs_extracted_n,
            docs_ocr_fallback=ocr_needed,
            modalities_present=uni_modalities,
        )
        manifest = _merge_coverage_manifests(manifest, incoming_uni_manifest)

    # 1b-bis. Propagate Wave 3A real-world structured metadata from bundle/ingestion_summary cleanly
    uni_sum_map = bundle.get("ingestion_summary") if isinstance(bundle.get("ingestion_summary"), Mapping) else {}
    for raw_tl in (bundle.get("imaging_timeline") or uni_sum_map.get("imaging_timeline") or ()):
        if isinstance(raw_tl, Mapping):
            tl_dict = dict(raw_tl)
            if tl_dict not in ctx.imaging_timeline:
                ctx.imaging_timeline.append(tl_dict)
    for raw_hint in (bundle.get("imaging_comparability_hints") or uni_sum_map.get("imaging_comparability_hints") or ()):
        if isinstance(raw_hint, Mapping):
            hint_dict = dict(raw_hint)
            if hint_dict not in ctx.imaging_comparability_hints:
                ctx.imaging_comparability_hints.append(hint_dict)
    for raw_ngs in (bundle.get("ngs_pdf_metadata") or uni_sum_map.get("ngs_pdf_metadata") or ()):
        if isinstance(raw_ngs, Mapping):
            ngs_dict = dict(raw_ngs)
            if ngs_dict not in ctx.ngs_pdf_metadata:
                ctx.ngs_pdf_metadata.append(ngs_dict)
    if ctx.ngs_pdf_metadata and ctx.ngs_pdf_metadata_extracted < len(ctx.ngs_pdf_metadata):
        ctx.ngs_pdf_metadata_extracted = len(ctx.ngs_pdf_metadata)
    raw_vitals_sum = bundle.get("vitals_summary")
    if isinstance(raw_vitals_sum, Mapping):
        for vk, vv in raw_vitals_sum.items():
            if vv is not None and str(vk) not in ctx.vitals_summary:
                ctx.vitals_summary[str(vk)] = vv
    for raw_alg in bundle.get("allergies") or ():
        if isinstance(raw_alg, Mapping):
            alg_dict = dict(raw_alg)
            if alg_dict not in ctx.ingested_allergies:
                ctx.ingested_allergies.append(alg_dict)
    for raw_proc in bundle.get("procedures") or ():
        if isinstance(raw_proc, Mapping):
            proc_dict = dict(raw_proc)
            if proc_dict not in ctx.ingested_procedures:
                ctx.ingested_procedures.append(proc_dict)
    if isinstance(bundle.get("patient_demographics"), Mapping):
        for dk, dv in bundle["patient_demographics"].items():
            if dv is not None:
                ctx.ingested_patient_demographics.setdefault(str(dk), dv)
    for phi_name_key in ("patient_name", "full_name", "name"):
        for src_map in (bundle, bundle.get("patient_demographics") if isinstance(bundle.get("patient_demographics"), Mapping) else {}, patient_ctx_cfg):
            raw_nm = src_map.get(phi_name_key) if isinstance(src_map, Mapping) else None
            if isinstance(raw_nm, str) and len(raw_nm.strip()) >= 3 and "[" not in raw_nm:
                nm_clean = raw_nm.strip()
                if nm_clean not in ctx.known_phi_names:
                    ctx.known_phi_names.append(nm_clean)
    for raw_gr in bundle.get("genetic_results") or bundle.get("geneticResults") or ():
        if isinstance(raw_gr, Mapping):
            ctx.structured_genetic_results.append(dict(raw_gr))

    # Ingest pre-extracted clinical_docs (supports both dicts and (doc_id, text[, provenance]) tuples)
    raw_clin_docs = bundle.get("clinical_docs")
    if isinstance(raw_clin_docs, list):
        for idx, item in enumerate(raw_clin_docs, start=1):
            if isinstance(item, Mapping):
                doc_id = str(item.get("doc_id") or item.get("id") or item.get("title") or f"clinical_doc_{idx}")
                text = str(item.get("text") or item.get("content") or "").strip()
                prov = str(item.get("provenance") or "CLINICAL_RECORD")
                _append_clinical_doc(doc_id, text, prov)
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                doc_id = str(item[0] or f"clinical_doc_{idx}")
                text = str(item[1] or "").strip()
                prov = str(item[2]) if len(item) >= 3 and item[2] else "CLINICAL_RECORD"
                _append_clinical_doc(doc_id, text, prov)

    # Safely quarantine untrusted web sources into ctx.untrusted_comments AND index with untrusted provenance
    raw_web_sources = bundle.get("untrusted_web_sources")
    if isinstance(raw_web_sources, list):
        for idx, ws in enumerate(raw_web_sources, start=1):
            if isinstance(ws, Mapping):
                src_id = str(ws.get("source_id") or ws.get("id") or f"web_source_{idx}")
                raw_txt = str(ws.get("raw_text") or ws.get("text") or "").strip()
                safe_txt = str(ws.get("safe_text") or "").strip()
                if not safe_txt and raw_txt:
                    label = str(ws.get("url") or ws.get("title") or src_id)
                    safe_txt = wrap_untrusted_source(raw_txt, source_label=f"WEB_PAGE:{label}")
                if safe_txt and safe_txt not in ctx.untrusted_comments:
                    ctx.untrusted_comments.append(safe_txt)
                if raw_txt:
                    _append_clinical_doc(src_id, raw_txt, "THIRD_PARTY_AGENT_COMMENT")
            elif isinstance(ws, str) and ws.strip():
                ws_clean = ws.strip()
                safe_txt = (
                    ws_clean
                    if "<<<UNTRUSTED_SOURCE" in ws_clean
                    else wrap_untrusted_source(ws_clean, source_label=f"WEB_SOURCE:{idx}")
                )
                if safe_txt not in ctx.untrusted_comments:
                    ctx.untrusted_comments.append(safe_txt)
                _append_clinical_doc(f"web_source_{idx}", ws_clean, "THIRD_PARTY_AGENT_COMMENT")

    # Index join.txt onboarding/manifest notes with provenance matching trust boundary
    raw_join_notes = bundle.get("join_txt_notes")
    if isinstance(raw_join_notes, str) and raw_join_notes.strip():
        jn_text = raw_join_notes.strip()
        if "<<<UNTRUSTED_SOURCE" in jn_text:
            if jn_text not in ctx.untrusted_comments:
                ctx.untrusted_comments.append(jn_text)
            inner_lines = [
                ln
                for ln in jn_text.splitlines()
                if not ln.startswith("<<<UNTRUSTED_SOURCE") and ln.strip() != "<<<END_UNTRUSTED_SOURCE>>>"
            ]
            inner_txt = "\n".join(inner_lines).strip()
            if inner_txt:
                _append_clinical_doc("join_txt_notes", inner_txt, "THIRD_PARTY_AGENT_COMMENT")
        else:
            _append_clinical_doc("join_txt_notes", jn_text, "CLINICAL_RECORD")

    # 1c. Genomics archive scanner (VCF + CNV + MD5/SHA-256 + .DS_Store exclusion)
    genomics_dir = bundle.get("genomics_dir")
    if isinstance(genomics_dir, (str, Path)) and Path(genomics_dir).is_dir():
        gen_dir_path = Path(genomics_dir)
        gen_res = scan_genomics_archive(gen_dir_path, case_id=case_id)
        manifest = _merge_coverage_manifests(manifest, gen_res.coverage_manifest)
        for vcf_rel in gen_res.vcf_files:
            parsed_vcf = parse_vcf_file(gen_dir_path / vcf_rel)
            ctx.scanned_vcf_records.extend(parsed_vcf.variants)
        for cnv_rec in getattr(gen_res, "parsed_cnv_records", ()) or ():
            ctx.scanned_cnv_records.append(cnv_rec)

    # 1c-bis. Packaged analysis_tables_dir, raw_bam_metrics_neutral / raw_drive_manifest, and bio_cache_dir
    analysis_tables_dir = bundle.get("analysis_tables_dir")
    if isinstance(analysis_tables_dir, (str, Path)) and Path(analysis_tables_dir).is_dir():
        manifest, extra_tx = _ingest_analysis_tables_dir(
            Path(analysis_tables_dir),
            manifest,
            ctx,
            extract_targets=not has_prebuilt_ledger,
        )
        seen_tx_keys = {(t.gene.upper(), t.source_pipeline, t.metric_unit) for t in tx_targets}
        for rec in extra_tx:
            tk = (rec.gene.upper(), rec.source_pipeline, rec.metric_unit)
            if tk not in seen_tx_keys:
                tx_targets.append(rec)
                seen_tx_keys.add(tk)

    manifest = _ingest_raw_bam_or_drive(bundle, manifest, ctx)

    bio_cache_raw = bundle.get("bio_cache_dir")
    if isinstance(bio_cache_raw, (str, Path)) and Path(bio_cache_raw).is_dir():
        ctx.bio_cache_dir = Path(bio_cache_raw)

    # 1d. Raw labs -> LabNormalizer
    if isinstance(bundle.get("raw_labs"), list):
        ctx.raw_labs.extend(r for r in bundle["raw_labs"] if isinstance(r, Mapping))
    if ctx.raw_labs:
        normalizer = LabNormalizer(config_path=oncology_cfg_path)
        ctx.normalized_labs = normalizer.normalize_records(ctx.raw_labs)

    # 1e. Raw medications -> normalize_medications
    if isinstance(bundle.get("raw_medications"), list):
        ctx.raw_medications.extend(m for m in bundle["raw_medications"] if isinstance(m, Mapping))
    meds = list(ledger.medications)
    if ctx.raw_medications:
        normalized_meds = normalize_medications(ctx.raw_medications, config_path=oncology_cfg_path)
        seen_meds = {m.canonical_name.lower() for m in meds}
        for nm in normalized_meds:
            if nm.canonical_name.lower() not in seen_meds:
                meds.append(nm)
                seen_meds.add(nm.canonical_name.lower())

    # 1f. Hydrate Wave 3A structured MDTB records & C-CDA allergies/vitals cleanly onto CaseLedger
    mdtb_updates = _hydrate_mdtb_records_from_sources(
        ledger,
        bundle,
        case_cfg=case_cfg,
        ngs_pdf_metadata=ctx.ngs_pdf_metadata,
    )
    updated_profile_s1 = _enrich_wave3_safety_profile(
        ledger.patient_safety_profile,
        demographics=_extract_patient_demographics(
            ledger,
            bundle,
            case_cfg,
            vitals_summary=ctx.vitals_summary,
            ingested_demographics=ctx.ingested_patient_demographics,
        ),
        vitals_summary=ctx.vitals_summary,
        pharm_dict=None,
        trusted_notes="",
        ingested_allergies=ctx.ingested_allergies,
    )

    stage1_updates: dict[str, Any] = {
        "patient_question": patient_question,
        "coverage_manifest": manifest,
        "patient_safety_profile": updated_profile_s1,
        "medications": meds,
        "transcriptome_targets": tx_targets,
    }
    stage1_updates.update(mdtb_updates)
    return ledger.model_copy(update=stage1_updates)


def _parse_optional_date(val: Any) -> Optional[date]:
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, str) and val.strip():
        return date.fromisoformat(val.strip()[:10])
    return None


def _coerce_optional_ref_bound(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    try:
        s = str(val).strip()
        if not s:
            return None
        fv = float(s)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _build_unit_normalized_draw_ref_bounds(
    raw_labs: Sequence[Mapping[str, Any]],
    normalizer: LabNormalizer,
) -> dict[Any, tuple[Optional[float], Optional[float]]]:
    """Build per-draw `(low, high)` reference bounds scaled to each analyte's canonical unit.

    Keys include `(draw_date, raw_series_id, performing_lab)` as well as `(draw_date, raw_series_id)`
    when unanimous, avoiding silent overwrite when cross-facility draws share `(draw_date, raw_series_id)`
    with discordant reference ranges (where per-draw `LabDraw.ref_low`/`ref_high` governs).
    """
    bounds_map: dict[Any, tuple[Optional[float], Optional[float]]] = {}
    series_day_candidates: dict[tuple[date, str], set[tuple[Optional[float], Optional[float]]]] = {}
    canonical_day_candidates: dict[tuple[str, date], set[tuple[Optional[float], Optional[float]]]] = {}
    canonical_day_series: dict[tuple[str, date], set[str]] = {}

    for rec in raw_labs:
        if not isinstance(rec, Mapping):
            continue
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
        raw_date_val = (
            rec.get("draw_date")
            or rec.get("date")
            or rec.get("collected_date")
            or rec.get("collectionDate")
        )
        if raw_date_val is None:
            continue
        try:
            draw_date = parse_lab_date(raw_date_val)
        except ValueError:
            continue

        raw_series_id = str(
            rec.get("raw_series_id")
            or rec.get("series_id")
            or rec.get("series")
            or raw_test
        ).strip()
        performing_lab = str(
            rec.get("performing_lab")
            or rec.get("facility")
            or rec.get("lab_facility")
            or ""
        ).strip()
        canonical_name, target_unit = normalizer.resolve_canonical_name(raw_test)
        raw_unit = str(rec.get("unit") or rec.get("unit_canonical") or rec.get("units") or "").strip()
        if not target_unit:
            target_unit = raw_unit

        canonical_day_series.setdefault((canonical_name, draw_date), set()).add(raw_series_id)

        raw_lo = _coerce_optional_ref_bound(
            rec.get("ref_low") if rec.get("ref_low") is not None else rec.get("low")
        )
        raw_hi = _coerce_optional_ref_bound(
            rec.get("ref_high") if rec.get("ref_high") is not None else rec.get("high")
        )
        if raw_lo is None and raw_hi is None:
            continue

        norm_lo = (
            normalize_unit_and_value(canonical_name, raw_lo, raw_unit, target_unit)[0]
            if raw_lo is not None
            else None
        )
        norm_hi = (
            normalize_unit_and_value(canonical_name, raw_hi, raw_unit, target_unit)[0]
            if raw_hi is not None
            else None
        )
        pair = (norm_lo, norm_hi)
        if performing_lab:
            bounds_map[(draw_date, raw_series_id, performing_lab)] = pair
            bounds_map[(draw_date.isoformat(), raw_series_id, performing_lab)] = pair
        series_day_candidates.setdefault((draw_date, raw_series_id), set()).add(pair)
        canonical_day_candidates.setdefault((canonical_name, draw_date), set()).add(pair)

    for (d_date, sid), pairs in series_day_candidates.items():
        if len(pairs) == 1:
            only_pair = next(iter(pairs))
            bounds_map[(d_date, sid)] = only_pair
            bounds_map[(d_date.isoformat(), sid)] = only_pair

    # Propagate same-day bounds to synonymous series aliases lacking bounds ONLY when unambiguous
    for (canon, d_date), pairs in canonical_day_candidates.items():
        if len(pairs) != 1:
            continue
        only_pair = next(iter(pairs))
        for sid in canonical_day_series.get((canon, d_date), ()):
            if (d_date, sid) not in series_day_candidates and (d_date, sid) not in bounds_map:
                bounds_map[(d_date, sid)] = only_pair
                bounds_map[(d_date.isoformat(), sid)] = only_pair

    return bounds_map


def _append_unique_forensic_flag(
    dst: list[dict[str, Any]],
    flag_dict: Mapping[str, Any],
) -> None:
    entry = dict(flag_dict)
    fcode = str(entry.get("flag_code") or entry.get("trap_category") or "").strip().upper()
    gene = str(entry.get("gene") or entry.get("target_entity") or "").strip().upper()
    loc = str(entry.get("locus_or_variant") or "").strip()
    if not fcode or not gene:
        return
    entry.setdefault("target_entity", str(entry.get("gene") or gene))
    if not entry.get("reason") and entry.get("summary"):
        entry["reason"] = str(entry["summary"])
    sig = (fcode, gene, loc)
    for existing in dst:
        ex_sig = (
            str(existing.get("flag_code") or existing.get("trap_category") or "").strip().upper(),
            str(existing.get("gene") or existing.get("target_entity") or "").strip().upper(),
            str(existing.get("locus_or_variant") or "").strip(),
        )
        if ex_sig == sig:
            return
    dst.append(entry)


_QTC_RECORD_RE = re.compile(
    r"\bQTc[BF]?\b\s*(?:interval)?\s*(?:is|was|=|:|of)?\s*(\d{3}(?:\.\d+)?)\s*ms\b",
    re.IGNORECASE,
)
_GERMLINE_PATHOGENIC_RE = re.compile(
    r"\bgermline\s+([A-Z][A-Z0-9-]{1,9})\s+"
    r"((?:NM_\d+\.\d+:)?c\.[^\s,;()]+(?:\s*\(p\.[^)]{2,30}\))?|p\.[A-Za-z0-9*_]{3,20})",
    re.IGNORECASE,
)


_QT_RAW_RECORD_RE = re.compile(
    r"\bQT\b(?:\s+interval)?\s*(?:is|was|=|:|of)?\s*(\d{3}(?:\.\d+)?)\s*ms\b",
    re.IGNORECASE,
)
_HR_RAW_RECORD_RE = re.compile(
    r"\b(?:ventricular\s+rate|heart\s+rate|\bHR\b)\s*(?:is|was|=|:|of)?\s*(\d{2,3}(?:\.\d+)?)\s*(?:bpm|beats/min|/min)\b",
    re.IGNORECASE,
)
_HYPERSENSITIVITY_NOTE_RE = re.compile(
    r"\b(?:urticaria|hives?|hive[- ]type\s+reaction|anaphylax\w*|angioedema|hypersensitivit\w*\s+reaction|"
    r"allergic\s+reaction|redness[,/\s]+itching(?:\s+and\s+hives)?)\b",
    re.IGNORECASE,
)


def _enrich_safety_profile_from_ingested_evidence(
    profile: Optional[PatientSafetyProfile],
    lab_audits: Sequence[LabSeriesAudit],
    verified_variants: Sequence[VerifiedVariant],
    clinical_docs: Sequence[tuple[str, str, str]],
    raw_labs: Sequence[Mapping[str, Any]] = (),
) -> Optional[PatientSafetyProfile]:
    """Deterministically populate empty PatientSafetyProfile fields from verified labs/variants/records."""
    if profile is None:
        return None
    updates: dict[str, Any] = {}
    audits_by_upper = {a.canonical_name.upper(): a for a in lab_audits}

    # 1. Latest numeric eGFR
    if profile.egfr_ml_min is None:
        egfr_audit = audits_by_upper.get("EGFR")
        if egfr_audit is not None:
            num_draws = sorted(
                (d for d in egfr_audit.all_draws if d.value_num is not None and math.isfinite(float(d.value_num))),
                key=lambda d: d.draw_date,
            )
            if num_draws:
                updates["egfr_ml_min"] = float(num_draws[-1].value_num)

    # 2. Concise factual hepatic status summary when >= 2 hepatic lab series exist
    if not profile.hepatic_status_summary:
        hepatic_parts: list[str] = []
        for canon_key, label in (
            ("ALP", "ALP"),
            ("GGT", "GGT"),
            ("ALT", "ALT"),
            ("AST", "AST"),
            ("TOTAL_BILIRUBIN", "Total Bilirubin"),
            ("TOTAL BILIRUBIN", "Total Bilirubin"),
            ("TOTAL BILI", "Total Bilirubin"),
        ):
            ha = audits_by_upper.get(canon_key)
            if ha is None or any(p.startswith(f"{label} ") for p in hepatic_parts):
                continue
            num_draws = sorted(
                (d for d in ha.all_draws if d.value_num is not None and math.isfinite(float(d.value_num))),
                key=lambda d: d.draw_date,
            )
            if num_draws:
                latest = num_draws[-1]
                val_s = f"{float(latest.value_num):g}"
                unit_s = f" {latest.unit_canonical}" if latest.unit_canonical else ""
                hepatic_parts.append(f"{label} {val_s}{unit_s} ({latest.draw_date.isoformat()})")
        if len(hepatic_parts) >= 2:
            updates["hepatic_status_summary"] = "Latest hepatic labs: " + ", ".join(hepatic_parts) + "."

    # 3. Baseline QTc from trusted clinical records or paired ECG QT + HR (Fridericia QTcF)
    trusted_texts = [
        txt for _, txt, prov in clinical_docs
        if prov in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} and txt
    ]
    if profile.baseline_qtc_ms is None:
        found_qtc: Optional[float] = None
        for txt in trusted_texts:
            qm = _QTC_RECORD_RE.search(txt)
            if qm:
                try:
                    qtc_val = float(qm.group(1))
                    if 280.0 <= qtc_val <= 700.0:
                        found_qtc = qtc_val
                        break
                except ValueError:
                    pass
        if found_qtc is None:
            qt_by_day: dict[str, float] = {}
            hr_by_day: dict[str, float] = {}
            for rl in raw_labs:
                if not isinstance(rl, Mapping):
                    continue
                nm = str(rl.get("test_name") or rl.get("name") or "").strip().lower()
                dt_s = str(rl.get("draw_date") or rl.get("date") or "")[:10]
                vnum = _safe_finite_float_opt(rl.get("value_num") if rl.get("value_num") is not None else rl.get("value"))
                if vnum is None or not dt_s:
                    continue
                if re.search(r"\bqtc[bf]?\b", nm) and 280.0 <= vnum <= 700.0:
                    found_qtc = round(vnum, 1)
                    break
                if re.fullmatch(r"qt(?:\s+interval)?", nm) and 250.0 <= vnum <= 650.0:
                    qt_by_day[dt_s] = vnum
                elif any(k in nm for k in ("ventricular rate", "heart rate", "ecg hr")) and 30.0 <= vnum <= 220.0:
                    hr_by_day[dt_s] = vnum
            if found_qtc is None:
                for dt_s in sorted(set(qt_by_day.keys()) & set(hr_by_day.keys())):
                    qt_v = qt_by_day[dt_s]
                    hr_v = hr_by_day[dt_s]
                    qtcf = round(qt_v / ((60.0 / hr_v) ** (1.0 / 3.0)), 1)
                    if 280.0 <= qtcf <= 700.0:
                        found_qtc = qtcf
        if found_qtc is None and trusted_texts:
            for txt in trusted_texts:
                m_qt = _QT_RAW_RECORD_RE.search(txt)
                m_hr = _HR_RAW_RECORD_RE.search(txt)
                if m_qt and m_hr:
                    qt_v = float(m_qt.group(1))
                    hr_v = float(m_hr.group(1))
                    if 250.0 <= qt_v <= 650.0 and 30.0 <= hr_v <= 220.0:
                        qtcf = round(qt_v / ((60.0 / hr_v) ** (1.0 / 3.0)), 1)
                        if 280.0 <= qtcf <= 700.0:
                            found_qtc = qtcf
                            break
        if found_qtc is not None:
            updates["baseline_qtc_ms"] = found_qtc

    # 3b. HBV serology status from structured lab_audits / raw_labs (HBsAg, anti-HBc, anti-HBs)
    if not profile.hbv_serology_status:
        hbv_bits: list[str] = []
        seen_hbv_labels: set[str] = set()
        hbv_matchers: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("HBsAg", ("hepatitis b surface antigen", "hbsag")),
            ("anti-HBc", ("hepatitis b core antibody", "anti-hbc", "hbcab")),
            ("anti-HBs", ("hepatitis b surface antibody", "anti-hbs", "hbsab")),
        )
        for la in lab_audits:
            nm_l = la.canonical_name.strip().lower()
            for short_lbl, pats in hbv_matchers:
                if short_lbl in seen_hbv_labels:
                    continue
                if any(p in nm_l for p in pats) and la.all_draws:
                    latest_d = sorted(la.all_draws, key=lambda d: d.draw_date)[-1]
                    v_str = str(latest_d.value_raw if latest_d.value_raw is not None else latest_d.value_num or "").strip()
                    if v_str:
                        unit_s = f" {latest_d.unit_canonical}" if latest_d.unit_canonical and latest_d.value_num is not None else ""
                        hbv_bits.append(f"{short_lbl} {v_str}{unit_s}")
                        seen_hbv_labels.add(short_lbl)
        for rl in raw_labs:
            if not isinstance(rl, Mapping):
                continue
            nm_l = str(rl.get("test_name") or rl.get("name") or "").strip().lower()
            for short_lbl, pats in hbv_matchers:
                if short_lbl in seen_hbv_labels:
                    continue
                if any(p in nm_l for p in pats):
                    v_str = str(rl.get("value") if rl.get("value") is not None else rl.get("value_num") or "").strip()
                    if v_str:
                        u_str = str(rl.get("unit") or "").strip()
                        unit_s = f" {u_str}" if u_str and rl.get("value_num") is not None else ""
                        hbv_bits.append(f"{short_lbl} {v_str}{unit_s}")
                        seen_hbv_labels.add(short_lbl)
        if hbv_bits:
            updates["hbv_serology_status"] = ", ".join(hbv_bits)

    # 3c. Documented drug/vaccine hypersensitivity reactions from trusted clinical records/timeline
    if not profile.documented_allergies_hypersensitivities and trusted_texts:
        detected_allergies: list[str] = []
        seen_alg_l: set[str] = set()
        for txt in trusted_texts:
            for sent in re.split(r"(?:\n+|(?<=[.!?])\s+)", txt):
                s_clean = " ".join(sent.split()).strip()
                if not s_clean or len(s_clean) > 320:
                    continue
                m_hyp = _HYPERSENSITIVITY_NOTE_RE.search(s_clean)
                if not m_hyp:
                    continue
                prefix = re.sub(
                    r"\[\s*not\s+shared\s*\]",
                    "",
                    s_clean[max(0, m_hyp.start() - 45) : m_hyp.start()],
                    flags=re.IGNORECASE,
                )
                local_clause_prefix = re.split(
                    r"[,;:]|\b(?:and|but|however|although|while|whereas)\b",
                    prefix,
                    flags=re.IGNORECASE,
                )[-1]
                if (
                    _CLINICAL_TEXT_NEGATION_RE.search(local_clause_prefix)
                    or "nkda" in s_clean.lower()
                    or "no known" in s_clean.lower()
                ):
                    continue
                if _TRIAL_CRITERIA_CONTEXT_RE.search(s_clean):
                    continue
                summary_alg = s_clean[:180]
                if summary_alg.lower() not in seen_alg_l:
                    seen_alg_l.add(summary_alg.lower())
                    detected_allergies.append(summary_alg)
                    if len(detected_allergies) >= 3:
                        break
            if len(detected_allergies) >= 3:
                break
        if detected_allergies:
            updates["documented_allergies_hypersensitivities"] = detected_allergies

    # 4. Germline predisposition hazards from verified variants or confirmed clinical records
    if not profile.germline_predisposition_hazards:
        hazards: list[str] = []
        seen_genes: set[str] = set()
        for v in verified_variants:
            if v.verdict == "VERIFIED_GERMLINE_HAZARD":
                g = v.gene.strip().upper()
                if g not in seen_genes:
                    p_str = f" ({v.hgvs_p})" if v.hgvs_p else ""
                    hazards.append(f"Germline {g} {v.hgvs_c}{p_str} — {v.clinvar_sig or 'Pathogenic'}")
                    seen_genes.add(g)
        for txt in trusted_texts:
            for sent in re.split(r"(?:\n+|(?<=[.!?])\s+)", txt):
                s_low = sent.lower()
                if any(neg in s_low for neg in ("benign", "false positive", "artifact", "cleared", "paralog", "negative for")):
                    continue
                if not any(pos in s_low for pos in ("pathogenic", "truncat", "loh", "confirmed", "heterozygous")):
                    continue
                gm = _GERMLINE_PATHOGENIC_RE.search(sent)
                if gm:
                    g = gm.group(1).strip().upper()
                    var_desc = " ".join(gm.group(2).split()).strip()
                    if g not in seen_genes and g not in {"DNA", "RNA", "NGS", "WGS", "CGP", "BAM", "VCF"}:
                        hazards.append(f"Germline {g} {var_desc} (pathogenic)")
                        seen_genes.add(g)
        if hazards:
            updates["germline_predisposition_hazards"] = hazards

    if not updates:
        return profile
    return profile.model_copy(update=updates)


_WAVE1_NON_VETO_ADVISORY_FLAG_CODES: frozenset[str] = frozenset(
    {
        "GERMLINE_CONFIRMATION_INDICATED",
        "LOW_TUMOR_CELLULARITY_PURITY",
        "BONE_BIOPSY_ACID_DECALCIFICATION_RISK",
        "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT",
        "STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION",
        "UNREVIEWED_OUTSIDE_PATHOLOGY",
    }
)
_THREE_TO_ONE_AA: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
_PAN_TUMOR_BIOMARKER_ID_TO_TRIAL_LABEL: dict[str, str] = {
    "MSI_H_DMMR": "MSI-H",
    "TMB_H": "TMB-H",
    "HER2_IHC_3PLUS": "HER2 IHC 3+",
    "NTRK_FUSIONS": "NTRK fusion",
    "RET_FUSIONS": "RET fusion",
    "BRAF_V600E": "BRAF V600E",
    "NRG1_FUSIONS": "NRG1 fusion",
    "HRD_BRCA1_2": "BRCA1/2 HRD",
    "POLE_POLD1": "POLE/POLD1",
}
_ACTIONABLE_GERMLINE_TRIAL_GENES: frozenset[str] = frozenset(
    {"BRCA1", "BRCA2", "PALB2", "ATM", "RAD51C", "RAD51D", "BRIP1", "CHEK2"}
)
_EXACT_AGE_RE = re.compile(
    r"^\s*(\d{1,3}(?:\.\d+)?)\s*(?:y|yr|yrs|year|years|yo|y/o|years\s+old)?\s*$",
    re.IGNORECASE,
)
_THOUSAND_COUNT_UNIT_TOKENS: frozenset[str] = frozenset(
    {
        "k/ul",
        "10^3/ul",
        "x10^3/ul",
        "10*3/ul",
        "10e3/ul",
        "x10e3/ul",
        "thou/ul",
        "k/mm3",
        "10^9/l",
        "x10^9/l",
        "10*9/l",
        "10e9/l",
        "x10e9/l",
        "g/l",
    }
)
_DIRECT_COUNT_UNIT_TOKENS: frozenset[str] = frozenset(
    {"", "/ul", "cells/ul", "/mm3", "1/ul", "10^6/l"}
)
_ECOG_VALUE_RE = re.compile(
    r"(?<![<>≤≥=])\bECOG(?:\s+(?:PS|performance\s+status))?\s*(?:is|was|=|:|of|score\s*(?:of|:|=)?)?\s*([0-4])\b(?!\s*(?:-|–|to|or|/)\s*[0-4])",
    re.IGNORECASE,
)
_PRIOR_LINES_RE = re.compile(
    r"\b(\d+)\s+prior\s+lines?\s+of\s+(?:systemic|cytotoxic|anti-?cancer|chemo|targeted)\w*\s+therap",
    re.IGNORECASE,
)
_ACTIVE_CNS_METS_RE = re.compile(
    r"\b(?:active|untreated|symptomatic|progressing|progressive)\s+(?:brain|cns|central\s+nervous\s+system)\s+metastas(?:es|is)\b",
    re.IGNORECASE,
)
_LEPTOMENINGEAL_RE = re.compile(
    r"\bleptomeningeal\s+(?:disease|carcinomatosis|metastas(?:es|is)|spread|involvement|enhancement)\b",
    re.IGNORECASE,
)
_CLINICAL_TEXT_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|never|absent|none|denied|denies|negative\s+for|ruled\s+out|free\s+of|no\s+evidence\s+of)\b",
    re.IGNORECASE,
)
_TRIAL_CRITERIA_CONTEXT_RE = re.compile(
    r"\b(?:inclusion|exclusion|eligible|eligibility|required|must\s+(?:have|be)|criterion|criteria)\b",
    re.IGNORECASE,
)


def _safe_finite_float_opt(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _safe_nonneg_int_opt(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value >= 0 and value.is_integer():
            return int(value)
        return None
    if isinstance(value, str):
        s = value.strip()
        if s.isdigit():
            return int(s)
    return None


def _extract_patient_age_years(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    case_cfg: Optional[Mapping[str, Any]],
) -> Optional[float]:
    """Return exact numeric patient age in years if unambiguously documented (never guess from brackets)."""
    demo = bundle.get("patient_demographics") if isinstance(bundle.get("patient_demographics"), Mapping) else {}
    pt_ctx_raw = bundle.get("patient_trial_context") if isinstance(bundle.get("patient_trial_context"), Mapping) else {}
    cfg_ctx = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    for cand in (
        demo.get("age_years"),
        bundle.get("age_years"),
        pt_ctx_raw.get("age_years"),
        cfg_ctx.get("age_years"),
    ):
        fv = _safe_finite_float_opt(cand)
        if fv is not None and 0.0 < fv < 130.0:
            return fv

    raw_bracket = str(ledger.patient_safety_profile.age_years_or_bracket or "").strip()
    if raw_bracket and "-" not in raw_bracket:
        m = _EXACT_AGE_RE.match(raw_bracket)
        if m:
            fv = _safe_finite_float_opt(m.group(1))
            if fv is not None and 0.0 < fv < 130.0:
                return fv
    return None


def _extract_patient_demographics(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    case_cfg: Optional[Mapping[str, Any]],
    *,
    vitals_summary: Optional[Mapping[str, Any]] = None,
    ingested_demographics: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Merge structured patient demographics across case_cfg, bundle, C-CDA/FHIR, vitals, and safety-profile fields."""
    cfg_ctx = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    pt_ctx_raw = bundle.get("patient_trial_context") if isinstance(bundle.get("patient_trial_context"), Mapping) else {}
    bundle_demo = bundle.get("patient_demographics") if isinstance(bundle.get("patient_demographics"), Mapping) else {}
    ing_demo = ingested_demographics if isinstance(ingested_demographics, Mapping) else {}

    demo_keys = (
        "age_years",
        "weight_kg",
        "height_cm",
        "sex",
        "inr",
        "ascites",
        "encephalopathy",
        "tbil_uln_mg_dl",
        "ast_uln_u_l",
        "gfr_ml_min",
        "serum_cr_mg_dl",
        "baseline_qtc_ms",
        "patient_country",
        "ecog_ps",
        "kps_score",
        "bsa_m2",
        "cockcroft_gault_crcl_ml_min",
        "nci_odwg_hepatic_group",
        "baseline_lvef_pct",
        "hbv_serology_status",
        "fertility_preservation_relevant",
        "family_cancer_history_summary",
        "prior_systemic_lines_count",
        "days_since_last_systemic_tx",
        "has_active_cns_mets",
        "has_leptomeningeal_disease",
    )
    merged: dict[str, Any] = {}
    for src in (ing_demo, cfg_ctx, pt_ctx_raw, bundle, bundle_demo):
        if not isinstance(src, Mapping):
            continue
        for key in demo_keys:
            if key in src and src[key] is not None:
                merged[key] = src[key]

    if isinstance(vitals_summary, Mapping):
        for v_key in ("weight_kg", "height_cm"):
            if v_key not in merged and vitals_summary.get(v_key) is not None:
                merged[v_key] = vitals_summary[v_key]

    psp = ledger.patient_safety_profile
    if psp is not None:
        for p_key in (
            "sex",
            "ecog_ps",
            "kps_score",
            "weight_kg",
            "height_cm",
            "bsa_m2",
            "cockcroft_gault_crcl_ml_min",
            "nci_odwg_hepatic_group",
            "baseline_lvef_pct",
            "hbv_serology_status",
            "fertility_preservation_relevant",
            "family_cancer_history_summary",
            "baseline_qtc_ms",
        ):
            if p_key not in merged:
                pval = getattr(psp, p_key, None)
                if pval is not None:
                    merged[p_key] = pval

    if "baseline_qtc_ms" not in merged:
        qtc_cand = _safe_finite_float_opt(pt_ctx_raw.get("qtc_ms"))
        if qtc_cand is not None:
            merged["baseline_qtc_ms"] = qtc_cand
    if "age_years" not in merged:
        exact_age = _extract_patient_age_years(ledger, bundle, case_cfg)
        if exact_age is not None:
            merged["age_years"] = exact_age
    if "patient_country" not in merged and isinstance(cfg_ctx.get("country"), str) and cfg_ctx["country"].strip():
        merged["patient_country"] = cfg_ctx["country"].strip()
    return merged


_KPS_VALUE_RE = re.compile(
    r"\b(?:KPS|Karnofsky(?:\s+performance\s+status)?)\s*(?:is|was|=|:|of|score\s*(?:of|:|=)?)?\s*(\d{2,3})\s*%?\b",
    re.IGNORECASE,
)
_LVEF_VALUE_RE = re.compile(
    r"\b(?:baseline\s+)?(?:LVEF|left\s+ventricular\s+ejection\s+fraction|ejection\s+fraction)"
    r"\s*(?:is|was|=|:|of)?\s*(\d{1,2}(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
_HBV_SEROLOGY_RESULT_RE = re.compile(
    r"\b((?:HBsAg|hepatitis\s+B\s+surface\s+antigen|anti[- ]?HBc|HBcAb|HBV\s+serolog\w*)"
    r"\s*(?:is|was|=|:)?\s*(?:negative|non[- ]?reactive|positive|reactive|immune|cleared)"
    r"(?:\s*[,;/]\s*(?:HBsAg|anti[- ]?HBc|HBcAb|anti[- ]?HBs|HBsAb)\s*(?:is|was|=|:)?\s*"
    r"(?:negative|non[- ]?reactive|positive|reactive|immune))?)",
    re.IGNORECASE,
)


def _sanitize_non_directive_text(text: str) -> str:
    """Ensure deterministic WorkupGapRecord prose stays strictly non-directive and Stage 6A compliant."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return ""
    replacements: tuple[tuple[str, str], ...] = (
        (r"\b(?:stop|discontinue|cease|quit)\s+(?:taking|using|your)\b", "discuss with the oncology team before altering"),
        (r"\bdiscontinue\s+([A-Za-z][A-Za-z0-9_-]{2,})\b", r"discuss with the oncology team whether to adjust \1"),
        (r"\b(?:start|begin)\s+(?:taking|using)\b", "discuss with the oncology team whether to initiate"),
        (r"\byou\s+(?:should|must|need\s+to)\s+(?:stop|discontinue|start|begin|change|increase|decrease|double|halve|skip)\b", "discuss with your oncology team whether to adjust"),
        (r"\b(?:we|i)\s+(?:recommend|advise)\s+(?:that\s+you\s+)?(?:stop(?:ping)?|discontinu(?:e|ing)|start(?:ing)?|hold(?:ing)?|adjust(?:ing)?)\b", "discuss with your oncology team"),
    )
    for pat, repl in replacements:
        cleaned = re.sub(pat, repl, cleaned, flags=re.IGNORECASE)
    return cleaned


def _extract_extra_safety_fields_from_notes(trusted_notes: str) -> dict[str, Any]:
    """Deterministically extract KPS, LVEF%, and explicit HBV serology from trusted clinical notes."""
    out: dict[str, Any] = {}
    if not trusted_notes or not trusted_notes.strip():
        return out
    for line in re.split(r"(?:\n+|(?<=[.!?])\s+)", trusted_notes):
        clean_line = line.strip()
        if not clean_line or _TRIAL_CRITERIA_CONTEXT_RE.search(clean_line):
            continue
        if "kps_score" not in out:
            km = _KPS_VALUE_RE.search(clean_line)
            if km:
                val = _safe_nonneg_int_opt(km.group(1))
                if val is not None and 0 <= val <= 100:
                    out["kps_score"] = val
        if "baseline_lvef_pct" not in out:
            lm = _LVEF_VALUE_RE.search(clean_line)
            if lm:
                lv = _safe_finite_float_opt(lm.group(1))
                if lv is not None and 5.0 <= lv <= 95.0:
                    out["baseline_lvef_pct"] = round(lv, 2)
        if "hbv_serology_status" not in out:
            hm = _HBV_SEROLOGY_RESULT_RE.search(clean_line)
            if hm:
                status_str = " ".join(hm.group(1).split()).strip()
                if status_str:
                    out["hbv_serology_status"] = status_str
    return out


def _enrich_wave3_safety_profile(
    profile: PatientSafetyProfile,
    *,
    demographics: Mapping[str, Any],
    vitals_summary: Mapping[str, Any],
    pharm_dict: Optional[Mapping[str, Any]],
    trusted_notes: str,
    ingested_allergies: Sequence[Mapping[str, Any]] = (),
) -> PatientSafetyProfile:
    """Deterministically populate empty Wave 3A PatientSafetyProfile fields without fabricating absent values."""
    updates: dict[str, Any] = {}
    note_status = _extract_clinical_status_field_from_notes(trusted_notes) if trusted_notes else {}
    note_extra = _extract_extra_safety_fields_from_notes(trusted_notes) if trusted_notes else {}

    if profile.sex is None:
        raw_sex = demographics.get("sex")
        if isinstance(raw_sex, str) and raw_sex.strip():
            updates["sex"] = raw_sex.strip()

    if profile.ecog_ps is None:
        ecog = _safe_nonneg_int_opt(demographics.get("ecog_ps"))
        if ecog is None:
            ecog = _safe_nonneg_int_opt(note_status.get("ecog_ps"))
        if ecog is not None and 0 <= ecog <= 5:
            updates["ecog_ps"] = ecog

    if profile.kps_score is None:
        kps = _safe_nonneg_int_opt(demographics.get("kps_score"))
        if kps is None:
            kps = _safe_nonneg_int_opt(note_extra.get("kps_score"))
        if kps is not None and 0 <= kps <= 100:
            updates["kps_score"] = kps

    if profile.weight_kg is None:
        wt = _safe_finite_float_opt(demographics.get("weight_kg"))
        if wt is None:
            wt = _safe_finite_float_opt(vitals_summary.get("weight_kg"))
        if wt is not None and wt > 0.0:
            updates["weight_kg"] = round(wt, 4)

    if profile.height_cm is None:
        ht = _safe_finite_float_opt(demographics.get("height_cm"))
        if ht is None:
            ht = _safe_finite_float_opt(vitals_summary.get("height_cm"))
        if ht is not None and ht > 0.0:
            updates["height_cm"] = round(ht, 4)

    if profile.bsa_m2 is None:
        bsa: Optional[float] = None
        if isinstance(pharm_dict, Mapping) and isinstance(pharm_dict.get("mosteller_bsa"), Mapping):
            bsa = _safe_finite_float_opt(pharm_dict["mosteller_bsa"].get("bsa_m2"))
        if bsa is None:
            bsa = _safe_finite_float_opt(demographics.get("bsa_m2"))
        if bsa is not None and bsa > 0.0:
            updates["bsa_m2"] = round(bsa, 4)

    if profile.cockcroft_gault_crcl_ml_min is None:
        crcl: Optional[float] = None
        if isinstance(pharm_dict, Mapping) and isinstance(pharm_dict.get("cockcroft_gault_crcl"), Mapping):
            crcl = _safe_finite_float_opt(pharm_dict["cockcroft_gault_crcl"].get("crcl_ml_min"))
        if crcl is None:
            crcl = _safe_finite_float_opt(demographics.get("cockcroft_gault_crcl_ml_min"))
        if crcl is not None and crcl >= 0.0:
            updates["cockcroft_gault_crcl_ml_min"] = round(crcl, 4)

    if profile.nci_odwg_hepatic_group is None:
        odwg_grp: Optional[str] = None
        if isinstance(pharm_dict, Mapping) and isinstance(pharm_dict.get("nci_odwg_hepatic"), Mapping):
            raw_g = pharm_dict["nci_odwg_hepatic"].get("odwg_group")
            if isinstance(raw_g, str) and raw_g.strip():
                odwg_grp = raw_g.strip()
        if odwg_grp is None:
            raw_g = demographics.get("nci_odwg_hepatic_group")
            if isinstance(raw_g, str) and raw_g.strip():
                odwg_grp = raw_g.strip()
        if odwg_grp is not None:
            updates["nci_odwg_hepatic_group"] = odwg_grp

    if profile.baseline_lvef_pct is None:
        lvef = _safe_finite_float_opt(demographics.get("baseline_lvef_pct"))
        if lvef is None:
            lvef = _safe_finite_float_opt(note_extra.get("baseline_lvef_pct"))
        if lvef is not None and 0.0 <= lvef <= 100.0:
            updates["baseline_lvef_pct"] = round(lvef, 2)

    if profile.hbv_serology_status is None:
        raw_hbv = demographics.get("hbv_serology_status") or note_extra.get("hbv_serology_status")
        if isinstance(raw_hbv, str) and raw_hbv.strip():
            updates["hbv_serology_status"] = raw_hbv.strip()

    if profile.fertility_preservation_relevant is None:
        raw_fert = demographics.get("fertility_preservation_relevant")
        if isinstance(raw_fert, bool):
            updates["fertility_preservation_relevant"] = raw_fert

    if profile.family_cancer_history_summary is None:
        raw_fhx = demographics.get("family_cancer_history_summary")
        if isinstance(raw_fhx, str) and raw_fhx.strip():
            updates["family_cancer_history_summary"] = raw_fhx.strip()

    if ingested_allergies:
        existing_allergies = list(profile.documented_allergies_hypersensitivities)
        seen_alg_low = {a.strip().lower() for a in existing_allergies if a.strip()}
        added_alg = False
        for alg in ingested_allergies:
            if not isinstance(alg, Mapping) or alg.get("negated") is True:
                continue
            txt = str(alg.get("text") or alg.get("substance") or "").strip()
            if txt and txt.lower() not in seen_alg_low:
                existing_allergies.append(txt)
                seen_alg_low.add(txt.lower())
                added_alg = True
        if added_alg:
            updates["documented_allergies_hypersensitivities"] = existing_allergies

    return profile.model_copy(update=updates) if updates else profile


def _merge_workup_gaps(
    existing: Sequence[WorkupGapRecord],
    incoming: Sequence[WorkupGapRecord],
) -> list[WorkupGapRecord]:
    merged = list(existing)
    seen_ids = {g.gap_id.strip().lower() for g in merged}
    for gap in incoming:
        key = gap.gap_id.strip().lower()
        if key and key not in seen_ids:
            merged.append(gap)
            seen_ids.add(key)
    return merged


def _safe_parse_optional_date(val: Any) -> Optional[date]:
    try:
        return _parse_optional_date(val)
    except (ValueError, TypeError):
        return None


def _specimen_record_from_spec_meta(raw: Mapping[str, Any], idx: int) -> Optional[PathologySpecimenRecord]:
    spec_id = str(raw.get("specimen_id") or "").strip() or f"specimen_{idx:02d}"
    purity = _safe_finite_float_opt(raw.get("tumor_purity_pct"))
    if purity is None:
        purity = _safe_finite_float_opt(raw.get("tumor_cellularity_pct"))
    if purity is None:
        frac = _safe_finite_float_opt(raw.get("tumor_purity"))
        if frac is not None:
            purity = round(frac * 100.0, 2) if 0.0 <= frac <= 1.0 else frac
    if purity is not None and not (0.0 <= purity <= 100.0):
        purity = None
    col_date = _safe_parse_optional_date(
        raw.get("collection_date") or raw.get("specimen_collection_date")
    )
    site = str(raw.get("anatomical_site") or raw.get("specimen_site") or "").strip() or None
    hist = str(raw.get("histology") or raw.get("tumor_type") or "").strip() or None
    grade = str(raw.get("grade") or "").strip() or None
    proc = str(raw.get("procedure_type") or "").strip() or None
    decalc = str(raw.get("decalcification_method") or "").strip() or None
    assay = str(raw.get("assay_type") or raw.get("sequencing_panel_type") or "").strip() or None
    if assay and assay.upper() == "UNKNOWN":
        assay = None
    reviewed = raw.get("outside_pathology_reviewed")
    if reviewed is None and "academic_or_subspecialty_rereview_documented" in raw:
        reviewed = raw.get("academic_or_subspecialty_rereview_documented")
    reviewed_bool = reviewed if isinstance(reviewed, bool) else None
    notes = str(raw.get("notes") or "").strip() or None
    if not any((col_date, site, proc, hist, grade, purity is not None, decalc, assay, reviewed_bool is not None, notes)):
        return None
    try:
        return PathologySpecimenRecord(
            specimen_id=spec_id,
            collection_date=col_date,
            anatomical_site=site,
            procedure_type=proc,
            histology=hist,
            grade=grade,
            tumor_purity_pct=purity,
            decalcification_method=decalc,
            assay_type=assay,
            outside_pathology_reviewed=reviewed_bool,
            notes=notes,
        )
    except (ValueError, TypeError):
        return None


def _hydrate_mdtb_records_from_sources(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    *,
    case_cfg: Optional[Mapping[str, Any]] = None,
    ngs_pdf_metadata: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Hydrate Wave 3A structured MDTB CaseLedger lists cleanly from bundle/case_cfg/NGS-PDF metadata."""
    cfg_ctx = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    updates: dict[str, Any] = {}

    # 1. PathologySpecimenRecord
    specs = list(ledger.pathology_specimens)
    seen_spec_ids = {s.specimen_id.strip().lower() for s in specs}
    seen_spec_sigs = {
        (s.collection_date, (s.anatomical_site or "").lower(), (s.assay_type or "").lower())
        for s in specs
    }

    def _add_spec(rec: Optional[PathologySpecimenRecord]) -> None:
        if rec is None:
            return
        sid_low = rec.specimen_id.strip().lower()
        sig = (rec.collection_date, (rec.anatomical_site or "").lower(), (rec.assay_type or "").lower())
        if sid_low in seen_spec_ids:
            return
        if any(sig) and sig in seen_spec_sigs:
            return
        specs.append(rec)
        seen_spec_ids.add(sid_low)
        seen_spec_sigs.add(sig)

    for src in (cfg_ctx.get("pathology_specimens"), bundle.get("pathology_specimens")):
        if isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            for item in src:
                if isinstance(item, PathologySpecimenRecord):
                    _add_spec(item)
                elif isinstance(item, Mapping):
                    try:
                        _add_spec(PathologySpecimenRecord.model_validate(dict(item)))
                    except (ValueError, TypeError) as exc:
                        logger.debug("Skipping invalid pathology_specimen record: %s", exc)

    spec_meta_idx = 1
    for single_meta in (cfg_ctx.get("specimen_metadata"), bundle.get("specimen_metadata")):
        if isinstance(single_meta, Mapping):
            _add_spec(_specimen_record_from_spec_meta(single_meta, spec_meta_idx))
            spec_meta_idx += 1
    for spec_list in (cfg_ctx.get("specimens"), bundle.get("specimens")):
        if isinstance(spec_list, Sequence) and not isinstance(spec_list, (str, bytes)):
            for sm in spec_list:
                if isinstance(sm, Mapping):
                    _add_spec(_specimen_record_from_spec_meta(sm, spec_meta_idx))
                    spec_meta_idx += 1

    for n_idx, ngs in enumerate(ngs_pdf_metadata, start=1):
        if not isinstance(ngs, Mapping):
            continue
        assay_raw = str(ngs.get("assay_type") or "").strip()
        vendor = str(ngs.get("vendor_detected") or "").strip()
        src_slug = _slugify_id(str(ngs.get("source_label") or f"ngs_{n_idx}"), max_len=24)
        ngs_rec = _specimen_record_from_spec_meta(
            {
                "specimen_id": f"ngs_pdf_{n_idx}_{src_slug}",
                "collection_date": ngs.get("specimen_collection_date"),
                "anatomical_site": ngs.get("specimen_site"),
                "tumor_purity_pct": ngs.get("tumor_purity_pct"),
                "decalcification_method": ngs.get("decalcification_method"),
                "assay_type": assay_raw if assay_raw and assay_raw.upper() != "UNKNOWN" else None,
                "notes": f"NGS PDF metadata ({vendor})" if vendor and vendor.upper() != "UNKNOWN" else None,
            },
            n_idx,
        )
        _add_spec(ngs_rec)

    if len(specs) != len(ledger.pathology_specimens):
        updates["pathology_specimens"] = specs

    # 2. RadiationCourseRecord
    rt_courses = list(ledger.prior_radiation_courses)
    seen_rt_ids = {r.course_id.strip().lower() for r in rt_courses}
    for src in (cfg_ctx.get("prior_radiation_courses"), bundle.get("prior_radiation_courses")):
        if isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            for item in src:
                try:
                    rec_rt = (
                        item
                        if isinstance(item, RadiationCourseRecord)
                        else RadiationCourseRecord.model_validate(dict(item))
                    )
                except (ValueError, TypeError) as exc:
                    logger.debug("Skipping invalid prior_radiation_course record: %s", exc)
                    continue
                if rec_rt.course_id.strip().lower() not in seen_rt_ids:
                    rt_courses.append(rec_rt)
                    seen_rt_ids.add(rec_rt.course_id.strip().lower())
    if len(rt_courses) != len(ledger.prior_radiation_courses):
        updates["prior_radiation_courses"] = rt_courses

    # 3. SerialLesionRecord
    lesions = list(ledger.lesion_measurements)
    seen_lesions = {
        (m.scan_date, m.criteria_system, m.lesion_id.strip().lower()) for m in lesions
    }
    for src in (cfg_ctx.get("lesion_measurements"), bundle.get("lesion_measurements")):
        if isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            for item in src:
                try:
                    rec_l = (
                        item
                        if isinstance(item, SerialLesionRecord)
                        else SerialLesionRecord.model_validate(dict(item))
                    )
                except (ValueError, TypeError) as exc:
                    logger.debug("Skipping invalid lesion_measurement record: %s", exc)
                    continue
                lkey = (rec_l.scan_date, rec_l.criteria_system, rec_l.lesion_id.strip().lower())
                if lkey not in seen_lesions:
                    lesions.append(rec_l)
                    seen_lesions.add(lkey)
    if len(lesions) != len(ledger.lesion_measurements):
        updates["lesion_measurements"] = lesions

    # 4. Explicit ResponseAssessmentRecord (preserve as-is if supplied so Stage 6B audits drift!)
    assessments = list(ledger.response_assessments)
    seen_ra = {(a.scan_date, a.criteria_system) for a in assessments}
    for src in (cfg_ctx.get("response_assessments"), bundle.get("response_assessments")):
        if isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            for item in src:
                try:
                    rec_ra = (
                        item
                        if isinstance(item, ResponseAssessmentRecord)
                        else ResponseAssessmentRecord.model_validate(dict(item))
                    )
                except (ValueError, TypeError) as exc:
                    logger.debug("Skipping invalid response_assessment record: %s", exc)
                    continue
                rkey = (rec_ra.scan_date, rec_ra.criteria_system)
                if rkey not in seen_ra:
                    assessments.append(rec_ra)
                    seen_ra.add(rkey)
    if len(assessments) != len(ledger.response_assessments):
        updates["response_assessments"] = assessments

    # 5. Explicit WorkupGapRecord
    gaps_in: list[WorkupGapRecord] = []
    for src in (cfg_ctx.get("workup_completeness_gaps"), bundle.get("workup_completeness_gaps")):
        if isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            for item in src:
                try:
                    rec_g = (
                        item
                        if isinstance(item, WorkupGapRecord)
                        else WorkupGapRecord.model_validate(dict(item))
                    )
                    gaps_in.append(rec_g)
                except (ValueError, TypeError) as exc:
                    logger.debug("Skipping invalid workup_completeness_gap record: %s", exc)
    if gaps_in:
        merged_gaps = _merge_workup_gaps(ledger.workup_completeness_gaps, gaps_in)
        if len(merged_gaps) != len(ledger.workup_completeness_gaps):
            updates["workup_completeness_gaps"] = merged_gaps

    # 6. Explicit PanTumorBiomarkerEntry
    bm_entries = list(ledger.pan_tumor_biomarker_audit)
    seen_bms = {(b.biomarker_id or b.biomarker).strip().lower() for b in bm_entries}
    for src in (cfg_ctx.get("pan_tumor_biomarker_audit"), bundle.get("pan_tumor_biomarker_audit")):
        if isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            for item in src:
                try:
                    rec_b = (
                        item
                        if isinstance(item, PanTumorBiomarkerEntry)
                        else PanTumorBiomarkerEntry.from_omics_entry(item)
                    )
                except (ValueError, TypeError) as exc:
                    logger.debug("Skipping invalid pan_tumor_biomarker_audit entry: %s", exc)
                    continue
                bkey = (rec_b.biomarker_id or rec_b.biomarker).strip().lower()
                if bkey not in seen_bms:
                    bm_entries.append(rec_b)
                    seen_bms.add(bkey)
    if len(bm_entries) != len(ledger.pan_tumor_biomarker_audit):
        updates["pan_tumor_biomarker_audit"] = bm_entries

    return updates


def _build_stage2a_workup_gaps(
    pharm_dict: Optional[Mapping[str, Any]],
    imaging_comparability_hints: Sequence[Mapping[str, Any]] = (),
) -> list[WorkupGapRecord]:
    """Synthesize deterministic, non-directive WorkupGapRecords from Stage 2A screenings & DICOM hints."""
    gaps: list[WorkupGapRecord] = []
    if isinstance(pharm_dict, Mapping):
        for item in pharm_dict.get("pretreatment_screenings") or ():
            if not isinstance(item, Mapping):
                continue
            status = str(item.get("status") or "").strip().upper()
            if status not in {"MISSING_BASELINE_SCREENING", "PARTIALLY_DOCUMENTED"}:
                continue
            cat = str(item.get("category") or "baseline_safety").strip()
            cat_label = cat.replace("_", " ").strip()
            triggered = [str(d).strip() for d in (item.get("triggered_by_drugs") or ()) if str(d).strip()]
            missing = [str(t).strip() for t in (item.get("missing_tests") or ()) if str(t).strip()]
            authority = str(item.get("guideline_authority") or "ASCO/NCCN").strip()
            raw_sev = str(item.get("severity") or "MODERATE").strip().upper()
            if raw_sev == "HIGH" and status == "MISSING_BASELINE_SCREENING":
                sev: Literal["CRITICAL", "MAJOR", "MINOR", "INFO"] = "CRITICAL"
            elif raw_sev in {"HIGH", "MODERATE"}:
                sev = "MAJOR"
            else:
                sev = "MINOR"
            title_prefix = "Missing" if status == "MISSING_BASELINE_SCREENING" else "Partially documented"
            rationale = _sanitize_non_directive_text(
                f"Triggered by {', '.join(triggered) or 'active regimen'}; missing {', '.join(missing) or cat_label} ({authority})."
            )
            prompt = _sanitize_non_directive_text(
                str(item.get("discussion_cue") or "")
                or f"Discuss baseline {cat_label} screening ({', '.join(missing)}) with the oncology care team."
            )
            gaps.append(
                WorkupGapRecord(
                    gap_id=f"stage2a_screening_{_slugify_id(cat, max_len=36)}",
                    category="pretreatment_safety_screening",
                    domain=ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE,
                    title=f"{title_prefix} baseline {cat_label} screening",
                    severity=sev,
                    status="OPEN",
                    rationale=rationale,
                    suggested_discussion_prompt=prompt,
                )
            )

    for idx, hint in enumerate(imaging_comparability_hints, start=1):
        if not isinstance(hint, Mapping):
            continue
        kind = str(hint.get("kind") or f"hint_{idx}").strip()
        modality = str(hint.get("modality") or "imaging").strip()
        body_part = str(hint.get("body_part") or "serial scans").strip()
        msg = _sanitize_non_directive_text(str(hint.get("message") or ""))
        if not msg:
            continue
        gaps.append(
            WorkupGapRecord(
                gap_id=f"stage1_dicom_{_slugify_id(f'{kind}_{modality}_{body_part}', max_len=36)}",
                category="imaging_comparability",
                domain=ClinicalCoverageDomain.DOMAIN1_IMAGING_RESPONSE,
                title=f"Serial {modality} {body_part} protocol comparability note ({kind.replace('_', ' ')})",
                severity="MINOR",
                status="OPEN",
                rationale=msg,
                suggested_discussion_prompt=(
                    f"Discuss serial {modality} {body_part} acquisition protocol comparability and review "
                    "original DICOM images with radiology/oncology."
                ),
            )
        )
    return gaps


_PREANALYTICAL_GAP_TITLES: dict[str, str] = {
    "LOW_TUMOR_CELLULARITY_PURITY": "Low tumor cellularity / purity on sequenced specimen",
    "BONE_BIOPSY_ACID_DECALCIFICATION_RISK": "Bone biopsy decalcification nucleic-acid degradation risk",
    "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT": "DNA-only NGS panel without RNA fusion coverage",
    "STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION": "Archival biopsy predates documented disease progression",
    "UNREVIEWED_OUTSIDE_PATHOLOGY": "Outside community pathology awaiting subspecialty review",
}
_HIGH_PRIORITY_PAN_TUMOR_IDS: frozenset[str] = frozenset(
    {"MSI_H_DMMR", "TMB_H", "HER2_IHC_3PLUS", "NTRK_FUSIONS", "RET_FUSIONS", "BRAF_V600E"}
)


def _build_stage2b_workup_gaps(
    wave1_omics_dict: Optional[Mapping[str, Any]],
    pan_tumor_entries: Sequence[PanTumorBiomarkerEntry] = (),
    *,
    tumor_type: Optional[str] = None,
    scarce_tissue: bool = False,
) -> list[WorkupGapRecord]:
    """Synthesize deterministic, non-directive WorkupGapRecords from Stage 2B pre-analytical & pan-tumor gaps."""
    gaps: list[WorkupGapRecord] = []
    if isinstance(wave1_omics_dict, Mapping):
        pre = wave1_omics_dict.get("preanalytical_adequacy")
        if isinstance(pre, Mapping):
            for finding in pre.get("findings") or ():
                if not isinstance(finding, Mapping):
                    continue
                fcode = str(finding.get("flag_code") or "").strip().upper()
                if not fcode:
                    continue
                spec_id = str(finding.get("specimen_id") or "primary").strip()
                raw_sev = str(finding.get("severity") or "HIGH").strip().upper()
                sev: Literal["CRITICAL", "MAJOR", "MINOR", "INFO"] = (
                    "MAJOR" if raw_sev == "HIGH" else ("MINOR" if raw_sev == "MEDIUM" else "INFO")
                )
                dom = (
                    ClinicalCoverageDomain.DOMAIN6_LOCOREGIONAL_STAGING_MDTB
                    if fcode == "UNREVIEWED_OUTSIDE_PATHOLOGY"
                    else ClinicalCoverageDomain.DOMAIN2_PATHOLOGY_CLASSIFIER
                )
                title = _PREANALYTICAL_GAP_TITLES.get(fcode, fcode.replace("_", " ").title())
                rationale = _sanitize_non_directive_text(str(finding.get("summary") or ""))
                prompt = _sanitize_non_directive_text(
                    str(finding.get("recommended_action") or "")
                    or f"Discuss {title.lower()} with pathology and the oncology care team."
                )
                gaps.append(
                    WorkupGapRecord(
                        gap_id=f"stage2b_preanalytical_{_slugify_id(fcode, max_len=28)}_{_slugify_id(spec_id, max_len=14)}",
                        category="preanalytical_tissue_assay",
                        domain=dom,
                        title=title,
                        severity=sev,
                        status="OPEN",
                        rationale=rationale,
                        suggested_discussion_prompt=prompt,
                    )
                )

    is_cns = _is_primary_cns_tumor(tumor_type)
    for entry in pan_tumor_entries:
        if entry.status not in {"NOT_TESTED", "INADEQUATE_ASSAY"}:
            continue
        bm_id = (entry.biomarker_id or entry.biomarker).strip().upper()
        if is_cns and entry.status == "NOT_TESTED" and bm_id in {
            "HER2_IHC_3PLUS",
            "POLE_POLD1",
            "NRG1_FUSIONS",
            "HRD_BRCA1_2",
        }:
            continue
        status_label = "inadequate assay" if entry.status == "INADEQUATE_ASSAY" else "not tested"
        sev_bm: Literal["CRITICAL", "MAJOR", "MINOR", "INFO"] = (
            "MAJOR"
            if (entry.status == "INADEQUATE_ASSAY" or bm_id in _HIGH_PRIORITY_PAN_TUMOR_IDS)
            else "MINOR"
        )
        if scarce_tissue and entry.status == "NOT_TESTED" and sev_bm == "MAJOR":
            sev_bm = "MINOR"
        rationale_bm = _sanitize_non_directive_text(
            entry.result_summary or f"{entry.biomarker} status is {entry.status}."
        )
        prompt_bm = _sanitize_non_directive_text(
            entry.discussion_cue
            or f"Discuss whether {entry.biomarker} evaluation is appropriate with the oncology care team."
        )
        gaps.append(
            WorkupGapRecord(
                gap_id=f"stage2b_biomarker_{_slugify_id(bm_id, max_len=36)}",
                category="pan_tumor_biomarker",
                domain=ClinicalCoverageDomain.DOMAIN4_BIOMARKER_TRIAL_READINESS,
                title=f"Pan-tumor biomarker {entry.biomarker} ({status_label})",
                severity=sev_bm,
                status="OPEN",
                rationale=rationale_bm,
                suggested_discussion_prompt=prompt_bm,
            )
        )

    return gaps


def _derive_ngs_pdf_stage2b_inputs(
    ngs_pdf_metadata: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Translate Stage 1 NGS PDF metadata into Stage 2B specimens, biomarker_results, and variant VAF inputs."""
    specimens: list[dict[str, Any]] = []
    biomarkers: dict[str, Any] = {}
    variants: list[dict[str, Any]] = []
    assay_map = {
        "DNA_ONLY": ("dna_only", True, False, "tumor_only"),
        "DNA_PLUS_RNA": ("dna_and_rna", True, True, "tumor_only"),
        "CTDNA_LIQUID": ("ctdna_dna_only", True, False, "ctdna"),
    }
    for idx, meta in enumerate(ngs_pdf_metadata, start=1):
        if not isinstance(meta, Mapping):
            continue
        assay_code = str(meta.get("assay_type") or "UNKNOWN").strip().upper()
        panel_type, dna_done, rna_done, var_assay = assay_map.get(assay_code, (None, None, None, "unknown"))
        src_slug = _slugify_id(str(meta.get("source_label") or f"ngs_{idx}"), max_len=24)
        spec_dict: dict[str, Any] = {
            "specimen_id": f"ngs_pdf_{idx}_{src_slug}",
        }
        if meta.get("specimen_site"):
            spec_dict["specimen_site"] = str(meta["specimen_site"])
        if meta.get("specimen_collection_date"):
            spec_dict["specimen_collection_date"] = str(meta["specimen_collection_date"])
        if meta.get("tumor_purity_pct") is not None:
            spec_dict["tumor_cellularity_pct"] = _safe_finite_float_opt(meta.get("tumor_purity_pct"))
        if meta.get("decalcification_method"):
            spec_dict["decalcification_method"] = str(meta["decalcification_method"])
        if panel_type is not None:
            spec_dict["sequencing_panel_type"] = panel_type
        if dna_done is not None:
            spec_dict["dna_ngs_performed"] = dna_done
        if rna_done is not None:
            spec_dict["rna_fusion_testing_performed"] = rna_done
        if len(spec_dict) > 1:
            specimens.append(spec_dict)

        assay_label = str(meta.get("vendor_detected") or "NGS PDF").strip()
        if (meta.get("tmb_mut_per_mb") is not None or meta.get("tmb_status")) and "TMB_H" not in biomarkers:
            tmb_entry: dict[str, Any] = {"assay": assay_label}
            if meta.get("tmb_mut_per_mb") is not None:
                tmb_entry["value"] = meta["tmb_mut_per_mb"]
            elif meta.get("tmb_status"):
                tmb_entry["status"] = meta["tmb_status"]
            biomarkers["TMB_H"] = tmb_entry
        msi_st = str(meta.get("msi_status") or "").strip()
        mmr_st = str(meta.get("mmr_status") or "").strip()
        if ((msi_st and msi_st.upper() != "UNKNOWN") or mmr_st) and "MSI_H_DMMR" not in biomarkers:
            biomarkers["MSI_H_DMMR"] = {
                "result": msi_st if (msi_st and msi_st.upper() != "UNKNOWN") else mmr_st,
                "assay": assay_label,
            }
        if (meta.get("hrd_score") is not None or meta.get("hrd_status")) and "HRD_BRCA1_2" not in biomarkers:
            hrd_val = meta.get("hrd_status") or (
                f"HRD score {meta['hrd_score']}" if meta.get("hrd_score") is not None else None
            )
            if hrd_val:
                biomarkers["HRD_BRCA1_2"] = {"result": str(hrd_val), "assay": assay_label}

        for vv in meta.get("variant_vafs") or ():
            if not isinstance(vv, Mapping):
                continue
            gene = str(vv.get("gene") or "").strip().upper()
            var_txt = str(vv.get("variant") or "").strip()
            vaf_val = _normalize_vaf_fraction(vv.get("vaf"), vv.get("vaf_pct"))
            if gene:
                variants.append(
                    {
                        "gene": gene,
                        "variant": var_txt,
                        "hgvs_c": var_txt if var_txt.startswith("c.") else None,
                        "hgvs_p": var_txt if var_txt.startswith("p.") else None,
                        "vaf": vaf_val,
                        "assay_type": var_assay,
                    }
                )
        for fus in meta.get("fusions") or ():
            if not isinstance(fus, Mapping):
                continue
            fusion_label = str(fus.get("fusion") or fus.get("name") or "").strip()
            g5 = str(fus.get("gene_5p") or fus.get("gene") or "").strip().upper()
            g3 = str(fus.get("gene_3p") or "").strip().upper()
            if not g5 and "-" in fusion_label:
                g5, g3 = [p.strip().upper() for p in fusion_label.split("-", 1)]
            for partner_g in (g5, g3):
                if partner_g in {"NTRK1", "NTRK2", "NTRK3"} and "NTRK_FUSIONS" not in biomarkers:
                    biomarkers["NTRK_FUSIONS"] = {"result": fusion_label or f"{partner_g} fusion", "assay": assay_label}
                elif partner_g == "RET" and "RET_FUSIONS" not in biomarkers:
                    biomarkers["RET_FUSIONS"] = {"result": fusion_label or "RET fusion", "assay": assay_label}
                elif partner_g == "NRG1" and "NRG1_FUSIONS" not in biomarkers:
                    biomarkers["NRG1_FUSIONS"] = {"result": fusion_label or "NRG1 fusion", "assay": assay_label}
            if g5:
                variants.append(
                    {
                        "gene": g5,
                        "variant": fusion_label or f"{g5}-{g3} fusion".strip("- "),
                        "consequence": "transcript_fusion",
                        "assay_type": "rna_fusion" if rna_done else var_assay,
                    }
                )
        pdl1 = meta.get("pdl1_status")
        if isinstance(pdl1, Mapping) and (pdl1.get("tps_pct") is not None or pdl1.get("cps") is not None or pdl1.get("status")):
            biomarkers.setdefault("PD_L1", dict(pdl1))
    return specimens, biomarkers, variants


def _normalize_vaf_fraction(raw_vaf: Any, raw_vaf_pct: Any = None) -> Optional[float]:
    fv = _safe_finite_float_opt(raw_vaf)
    if fv is not None:
        if 0.0 <= fv <= 1.0:
            return round(fv, 4)
        if 1.0 < fv <= 100.0:
            return round(fv / 100.0, 4)
    fp = _safe_finite_float_opt(raw_vaf_pct)
    if fp is not None and 0.0 <= fp <= 100.0:
        return round(fp / 100.0, 4)
    return None


def _variant_tokens_match(var: VerifiedVariant, cand_gene: str, cand_text: str) -> bool:
    if var.gene.strip().upper() != cand_gene.strip().upper():
        return False
    ct = (cand_text or "").strip().lower()
    if not ct:
        return True
    v_tokens = {
        t.strip().lower()
        for t in (
            var.hgvs_c,
            var.hgvs_p or "",
            var.grch38_coord,
            _format_variant_biomarker_label(var.gene, var.hgvs_p),
        )
        if t and t.strip()
    }
    if ct in v_tokens:
        return True
    for vt in v_tokens:
        if vt and (vt in ct or ct in vt):
            return True
    return False


def _enrich_verified_variants_wave3_stage2b(
    variants: Sequence[VerifiedVariant],
    *,
    raw_bundle_variant_dicts: Sequence[Mapping[str, Any]],
    scanned_vcf_records: Sequence[Any],
    ngs_pdf_metadata: Sequence[Mapping[str, Any]],
    wave1_omics_dict: Optional[Mapping[str, Any]],
) -> list[VerifiedVariant]:
    """Enrich VerifiedVariant optional fields (`vaf_tumor`, `vaf_normal`, `suspected_chip`, `germline_confirmation_indicated`)."""
    if not variants:
        return []

    chip_flags = [
        f for f in ((wave1_omics_dict or {}).get("chip_flags") or ()) if isinstance(f, Mapping)
    ]
    gct = (wave1_omics_dict or {}).get("germline_conversion_triage")
    germline_decisions = [
        d for d in ((gct or {}).get("evaluated_decisions") or ()) if isinstance(d, Mapping)
    ] if isinstance(gct, Mapping) else []

    ngs_vafs: list[tuple[str, str, float]] = []
    for meta in ngs_pdf_metadata:
        if not isinstance(meta, Mapping):
            continue
        for vv in meta.get("variant_vafs") or ():
            if not isinstance(vv, Mapping):
                continue
            g = str(vv.get("gene") or "").strip().upper()
            v_str = str(vv.get("variant") or "").strip()
            v_frac = _normalize_vaf_fraction(vv.get("vaf"), vv.get("vaf_pct"))
            if g and v_frac is not None:
                ngs_vafs.append((g, v_str, v_frac))

    enriched: list[VerifiedVariant] = []
    for var in variants:
        updates: dict[str, Any] = {}

        # 1. vaf_tumor from BAM counts, raw bundle variant dicts, VCF records, or NGS PDF VAFs
        if var.vaf_tumor is None:
            vaf_t: Optional[float] = None
            if var.bam_dna_t_alt_dp is not None and var.bam_dna_t_alt_dp[1] > 0:
                vaf_t = _normalize_vaf_fraction(var.bam_dna_t_alt_dp[0] / float(var.bam_dna_t_alt_dp[1]))
            if vaf_t is None:
                for rd in raw_bundle_variant_dicts:
                    if not isinstance(rd, Mapping):
                        continue
                    rg = str(rd.get("gene") or "").strip().upper()
                    rtxt = str(rd.get("hgvs_c") or rd.get("hgvs_p") or rd.get("variant") or rd.get("grch38_coord") or "")
                    if _variant_tokens_match(var, rg, rtxt):
                        vaf_t = _normalize_vaf_fraction(
                            rd.get("vaf_tumor") if rd.get("vaf_tumor") is not None else rd.get("vaf"),
                            rd.get("vaf_pct"),
                        )
                        if vaf_t is not None:
                            break
            if vaf_t is None:
                for rec in scanned_vcf_records:
                    rg = str(getattr(rec, "gene", "") or "").strip().upper()
                    rtxt = str(getattr(rec, "hgvs_c", None) or getattr(rec, "grch38_coord", "") or "")
                    if rg and _variant_tokens_match(var, rg, rtxt):
                        vaf_t = _normalize_vaf_fraction(
                            getattr(rec, "vaf_tumor", None)
                            if getattr(rec, "vaf_tumor", None) is not None
                            else getattr(rec, "vaf", getattr(rec, "af", None))
                        )
                        if vaf_t is not None:
                            break
            if vaf_t is None:
                for ng, nv, nfrac in ngs_vafs:
                    if _variant_tokens_match(var, ng, nv):
                        vaf_t = nfrac
                        break
            if vaf_t is not None:
                updates["vaf_tumor"] = vaf_t

        # 2. vaf_normal from BAM counts or raw bundle variant dicts
        if var.vaf_normal is None:
            vaf_n: Optional[float] = None
            if var.bam_dna_n_alt_dp is not None and var.bam_dna_n_alt_dp[1] > 0:
                vaf_n = _normalize_vaf_fraction(var.bam_dna_n_alt_dp[0] / float(var.bam_dna_n_alt_dp[1]))
            if vaf_n is None:
                for rd in raw_bundle_variant_dicts:
                    if not isinstance(rd, Mapping):
                        continue
                    rg = str(rd.get("gene") or "").strip().upper()
                    rtxt = str(rd.get("hgvs_c") or rd.get("hgvs_p") or rd.get("variant") or rd.get("grch38_coord") or "")
                    if _variant_tokens_match(var, rg, rtxt):
                        vaf_n = _normalize_vaf_fraction(
                            rd.get("vaf_normal")
                            if rd.get("vaf_normal") is not None
                            else rd.get("matched_normal_vaf")
                        )
                        if vaf_n is not None:
                            break
            if vaf_n is not None:
                updates["vaf_normal"] = vaf_n

        # 3. suspected_chip from Stage 2B CHIP forensics
        if var.suspected_chip is None:
            for flg in chip_flags:
                fg = str(flg.get("gene") or flg.get("target_entity") or "").strip().upper()
                floc = str(flg.get("locus_or_variant") or "").strip()
                if fg and _variant_tokens_match(var, fg, floc):
                    updates["suspected_chip"] = True
                    break

        # 4. germline_confirmation_indicated from Stage 2B ESMO germline conversion triage
        if var.germline_confirmation_indicated is None:
            for dec in germline_decisions:
                dg = str(dec.get("gene") or "").strip().upper()
                dvar = str(dec.get("variant") or "").strip()
                if dg and _variant_tokens_match(var, dg, dvar):
                    st = str(dec.get("status") or "").strip().upper()
                    if st == "INDICATED":
                        updates["germline_confirmation_indicated"] = True
                        break
                    if st == "SUPPRESSED":
                        updates["germline_confirmation_indicated"] = False
                        break

        enriched.append(var.model_copy(update=updates) if updates else var)
    return enriched


def _resolve_stage6b_response_assessments(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
) -> Optional[list[Any]]:
    """Resolve serial response assessments for Stage 6B clean-room recomputation."""
    raw_bundle_ra = bundle.get("response_assessments")
    if isinstance(raw_bundle_ra, Sequence) and not isinstance(raw_bundle_ra, (str, bytes)) and len(raw_bundle_ra) > 0:
        return list(raw_bundle_ra)
    if ledger.response_assessments:
        return list(ledger.response_assessments)
    return None


def _collect_trusted_clinical_notes_text(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
) -> str:
    """Collect trusted clinical record text (strictly excluding untrusted third-party comments)."""
    parts: list[str] = []
    bundle_notes = bundle.get("clinical_notes_text")
    if isinstance(bundle_notes, str) and bundle_notes.strip():
        parts.append(bundle_notes.strip())
    for _, txt, prov in ctx.clinical_docs:
        if prov in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} and txt and txt.strip():
            parts.append(txt.strip())
    for finding in ledger.imaging_and_pathology_findings:
        if finding.summary and finding.summary.strip():
            parts.append(finding.summary.strip())
    return "\n".join(parts)


def _extract_latest_lab_value_and_uln(
    lab_audits: Sequence[LabSeriesAudit],
    aliases: Sequence[str],
    canonical_analyte: str,
    default_uln: Optional[float] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Extract latest unit-normalized numeric value (and optional ULN ratio) from `lab_audits`."""
    alias_set = {a.strip().lower() for a in aliases}
    audit = next(
        (a for a in lab_audits if a.canonical_name.strip().lower() in alias_set),
        None,
    )
    if audit is None:
        return None, None
    dated: list[tuple[date, LabDraw]] = [
        (d.draw_date, d)
        for d in audit.all_draws
        if d.value_num is not None and not isinstance(d.value_num, bool) and math.isfinite(float(d.value_num))
    ]
    if not dated:
        return None, None
    dated.sort(key=lambda pair: pair[0])
    latest = dated[-1][1]
    val = float(latest.value_num)  # type: ignore[arg-type]
    unit_low = re.sub(r"\s+", "", (latest.unit_canonical or audit.unit_canonical or "").strip().lower())

    norm_val: Optional[float] = None
    if canonical_analyte in {"ANC", "Platelets"}:
        if unit_low in _THOUSAND_COUNT_UNIT_TOKENS:
            norm_val = round(val * 1000.0, 4)
        elif unit_low in _DIRECT_COUNT_UNIT_TOKENS:
            norm_val = val
    elif canonical_analyte == "Hemoglobin":
        if unit_low in {"", "g/dl", "gm/dl", "g/100ml"}:
            norm_val = val
        elif unit_low in {"g/l", "gm/l"}:
            norm_val = round(val / 10.0, 4)
    elif canonical_analyte == "Total_Bilirubin":
        if unit_low in {"", "mg/dl"}:
            norm_val = val
        elif unit_low in {"umol/l", "mcmol/l", "micromol/l", "micromoles/l"}:
            norm_val = round(val / 17.104, 4)
    elif canonical_analyte in {"AST", "ALT"}:
        if unit_low in {"", "u/l", "iu/l", "units/l"}:
            norm_val = val
    elif canonical_analyte == "eGFR":
        if unit_low in {"", "ml/min/1.73m2", "ml/min", "ml/min/1.73m^2"}:
            norm_val = val

    if norm_val is None or not math.isfinite(norm_val):
        return None, None
    ratio = round(norm_val / default_uln, 4) if (default_uln is not None and default_uln > 0.0) else None
    return norm_val, ratio


def _format_variant_biomarker_label(gene: str, hgvs_p: Optional[str]) -> str:
    """Format verified actionable variant into a clean trial-matching biomarker token (e.g. 'BRAF V600E')."""
    g = (gene or "").strip().upper()
    if not g:
        return ""
    p_raw = (hgvs_p or "").strip()
    if not p_raw:
        return g
    m3 = re.fullmatch(r"(?:p\.)?([A-Za-z]{3})(\d+)([A-Za-z]{3})", p_raw)
    if m3:
        a1 = _THREE_TO_ONE_AA.get(m3.group(1).upper())
        a2 = _THREE_TO_ONE_AA.get(m3.group(3).upper())
        if a1 and a2:
            return f"{g} {a1}{m3.group(2)}{a2}"
    m1 = re.fullmatch(r"(?:p\.)?([ACDEFGHIKLMNPQRSTVWY]\d+[ACDEFGHIKLMNPQRSTVWY])", p_raw)
    if m1:
        return f"{g} {m1.group(1)}"
    return g


def _collect_verified_actionable_biomarkers(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    case_cfg: Optional[Mapping[str, Any]],
    ctx: _PipelineRuntimeContext,
) -> list[str]:
    """Collect deduplicated verified actionable biomarkers from Stage 2B variants & pan-tumor matrix."""
    cfg_ctx = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    out: list[str] = []
    seen_low: set[str] = set()

    def _add(label: str) -> None:
        clean = " ".join((label or "").split()).strip()
        if not clean:
            return
        low = clean.lower()
        if low not in seen_low:
            seen_low.add(low)
            out.append(clean)

    for src_list in (bundle.get("actionable_biomarkers"), cfg_ctx.get("actionable_biomarkers")):
        if isinstance(src_list, Sequence) and not isinstance(src_list, (str, bytes)):
            for item in src_list:
                if isinstance(item, str):
                    _add(item)

    if isinstance(ctx.stage2b_omics_biomarkers, Mapping):
        matrix = ctx.stage2b_omics_biomarkers.get("pan_tumor_biomarker_matrix")
        if isinstance(matrix, Mapping):
            for entry in matrix.get("entries") or ():
                if not isinstance(entry, Mapping):
                    continue
                if str(entry.get("status") or "").strip().upper() == "TESTED_POSITIVE":
                    bm_id = str(entry.get("biomarker_id") or "").strip().upper()
                    mapped = _PAN_TUMOR_BIOMARKER_ID_TO_TRIAL_LABEL.get(bm_id) or str(
                        entry.get("biomarker_name") or ""
                    )
                    _add(mapped)

    for bm_entry in ledger.pan_tumor_biomarker_audit:
        if bm_entry.status == "TESTED_POSITIVE":
            bm_id = (bm_entry.biomarker_id or "").strip().upper()
            mapped = _PAN_TUMOR_BIOMARKER_ID_TO_TRIAL_LABEL.get(bm_id) or bm_entry.biomarker
            _add(mapped)

    for v in ledger.verified_variants:
        if v.verdict == "VERIFIED_ACTIONABLE":
            _add(_format_variant_biomarker_label(v.gene, v.hgvs_p))
        elif (
            v.verdict == "VERIFIED_GERMLINE_HAZARD"
            and v.gene.strip().upper() in _ACTIONABLE_GERMLINE_TRIAL_GENES
        ):
            _add(v.gene.strip().upper())

    return out


def _compact_stage2a_pharmacy_summary(
    report: Optional[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """Build a compact JSON-serializable Stage 2A pharmacy & calculator digest for packets/fact sheets."""
    if not isinstance(report, Mapping):
        return None
    calculators: dict[str, Any] = {}
    if isinstance(report.get("corrected_calcium"), Mapping):
        cc = report["corrected_calcium"]
        calculators["corrected_calcium_mg_dl"] = cc.get("corrected_calcium_mg_dl")
    if isinstance(report.get("cockcroft_gault_crcl"), Mapping):
        cg = report["cockcroft_gault_crcl"]
        calculators["cockcroft_gault_crcl_ml_min"] = cg.get("crcl_ml_min")
        calculators["renal_band"] = cg.get("renal_band")
    if isinstance(report.get("mosteller_bsa"), Mapping):
        calculators["mosteller_bsa_m2"] = report["mosteller_bsa"].get("bsa_m2")
    if isinstance(report.get("carboplatin_calvert_checks"), list) and report["carboplatin_calvert_checks"]:
        calculators["carboplatin_calvert_checks"] = [
            {
                "target_auc": c.get("target_auc"),
                "effective_gfr_ml_min": c.get("effective_gfr_ml_min"),
                "expected_dose_mg": c.get("expected_dose_mg"),
                "prescribed_dose_mg": c.get("prescribed_dose_mg"),
                "dose_deviation_exceeds_15pct": c.get("dose_deviation_exceeds_15pct"),
            }
            for c in report["carboplatin_calvert_checks"][:4]
            if isinstance(c, Mapping)
        ]
    if isinstance(report.get("nci_odwg_hepatic"), Mapping):
        odwg = report["nci_odwg_hepatic"]
        calculators["nci_odwg_hepatic_group"] = odwg.get("odwg_group")
        calculators["tbil_uln_ratio"] = odwg.get("tbil_uln_ratio")
        calculators["ast_uln_ratio"] = odwg.get("ast_uln_ratio")
    if isinstance(report.get("child_pugh"), Mapping):
        cp = report["child_pugh"]
        calculators["child_pugh_class"] = cp.get("child_pugh_class")
        calculators["child_pugh_score"] = cp.get("total_score")

    summary_flags = list(report.get("summary_flags") or ())
    discussion_cues = list(report.get("discussion_cues") or ())[:8]
    qtc_burden = report.get("qtc_burden") if isinstance(report.get("qtc_burden"), Mapping) else {}
    qtc_risk = str(qtc_burden.get("risk_level") or "LOW")
    ctcae_high = [
        {
            "analyte": ev.get("analyte"),
            "grade": ev.get("grade"),
            "direction": ev.get("direction"),
            "draw_date": ev.get("draw_date"),
        }
        for ev in (report.get("ctcae_high_grade_events") or ())[:8]
        if isinstance(ev, Mapping)
    ]
    if not calculators and not summary_flags and not ctcae_high and qtc_risk == "LOW":
        return None
    return {
        "calculators": calculators,
        "ctcae_high_grade_events": ctcae_high,
        "qtc_risk_level": qtc_risk,
        "summary_flags": summary_flags,
        "discussion_cues": discussion_cues,
    }


def _compact_stage2b_omics_summary(
    report: Optional[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """Build a compact JSON-serializable Stage 2B Wave 1 omics & pan-tumor matrix digest."""
    if not isinstance(report, Mapping):
        return None
    summary_counts = dict(report.get("summary_counts") or {})
    matrix = report.get("pan_tumor_biomarker_matrix") if isinstance(report.get("pan_tumor_biomarker_matrix"), Mapping) else {}
    pre = report.get("preanalytical_adequacy") if isinstance(report.get("preanalytical_adequacy"), Mapping) else {}
    positive_bms = [
        str(e.get("biomarker_name") or e.get("biomarker_id") or "")
        for e in (matrix.get("entries") or ())
        if isinstance(e, Mapping) and str(e.get("status") or "").upper() == "TESTED_POSITIVE"
    ]
    missing_or_inadequate = list(matrix.get("missing_or_inadequate_biomarkers") or ())
    flag_codes = [
        str(f.get("flag_code") or "")
        for f in (report.get("all_deterministic_flags") or ())
        if isinstance(f, Mapping) and f.get("flag_code")
    ]
    return {
        "summary_counts": summary_counts,
        "adequacy_status": str(pre.get("adequacy_status") or "ADEQUATE"),
        "flag_codes": flag_codes,
        "biomarkers_tested_positive": positive_bms,
        "missing_or_inadequate_biomarkers": missing_or_inadequate,
        "clinical_discussion_cues": list(report.get("clinical_discussion_cues") or ())[:8],
    }


def _resolve_stage6b_clinical_calculators(
    ctx: _PipelineRuntimeContext,
    bundle: Mapping[str, Any],
    *,
    run_dir: Optional[Path] = None,
) -> Optional[Any]:
    """Collect Stage 2A computed clinical calculators and optional bundle calculators for Stage 6B verification."""
    stage2a_calcs: Optional[Any] = ctx.stage2a_pharmacy_calculators
    if stage2a_calcs is None and run_dir is not None:
        pkt_path = run_dir / "packets" / "stage2a_pharmacy_calculators.json"
        if pkt_path.is_file():
            try:
                loaded = json.loads(pkt_path.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    stage2a_calcs = dict(loaded)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                logger.debug("Ignoring unreadable stage2a_pharmacy_calculators.json: %s", exc)

    bundle_calcs = bundle.get("clinical_calculators")
    items = [item for item in (stage2a_calcs, bundle_calcs) if item is not None]
    if not items:
        return None
    if len(items) == 1:
        return items[0]
    return items


_ELISPOT_RAW_LAB_RE = re.compile(
    r"^\s*(CD4\+|CD8\+)\s+T-?cell\s+response\s+to\s+([A-Za-z0-9_-]+)(?:\s+peptide\s+([A-Z]{6,40}))?\s+Stimulation\s+Index\s*$",
    re.IGNORECASE,
)
_RADIOLOGY_DOC_HINT_RE = re.compile(
    r"\b(?:mri|ct\b|pet|radiolog\w*|imaging|diagnosticreport|narrative_radiology|"
    r"flair|contrast|enhancement|lesion|midline\s+shift|herniation|cord\s+compression|"
    r"hemorrhage|pulmonary\s+embolism|hydrocephalus|mass\s+effect)\b",
    re.IGNORECASE,
)
_CARBOPLATIN_ORDER_NOTE_RE = re.compile(
    r"\bcarboplatin\b[^.\n]{0,90}?\bAUC\s*(\d+(?:\.\d+)?)\b[^.\n]{0,90}?\b(\d{2,4}(?:\.\d+)?)\s*mg\b"
    r"|\bcarboplatin\b[^.\n]{0,90}?\b(\d{2,4}(?:\.\d+)?)\s*mg\b[^.\n]{0,90}?\bAUC\s*(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def _extract_elispot_from_raw_labs(raw_labs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Auto-extract CD4+/CD8+ T-cell ELISPOT Stimulation Index (`SI`) series from `raw_labs`."""
    extracted: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in raw_labs:
        if not isinstance(row, Mapping):
            continue
        nm = str(row.get("test_name") or row.get("name") or "").strip()
        if not nm:
            continue
        m = _ELISPOT_RAW_LAB_RE.match(nm)
        if not m:
            continue
        subset = m.group(1).upper()
        gene_tok = m.group(2).upper()
        seq_tok = (m.group(3) or "").upper()
        target_pep = f"{gene_tok} ({seq_tok})" if seq_tok else gene_tok
        dt_val = row.get("draw_date") or row.get("date")
        si_val = _safe_finite_float_opt(row.get("value_num") if row.get("value_num") is not None else row.get("value"))
        if dt_val is None or si_val is None or si_val < 0.0:
            continue
        dt_str = str(dt_val)[:10]
        key = (dt_str, target_pep, subset)
        if key in seen:
            continue
        seen.add(key)
        cutoff = _coerce_optional_ref_bound(row.get("ref_low") if row.get("ref_low") is not None else row.get("low"))
        extracted.append(
            {
                "assay_date": dt_str,
                "target_peptide": target_pep,
                "t_cell_subset": subset,
                "stimulation_index": si_val,
                **({"positivity_cutoff": cutoff} if cutoff is not None and cutoff > 0 else {}),
            }
        )
    return extracted


def _hydrate_timeline_milestones_onto_ledger(
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
) -> dict[str, Any]:
    """Hydrate medication dose/start/hold/restart dates, surgery dates, and MRI scan dates from dated timeline entries."""
    if not ctx.timeline_entry_dates and not ctx.clinical_docs:
        return {}

    dated_events: list[tuple[date, str]] = []
    for at_str, words in ctx.timeline_entry_dates:
        d_parsed = _safe_parse_optional_date(at_str)
        if d_parsed is not None and words and words.strip():
            dated_events.append((d_parsed, words.strip()))
    for doc_id, txt, prov in ctx.clinical_docs:
        if prov not in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} or not txt:
            continue
        m_doc_dt = re.match(r"^(\d{4}-\d{2}-\d{2})\b", doc_id.strip())
        if m_doc_dt:
            d_doc = _safe_parse_optional_date(m_doc_dt.group(1))
            if d_doc is not None:
                dated_events.append((d_doc, f"{doc_id}: {txt[:400]}"))

    if not dated_events:
        return {}
    dated_events.sort(key=lambda pair: pair[0])

    updates: dict[str, Any] = {}
    if ledger.medications:
        new_meds = []
        meds_changed = False
        for med in ledger.medications:
            m_low = med.canonical_name.strip().lower()
            if len(m_low) < 4:
                new_meds.append(med)
                continue
            med_pat = re.compile(rf"\b{re.escape(m_low)}\b", re.IGNORECASE)
            start_d = med.start_date
            dose_s = med.dose_and_schedule
            holds = list(med.hold_dates)
            restarts = list(med.restart_dates)
            for ev_d, ev_txt in dated_events:
                if not med_pat.search(ev_txt):
                    continue
                ev_low = ev_txt.lower()
                if not dose_s:
                    m_dose = re.search(
                        rf"\b{re.escape(m_low)}\b[^.\n]{{0,40}}?\b(\d+(?:\.\d+)?\s*(?:mg|mcg|g)\b(?:\s*(?:daily|once\s+daily|qd|bid|tid|weekly))?)",
                        ev_txt,
                        re.IGNORECASE,
                    )
                    if m_dose:
                        dose_s = " ".join(m_dose.group(1).split())
                if any(w in ev_low for w in ("started", "initiated", "began", "commenced", "first dose", "dose 1")):
                    if start_d is None or ev_d < start_d:
                        start_d = ev_d
                if any(w in ev_low for w in ("held", "paused", "temporarily stopped", "interrupted", "on hold", "withheld")):
                    if ev_d not in holds:
                        holds.append(ev_d)
                if any(w in ev_low for w in ("restarted", "resumed", "re-initiated", "rechallenged")):
                    if ev_d not in restarts:
                        restarts.append(ev_d)
                if start_d is None and med.status in {"ACTIVE", "HELD", "COMPLETED", "OFF_EHR_ACTIVE"}:
                    start_d = ev_d
            holds.sort()
            restarts.sort()
            m_upd: dict[str, Any] = {}
            if start_d != med.start_date and (med.end_date is None or (start_d is not None and start_d <= med.end_date)):
                m_upd["start_date"] = start_d
            if dose_s != med.dose_and_schedule:
                m_upd["dose_and_schedule"] = dose_s
            if holds != list(med.hold_dates):
                m_upd["hold_dates"] = holds
            if restarts != list(med.restart_dates):
                m_upd["restart_dates"] = restarts
            if m_upd:
                new_meds.append(med.model_copy(update=m_upd))
                meds_changed = True
            else:
                new_meds.append(med)
        if meds_changed:
            updates["medications"] = new_meds

    existing_img_dates = {str(it.get("study_date") or "")[:10] for it in ctx.imaging_timeline if isinstance(it, Mapping)}
    existing_proc_dates = {str(pr.get("date") or "")[:10] for pr in ctx.ingested_procedures if isinstance(pr, Mapping)}
    for ev_d, ev_txt in dated_events:
        d_iso = ev_d.isoformat()
        ev_low = ev_txt.lower()
        if d_iso not in existing_img_dates and re.search(r"\b(?:mri|pet(?:/ct)?|ct\s+(?:chest|abdomen|pelvis|brain|head))\b", ev_low):
            mod = "MRI" if "mri" in ev_low else ("PET" if "pet" in ev_low else "CT")
            ctx.imaging_timeline.append({"study_date": d_iso, "modality": mod, "summary": ev_txt[:120]})
            existing_img_dates.add(d_iso)
        if d_iso not in existing_proc_dates and re.search(r"\b(?:resection|craniotomy|biopsy|lobectomy|colectomy|nephrectomy|mastectomy|surgery)\b", ev_low):
            m_pr = re.search(r"\b(resection|craniotomy|biopsy|lobectomy|colectomy|nephrectomy|mastectomy|surgery)\b", ev_txt, re.IGNORECASE)
            lbl = m_pr.group(1).title() if m_pr else "Procedure"
            ctx.ingested_procedures.append({"date": d_iso, "name": lbl})
            existing_proc_dates.add(d_iso)

    return updates


def _run_default_stage2a_lab_forensics(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    *,
    oncology_cfg_path: Optional[Path],
    case_cfg: Optional[Mapping[str, Any]] = None,
    run_dir: Optional[Path] = None,
) -> CaseLedger:
    """Real Stage 2A lab window, BCP/BCG analytical offset, immunomonitoring, red-flag & pharmacy/calculator forensics."""
    timeline_hydration = _hydrate_timeline_milestones_onto_ledger(ledger, ctx)
    if timeline_hydration:
        ledger = ledger.model_copy(update=timeline_hydration)

    radiology_texts: list[tuple[str, Optional[date], str]] = []
    seen_rad_ids: set[str] = set()
    for idx, item in enumerate(bundle.get("radiology_texts") or (), start=1):
        if isinstance(item, Mapping):
            rid = str(item.get("doc_id") or f"rad_{idx}")
            radiology_texts.append(
                (
                    rid,
                    _safe_parse_optional_date(item.get("date") or item.get("event_date")),
                    str(item.get("text") or ""),
                )
            )
            seen_rad_ids.add(rid)
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            rid = str(item[0])
            radiology_texts.append((rid, _safe_parse_optional_date(item[1]), str(item[2])))
            seen_rad_ids.add(rid)

    for doc_id, txt, prov in ctx.clinical_docs:
        if prov not in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} or not txt or doc_id in seen_rad_ids:
            continue
        if _RADIOLOGY_DOC_HINT_RE.search(doc_id) or _RADIOLOGY_DOC_HINT_RE.search(txt[:1500]):
            m_dt = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", f"{doc_id} {txt[:240]}")
            rad_dt = _safe_parse_optional_date(m_dt.group(1)) if m_dt else None
            radiology_texts.append((doc_id, rad_dt, txt))
            seen_rad_ids.add(doc_id)

    raw_immuno = [
        dict(row) for row in (bundle.get("raw_immunomonitoring") or ()) if isinstance(row, Mapping)
    ]
    if ctx.raw_labs:
        seen_imm_raw = {
            (str(r.get("assay_date") or "")[:10], str(r.get("target_peptide") or "").upper(), str(r.get("t_cell_subset") or "").upper())
            for r in raw_immuno
        }
        for auto_imm in _extract_elispot_from_raw_labs(ctx.raw_labs):
            ikey = (auto_imm["assay_date"], auto_imm["target_peptide"].upper(), auto_imm["t_cell_subset"].upper())
            if ikey not in seen_imm_raw:
                raw_immuno.append(auto_imm)
                seen_imm_raw.add(ikey)

    custom_sub_windows: Optional[dict[str, tuple[date, date]]] = None
    raw_sw = bundle.get("custom_sub_windows")
    if isinstance(raw_sw, Mapping):
        custom_sub_windows = {}
        for k, bounds in raw_sw.items():
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                d0 = _safe_parse_optional_date(bounds[0])
                d1 = _safe_parse_optional_date(bounds[1])
                if d0 and d1:
                    custom_sub_windows[str(k)] = (d0, d1)

    normalizer = LabNormalizer(config_path=oncology_cfg_path)
    draw_ref_bounds = (
        _build_unit_normalized_draw_ref_bounds(ctx.raw_labs, normalizer)
        if ctx.raw_labs
        else None
    )

    updated_ledger = ledger
    all_unfiltered_audits = list(ledger.lab_audits)
    filtered_audits = list(ledger.lab_audits)
    enriched_profile = ledger.patient_safety_profile
    med_peak_audit_dicts: list[dict[str, Any]] = list(ledger.medication_peak_audits)

    if ctx.normalized_labs is not None or radiology_texts or raw_immuno or ledger.imaging_and_pathology_findings:
        norm_bundle = ctx.normalized_labs or normalizer.normalize_records([])
        report = run_lab_forensics(
            norm_bundle,
            medications=ledger.medications,
            clinical_findings=ledger.imaging_and_pathology_findings,
            radiology_texts=radiology_texts,
            raw_immunomonitoring=raw_immuno,
            custom_sub_windows=custom_sub_windows,
            patient_safety_profile=ledger.patient_safety_profile,
            config_path=oncology_cfg_path,
            draw_ref_bounds=draw_ref_bounds or None,
        )

        audits_by_name = {a.canonical_name.upper(): a for a in ledger.lab_audits}
        for audit in report.lab_audits:
            audits_by_name[audit.canonical_name.upper()] = audit
        all_unfiltered_audits = list(audits_by_name.values())
        if report.medication_peak_audits:
            med_peak_audit_dicts = [a.model_dump(mode="json") for a in report.medication_peak_audits]

        immuno = list(ledger.immunomonitoring_assays)
        seen_immuno = {(a.assay_date, a.target_peptide.upper(), a.t_cell_subset) for a in immuno}
        for rec in report.immunomonitoring_assays:
            key = (rec.assay_date, rec.target_peptide.upper(), rec.t_cell_subset)
            if key not in seen_immuno:
                immuno.append(rec)
                seen_immuno.add(key)

        ruled_out = list(ledger.ruled_out)
        if report.suppress_myeloma_workup:
            _append_unique_forensic_flag(
                ctx.deterministic_forensic_flags,
                {
                    "flag_code": "ANALYTICAL_LAB_OFFSET",
                    "target_entity": "SPEP",
                    "gene": "SPEP",
                    "locus_or_variant": "albumin_globulin_cross_lab",
                    "severity": "MAJOR",
                    "reason": "Cross-lab BCP vs BCG albumin analytical offset detected; suppress false myeloma SPEP workup.",
                    "source": "stage2a_lab_forensics",
                },
            )
            if not any(
                "myeloma" in str(r.get("candidate", "")).lower() or "myeloma" in str(r.get("reason", "")).lower()
                for r in ruled_out
            ):
                ruled_out.append(
                    {
                        "candidate": "Spurious multiple myeloma SPEP workup",
                        "verdict": "FALSE_ALARM_CLEARANCE",
                        "reason": "Cross-lab BCP vs BCG albumin analytical offset detected; suppress false myeloma workup.",
                    }
                )

        enriched_profile = _enrich_safety_profile_from_ingested_evidence(
            report.patient_safety_profile,
            all_unfiltered_audits,
            ledger.verified_variants,
            ctx.clinical_docs,
            raw_labs=ctx.raw_labs,
        ) or report.patient_safety_profile
        filtered_audits = _filter_colliding_noncore_lab_audits(all_unfiltered_audits)

        updated_ledger = ledger.model_copy(
            update={
                "lab_audits": filtered_audits,
                "immunomonitoring_assays": immuno,
                "patient_safety_profile": enriched_profile,
                "ruled_out": ruled_out,
                "medication_peak_audits": med_peak_audit_dicts,
            }
        )
    else:
        enriched_profile = _enrich_safety_profile_from_ingested_evidence(
            ledger.patient_safety_profile,
            all_unfiltered_audits,
            ledger.verified_variants,
            ctx.clinical_docs,
            raw_labs=ctx.raw_labs,
        ) or ledger.patient_safety_profile
        if enriched_profile != ledger.patient_safety_profile:
            updated_ledger = ledger.model_copy(update={"patient_safety_profile": enriched_profile})

    cfg_ctx = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    demographics = _extract_patient_demographics(
        updated_ledger,
        bundle,
        case_cfg,
        vitals_summary=ctx.vitals_summary,
        ingested_demographics=ctx.ingested_patient_demographics,
    )
    meds_for_pharmacy: list[Any] = list(updated_ledger.medications)
    for extra_med in bundle.get("extra_medications") or ():
        if isinstance(extra_med, (str, Mapping)):
            meds_for_pharmacy.append(extra_med)

    supplements: list[Any] = []
    for supp_src in (cfg_ctx.get("supplements"), bundle.get("supplements")):
        if isinstance(supp_src, Sequence) and not isinstance(supp_src, (str, bytes)):
            supplements.extend(supp_src)

    carboplatin_orders: list[Mapping[str, Any]] = []
    for ord_src in (cfg_ctx.get("carboplatin_orders"), bundle.get("carboplatin_orders")):
        if isinstance(ord_src, Sequence) and not isinstance(ord_src, (str, bytes)):
            carboplatin_orders.extend(o for o in ord_src if isinstance(o, Mapping))

    documented_screenings = (
        bundle.get("documented_screenings")
        if bundle.get("documented_screenings") is not None
        else cfg_ctx.get("documented_screenings")
    )
    trusted_notes = _collect_trusted_clinical_notes_text(updated_ledger, bundle, ctx)
    if not carboplatin_orders:
        for med in updated_ledger.medications:
            if "carboplatin" in med.canonical_name.lower() and med.status in {"ACTIVE", "OFF_EHR_ACTIVE"}:
                blob_c = f"{med.canonical_name} {med.dose_and_schedule or ''} {med.source_note or ''}"
                mc = _CARBOPLATIN_ORDER_NOTE_RE.search(blob_c) or _CARBOPLATIN_ORDER_NOTE_RE.search(trusted_notes)
                if mc:
                    auc_v = float(mc.group(1) or mc.group(4))
                    mg_v = float(mc.group(2) or mc.group(3))
                    carboplatin_orders.append({"target_auc": auc_v, "prescribed_dose_mg": mg_v})
                    break

    ref_date_s2a = (
        _safe_parse_optional_date(bundle.get("reference_date") or cfg_ctx.get("reference_date"))
        or updated_ledger.coverage_manifest.captured_at_utc.date()
    )
    ongoing_rt_course = any(
        (r.start_date is not None and (r.end_date is None or r.end_date >= ref_date_s2a))
        for r in updated_ledger.prior_radiation_courses
    )
    active_radiotherapy = bool(
        bundle.get("active_radiotherapy", False)
        or cfg_ctx.get("active_radiotherapy", False)
        or ongoing_rt_course
    )
    has_bone_metastases = bool(
        bundle.get("has_bone_metastases", False) or cfg_ctx.get("has_bone_metastases", False)
    )
    eff_baseline_qtc = (
        enriched_profile.baseline_qtc_ms
        if enriched_profile is not None and enriched_profile.baseline_qtc_ms is not None
        else _safe_finite_float_opt(demographics.get("baseline_qtc_ms"))
    )

    pharm_report = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits=all_unfiltered_audits,
        medications=meds_for_pharmacy,
        supplements=supplements,
        patient_demographics=demographics,
        carboplatin_orders=carboplatin_orders,
        documented_screenings=documented_screenings,
        clinical_notes_text=trusted_notes,
        active_radiotherapy=active_radiotherapy,
        has_bone_metastases=has_bone_metastases,
        baseline_qtc_ms=eff_baseline_qtc,
        draw_ref_bounds=draw_ref_bounds or None,
        config_path=oncology_cfg_path,
    )
    pharm_dict = pharm_report.model_dump(mode="json")
    ctx.stage2a_pharmacy_calculators = pharm_dict
    compact_pharm = _compact_stage2a_pharmacy_summary(pharm_dict) or {}
    if run_dir is not None:
        atomic_write_json(
            run_dir / "packets" / "stage2a_pharmacy_calculators.json",
            redact_obj(pharm_dict),
        )

    # Wave 3B MDTB Population: enrich PatientSafetyProfile, compute serial response assessments,
    # and synthesize deterministic Stage 2A missing screening & DICOM comparability WorkupGapRecords.
    mdtb_s2a_updates = _hydrate_mdtb_records_from_sources(
        updated_ledger,
        bundle,
        case_cfg=case_cfg,
        ngs_pdf_metadata=ctx.ngs_pdf_metadata,
    )
    if mdtb_s2a_updates:
        updated_ledger = updated_ledger.model_copy(update=mdtb_s2a_updates)

    wave3_profile = _enrich_wave3_safety_profile(
        updated_ledger.patient_safety_profile,
        demographics=demographics,
        vitals_summary=ctx.vitals_summary,
        pharm_dict=pharm_dict,
        trusted_notes=trusted_notes,
        ingested_allergies=ctx.ingested_allergies,
    )
    s2a_ledger_updates: dict[str, Any] = {}
    if compact_pharm:
        s2a_ledger_updates["stage2a_pharmacy_alerts"] = compact_pharm
    if wave3_profile != updated_ledger.patient_safety_profile:
        s2a_ledger_updates["patient_safety_profile"] = wave3_profile

    if updated_ledger.lesion_measurements and not updated_ledger.response_assessments:
        raw_crit = bundle.get("response_criteria_system") or cfg_ctx.get("response_criteria_system")
        crit_override = str(raw_crit).strip() if isinstance(raw_crit, str) and raw_crit.strip() else None
        computed_ra = compute_serial_response_assessments(
            updated_ledger.lesion_measurements,
            criteria_system=crit_override,
        )
        if computed_ra:
            s2a_ledger_updates["response_assessments"] = computed_ra

    s2a_gaps = _build_stage2a_workup_gaps(
        pharm_dict,
        imaging_comparability_hints=ctx.imaging_comparability_hints,
    )
    if s2a_gaps:
        merged_s2a_gaps = _merge_workup_gaps(updated_ledger.workup_completeness_gaps, s2a_gaps)
        if len(merged_s2a_gaps) != len(updated_ledger.workup_completeness_gaps):
            s2a_ledger_updates["workup_completeness_gaps"] = merged_s2a_gaps

    if s2a_ledger_updates:
        updated_ledger = updated_ledger.model_copy(update=s2a_ledger_updates)

    return updated_ledger


def _load_bio_cache_records_for_gene(
    bio_cache_dir: Optional[Path],
    gene_query: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load optional local cached gnomAD & ClinVar records for `gene_query` inside `bio_cache_dir`."""
    gnomad_recs: list[dict[str, Any]] = []
    clinvar_recs: list[dict[str, Any]] = []
    if bio_cache_dir is None or not bio_cache_dir.is_dir():
        return gnomad_recs, clinvar_recs
    q_up = (gene_query or "").strip().upper()
    q_low = q_up.lower()
    if not q_up:
        return gnomad_recs, clinvar_recs

    gnomad_dir = bio_cache_dir / "gnomad"
    if gnomad_dir.is_dir():
        for fp in sorted(gnomad_dir.iterdir()):
            if not fp.is_file() or fp.suffix.lower() != ".json" or q_low not in fp.name.lower():
                continue
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            variant = ((raw.get("data") or {}).get("variant") if isinstance(raw, Mapping) else None) or raw
            if not isinstance(variant, Mapping):
                continue
            exome = variant.get("exome") if isinstance(variant.get("exome"), Mapping) else {}
            genome = variant.get("genome") if isinstance(variant.get("genome"), Mapping) else {}
            ac = (_safe_nonneg_int_opt(exome.get("ac")) or 0) + (
                _safe_nonneg_int_opt(genome.get("ac")) or 0
            )
            an = (_safe_nonneg_int_opt(exome.get("an")) or 0) + (
                _safe_nonneg_int_opt(genome.get("an")) or 0
            )
            hom = (_safe_nonneg_int_opt(exome.get("homozygote_count")) or 0) + (
                _safe_nonneg_int_opt(genome.get("homozygote_count")) or 0
            )
            af = (ac / an) if an > 0 else exome.get("af")
            gnomad_recs.append(
                {
                    "variant_id": str(variant.get("variant_id") or fp.stem),
                    "af": af,
                    "an": an if an > 0 else None,
                    "homozygote_count": hom,
                }
            )

    clinvar_dir = bio_cache_dir / "clinvar"
    if clinvar_dir.is_dir():
        for fp in sorted(clinvar_dir.iterdir()):
            if not fp.is_file() or fp.suffix.lower() != ".json":
                continue
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rows = raw if isinstance(raw, list) else [raw]
            for row in rows:
                if not isinstance(row, Mapping):
                    continue
                genes = [
                    str(g.get("symbol") or "").strip().upper()
                    for g in (row.get("genes") or [])
                    if isinstance(g, Mapping)
                ]
                title_up = str(row.get("title") or "").upper()
                if q_up in genes or f"({q_up})" in title_up:
                    clinvar_recs.append(dict(row))

    return gnomad_recs, clinvar_recs


def _scan_runtime_bam_forensic_flags(ctx: _PipelineRuntimeContext) -> None:
    """Scan staged `ctx.raw_bam_metrics_neutral` loci via deterministic Stage 2B/3 BAM detectors."""
    bam = ctx.raw_bam_metrics_neutral
    if not isinstance(bam, Mapping):
        return
    loci = bam.get("loci")
    if not isinstance(loci, Mapping):
        return

    def _scan_entry(locus_key: str, locus_val: Any) -> None:
        if not isinstance(locus_val, Mapping):
            return
        gene_prefix = str(locus_key).split("_", 1)[0]
        gn_recs, cv_recs = _load_bio_cache_records_for_gene(ctx.bio_cache_dir, gene_prefix)
        for flg in scan_bam_locus_forensic_flags(
            locus_key,
            locus_val,
            gnomad_records=gn_recs,
            clinvar_records=cv_recs,
        ):
            _append_unique_forensic_flag(ctx.deterministic_forensic_flags, flg.model_dump(mode="json"))

    for lk, lv in loci.items():
        if lk == "extended_loci" and isinstance(lv, Mapping):
            for xk, xv in lv.items():
                _scan_entry(str(xk), xv)
        elif lk != "expression_targets" and isinstance(lv, Mapping):
            _scan_entry(str(lk), lv)


def _resolve_stage2b_assembly_mapper(
    ctx: _PipelineRuntimeContext,
    run_dir: Optional[Path] = None,
) -> Optional[Callable[[str, int, str, str], Optional[tuple[str, int, str]]]]:
    """Return optional Ensembl GRCh37->GRCh38 liftover mapper ONLY when `live_bio_pull=True` (zero network offline)."""
    if not ctx.live_bio_pull:
        return None
    fetcher = ctx.live_fetcher
    if fetcher is None:
        if _is_no_network_mode():
            return None
        fetcher = _resolve_live_bio_fetcher(ctx, run_dir)
    if fetcher is None:
        return None

    ensembl_client = getattr(fetcher, "ensembl", None)
    if isinstance(ensembl_client, EnsemblRestClient):
        return make_ensembl_assembly_mapper(ensembl_client)
    if hasattr(fetcher, "map_assembly_coordinate") and callable(fetcher.map_assembly_coordinate):
        return make_ensembl_assembly_mapper(fetcher)
    if hasattr(fetcher, "query") and callable(fetcher.query):
        def _fetcher_assembly_mapper(
            chrom: str,
            pos_1b: int,
            source_build: str,
            target_build: str,
        ) -> Optional[tuple[str, int, str]]:
            resp = _safe_bio_query(
                fetcher,
                ctx,
                "ensembl_vep",
                f"{chrom}:{pos_1b}",
                limit=1,
                stage="stage2b",
                mode="assembly_map",
                chrom=chrom,
                pos=pos_1b,
                from_build=source_build,
                to_build=target_build,
            )
            if not isinstance(resp, Mapping) or not resp.get("mapped"):
                return None
            tgt_chrom = resp.get("target_chrom")
            tgt_pos = resp.get("target_pos")
            strand = str(resp.get("strand") or "+")
            if not tgt_chrom or tgt_pos is None:
                return None
            return (str(tgt_chrom), int(tgt_pos), strand)

        return _fetcher_assembly_mapper
    return None


def _resolve_stage2b_sequence_fetcher(
    ctx: _PipelineRuntimeContext,
    run_dir: Optional[Path] = None,
) -> Optional[Callable[[str, int, int], Optional[str]]]:
    """Return optional Ensembl target-reference sequence fetcher when `live_bio_pull=True`."""
    if not ctx.live_bio_pull:
        return None
    fetcher = ctx.live_fetcher
    if fetcher is None and not _is_no_network_mode():
        fetcher = _resolve_live_bio_fetcher(ctx, run_dir)
    if fetcher is None:
        return None
    ensembl_client = getattr(fetcher, "ensembl", None)
    if isinstance(ensembl_client, EnsemblRestClient):
        return make_ensembl_sequence_fetcher(ensembl_client)
    return None


def _candidates_from_vcf_with_optional_liftover(
    rec: Any,
    assembly_mapper: Optional[Callable[[str, int, str, str], Optional[tuple[str, int, str]]]],
    ctx: _PipelineRuntimeContext,
    *,
    target_sequence_fetcher: Optional[Callable[[str, int, int], Optional[str]]] = None,
) -> list[VariantAuditCandidate]:
    """Build `VariantAuditCandidate` list from VCF (splitting multi-allelic ALTs), preserving fail-closed `ref_base_verified`."""
    cands = candidates_from_vcf_record(rec)
    if (
        getattr(rec, "genome_build", None) == "GRCh37"
        and assembly_mapper is not None
        and any(c.grch38_coord.startswith("UNLIFTED_GRCh37:") for c in cands)
    ):
        updated_cands: list[VariantAuditCandidate] = []
        alts_list = getattr(rec, "alts", None) or [rec.alt]
        for alt_idx, c in enumerate(cands):
            if not c.grch38_coord.startswith("UNLIFTED_GRCh37:"):
                updated_cands.append(c)
                continue
            alt_allele = alts_list[alt_idx] if alt_idx < len(alts_list) else rec.alt
            try:
                lifted = liftover_coordinate(
                    rec.chrom,
                    rec.pos,
                    rec.ref,
                    alt_allele,
                    source_build="GRCh37",
                    target_build="GRCh38",
                    assembly_mapper=assembly_mapper,
                    target_sequence_fetcher=target_sequence_fetcher,
                    reanchor_minus_strand_indels=bool(target_sequence_fetcher is not None),
                )
                lifted_coord = lifted.reanchored_5prime_coord or lifted.target_coord
                updated_cands.append(
                    candidate_from_vcf_record(
                        rec,
                        alt_index=alt_idx,
                        grch38_coord=lifted_coord,
                        ref_base_verified=bool(lifted.ref_base_verified),
                    )
                )
                ctx.live_bio_audit.setdefault("liftover_ensembl_mapped", []).append(
                    {
                        "source": lifted.source_coord,
                        "target": lifted_coord,
                        "ref_base_verified": bool(lifted.ref_base_verified),
                    }
                )
                sources_set = set(ctx.live_bio_audit.get("sources_invoked") or [])
                sources_set.add("ensembl_vep")
                ctx.live_bio_audit["sources_invoked"] = sorted(sources_set)
            except Exception as exc:
                ctx.live_bio_audit.setdefault("errors", []).append(
                    {
                        "stage": "stage2b",
                        "source": "ensembl_vep_liftover",
                        "query": getattr(rec, "coord_str", str(rec)),
                        "error": redact_text(str(exc))[:240],
                    }
                )
                updated_cands.append(c)
        return updated_cands
    return cands


_STRUCTURED_NON_VCF_GENE_BLOCKLIST: frozenset[str] = frozenset(
    {
        "MSI",
        "MSS",
        "TMB",
        "PDL1",
        "PD-L1",
        "HRD",
        "LOH",
        "MGMT",
        "IHC",
        "FISH",
        "HER2",
        "ER",
        "PR",
        "KI67",
        "KI-67",
        "DNA",
        "RNA",
        "NGS",
        "WGS",
        "WES",
    }
)
_HGVS_P_EXTRACT_RE = re.compile(
    r"\b(p\.\(?[A-Za-z]{1,3}\d+[A-Za-z0-9*_=]+(?:\))?)\b"
)
_HGVS_C_EXTRACT_RE = re.compile(
    r"\b(c\.[0-9+-_*]+[ACGTdelinsdup>]+)\b",
    re.IGNORECASE,
)


_AA3_TO_AA1: dict[str, str] = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}


def _normalize_hgvs_p_key(hgvs_p: Optional[str]) -> str:
    """Normalize 3-letter/1-letter HGVS protein notation and frameshift aliases (`p.Gln144CysfsTer27` -> `p.q144fs`)."""
    if not hgvs_p:
        return ""
    s = hgvs_p.strip().replace("(", "").replace(")", "")
    for aa3, aa1 in _AA3_TO_AA1.items():
        s = re.sub(aa3, aa1, s)
    m_fs = re.fullmatch(r"(p\.[A-Za-z*]\d+)[A-Za-z*]?fs(?:\*?\d+)?", s, flags=re.IGNORECASE)
    if m_fs:
        return f"{m_fs.group(1)}fs".lower()
    return s.lower()


def _promote_non_vcf_clinical_variants(
    existing_variants: Sequence[VerifiedVariant],
    ctx: _PipelineRuntimeContext,
    *,
    germline_hazards: Sequence[str] = (),
) -> list[VerifiedVariant]:
    """Promote Tier-1 non-VCF variants from NGS PDFs, EHR `geneticResults`, and structured molecular lab results."""
    promoted: list[VerifiedVariant] = []
    covered_genes = {v.gene.strip().upper() for v in existing_variants}
    seen_sigs: set[tuple[str, str]] = set()
    for v in existing_variants:
        vg = v.gene.strip().upper()
        if v.hgvs_p:
            seen_sigs.add((vg, _normalize_hgvs_p_key(v.hgvs_p)))
        if v.hgvs_c:
            seen_sigs.add((vg, v.hgvs_c.strip().lower()))

    # Collect confirmed germline (gene, normalized_hgvs_p / hgvs_c) signatures from safety profile,
    # structured genetic results, and clinical notes so germline hazards are NEVER mislabeled as somatic.
    germline_sigs: set[tuple[str, str]] = set()

    def _register_germline_text(raw_txt: str, gene_hint: Optional[str] = None) -> None:
        if not raw_txt:
            return
        g_found = (gene_hint or "").strip().upper()
        if not g_found:
            mg = re.search(
                r"\b(?:germline|hereditary)\s+(?:likely\s+pathogenic\s+|pathogenic\s+)?([A-Z][A-Z0-9-]{1,10})\b",
                raw_txt,
                re.IGNORECASE,
            )
            if mg:
                g_found = mg.group(1).upper()
        if not g_found:
            return
        for mp_g in _HGVS_P_EXTRACT_RE.finditer(raw_txt):
            pk = _normalize_hgvs_p_key(mp_g.group(1))
            if pk:
                germline_sigs.add((g_found, pk))
        for mc_g in _HGVS_C_EXTRACT_RE.finditer(raw_txt):
            germline_sigs.add((g_found, mc_g.group(1).strip().lower()))

    for hz in germline_hazards:
        _register_germline_text(str(hz))
    for gr in ctx.structured_genetic_results:
        g_txt = str(gr.get("text") or "").strip()
        hist_txt = str(gr.get("history") or gr.get("interpretation") or "").strip()
        blob = f"{g_txt} {hist_txt}".strip()
        if re.search(r"\b(?:germline|hereditary)\b", blob, re.IGNORECASE):
            g_sym = str(gr.get("gene") or "").strip()
            if not g_sym and g_txt:
                mg = _GENE_SYMBOL_PREFIX_RE.match(g_txt)
                if mg:
                    g_sym = mg.group(1)
            _register_germline_text(blob, gene_hint=g_sym or None)
    for _, doc_txt, prov in ctx.clinical_docs:
        if prov not in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} or not doc_txt:
            continue
        for sent in re.split(r"(?:\n+|(?<=[.!?])\s+)", doc_txt):
            if re.search(r"\b(?:germline|hereditary)\b", sent, re.IGNORECASE):
                _register_germline_text(sent)

    def _consider_record(
        gene_raw: str,
        detail_text: str,
        *,
        vaf_val: Optional[float] = None,
        origin_hint: Literal["somatic", "germline", "unknown"] = "somatic",
    ) -> None:
        g = (gene_raw or "").strip().upper()
        if (
            not g
            or len(g) < 2
            or len(g) > 12
            or g in _STRUCTURED_NON_VCF_GENE_BLOCKLIST
            or re.match(r"^\d+[PQ]$", g)
            or not re.fullmatch(r"[A-Z][A-Z0-9-]{1,11}", g)
        ):
            return
        low_d = (detail_text or "").lower()
        if any(neg in low_d for neg in ("negative", "not detected", "wild-type", "wild type", "normal", "intact", "retained", "tpm (log2)")):
            return
        if any(cna_tok in low_d for cna_tok in ("amplification", "copy number", "gain", "homozygous deletion")):
            if "fusion" not in low_d:
                return
        mp = _HGVS_P_EXTRACT_RE.search(detail_text or "")
        mc = _HGVS_C_EXTRACT_RE.search(detail_text or "")
        hgvs_p = mp.group(1).replace("(", "").replace(")", "") if mp else None
        hgvs_c = mc.group(1) if mc else None
        if not hgvs_c:
            if hgvs_p:
                hgvs_c = f"clinical_report:{hgvs_p}"
            elif "frameshift" in low_d:
                hgvs_c = "clinical_report:frameshift"
            elif "fusion" in low_d:
                hgvs_c = f"clinical_report:{detail_text.strip()[:40]}"
            elif any(k in low_d for k in ("missense", "mutation", "mutant", "loss of expression", "truncat", "splice", "positive")):
                if g in covered_genes:
                    return
                hgvs_c = "clinical_report:mutation_detected"
            else:
                return
        if g in covered_genes and hgvs_c in {"clinical_report:mutation_detected", "clinical_report:frameshift"}:
            return
        sig_p = (g, _normalize_hgvs_p_key(hgvs_p)) if hgvs_p else None
        sig_c = (g, hgvs_c.strip().lower())
        if (sig_p is not None and sig_p in seen_sigs) or sig_c in seen_sigs:
            return
        if sig_p is not None:
            seen_sigs.add(sig_p)
        seen_sigs.add(sig_c)
        covered_genes.add(g)

        resolved_origin: Literal["somatic", "germline", "unknown"] = origin_hint
        if (
            resolved_origin != "germline"
            and (
                re.search(r"\b(?:germline|hereditary)\b", low_d)
                or (sig_p is not None and sig_p in germline_sigs)
                or sig_c in germline_sigs
            )
        ):
            resolved_origin = "germline"

        cand = VariantAuditCandidate(
            gene=g,
            hgvs_c=hgvs_c,
            hgvs_p=hgvs_p,
            grch38_coord=f"CLINICAL_REPORT:{g}:{hgvs_p or hgvs_c}",
            ref_base_verified=True,
            origin=resolved_origin,
            caller_filter="PASS",
            consequence=(
                "frameshift_variant"
                if "frameshift" in low_d or (hgvs_p and "fs" in hgvs_p.lower())
                else ("transcript_fusion" if "fusion" in low_d else ("missense_variant" if (hgvs_p or "missense" in low_d) else "coding_sequence_variant"))
            ),
        )
        vv, _, _ = audit_variant_candidate(cand)
        vv_updates: dict[str, Any] = {
            "evidence_tier": EpistemicTier.TIER_1_CLINICAL_RECORD,
        }
        if vaf_val is not None:
            vv_updates["vaf_tumor"] = vaf_val
        if vv.verdict == "VUS_FRONTIER_CANDIDATE" and g in {"IDH1", "IDH2", "TP53", "ATRX", "BRCA1", "BRCA2", "EGFR", "ALK", "ROS1", "BRAF", "KRAS", "PIK3CA", "ERBB2", "MET", "RET"}:
            if any(k in low_d for k in ("gain of function", "inactivating", "deleterious", "pathogenic", "frameshift", "loss of expression", "r132", "arg132", "v600", "g12", "exon 19", "l858r", "fusion")) or (hgvs_p and "fs" in hgvs_p.lower()):
                vv_updates["verdict"] = "VERIFIED_ACTIONABLE"
        promoted.append(vv.model_copy(update=vv_updates))

    for meta in ctx.ngs_pdf_metadata:
        if not isinstance(meta, Mapping):
            continue
        for vv in meta.get("variant_vafs") or ():
            if isinstance(vv, Mapping) and vv.get("gene"):
                v_frac = _normalize_vaf_fraction(vv.get("vaf"), vv.get("vaf_pct"))
                _consider_record(str(vv["gene"]), str(vv.get("variant") or "mutation"), vaf_val=v_frac)
        for fus in meta.get("fusions") or ():
            if isinstance(fus, Mapping):
                flbl = str(fus.get("fusion") or fus.get("name") or "").strip()
                g5 = str(fus.get("gene_5p") or (flbl.split("-", 1)[0] if "-" in flbl else "")).strip()
                if g5 and flbl:
                    _consider_record(g5, f"{flbl} fusion")

    for rl in ctx.raw_labs:
        if not isinstance(rl, Mapping):
            continue
        nm = str(rl.get("test_name") or rl.get("name") or "").strip()
        val_s = str(rl.get("value") if rl.get("value") is not None else "").strip()
        if not nm:
            continue
        m_vaf_nm = re.match(r"^([A-Z][A-Z0-9-]{1,10})\s+(p\.[A-Za-z0-9*_]+)", nm)
        if m_vaf_nm:
            unit_s = str(rl.get("unit") or "").strip()
            vnum = _safe_finite_float_opt(rl.get("value_num") if rl.get("value_num") is not None else rl.get("value"))
            vaf_f = _normalize_vaf_fraction(None, vnum) if unit_s == "%" and vnum is not None else None
            _consider_record(m_vaf_nm.group(1), f"{m_vaf_nm.group(2)} missense mutation", vaf_val=vaf_f)
        elif re.fullmatch(r"[A-Z][A-Z0-9-]{1,10}", nm) and val_s and any(
            k in val_s.lower() for k in ("p.", "c.", "mutation", "loss of expression")
        ):
            _consider_record(nm, val_s)

    for gr in ctx.structured_genetic_results:
        g_txt = str(gr.get("text") or "").strip()
        hist_txt = str(gr.get("history") or gr.get("interpretation") or "").strip()
        g_sym = str(gr.get("gene") or "").strip()
        if not g_sym and g_txt:
            mg = _GENE_SYMBOL_PREFIX_RE.match(g_txt)
            if mg:
                g_sym = mg.group(1)
        if g_sym:
            orig_h: Literal["somatic", "germline", "unknown"] = (
                "germline" if re.search(r"\b(?:germline|hereditary)\b", f"{g_txt} {hist_txt}", re.IGNORECASE) else "somatic"
            )
            _consider_record(g_sym, f"{g_txt} {hist_txt}".strip(), origin_hint=orig_h)

    # Drop generic bare-gene placeholders (`hgvs_p is None`) whenever a specific variant exists for the same gene
    genes_with_specific = {
        v.gene.strip().upper()
        for v in (*existing_variants, *promoted)
        if v.hgvs_p is not None
        or (
            v.hgvs_c
            and v.hgvs_c not in {"clinical_report:mutation_detected", "clinical_report:frameshift"}
        )
    }
    filtered_promoted = [
        v
        for v in promoted
        if not (
            v.hgvs_p is None
            and v.hgvs_c in {"clinical_report:mutation_detected", "clinical_report:frameshift"}
            and v.gene.strip().upper() in genes_with_specific
        )
    ]
    return filtered_promoted


def _reconcile_pan_tumor_audit_with_structured_labs(
    pan_tumor_audit: list[PanTumorBiomarkerEntry],
    *,
    ctx: _PipelineRuntimeContext,
    trusted_notes: str,
) -> list[PanTumorBiomarkerEntry]:
    """Ensure structured `raw_labs`/`ngs_pdf_metadata` MSS/TMB calls never lose to unverified `(notes)` regex hits, and flag multi-report TMB discordance."""
    structured_mss_values: list[str] = []
    structured_tmb_values: list[float] = []
    for rl in ctx.raw_labs:
        if not isinstance(rl, Mapping):
            continue
        nm_l = str(rl.get("test_name") or rl.get("name") or "").strip().lower()
        val_s = str(rl.get("value") if rl.get("value") is not None else rl.get("value_num") or "").strip()
        if not nm_l or not val_s:
            continue
        if "microsatellite" in nm_l or nm_l == "msi":
            if any(k in val_s.lower() for k in ("stable", "mss")) and "high" not in val_s.lower():
                structured_mss_values.append(val_s)
        elif "tumor mutational burden" in nm_l or nm_l in {"tmb", "tmb (mutations/mb)"}:
            fv = _safe_finite_float_opt(rl.get("value_num") if rl.get("value_num") is not None else rl.get("value"))
            if fv is not None and 0.0 <= fv <= 500.0:
                structured_tmb_values.append(round(fv, 2))
    for meta in ctx.ngs_pdf_metadata:
        if not isinstance(meta, Mapping):
            continue
        fv = _safe_finite_float_opt(meta.get("tmb_mut_per_mb"))
        if fv is not None and 0.0 <= fv <= 500.0:
            structured_tmb_values.append(round(fv, 2))

    note_tmb_values: list[float] = []
    if trusted_notes:
        for mt in re.finditer(r"\bTMB(?:\s*(?:is|was|=|:|of))?\s*(\d+(?:\.\d+)?)\s*(?:mut(?:ations)?\s*/\s*(?:Mb|megabase))\b", trusted_notes, re.IGNORECASE):
            fv = _safe_finite_float_opt(mt.group(1))
            if fv is not None and 0.0 <= fv <= 500.0:
                note_tmb_values.append(round(fv, 2))

    all_distinct_tmbs = sorted(set([*structured_tmb_values, *note_tmb_values]))
    has_tmb_discordance = len(all_distinct_tmbs) >= 2 and (max(all_distinct_tmbs) - min(all_distinct_tmbs) >= 2.0)
    if has_tmb_discordance:
        tmb_list_s = " vs ".join(f"{v:g} mut/Mb" for v in all_distinct_tmbs[:4])
        _append_unique_forensic_flag(
            ctx.deterministic_forensic_flags,
            {
                "flag_code": "MULTI_REPORT_TMB_DISCORDANCE",
                "gene": "TMB",
                "target_entity": "TMB",
                "locus_or_variant": tmb_list_s,
                "severity": "MODERATE",
                "summary": f"Multi-report TMB discordance detected across clinical assays ({tmb_list_s}); reconcile panel size/filtering before immunotherapy triage.",
                "source": "stage2b_tmb_reconciliation",
            },
        )

    reconciled: list[PanTumorBiomarkerEntry] = []
    for entry in pan_tumor_audit:
        bm_id = (entry.biomarker_id or entry.biomarker).strip().upper()
        assay_l = (entry.assay_used or "").lower()
        if bm_id == "MSI_H_DMMR" and structured_mss_values and ("note" in assay_l or entry.status == "TESTED_POSITIVE"):
            if "note" in assay_l or not entry.assay_used:
                mss_lbl = structured_mss_values[-1]
                reconciled.append(
                    entry.model_copy(
                        update={
                            "status": "TESTED_NEGATIVE",
                            "assay_used": "structured_clinical_lab",
                            "observed_value": mss_lbl,
                            "result_summary": f"Structured clinical laboratory record reports {mss_lbl} (superseding unverified free-text note mention).",
                        }
                    )
                )
                continue
        if bm_id == "TMB_H" and structured_tmb_values:
            max_tmb = max(all_distinct_tmbs) if all_distinct_tmbs else max(structured_tmb_values)
            tmb_obs = (
                " vs ".join(f"{v:g} mut/Mb" for v in all_distinct_tmbs[:3])
                if has_tmb_discordance
                else f"{structured_tmb_values[-1]:g} mut/Mb"
            )
            new_status = entry.status
            if "note" in assay_l or entry.status == "NOT_TESTED":
                new_status = "TESTED_POSITIVE" if max_tmb >= 10.0 else "TESTED_NEGATIVE"
            disc_note = (
                f" Multi-report TMB discordance ({tmb_obs}) requires assay denominator review."
                if has_tmb_discordance
                else ""
            )
            reconciled.append(
                entry.model_copy(
                    update={
                        "status": new_status,
                        "assay_used": entry.assay_used if (entry.assay_used and "note" not in assay_l) else "structured_clinical_lab",
                        "observed_value": tmb_obs,
                        "result_summary": f"TMB {tmb_obs} ({new_status}).{disc_note}".strip(),
                    }
                )
            )
            continue
        reconciled.append(entry)
    return reconciled


def _run_default_stage2b_omics_forensics(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    *,
    oncology_cfg_path: Optional[Path] = None,
    case_cfg: Optional[Mapping[str, Any]] = None,
    run_dir: Optional[Path] = None,
) -> CaseLedger:
    """Real Stage 2B VCF/Mutect2/ClinGen/CNV-vs-RNA/UniProt/BAM & Wave 1 omics/biomarker forensics."""
    _scan_runtime_bam_forensic_flags(ctx)
    assembly_mapper = _resolve_stage2b_assembly_mapper(ctx, run_dir)
    seq_fetcher = _resolve_stage2b_sequence_fetcher(ctx, run_dir)

    variant_candidates: list[VariantAuditCandidate] = []
    raw_bundle_variant_dicts: list[dict[str, Any]] = []
    for rec in ctx.scanned_vcf_records:
        variant_candidates.extend(
            _candidates_from_vcf_with_optional_liftover(
                rec,
                assembly_mapper,
                ctx,
                target_sequence_fetcher=seq_fetcher,
            )
        )

    vcf_text = bundle.get("vcf_text")
    if isinstance(vcf_text, str) and vcf_text.strip():
        parsed_vcf = parse_vcf_text(vcf_text, source_path="offline_bundle.vcf")
        for rec in parsed_vcf.variants:
            variant_candidates.extend(
                _candidates_from_vcf_with_optional_liftover(
                    rec,
                    assembly_mapper,
                    ctx,
                    target_sequence_fetcher=seq_fetcher,
                )
            )

    for raw_v in bundle.get("variants") or ():
        if isinstance(raw_v, VariantAuditCandidate):
            variant_candidates.append(raw_v)
        elif isinstance(raw_v, Mapping):
            raw_copy = dict(raw_v)
            if (
                assembly_mapper is not None
                and raw_copy.get("grch37_coord")
                and (
                    not raw_copy.get("grch38_coord")
                    or str(raw_copy.get("grch38_coord")).startswith("UNLIFTED_GRCh37:")
                )
            ):
                m_37 = re.fullmatch(
                    r"(?:chr)?([1-9]|1\d|2[0-2]|X|Y|M|MT):(\d+):([ACGTN]+)>([ACGTN]+)",
                    str(raw_copy["grch37_coord"]).strip(),
                    re.IGNORECASE,
                )
                if m_37:
                    try:
                        lifted = liftover_coordinate(
                            m_37.group(1),
                            int(m_37.group(2)),
                            m_37.group(3),
                            m_37.group(4),
                            source_build="GRCh37",
                            target_build="GRCh38",
                            assembly_mapper=assembly_mapper,
                            target_sequence_fetcher=seq_fetcher,
                            reanchor_minus_strand_indels=bool(seq_fetcher is not None),
                        )
                        raw_copy["grch38_coord"] = lifted.reanchored_5prime_coord or lifted.target_coord
                        raw_copy["ref_base_verified"] = bool(lifted.ref_base_verified)
                        ctx.live_bio_audit.setdefault("liftover_ensembl_mapped", []).append(
                            {
                                "source": lifted.source_coord,
                                "target": raw_copy["grch38_coord"],
                                "ref_base_verified": bool(lifted.ref_base_verified),
                            }
                        )
                        sources_set = set(ctx.live_bio_audit.get("sources_invoked") or [])
                        sources_set.add("ensembl_vep")
                        ctx.live_bio_audit["sources_invoked"] = sorted(sources_set)
                    except Exception as exc:
                        ctx.live_bio_audit.setdefault("errors", []).append(
                            {
                                "stage": "stage2b",
                                "source": "ensembl_vep_liftover",
                                "query": str(raw_copy["grch37_coord"]),
                                "error": redact_text(str(exc))[:240],
                            }
                        )
            raw_bundle_variant_dicts.append(raw_copy)
            variant_candidates.append(VariantAuditCandidate.model_validate(raw_copy))

    cnv_inputs = [
        (item if isinstance(item, CnvExpressionInput) else CnvExpressionInput.model_validate(item))
        for item in (bundle.get("cnv_expression_inputs") or ())
        if isinstance(item, (CnvExpressionInput, Mapping))
    ]
    if ctx.scanned_cnv_records and ledger.transcriptome_targets:
        seen_cnv_genes = {c.gene.strip().upper() for c in cnv_inputs}
        rna_tpm_map: dict[str, float] = {}
        for tr in ledger.transcriptome_targets:
            g_u = tr.gene.strip().upper()
            if tr.metric_unit == "TPM":
                rna_tpm_map[g_u] = float(tr.value)
            elif tr.metric_unit == "log2_TPM":
                rna_tpm_map.setdefault(g_u, round(2.0 ** float(tr.value), 4))
            elif tr.metric_unit == "log2_TPM_plus_1":
                rna_tpm_map.setdefault(g_u, round(max(0.0, (2.0 ** float(tr.value)) - 1.0), 4))
        for paired_dict in pair_cnv_records_with_rna(ctx.scanned_cnv_records, rna_tpm_by_gene=rna_tpm_map):
            if paired_dict["gene"].upper() not in seen_cnv_genes:
                try:
                    cnv_inputs.append(CnvExpressionInput.model_validate(paired_dict))
                    seen_cnv_genes.add(paired_dict["gene"].upper())
                except (ValueError, TypeError):
                    pass
    peptide_inputs = [
        (item if isinstance(item, VaccinePeptideCandidate) else VaccinePeptideCandidate.model_validate(item))
        for item in (bundle.get("vaccine_peptides") or ())
        if isinstance(item, (VaccinePeptideCandidate, Mapping))
    ]
    if not peptide_inputs and isinstance(ctx.raw_bam_metrics_neutral, Mapping):
        for raw_pep in ctx.raw_bam_metrics_neutral.get("peptide_alignment_measurements") or ():
            if not isinstance(raw_pep, Mapping):
                continue
            printed_seq = str(
                raw_pep.get("printed_sequence")
                or raw_pep.get("document_printed_sequence")
                or raw_pep.get("sequence")
                or ""
            ).strip()
            gene_val = str(raw_pep.get("gene") or "").strip()
            if gene_val and printed_seq:
                entry_no = raw_pep.get("entry_number")
                default_pid = f"{gene_val} #{entry_no}" if entry_no is not None else f"{gene_val}_pep"
                exp_mut = raw_pep.get("expected_mutation") or raw_pep.get("substitution_applied")
                try:
                    peptide_inputs.append(
                        VaccinePeptideCandidate(
                            peptide_id=str(raw_pep.get("peptide_id") or default_pid),
                            gene=gene_val,
                            printed_sequence=printed_seq,
                            uniprot_accession=(
                                str(raw_pep["uniprot_accession"]) if raw_pep.get("uniprot_accession") else None
                            ),
                            expected_mutation=str(exp_mut) if exp_mut else None,
                        )
                    )
                except (ValueError, TypeError) as exc:
                    logger.debug("Skipping malformed vaccine peptide candidate %s: %s", default_pid, exc)
                    continue

    variants = list(ledger.verified_variants)
    tx_targets = list(ledger.transcriptome_targets)
    ruled_out = list(ledger.ruled_out)
    updated_ledger = ledger

    if variant_candidates or cnv_inputs or peptide_inputs:
        live_uniprot = _resolve_live_bio_fetcher(ctx, run_dir) if (ctx.live_bio_pull and peptide_inputs) else None
        report = run_local_omics_forensics(
            variants=variant_candidates,
            cnv_expression_inputs=cnv_inputs,
            extra_transcriptome_targets=ledger.transcriptome_targets,
            vaccine_peptides=peptide_inputs,
            uniprot_fetcher=live_uniprot,
            config_path=oncology_cfg_path,
        )

        for flg in report.deterministic_forensic_flags:
            _append_unique_forensic_flag(ctx.deterministic_forensic_flags, flg.model_dump(mode="json"))
        for pa in report.peptide_audits:
            pa_dict = pa.model_dump(mode="json")
            ctx.peptide_audits.append(pa_dict)
            if pa.status != "EXACT_MATCH":
                # Store strictly neutral verbatim sequence alignment measurements (no prescriptive clinical guidance)
                raw_pep_parts = [
                    part.strip()
                    for part in (pa.discrepancy_summary or "",)
                    if part and part.strip()
                ]
                if raw_pep_parts:
                    ctx.clinical_docs.append(
                        (f"peptide_qa_{_slugify_id(pa.peptide_id)}", "\n\n".join(raw_pep_parts), "CLINICAL_RECORD")
                    )

        seen_vars = {(v.gene.upper(), v.hgvs_c, v.grch38_coord) for v in variants}
        for vv in report.verified_variants:
            key = (vv.gene.upper(), vv.hgvs_c, vv.grch38_coord)
            if key not in seen_vars:
                variants.append(vv)
                seen_vars.add(key)

        seen_tx = {(t.gene.upper(), t.source_pipeline, t.metric_unit) for t in tx_targets}
        for tr in report.transcriptome_targets:
            key = (tr.gene.upper(), tr.source_pipeline, tr.metric_unit)
            if key not in seen_tx:
                tx_targets.append(tr)
                seen_tx.add(key)

        seen_ro = {json.dumps(r, sort_keys=True) for r in ruled_out}
        for ro in report.ruled_out:
            ro_clean = {str(k): str(v) for k, v in ro.items()}
            sig = json.dumps(ro_clean, sort_keys=True)
            if sig not in seen_ro:
                ruled_out.append(ro_clean)
                seen_ro.add(sig)

        updated_ledger = ledger.model_copy(
            update={
                "verified_variants": variants,
                "transcriptome_targets": tx_targets,
                "ruled_out": ruled_out,
            }
        )

    # Promote structured Tier-1 non-VCF clinical variants (NGS PDFs, EHR geneticResults, pathology molecular rows)
    non_vcf_promoted = _promote_non_vcf_clinical_variants(
        variants,
        ctx,
        germline_hazards=ledger.patient_safety_profile.germline_predisposition_hazards,
    )
    if non_vcf_promoted:
        variants.extend(non_vcf_promoted)
        updated_ledger = updated_ledger.model_copy(update={"verified_variants": variants})

    # Wave 1 Stage 2B CHIP, ESMO Germline Conversion Triage, Pre-Analytical Adequacy & Pan-Tumor Matrix
    cfg_ctx = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    wave1_variants: list[Any] = []
    seen_w1_keys: set[tuple[str, str, str]] = set()

    def _w1_var_key(item: Any) -> tuple[str, str, str]:
        if isinstance(item, Mapping):
            gene = str(item.get("gene") or "").strip().upper()
            hgvs_c = str(item.get("hgvs_c") or item.get("variant") or "").strip()
            hgvs_p = str(item.get("hgvs_p") or item.get("grch38_coord") or "").strip()
            return (gene, hgvs_c, hgvs_p)
        gene = str(getattr(item, "gene", "") or "").strip().upper()
        hgvs_c = str(getattr(item, "hgvs_c", None) or getattr(item, "variant", "") or "").strip()
        hgvs_p = str(getattr(item, "hgvs_p", None) or getattr(item, "grch38_coord", "") or "").strip()
        return (gene, hgvs_c, hgvs_p)

    def _add_w1_variant(item: Any) -> None:
        k = _w1_var_key(item)
        if not k[0]:
            return
        if k not in seen_w1_keys:
            seen_w1_keys.add(k)
            wave1_variants.append(item)

    for key_name in ("wave1_omics_variants", "chip_variants", "germline_triage_variants"):
        for item in bundle.get(key_name) or ():
            if isinstance(item, Mapping) or hasattr(item, "gene"):
                _add_w1_variant(dict(item) if isinstance(item, Mapping) else item)
    for raw_d in raw_bundle_variant_dicts:
        _add_w1_variant(raw_d)
    for vc in variant_candidates:
        _add_w1_variant(vc)
    for vv in variants:
        _add_w1_variant(vv)

    ngs_specimens, ngs_biomarkers, ngs_variant_vafs = _derive_ngs_pdf_stage2b_inputs(
        ctx.ngs_pdf_metadata
    )
    for ngs_v in ngs_variant_vafs:
        _add_w1_variant(ngs_v)

    specimen_metadata = (
        bundle.get("specimen_metadata")
        if bundle.get("specimen_metadata") is not None
        else cfg_ctx.get("specimen_metadata")
    )
    specimens: list[Any] = []
    for spec_src in (cfg_ctx.get("specimens"), bundle.get("specimens")):
        if isinstance(spec_src, Sequence) and not isinstance(spec_src, (str, bytes)):
            specimens.extend(spec_src)
    existing_spec_ids_s2b = {
        str(s.get("specimen_id") if isinstance(s, Mapping) else getattr(s, "specimen_id", "")).strip().lower()
        for s in specimens
    }
    if specimen_metadata is not None:
        sm_id = str(
            specimen_metadata.get("specimen_id")
            if isinstance(specimen_metadata, Mapping)
            else getattr(specimen_metadata, "specimen_id", "")
        ).strip().lower()
        if sm_id:
            existing_spec_ids_s2b.add(sm_id)
    for ns in ngs_specimens:
        ns_id = str(ns.get("specimen_id") or "").strip().lower()
        if ns_id not in existing_spec_ids_s2b:
            specimens.append(ns)
            existing_spec_ids_s2b.add(ns_id)

    raw_biomarker_results = (
        bundle.get("biomarker_results")
        if bundle.get("biomarker_results") is not None
        else cfg_ctx.get("biomarker_results")
    )
    biomarker_results: Any = raw_biomarker_results
    if ngs_biomarkers:
        if raw_biomarker_results is None:
            biomarker_results = dict(ngs_biomarkers)
        elif isinstance(raw_biomarker_results, Mapping):
            merged_bm = dict(ngs_biomarkers)
            merged_bm.update(raw_biomarker_results)
            biomarker_results = merged_bm
        elif isinstance(raw_biomarker_results, Sequence) and not isinstance(raw_biomarker_results, (str, bytes)):
            biomarker_results = [
                *[
                    {"biomarker_id": k, **(dict(v) if isinstance(v, Mapping) else {"result": v})}
                    for k, v in ngs_biomarkers.items()
                ],
                *list(raw_biomarker_results),
            ]
    tumor_type = (
        str(
            bundle.get("tumor_type")
            or cfg_ctx.get("tumor_type")
            or ctx.primary_condition
            or cfg_ctx.get("diagnosis_summary")
            or ""
        ).strip()
        or None
    )
    patient_age_years = _extract_patient_age_years(updated_ledger, bundle, case_cfg)
    hereditary_or_lfs_context = bool(
        bundle.get("hereditary_or_lfs_context", False)
        or cfg_ctx.get("hereditary_or_lfs_context", False)
        or any(
            any(tok in h.lower() for tok in ("tp53", "li-fraumeni", "lfs", "hereditary"))
            for h in updated_ledger.patient_safety_profile.germline_predisposition_hazards
        )
    )
    trusted_notes = _collect_trusted_clinical_notes_text(updated_ledger, bundle, ctx)
    default_assay_type = str(
        bundle.get("default_assay_type") or cfg_ctx.get("default_assay_type") or "unknown"
    )
    matched_normal_sequenced = bool(
        bundle.get("matched_normal_sequenced", False) or cfg_ctx.get("matched_normal_sequenced", False)
    )
    reference_date = (
        bundle.get("reference_date")
        or cfg_ctx.get("reference_date")
        or updated_ledger.coverage_manifest.captured_at_utc.date()
    )

    wave1_omics_dict = run_wave1_omics_and_biomarker_forensics(
        variants=wave1_variants,
        cnv_inputs=cnv_inputs,
        specimen_metadata=specimen_metadata,
        specimens=specimens,
        biomarker_results=biomarker_results,
        tumor_type=tumor_type,
        patient_age_years=patient_age_years,
        hereditary_or_lfs_context=hereditary_or_lfs_context,
        clinical_notes_text=trusted_notes,
        default_assay_type=default_assay_type,
        matched_normal_sequenced=matched_normal_sequenced,
        reference_date=reference_date,
    )
    ctx.stage2b_omics_biomarkers = wave1_omics_dict
    for flg in wave1_omics_dict.get("all_deterministic_flags") or ():
        if isinstance(flg, Mapping):
            flg_copy = dict(flg)
            flg_copy.setdefault("source", "stage2b_wave1_omics_forensics")
            _append_unique_forensic_flag(ctx.deterministic_forensic_flags, flg_copy)
    if run_dir is not None:
        atomic_write_json(
            run_dir / "packets" / "stage2b_omics_biomarkers.json",
            redact_obj(wave1_omics_dict),
        )

    # Wave 3B Stage 2B -> CaseLedger MDTB Population:
    # 1. Enrich VerifiedVariant optional fields (vaf_tumor, vaf_normal, suspected_chip, germline_confirmation_indicated)
    s2b_updates: dict[str, Any] = {}
    if updated_ledger.verified_variants:
        enriched_vars = _enrich_verified_variants_wave3_stage2b(
            updated_ledger.verified_variants,
            raw_bundle_variant_dicts=raw_bundle_variant_dicts,
            scanned_vcf_records=ctx.scanned_vcf_records,
            ngs_pdf_metadata=ctx.ngs_pdf_metadata,
            wave1_omics_dict=wave1_omics_dict,
        )
        if enriched_vars != list(updated_ledger.verified_variants):
            s2b_updates["verified_variants"] = enriched_vars

    # 2. Ensure pathology_specimens reflects specimen_metadata / specimens / ngs_pdf_metadata
    mdtb_s2b = _hydrate_mdtb_records_from_sources(
        updated_ledger,
        bundle,
        case_cfg=case_cfg,
        ngs_pdf_metadata=ctx.ngs_pdf_metadata,
    )
    if "pathology_specimens" in mdtb_s2b:
        s2b_updates["pathology_specimens"] = mdtb_s2b["pathology_specimens"]

    # 3. Populate CaseLedger.pan_tumor_biomarker_audit via PanTumorBiomarkerEntry.from_omics_entry
    matrix_obj = (
        wave1_omics_dict.get("pan_tumor_biomarker_matrix")
        if isinstance(wave1_omics_dict, Mapping)
        and isinstance(wave1_omics_dict.get("pan_tumor_biomarker_matrix"), Mapping)
        else {}
    )
    raw_matrix_entries = [
        e for e in (matrix_obj.get("entries") or ()) if isinstance(e, Mapping)
    ]
    has_non_empty_matrix_signal = any(
        str(e.get("status") or "").strip().upper() != "NOT_TESTED" for e in raw_matrix_entries
    )
    has_oncology_note_cue = bool(
        trusted_notes
        and re.search(
            r"\b(?:cancer|carcinoma|adenocarcinoma|sarcoma|melanoma|lymphoma|leukemia|"
            r"glioma|glioblastoma|myeloma|metastat\w*|oncolog\w*|tumor|tumour|malignan\w*|neoplasm|chemotherapy|immunotherapy)\b",
            trusted_notes,
            re.IGNORECASE,
        )
    )
    has_omics_or_clinical_context = bool(
        has_non_empty_matrix_signal
        or wave1_variants
        or cnv_inputs
        or specimen_metadata is not None
        or specimens
        or biomarker_results is not None
        or ctx.ngs_pdf_metadata
        or updated_ledger.pathology_specimens
        or s2b_updates.get("pathology_specimens")
        or has_oncology_note_cue
        or tumor_type
        or updated_ledger.pan_tumor_biomarker_audit
    )
    pan_tumor_audit = list(updated_ledger.pan_tumor_biomarker_audit)
    if has_omics_or_clinical_context and raw_matrix_entries:
        seen_bm_keys = {(b.biomarker_id or b.biomarker).strip().lower() for b in pan_tumor_audit}
        for raw_bm in raw_matrix_entries:
            try:
                converted = PanTumorBiomarkerEntry.from_omics_entry(raw_bm)
            except (ValueError, TypeError) as exc:
                logger.debug("Skipping non-coercible pan_tumor_biomarker entry: %s", exc)
                continue
            bkey = (converted.biomarker_id or converted.biomarker).strip().lower()
            if bkey not in seen_bm_keys:
                pan_tumor_audit.append(converted)
                seen_bm_keys.add(bkey)
        if len(pan_tumor_audit) != len(updated_ledger.pan_tumor_biomarker_audit):
            s2b_updates["pan_tumor_biomarker_audit"] = pan_tumor_audit

    if pan_tumor_audit:
        reconciled_pan = _reconcile_pan_tumor_audit_with_structured_labs(
            pan_tumor_audit,
            ctx=ctx,
            trusted_notes=trusted_notes,
        )
        if reconciled_pan != list(updated_ledger.pan_tumor_biomarker_audit):
            pan_tumor_audit = reconciled_pan
            s2b_updates["pan_tumor_biomarker_audit"] = pan_tumor_audit

    # 4. Synthesize deterministic Stage 2B pre-analytical & pan-tumor WorkupGapRecords
    pre_status = str(
        ((wave1_omics_dict.get("preanalytical_adequacy") or {}) if isinstance(wave1_omics_dict, Mapping) else {}).get(
            "adequacy_status"
        )
        or ""
    ).upper()
    has_scarce_tissue = pre_status in {"INADEQUATE", "SUBOPTIMAL"} or any(
        (s.tumor_purity_pct is not None and s.tumor_purity_pct < 20.0)
        for s in (s2b_updates.get("pathology_specimens") or updated_ledger.pathology_specimens)
    )
    s2b_gaps = _build_stage2b_workup_gaps(
        wave1_omics_dict,
        pan_tumor_entries=pan_tumor_audit if has_omics_or_clinical_context else (),
        tumor_type=tumor_type,
        scarce_tissue=has_scarce_tissue,
    )
    if s2b_gaps:
        merged_s2b_gaps = _merge_workup_gaps(updated_ledger.workup_completeness_gaps, s2b_gaps)
        if len(merged_s2b_gaps) != len(updated_ledger.workup_completeness_gaps):
            s2b_updates["workup_completeness_gaps"] = merged_s2b_gaps

    if s2b_updates:
        updated_ledger = updated_ledger.model_copy(update=s2b_updates)

    return updated_ledger


_ONCOLOGY_PRIORITY_MED_CUES: tuple[str, ...] = (
    "olaparib", "pembrolizumab", "nivolumab", "ipilimumab", "vorasidenib", "ivosidenib",
    "olutasidenib", "osimertinib", "trastuzumab", "bevacizumab", "temozolomide", "lomustine",
    "sotorasib", "adagrasib", "dabrafenib", "trametinib", "palbociclib", "ribociclib",
    "venetoclax", "imatinib", "ibrutinib", "tarlatamab", "capmatinib", "rucaparib",
    "niraparib", "talazoparib", "atezolizumab", "durvalumab", "cetuximab", "panitumumab",
    "irinotecan", "oxaliplatin", "fluorouracil", "capecitabine", "gemcitabine", "paclitaxel",
    "carboplatin", "cisplatin", "lenvatinib", "sorafenib", "cabozantinib", "regorafenib",
)
_OTC_SUPPLEMENT_MED_CUES: tuple[str, ...] = (
    "vitamin", "folic", "folate", "pancrelipase", "creon", "zenpep", "multivitamin",
    "biotin", "calcium carbonate", "magnesium", "iron ", "ferrous", "fish oil", "omega",
    "probiotic", "melatonin",
)


def _is_oncology_drug_name(name: str) -> bool:
    low = (name or "").strip().lower()
    return any(cue in low for cue in _ONCOLOGY_PRIORITY_MED_CUES)


def _is_otc_supplement_name(name: str) -> bool:
    low = (name or "").strip().lower()
    return any(cue in low for cue in _OTC_SUPPLEMENT_MED_CUES)


def _collect_patient_medications_for_fda(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    *,
    max_meds: int = 6,
) -> list[str]:
    """Extract clean canonical patient drug names prioritizing primary oncology therapies & Rx drugs."""
    raw_candidates: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        cleaned = re.sub(r"\s*\([^)]*\)", "", (name or "").strip()).strip()
        low = cleaned.lower()
        if not cleaned or len(cleaned) < 3 or low in seen:
            return
        if any(tok in low for tok in _NON_FDA_MED_TOKENS):
            return
        if _is_otc_supplement_name(cleaned):
            return
        seen.add(low)
        raw_candidates.append(cleaned)

    for m in ledger.medications:
        if m.status == "REDACTED_PRIOR":
            continue
        _add(m.canonical_name)
    for extra in bundle.get("live_medications") or ():
        if isinstance(extra, str):
            _add(extra)

    # Sort oncology/antineoplastic therapies FIRST, then other prescription medications alphabetically
    raw_candidates.sort(key=lambda nm: (0 if _is_oncology_drug_name(nm) else 1, nm.lower()))
    return raw_candidates[:max_meds]


def _extract_faers_contingency_rows_from_live(
    faers_resp: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Extract REAL disjoint 2x2 contingency rows from live openFDA FAERS responses for `audit_faers_panel()`.

    Strictly refuses to fabricate synthetic background counts (`0.5%` / `N=100,000`):
    requires either precomputed `contingency_rows` / `faers_rows` OR real openFDA
    `total_drug_reports`, `background_total_reports`, and per-term `background_count`.
    """
    direct_rows = faers_resp.get("contingency_rows") or faers_resp.get("faers_rows")
    if isinstance(direct_rows, list) and direct_rows:
        valid_direct = [
            dict(r)
            for r in direct_rows
            if isinstance(r, Mapping)
            and (r.get("preferred_term") or r.get("pt") or r.get("term"))
            and (
                all(k in r for k in ("a", "b", "c", "d"))
                or all(k in r for k in ("a_drug_event", "b_drug_other", "c_other_event", "d_other_other"))
            )
        ]
        if valid_direct:
            return valid_direct

    raw_items = faers_resp.get("top_reactions")
    if not isinstance(raw_items, list):
        raw_items = faers_resp.get("results")
    if not isinstance(raw_items, list) or not raw_items:
        return []

    raw_total_drug = faers_resp.get("total_drug_reports")
    raw_bg_total = faers_resp.get("background_total_reports")
    has_real_totals = (
        isinstance(raw_total_drug, (int, float))
        and not isinstance(raw_total_drug, bool)
        and int(raw_total_drug) > 0
        and isinstance(raw_bg_total, (int, float))
        and not isinstance(raw_bg_total, bool)
        and int(raw_bg_total) > int(raw_total_drug)
    )
    total_drug_reports = int(raw_total_drug) if has_real_totals else 0
    background_total = int(raw_bg_total) if has_real_totals else 0

    rows: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        term = str(item.get("preferred_term") or item.get("term") or item.get("pt") or "").strip()
        if not term:
            continue
        if all(k in item for k in ("a", "b", "c", "d")):
            rows.append(
                {
                    "preferred_term": term,
                    "a": int(item["a"]),
                    "b": int(item["b"]),
                    "c": int(item["c"]),
                    "d": int(item["d"]),
                    **({"p_value": float(item["p_value"])} if item.get("p_value") is not None else {}),
                }
            )
            continue
        if all(k in item for k in ("a_drug_event", "b_drug_other", "c_other_event", "d_other_other")):
            rows.append(dict(item))
            continue

        # Only construct 2x2 table when real denominators AND real per-term background_count are present!
        if not has_real_totals:
            continue
        cnt_raw = item.get("count")
        bg_raw = item.get("background_count")
        if cnt_raw is None or bg_raw is None:
            continue
        try:
            a_cnt = max(0, int(cnt_raw))
            bg_term_cnt = max(0, int(bg_raw))
        except (TypeError, ValueError):
            continue
        b_cnt = max(0, total_drug_reports - a_cnt)
        c_cnt = max(0, bg_term_cnt - a_cnt)
        d_cnt = max(0, background_total - total_drug_reports - c_cnt)
        rows.append(
            {
                "preferred_term": term,
                "a_drug_event": a_cnt,
                "b_drug_other": b_cnt,
                "c_other_event": c_cnt,
                "d_other_other": d_cnt,
            }
        )
    return rows


def _ddi_result_richness(res: FdaDdiSeparationResult) -> int:
    return (
        len(res.clinical_pk_and_tested_negative_ddis)
        + len(res.in_vitro_enzyme_induction)
        + len(res.other_ddi_notes)
        + len(getattr(res, "victim_ddis", ()) or ())
        + len(getattr(res, "perpetrator_ddis", ()) or ())
        + len(getattr(res, "transporters_flagged", ()) or ())
    )


def _ingest_openfda_label_payload(
    label_payload: Mapping[str, Any],
    drug_name: str,
    ctx: _PipelineRuntimeContext,
) -> Optional[FdaDdiSeparationResult]:
    """Parse an openFDA drug label via `parse_fda_label_ddi()`, indexing DDI + Boxed Warning + Sec 1/4/5/7/8."""
    ddi_res = parse_fda_label_ddi(label_payload, drug_name=drug_name)
    raw_sep = label_payload.get("ddi_separation")
    if isinstance(raw_sep, Mapping):
        try:
            precomputed = FdaDdiSeparationResult.model_validate(raw_sep)
            if _ddi_result_richness(precomputed) > 0 and _ddi_result_richness(precomputed) >= _ddi_result_richness(ddi_res):
                ddi_res = precomputed
        except (ValueError, TypeError) as exc:
            logger.debug("Ignoring invalid precomputed ddi_separation for %s: %s", drug_name, exc)

    existing_names = {
        str(getattr(r, "drug_name", "")).strip().lower() for r in ctx.fda_ddi_results
    }
    if ddi_res.drug_name.strip().lower() not in existing_names:
        ctx.fda_ddi_results.append(ddi_res)

    doc_id = f"openfda_{_slugify_id(drug_name)}"
    summary_parts: list[str] = []
    for part in (
        *list(ddi_res.clinical_pk_and_tested_negative_ddis),
        *list(getattr(ddi_res, "victim_ddis", ()) or ()),
        *list(getattr(ddi_res, "perpetrator_ddis", ()) or ()),
        *list(ddi_res.in_vitro_enzyme_induction),
        *list(ddi_res.other_ddi_notes),
    ):
        p_clean = str(part).strip()
        if p_clean and p_clean not in summary_parts:
            summary_parts.append(p_clean)

    # Always index Boxed Warning + Sections 1, 4, 5, 7 (gastric pH/acid-reducing), and 8 when present on payload
    section_Source = label_payload
    if isinstance(label_payload.get("results"), list) and label_payload["results"] and isinstance(label_payload["results"][0], Mapping):
        section_Source = label_payload["results"][0]
    for field_key, sec_label in (
        ("boxed_warning", "Boxed Warning"),
        ("indications_and_usage", "Indications and Usage (Sec 1)"),
        ("contraindications", "Contraindications (Sec 4)"),
        ("warnings_and_precautions", "Warnings and Precautions (Sec 5)"),
        ("warnings", "Warnings"),
        ("gastric_ph_acid_reducing_interactions", "Gastric pH / Acid-Reducing Agent Interactions"),
        ("use_in_specific_populations", "Use in Specific Populations (Sec 8)"),
        ("pregnancy", "Pregnancy / Lactation (Sec 8)"),
        ("renal_impairment", "Renal Impairment (Sec 8)"),
        ("hepatic_impairment", "Hepatic Impairment (Sec 8)"),
    ):
        val = label_payload.get(field_key) if label_payload.get(field_key) is not None else section_Source.get(field_key)
        raw_txt = ""
        if isinstance(val, list):
            raw_txt = " ".join(str(x).strip() for x in val[:2] if str(x).strip())
        elif isinstance(val, str) and val.strip():
            raw_txt = val.strip()
        if raw_txt:
            clipped = " ".join(raw_txt.split())[:320]
            summary_parts.append(_ensure_sentence_period(f"{drug_name} FDA Label {sec_label}: {clipped}"))

    if not summary_parts:
        for field_key in ("drug_interactions", "clinical_pharmacology"):
            val = label_payload.get(field_key) if label_payload.get(field_key) is not None else section_Source.get(field_key)
            if isinstance(val, list):
                summary_parts.extend(str(x).strip()[:320] for x in val[:2] if str(x).strip())
            elif isinstance(val, str) and val.strip():
                summary_parts.append(val.strip()[:320])
    if summary_parts and not ctx.sentence_index.has_document(doc_id):
        ctx.sentence_index.index_document(
            doc_id,
            _ensure_sentence_period(" ".join(summary_parts)),
            provenance="BIO_API_GROUNDED",
        )
    return ddi_res


def _is_lcl_track_key(key: str) -> bool:
    low = (key or "").strip().lower()
    return any(marker in low for marker in _LCL_SCORE_MARKERS)


def _is_allowed_ag2_tissue_key(key: str) -> bool:
    """Allow strictly EFO:/UBERON:/consensus: keys in VerifiedVariant.ag2_tissue_scores (excluding CL:/NTR: CURIEs)."""
    k = (key or "").strip()
    if not k or _DISALLOWED_CURIE_RE.search(k):
        return False
    low = k.lower()
    return any(low.startswith(pref) for pref in _ALLOWED_AG2_TISSUE_PREFIXES)


def _partition_live_alphagenome_scores(
    resp: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    """Strictly separate UBERON/EFO/consensus tissue scores from LCL (`EFO:0002784`) scores, banning imputed_exploratory."""
    tissue_scores: dict[str, float] = {}
    lcl_scores: dict[str, float] = {}

    def _ingest_map(mapping: Any, *, force_lcl: bool = False) -> None:
        if not isinstance(mapping, Mapping):
            return
        for raw_k, raw_v in mapping.items():
            k = str(raw_k).strip()
            if not k or "imputed_exploratory" in k.lower():
                continue
            try:
                val = float(raw_v)
            except (TypeError, ValueError):
                continue
            if force_lcl or _is_lcl_track_key(k):
                if _DISALLOWED_CURIE_RE.search(k):
                    continue
                lcl_key = (
                    k
                    if any(m in k.lower() for m in _LCL_ONTOLOGY_MARKERS)
                    else f"{ALPHAGENOME_LCL_ONTOLOGY_ID}:{k}"
                )
                lcl_scores[lcl_key] = val
            elif _is_allowed_ag2_tissue_key(k):
                tissue_scores[k] = val

    _ingest_map(resp.get("ag2_tissue_scores"))
    _ingest_map(resp.get("tissue_scores"))
    _ingest_map(resp.get("scores"))
    _ingest_map(resp.get("splice_scores"))
    _ingest_map(resp.get("ag2_lcl_scores"), force_lcl=True)
    _ingest_map(resp.get("lcl_scores"), force_lcl=True)

    for track in resp.get("tracks") or ():
        if not isinstance(track, Mapping):
            continue
        ont = str(track.get("ontology_term") or track.get("ontology") or track.get("tissue") or "").strip()
        ttype = str(track.get("track_type") or track.get("output_type") or "score").strip()
        if "imputed_exploratory" in ont.lower() or "imputed_exploratory" in ttype.lower():
            continue
        raw_val = track.get("score", track.get("value"))
        if raw_val is None:
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        label = f"{ont}:{ttype}" if ont else ttype
        if _is_lcl_track_key(ont) or _is_lcl_track_key(label):
            if _DISALLOWED_CURIE_RE.search(label):
                continue
            lcl_key = (
                label
                if any(m in label.lower() for m in _LCL_ONTOLOGY_MARKERS)
                else f"{ALPHAGENOME_LCL_ONTOLOGY_ID}:{label}"
            )
            lcl_scores[lcl_key] = val
        elif _is_allowed_ag2_tissue_key(label):
            tissue_scores[label] = val

    return tissue_scores, lcl_scores


def _is_alphagenome_candidate_variant(var: VerifiedVariant) -> bool:
    """Return True if a VerifiedVariant is a GRCh38 non-coding, splice, or VUS candidate for AlphaGenome."""
    if not var.grch38_coord:
        return False
    try:
        parse_grch38_variant(var.grch38_coord, assembly="GRCh38")
    except ValueError:
        return False
    if var.verdict == "VUS_FRONTIER_CANDIDATE":
        return True
    if _NONCODING_HGVS_RE.search(var.hgvs_c or ""):
        return True
    if var.hgvs_p is None and var.verdict not in {"FALSE_POSITIVE_ARTIFACT", "BENIGN_OR_PARALOG_FILTERED"}:
        return True
    return False


def _collect_clinvar_queries(
    ledger: CaseLedger,
    case_cfg: Optional[Mapping[str, Any]],
    ctx: _PipelineRuntimeContext,
    *,
    max_queries: int = 8,
) -> list[tuple[str, Optional[int]]]:
    """Build `(query_str, optional_variant_index)` targets using strict NCBI field syntax for variants."""
    targets: list[tuple[str, Optional[int]]] = []
    seen_q: set[str] = set()
    covered_genes: set[str] = set()

    for idx, var in enumerate(ledger.verified_variants):
        if var.verdict == "FALSE_POSITIVE_ARTIFACT":
            continue
        if var.clinvar_vid and var.clinvar_vid.strip():
            q = var.clinvar_vid.strip()
        elif var.gene.strip() and var.hgvs_c.strip():
            q = f"{var.gene.strip()}[gene] AND {var.hgvs_c.strip()}"
        else:
            continue
        if q.lower() not in seen_q:
            seen_q.add(q.lower())
            targets.append((q, idx))
            covered_genes.add(var.gene.upper())

    patient_ctx = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    watchlists = patient_ctx.get("watchlists") if isinstance(patient_ctx.get("watchlists"), Mapping) else {}
    extra_genes: list[str] = []
    for wl_key in ("germline_hazards", "pgx_fallback_genes", "somatic_drivers"):
        for g in watchlists.get(wl_key) or ():
            if isinstance(g, str) and g.strip():
                extra_genes.append(g.strip().upper())
    for g in ctx.genetic_markers:
        if g.strip():
            extra_genes.append(g.strip().upper())

    for gene in extra_genes:
        if len(targets) >= max_queries:
            break
        if gene in covered_genes or gene.lower() in seen_q:
            continue
        seen_q.add(gene.lower())
        covered_genes.add(gene)
        targets.append((gene, None))

    return targets[:max_queries]


def _clinvar_record_matches_variant(
    var: VerifiedVariant,
    rec: Mapping[str, Any],
) -> bool:
    """Strictly verify a ClinVar record matches `var` by exact VID OR exact gene + token-boundary HGVS c."""
    rec_vid = str(rec.get("variation_id") or rec.get("vid") or "").strip()
    if var.clinvar_vid and var.clinvar_vid.strip():
        return bool(rec_vid) and rec_vid == var.clinvar_vid.strip()

    var_gene = var.gene.strip().upper()
    var_hgvs_c = (var.hgvs_c or "").strip()
    if not var_gene or not var_hgvs_c:
        return False

    rec_title = str(rec.get("title") or "").strip()
    rec_genes: set[str] = set()
    for g in rec.get("genes") or []:
        sym = str(g.get("symbol") or "").strip().upper() if isinstance(g, Mapping) else str(g or "").strip().upper()
        if sym:
            rec_genes.add(sym)

    if rec_genes:
        if var_gene not in rec_genes:
            return False
    else:
        gene_pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(var_gene)}(?![A-Za-z0-9_])", re.IGNORECASE)
        if not gene_pat.search(rec_title):
            return False

    rec_hgvs = str(rec.get("hgvs_c") or "").strip()
    if rec_hgvs and rec_hgvs.lower() == var_hgvs_c.lower():
        return True

    hgvs_pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(var_hgvs_c)}(?![A-Za-z0-9_>])", re.IGNORECASE)
    return bool(hgvs_pat.search(rec_title))


def _enrich_variant_from_clinvar_record(
    var: VerifiedVariant,
    rec: Mapping[str, Any],
) -> VerifiedVariant:
    """Enrich a `VerifiedVariant` safely with live NCBI ClinVar annotation without violating invariants."""
    updates: dict[str, Any] = {}
    vid = str(rec.get("variation_id") or rec.get("vid") or "").strip()
    if vid and not var.clinvar_vid:
        updates["clinvar_vid"] = vid

    sig = str(rec.get("clinical_significance") or "").strip()
    stars_raw = rec.get("review_stars")
    stars: Optional[int] = None
    if stars_raw is not None:
        try:
            stars = max(0, min(4, int(stars_raw)))
        except (TypeError, ValueError):
            stars = None

    if sig and (not var.clinvar_sig or (stars is not None and (var.clinvar_review_stars or 0) < stars)):
        updates["clinvar_sig"] = sig
    if stars is not None and (var.clinvar_review_stars is None or stars > var.clinvar_review_stars):
        updates["clinvar_review_stars"] = stars

    overrides = bool(rec.get("overrides_automated_warning")) or (
        bool(rec.get("clingen_expert_panel")) and any(tok in sig.lower() for tok in ("benign", "likely benign"))
    )
    if overrides and not var.clingen_expert_override:
        updates["clingen_expert_override"] = True

    if not updates:
        return var
    return var.model_copy(update=updates)


def _infer_ag2_locus_category(hgvs_c: str, consequence: str = "") -> str:
    h = (hgvs_c or "").strip().lower()
    c = (consequence or "").strip().lower()
    if "5_prime_utr" in c or re.search(r"c\.-\d+", h) or "5'utr" in h or "5utr" in h:
        return "5prime_utr"
    if "3_prime_utr" in c or re.search(r"c\.\*\d+", h) or "3'utr" in h or "3utr" in h:
        return "3prime_utr"
    if "promoter" in c or "promoter" in h:
        return "promoter"
    if "splice_acceptor" in c or "splice_donor" in c or re.search(r"[+-][12](?![0-9])", h):
        return "canonical_splice"
    if "splice_region" in c or re.search(r"[+-][3-8](?![0-9])", h):
        return "near_splice"
    return "deep_intronic"


def _run_stage3a_alphagenome_vus_funnel(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    *,
    run_dir: Optional[Path] = None,
    fetcher: Optional[Any] = None,
    vep_meta_by_gene: Optional[Mapping[str, Mapping[str, Any]]] = None,
    fetched_lcl_tpm_by_gene: Optional[Mapping[str, float]] = None,
) -> CaseLedger:
    """Run Phase 2 AlphaGenome 2 non-coding/splice VUS funnel after live VEP/gnomAD/GTEx enrichment."""
    raw_cands = bundle.get("alphagenome_vus_candidates")
    cands: list[Any] = list(raw_cands) if isinstance(raw_cands, list) else []
    vep_lookup = vep_meta_by_gene or {}

    if not cands and bool(bundle.get("run_alphagenome_funnel")):
        for var in ledger.verified_variants:
            if not _is_alphagenome_candidate_variant(var):
                continue
            v_meta = vep_lookup.get(var.gene.strip().upper(), {})
            raw_strand = str(v_meta.get("strand") or "+").strip()
            gene_strand = "-" if raw_strand in {"-", "-1"} else "+"
            locus_cat = _infer_ag2_locus_category(var.hgvs_c, str(v_meta.get("consequence") or ""))
            max_af = var.gnomad_max_pop_af if var.gnomad_max_pop_af is not None else var.gnomad_af
            cands.append(
                {
                    "candidate_id": f"{var.gene}:{var.grch38_coord}",
                    "gene": var.gene,
                    "variant_grch38": var.grch38_coord,
                    "gene_strand": gene_strand,
                    "locus_category": locus_cat,
                    "origin": var.origin,
                    **({"gnomad_max_pop_af": float(max_af)} if max_af is not None else {}),
                    "ag2_tissue_scores": dict(var.ag2_tissue_scores),
                    "ag2_lcl_scores": dict(var.ag2_lcl_scores),
                    "non_commercial_ack": True,
                }
            )

    if not cands:
        return ledger

    scorer = bundle.get("alphagenome_vus_scorer")
    if scorer is None and fetcher is not None:
        ag_client = getattr(fetcher, "alphagenome", None)
        if callable(ag_client):
            scorer = ag_client
        elif hasattr(fetcher, "query") and callable(fetcher.query):
            diag_ontologies = _resolve_alphagenome_ontology_terms(ctx.primary_condition)

            def _live_ag2_scorer(cand_obj: Any) -> tuple[dict[str, float], dict[str, float]]:
                coord_q = getattr(cand_obj, "variant_grch38", None) or (
                    cand_obj.get("variant_grch38") if isinstance(cand_obj, Mapping) else ""
                )
                resp = _safe_bio_query(
                    fetcher,
                    ctx,
                    "alphagenome",
                    str(coord_q),
                    limit=1,
                    stage="stage3a",
                    assembly="GRCh38",
                    include_lcl_proxy=True,
                    ontology_terms=diag_ontologies,
                )
                if not resp:
                    return {}, {}
                return _partition_live_alphagenome_scores(resp)

            scorer = _live_ag2_scorer

    calibration_path = bundle.get("alphagenome_calibration_path")
    merged_lcl_tpm: dict[str, float] = {}
    if isinstance(fetched_lcl_tpm_by_gene, Mapping):
        for gk, gv in fetched_lcl_tpm_by_gene.items():
            fv = _safe_finite_float_opt(gv)
            if fv is not None:
                merged_lcl_tpm[str(gk).strip().upper()] = fv
    if isinstance(bundle.get("alphagenome_lcl_tpm_by_gene"), Mapping):
        for gk, gv in bundle["alphagenome_lcl_tpm_by_gene"].items():
            fv = _safe_finite_float_opt(gv)
            if fv is not None:
                merged_lcl_tpm[str(gk).strip().upper()] = fv
    lcl_tpm_by_gene = merged_lcl_tpm or None
    require_ack = bool(bundle.get("alphagenome_require_non_commercial_ack", True))

    ag2_report: AlphaGenomeFunnelReport = run_alphagenome_vus_funnel(
        cands,
        scorer=scorer,
        calibration_path=calibration_path,
        lcl_tpm_by_gene=lcl_tpm_by_gene,
        require_non_commercial_ack=require_ack,
    )

    safe_report_dict = redact_obj(ag2_report.model_dump(mode="json"))
    ctx.alphagenome_funnel_report = safe_report_dict
    if run_dir is not None:
        atomic_write_json(
            run_dir / "state" / "alphagenome_funnel_report.json",
            safe_report_dict,
        )

    variants = list(ledger.verified_variants)
    ruled_out = list(ledger.ruled_out)
    provenances = list(ledger.provenance_attributions)

    var_idx_by_coord: dict[str, int] = {}
    for idx, v in enumerate(variants):
        try:
            _, _, _, _, canonical = parse_grch38_variant(v.grch38_coord, assembly="GRCh38")
            var_idx_by_coord[canonical.upper()] = idx
        except ValueError:
            var_idx_by_coord[v.grch38_coord.strip().upper()] = idx

    for res in ag2_report.prioritized_candidates:
        tissue_clean: dict[str, float] = {
            k: float(v)
            for k, v in res.ag2_tissue_scores.items()
            if _is_allowed_ag2_tissue_key(k) and "imputed_exploratory" not in k.lower()
        }
        lcl_clean: dict[str, float] = {}
        for k, v in res.ag2_lcl_scores.items():
            if "imputed_exploratory" in k.lower() or _DISALLOWED_CURIE_RE.search(k):
                continue
            lcl_key = (
                k
                if ALPHAGENOME_LCL_ONTOLOGY_ID.lower() in k.lower()
                else f"{ALPHAGENOME_LCL_ONTOLOGY_ID}:{k}"
            )
            lcl_clean[lcl_key] = float(v)

        coord_key = res.variant_grch38.strip().upper()
        res_origin: Any = getattr(res, "origin", "germline")
        if res_origin not in {"somatic", "germline", "unknown"}:
            res_origin = "germline"
        if coord_key in var_idx_by_coord:
            cur = variants[var_idx_by_coord[coord_key]]
            variants[var_idx_by_coord[coord_key]] = cur.model_copy(
                update={
                    "ag2_tissue_scores": {**cur.ag2_tissue_scores, **tissue_clean},
                    "ag2_lcl_scores": {**cur.ag2_lcl_scores, **lcl_clean},
                }
            )
        else:
            variants.append(
                VerifiedVariant(
                    gene=res.gene.strip().upper(),
                    hgvs_c=f"n.{res.locus_category}",
                    hgvs_p=None,
                    grch38_coord=res.variant_grch38,
                    ref_base_verified=True,
                    origin=res_origin,
                    caller_filter="PASS",
                    ag2_tissue_scores=tissue_clean,
                    ag2_lcl_scores=lcl_clean,
                    evidence_tier=EpistemicTier.TIER_4_IN_SILICO,
                    verdict="VUS_FRONTIER_CANDIDATE",
                )
            )
            var_idx_by_coord[coord_key] = len(variants) - 1

        doc_id = f"alphagenome_funnel:{_slugify_id(res.candidate_id)}"
        if not ctx.sentence_index.has_document(doc_id):
            ctx.sentence_index.index_document(
                doc_id,
                _ensure_sentence_period(
                    f"AlphaGenome 2 VUS funnel prioritized {res.gene} ({res.variant_grch38}, "
                    f"category={res.locus_category}, assay_route={res.assay_route or 'UNASSIGNED'}, "
                    f"atlas={res.atlas_url}) under non-commercial research terms ({ALPHAGENOME_TERMS_URL})"
                ),
                provenance="BIO_API_GROUNDED",
            )

    seen_ro = {json.dumps(r, sort_keys=True) for r in ruled_out}
    for rej in ag2_report.rejected_candidates:
        is_unassessable_translational = bool(
            getattr(rej, "exclude_from_benign_ruled_out", False)
            or getattr(rej, "modality_classification", "") == "UNASSESSABLE_TRANSLATIONAL_MODALITY"
        )
        rej_verdict = (
            "UNASSESSABLE_TRANSLATIONAL_MODALITY"
            if is_unassessable_translational
            else "REJECTED_ALPHAGENOME_FUNNEL"
        )
        rej_reason = "; ".join(rej.rejection_reasons) or (
            "5'UTR translational uORF/IRE modality is unassessable by transcriptional/splicing tracks (not benign)"
            if is_unassessable_translational
            else "Rejected by AlphaGenome 2 Stage 1 guard"
        )
        rej_doc_id = f"alphagenome_funnel_rejected:{_slugify_id(rej.candidate_id)}"
        if not ctx.sentence_index.has_document(rej_doc_id):
            ctx.sentence_index.index_document(
                rej_doc_id,
                _ensure_sentence_period(
                    f"AlphaGenome 2 VUS funnel evaluated {rej.gene} ({rej.variant_grch38}, "
                    f"category={rej.locus_category}) with disposition {rej_verdict}: {rej_reason}"
                ),
                provenance="BIO_API_GROUNDED",
            )
        ro_entry = {
            "candidate": f"{rej.gene} {rej.variant_grch38} (AlphaGenome 2 VUS)",
            "verdict": rej_verdict,
            "reason": rej_reason,
        }
        sig = json.dumps(ro_entry, sort_keys=True)
        if sig not in seen_ro:
            ruled_out.append(ro_entry)
            seen_ro.add(sig)

    # Strictly enforce mandatory non-commercial terms ProvenanceAttribution whenever AG2 funnel runs
    if not any(ALPHAGENOME_TERMS_URL in p.license_or_terms_url for p in provenances):
        provenances.append(
            ProvenanceAttribution(
                database_name="Google DeepMind AlphaGenome 2",
                version_or_snapshot_date=date.today().isoformat(),
                license_or_terms_url=ALPHAGENOME_TERMS_URL,
                disclaimer_text=ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
            )
        )

    return ledger.model_copy(
        update={
            "verified_variants": variants,
            "ruled_out": ruled_out,
            "provenance_attributions": provenances,
        }
    )


def _is_oncokb_configured(fetcher: Any) -> bool:
    """Return True ONLY when `ONCOKB_API_KEY` is configured on `fetcher` or active environment."""
    okb_client = getattr(fetcher, "oncokb", None)
    if okb_client is not None and hasattr(okb_client, "is_enabled"):
        return bool(okb_client.is_enabled)
    store = getattr(fetcher, "credential_store", None)
    if store is not None and hasattr(store, "get_key"):
        return bool(store.get_key("ONCOKB_API_KEY"))
    if hasattr(fetcher, "oncokb_enabled"):
        return bool(fetcher.oncokb_enabled)
    return bool(os.environ.get("ONCOKB_API_KEY", "").strip())


def _collect_stage3a_pgx_targets(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    case_cfg: Optional[Mapping[str, Any]],
    ctx: _PipelineRuntimeContext,
    *,
    max_targets: int = 4,
) -> list[tuple[str, Optional[str]]]:
    """Collect deduplicated `(gene, optional_drug)` PGx targets for CPIC & ClinPGx grounding."""
    meds_low = [m.lower() for m in _collect_patient_medications_for_fda(ledger, bundle, max_meds=8)]
    known_pgx_genes = set(CPIC_LEVEL_A_FALLBACK_TABLE.keys()) | set(CPIC_PGX_TABLE.keys())

    def _match_drug_for_gene(sym: str) -> Optional[str]:
        rich = CPIC_LEVEL_A_FALLBACK_TABLE.get(sym)
        substrates = [str(d).lower() for d in (rich.get("drugs") or ())] if rich else []
        if not substrates and sym in CPIC_PGX_TABLE:
            substrates = [str(d).lower() for d in (CPIC_PGX_TABLE[sym].get("key_substrates") or ())]
        for med in meds_low:
            if len(med) < 3:
                continue
            for sub in substrates:
                if len(sub) >= 3 and (sub in med or med in sub):
                    return med
        return None

    targets: list[tuple[str, Optional[str]]] = []
    seen_genes: set[str] = set()

    def _add(raw_gene: str, explicit_drug: Optional[str] = None) -> None:
        sym = (raw_gene or "").strip().upper()
        if not sym or sym in seen_genes:
            return
        seen_genes.add(sym)
        targets.append((sym, explicit_drug or _match_drug_for_gene(sym)))

    # 1. Patient medications matching CPIC Level A substrates (highest clinical relevance)
    for sym, entry in CPIC_LEVEL_A_FALLBACK_TABLE.items():
        for med in meds_low:
            if len(med) < 3:
                continue
            if any(
                len(sub_l) >= 3 and (sub_l in med or med in sub_l)
                for sub_l in (str(sub).lower() for sub in (entry.get("drugs") or ()))
            ):
                _add(sym, med)
                break

    # 2. Explicit bundle PGx genes & patient variants in PGx genes
    for g in bundle.get("pgx_genes") or ():
        if isinstance(g, str) and g.strip():
            _add(g)
    for var in ledger.verified_variants:
        if var.verdict != "FALSE_POSITIVE_ARTIFACT" and var.gene.strip().upper() in known_pgx_genes:
            _add(var.gene)

    # 3. Case config PGx watchlist & genetic markers
    patient_ctx = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    watchlists = patient_ctx.get("watchlists") if isinstance(patient_ctx.get("watchlists"), Mapping) else {}
    for g in watchlists.get("pgx_fallback_genes") or ():
        if isinstance(g, str) and g.strip():
            _add(g)
    for g in ctx.genetic_markers:
        if g.strip().upper() in known_pgx_genes:
            _add(g)

    return targets[:max_targets]


def _collect_stage3a_precision_variant_targets(
    variants: Sequence[VerifiedVariant],
    bundle: Mapping[str, Any],
    *,
    max_targets: int = 6,
) -> list[tuple[Optional[int], str, str, str]]:
    """Collect `(variant_idx, gene, formatted_gene_alt, vep_query)` for CIViC/cBioPortal/Ensembl VEP/OncoKB."""
    indexed: list[tuple[int, int, str, str, str]] = []
    seen_q: set[str] = set()

    for idx, var in enumerate(variants):
        if var.verdict in {"FALSE_POSITIVE_ARTIFACT", "BENIGN_OR_PARALOG_FILTERED"}:
            continue
        gene = var.gene.strip().upper()
        if not gene:
            continue
        fmt_label = _format_variant_biomarker_label(gene, var.hgvs_p)
        if fmt_label == gene and var.hgvs_c and not var.hgvs_c.startswith("clinical_report:"):
            fmt_q = f"{gene} {var.hgvs_c.strip()}"
        else:
            fmt_q = fmt_label or gene
        vep_q = (
            var.grch38_coord.strip()
            if var.grch38_coord and not var.grch38_coord.startswith(("UNLIFTED_", "CLINICAL_REPORT:"))
            else (
                f"{gene}:{var.hgvs_c.strip()}"
                if var.hgvs_c and var.hgvs_c.strip() and not var.hgvs_c.startswith("clinical_report:")
                else fmt_q
            )
        )
        prio = 0 if var.verdict == "VERIFIED_ACTIONABLE" else (1 if var.verdict == "VERIFIED_GERMLINE_HAZARD" else 2)
        if fmt_q.lower() not in seen_q:
            seen_q.add(fmt_q.lower())
            indexed.append((prio, idx, gene, fmt_q, vep_q))

    indexed.sort(key=lambda item: (item[0], item[1]))
    targets: list[tuple[Optional[int], str, str, str]] = [
        (idx, gene, fmt_q, vep_q) for _, idx, gene, fmt_q, vep_q in indexed
    ]

    for extra in bundle.get("live_precision_variants") or ():
        if isinstance(extra, str) and extra.strip():
            q_clean = extra.strip()
            if q_clean.lower() not in seen_q:
                seen_q.add(q_clean.lower())
                g_tok = q_clean.split()[0].upper()
                targets.append((None, g_tok, q_clean, q_clean))

    return targets[:max_targets]


def _run_default_stage3a_grounding(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    *,
    case_cfg: Optional[Mapping[str, Any]] = None,
    run_dir: Optional[Path] = None,
) -> CaseLedger:
    """Real Stage 3A sentence indexing, FAERS BH-FDR panel auditing, openFDA DDI separation, and live bio-API grounding."""
    # Index clinical documents collected in Stage 1
    for doc_id, text, provenance in ctx.clinical_docs:
        if not ctx.sentence_index.has_document(doc_id) and text.strip():
            prov_lit: Any = (
                provenance
                if provenance
                in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE", "BIO_API_GROUNDED", "THIRD_PARTY_AGENT_COMMENT"}
                else "CLINICAL_RECORD"
            )
            ctx.sentence_index.index_document(doc_id, text, provenance=prov_lit)

    # Index explicit source_documents supplied in offline bundle
    src_docs = bundle.get("source_documents")
    if isinstance(src_docs, Mapping):
        for doc_id, spec in src_docs.items():
            if ctx.sentence_index.has_document(str(doc_id)):
                continue
            if isinstance(spec, str) and spec.strip():
                ctx.sentence_index.index_document(str(doc_id), spec, provenance="BIO_API_GROUNDED")
            elif isinstance(spec, Mapping) and str(spec.get("text") or "").strip():
                prov: Any = str(spec.get("provenance") or "BIO_API_GROUNDED")
                ctx.sentence_index.index_document(str(doc_id), str(spec["text"]), provenance=prov)

    # Audit raw 2x2 FAERS contingency counts through real audit_faers_panel()
    raw_faers = bundle.get("raw_faers_rows")
    if isinstance(raw_faers, list) and raw_faers:
        ctx.audited_faers = list(audit_faers_panel(raw_faers))
    elif isinstance(bundle.get("faers_rows"), list) and bundle["faers_rows"]:
        # If rows carry 2x2 contingency keys (short a/b/c/d OR canonical a_drug_event/...), compute exact BH-FDR!
        first = bundle["faers_rows"][0]
        has_short_2x2 = isinstance(first, Mapping) and all(k in first for k in ("a", "b", "c", "d"))
        has_canon_2x2 = isinstance(first, Mapping) and all(
            k in first for k in ("a_drug_event", "b_drug_other", "c_other_event", "d_other_other")
        )
        if has_short_2x2 or has_canon_2x2:
            ctx.audited_faers = list(audit_faers_panel(bundle["faers_rows"]))
        else:
            ctx.audited_faers = list(bundle["faers_rows"])

    # Separate clinical PK/DDI from in vitro induction via real parse_fda_label_ddi()
    fda_labels = bundle.get("fda_label_payloads")
    if isinstance(fda_labels, list):
        for idx, payload in enumerate(fda_labels, start=1):
            if not isinstance(payload, Mapping):
                continue
            drug_name = str(payload.get("drug_name") or f"drug_{idx}")
            _ingest_openfda_label_payload(payload, drug_name, ctx)

    # Resolve live Bio-API fetcher BEFORE AlphaGenome 2 funnel so live VEP/gnomAD/GTEx/AG2 scorer feed into it
    fetcher = _resolve_live_bio_fetcher(ctx, run_dir)
    if fetcher is None:
        ledger = _run_stage3a_alphagenome_vus_funnel(ledger, bundle, ctx, run_dir=run_dir)
        return ledger

    variants = list(ledger.verified_variants)
    tx_targets = list(ledger.transcriptome_targets)
    ruled_out = list(ledger.ruled_out)
    provenances = list(ledger.provenance_attributions)
    vep_meta_by_gene: dict[str, dict[str, Any]] = {}
    fetched_lcl_tpm_by_gene: dict[str, float] = {}

    # 3A.1: Live openFDA drug labels & FAERS across all active oncology/Rx patient medications
    seen_faers_pts = {
        (
            str(r.get("preferred_term") or r.get("pt") or r.get("term") or "")
            if isinstance(r, Mapping)
            else str(getattr(r, "preferred_term", ""))
        )
        .strip()
        .lower()
        for r in ctx.audited_faers
    }
    faers_caveat_clause = (
        "spontaneous FAERS reporting reflects disproportionality only (subject to Weber effect and "
        "indication confounding) and does not establish incidence or causality"
    )
    for med_name in _collect_patient_medications_for_fda(ledger, bundle):
        label_resp = _safe_bio_query(fetcher, ctx, "openfda_label", med_name, limit=1, stage="stage3a")
        if label_resp:
            _ingest_openfda_label_payload(label_resp, med_name, ctx)

        faers_resp = _safe_bio_query(fetcher, ctx, "openfda_faers", med_name, limit=10, stage="stage3a")
        if faers_resp:
            contingency_rows = _extract_faers_contingency_rows_from_live(faers_resp)
            faers_doc_id = f"openfda_faers_{_slugify_id(med_name)}"
            if contingency_rows:
                audited = list(audit_faers_panel(contingency_rows))
                # Keep ctx.audited_faers scoped to primary oncology drug's complete BH-FDR panel for Stage 6B monotonicity,
                # while running audit_faers_panel() across ALL active oncology drugs and indexing every drug's signals!
                if not ctx.audited_faers:
                    added_any = False
                    for term_res in audited:
                        pt_low = term_res.preferred_term.strip().lower()
                        if pt_low and pt_low not in seen_faers_pts:
                            ctx.audited_faers.append(term_res)
                            seen_faers_pts.add(pt_low)
                            added_any = True
                    if added_any and med_name not in ctx.faers_drug_names:
                        ctx.faers_drug_names.append(med_name)
                elif _is_oncology_drug_name(med_name) and med_name not in ctx.faers_drug_names:
                    ctx.faers_drug_names.append(med_name)
                if not ctx.sentence_index.has_document(faers_doc_id):
                    elevated_terms = [
                        f"{r.preferred_term} (PRR={r.prr:.2f}, q={r.bh_fdr:.3g})"
                        for r in audited
                        if getattr(r, "significant", False) and not getattr(r, "is_indication_or_admin_confounder", False)
                    ][:5]
                    top_terms = ", ".join(elevated_terms) if elevated_terms else ", ".join(r.preferred_term for r in audited[:5])
                    ctx.sentence_index.index_document(
                        faers_doc_id,
                        _ensure_sentence_period(
                            f"openFDA FAERS pharmacovigilance audit for {med_name} evaluated {len(audited)} MedDRA terms "
                            f"({top_terms}); {faers_caveat_clause}"
                        ),
                        provenance="BIO_API_GROUNDED",
                    )
            else:
                raw_top = faers_resp.get("top_reactions") or faers_resp.get("results") or []
                desc_pairs = [
                    f"{str(it.get('term') or it.get('preferred_term') or '').strip()} (n={int(it.get('count'))})"
                    for it in raw_top[:5]
                    if isinstance(it, Mapping)
                    and str(it.get("term") or it.get("preferred_term") or "").strip()
                    and it.get("count") is not None
                    and not bool(it.get("is_indication_or_admin_confounder", False))
                ]
                if desc_pairs and not ctx.sentence_index.has_document(faers_doc_id):
                    ctx.sentence_index.index_document(
                        faers_doc_id,
                        _ensure_sentence_period(
                            f"openFDA FAERS raw reaction counts for {med_name} (descriptive only, background denominators unavailable; "
                            f"{faers_caveat_clause}): {', '.join(desc_pairs)}"
                        ),
                        provenance="BIO_API_GROUNDED",
                    )

    # 3A.2: Live NCBI ClinVar for patient germline/PGx/somatic variants
    for cv_query, matched_var_idx in _collect_clinvar_queries(ledger, case_cfg, ctx):
        cv_resp = _safe_bio_query(fetcher, ctx, "ncbi_clinvar", cv_query, limit=3, stage="stage3a")
        if not cv_resp:
            continue
        records_raw = cv_resp.get("records") or cv_resp.get("results") or []
        if not records_raw and isinstance(cv_resp.get("record"), Mapping):
            records_raw = [cv_resp["record"]]
        records = [r for r in records_raw if isinstance(r, Mapping)]
        if not records:
            continue

        # Enrich ONLY when variant-specific query AND exact VID or exact gene + token-boundary HGVS c. matches!
        # NEVER enrich a specific VerifiedVariant from a bare gene-only query.
        if matched_var_idx is not None and 0 <= matched_var_idx < len(variants):
            target_var = variants[matched_var_idx]
            matched_rec = next(
                (r for r in records if _clinvar_record_matches_variant(target_var, r)),
                None,
            )
            if matched_rec is not None:
                variants[matched_var_idx] = _enrich_variant_from_clinvar_record(target_var, matched_rec)

        for rec in records[:3]:
            vid = str(rec.get("variation_id") or rec.get("vid") or "").strip()
            sig = str(rec.get("clinical_significance") or "Unknown").strip()
            rev = str(rec.get("review_status") or "").strip()
            title = str(rec.get("title") or cv_query).strip()
            doc_id = f"clinvar:{vid}" if vid else f"clinvar:{_slugify_id(cv_query)}"
            if not ctx.sentence_index.has_document(doc_id):
                sent_body = f"NCBI ClinVar record {vid or cv_query} ({title}) reports clinical significance {sig}"
                if rev:
                    sent_body += f" with review status {rev}"
                ctx.sentence_index.index_document(
                    doc_id,
                    _ensure_sentence_period(sent_body),
                    provenance="BIO_API_GROUNDED",
                )

    # 3A.2b: Live gnomAD v4 population allele frequencies for GRCh38 variants
    for v_idx, var in enumerate(variants[:6]):
        if not var.grch38_coord or var.grch38_coord.startswith(("UNLIFTED_", "CLINICAL_REPORT:")):
            continue
        if var.gnomad_global_af is not None and var.gnomad_max_pop_af is not None:
            continue
        m_g38 = re.match(r"^(?:chr)?([0-9XYM]+):(\d+):([ACGT]+)>([ACGT]+)$", var.grch38_coord.strip(), re.IGNORECASE)
        if not m_g38:
            continue
        gn_q = f"{m_g38.group(1)}-{m_g38.group(2)}-{m_g38.group(3)}-{m_g38.group(4)}"
        gn_resp = _safe_bio_query(
            fetcher,
            ctx,
            "gnomad",
            gn_q,
            limit=1,
            stage="stage3a",
            gene=var.gene,
            hgvs_p=var.hgvs_p,
            origin=var.origin,
        )
        if not gn_resp:
            continue
        g_af = _safe_finite_float_opt(gn_resp.get("global_af") if gn_resp.get("global_af") is not None else gn_resp.get("af"))
        g_max = _safe_finite_float_opt(gn_resp.get("max_pop_af") if gn_resp.get("max_pop_af") is not None else g_af)
        g_hom = _safe_nonneg_int_opt(gn_resp.get("homozygote_count"))
        gn_upd: dict[str, Any] = {}
        if g_af is not None and var.gnomad_global_af is None:
            gn_upd["gnomad_global_af"] = g_af
        if g_max is not None and var.gnomad_max_pop_af is None:
            gn_upd["gnomad_max_pop_af"] = g_max
        if g_hom is not None and var.gnomad_hom_count is None:
            gn_upd["gnomad_hom_count"] = g_hom
        if gn_upd:
            variants[v_idx] = var.model_copy(update=gn_upd)
        gn_doc_id = f"gnomad:{_slugify_id(f'{var.gene}_{gn_q}')}"
        if (g_af is not None or g_max is not None) and not ctx.sentence_index.has_document(gn_doc_id):
            ctx.sentence_index.index_document(
                gn_doc_id,
                _ensure_sentence_period(
                    f"gnomAD v4 population frequency for {var.gene} ({gn_q}): "
                    f"global_af={g_af if g_af is not None else 'N/A'}, max_pop_af={g_max if g_max is not None else 'N/A'}"
                ),
                provenance="BIO_API_GROUNDED",
            )

    # 3A.2c: Live GTEx normal tissue & EBV-LCL baseline expression for top transcriptome targets & VUS genes
    gtex_genes: list[str] = []
    for tr in sorted(tx_targets, key=lambda x: float(x.value), reverse=True)[:4]:
        if tr.gtex_normal_brain_tpm is None or tr.gtex_normal_max_vital_organ_tpm is None:
            if tr.gene.strip().upper() not in gtex_genes:
                gtex_genes.append(tr.gene.strip().upper())
    for var in variants[:4]:
        if _is_alphagenome_candidate_variant(var) and var.gene.strip().upper() not in gtex_genes:
            gtex_genes.append(var.gene.strip().upper())
    for gx_gene in gtex_genes[:5]:
        gx_resp = _safe_bio_query(fetcher, ctx, "gtex", gx_gene, limit=10, stage="stage3a")
        if not gx_resp:
            continue
        lcl_v = _safe_finite_float_opt(gx_resp.get("lcl_median_tpm") if gx_resp.get("lcl_median_tpm") is not None else gx_resp.get("ebv_lcl_tpm"))
        if lcl_v is not None:
            fetched_lcl_tpm_by_gene[gx_gene] = lcl_v
        brain_v = _safe_finite_float_opt(gx_resp.get("brain_median_tpm"))
        vital_max_v = _safe_finite_float_opt(gx_resp.get("max_vital_organ_tpm"))
        tissues_map = gx_resp.get("top_tissues") or gx_resp.get("tissues") or ()
        if isinstance(tissues_map, list):
            for t_row in tissues_map:
                if not isinstance(t_row, Mapping):
                    continue
                t_nm = str(t_row.get("tissue") or t_row.get("tissueSiteDetailId") or "").lower()
                t_med = _safe_finite_float_opt(t_row.get("median_tpm") if t_row.get("median_tpm") is not None else t_row.get("median"))
                if t_med is None:
                    continue
                if "brain" in t_nm and (brain_v is None or t_med > brain_v):
                    brain_v = t_med
                if any(vo in t_nm for vo in ("heart", "lung", "liver", "kidney", "brain")) and (vital_max_v is None or t_med > vital_max_v):
                    vital_max_v = t_med
                if ("ebv" in t_nm or "lymphocyte" in t_nm) and gx_gene not in fetched_lcl_tpm_by_gene:
                    fetched_lcl_tpm_by_gene[gx_gene] = t_med
        if brain_v is not None or vital_max_v is not None:
            for t_i, tr in enumerate(tx_targets):
                if tr.gene.strip().upper() == gx_gene:
                    t_upd: dict[str, Any] = {}
                    if brain_v is not None and tr.gtex_normal_brain_tpm is None:
                        t_upd["gtex_normal_brain_tpm"] = round(brain_v, 4)
                    if vital_max_v is not None and tr.gtex_normal_max_vital_organ_tpm is None:
                        t_upd["gtex_normal_max_vital_organ_tpm"] = round(vital_max_v, 4)
                    if t_upd:
                        tx_targets[t_i] = tr.model_copy(update=t_upd)
        gx_doc_id = f"gtex:{_slugify_id(gx_gene)}"
        if (brain_v is not None or vital_max_v is not None or lcl_v is not None) and not ctx.sentence_index.has_document(gx_doc_id):
            ctx.sentence_index.index_document(
                gx_doc_id,
                _ensure_sentence_period(
                    f"GTEx normal baseline expression for {gx_gene}: "
                    f"brain_median_tpm={brain_v if brain_v is not None else 'N/A'}, "
                    f"max_vital_organ_tpm={vital_max_v if vital_max_v is not None else 'N/A'}, "
                    f"ebv_lcl_tpm={fetched_lcl_tpm_by_gene.get(gx_gene, 'N/A')}"
                ),
                provenance="BIO_API_GROUNDED",
            )

    # 3A.2d: Live UniProt canonical sequence grounding for immunomonitoring / vaccine peptide genes
    uniprot_genes: list[str] = []
    for pa in ctx.peptide_audits[:3]:
        g_p = str(pa.get("gene") or "").strip().upper()
        if g_p and g_p not in uniprot_genes:
            uniprot_genes.append(g_p)
    for ia in ledger.immunomonitoring_assays[:3]:
        g_i = ia.target_peptide.split("(", 1)[0].strip().upper()
        if g_i and re.fullmatch(r"[A-Z][A-Z0-9-]{1,10}", g_i) and g_i not in uniprot_genes:
            uniprot_genes.append(g_i)
    for up_gene in uniprot_genes[:3]:
        up_resp = _safe_bio_query(fetcher, ctx, "uniprot", up_gene, limit=1, stage="stage3a")
        if up_resp:
            acc = str(up_resp.get("accession") or "").strip()
            seq_len = len(str(up_resp.get("sequence") or ""))
            up_doc_id = f"uniprot:{_slugify_id(up_gene)}"
            if (acc or seq_len > 0) and not ctx.sentence_index.has_document(up_doc_id):
                ctx.sentence_index.index_document(
                    up_doc_id,
                    _ensure_sentence_period(
                        f"UniProt canonical protein reference for {up_gene} (accession={acc or 'N/A'}, length={seq_len} aa)"
                    ),
                    provenance="BIO_API_GROUNDED",
                )

    diag_ag_ontologies = _resolve_alphagenome_ontology_terms(ctx.primary_condition)

    # 3A.3: Live AlphaGenome for GRCh38 non-coding/splice/VUS variants
    ag_targets: list[tuple[Optional[int], str, dict[str, Any]]] = []
    seen_ag_coords: set[str] = set()
    var_idx_by_coord: dict[str, int] = {}

    for idx, var in enumerate(variants):
        try:
            _, _, _, _, canonical = parse_grch38_variant(var.grch38_coord, assembly="GRCh38")
            var_idx_by_coord[canonical.upper()] = idx
            if _is_alphagenome_candidate_variant(var) and canonical.upper() not in seen_ag_coords:
                seen_ag_coords.add(canonical.upper())
                ag_targets.append((idx, canonical, {"gene": var.gene, "hgvs_c": var.hgvs_c}))
        except ValueError:
            continue

    for raw_ag in bundle.get("alphagenome_variants") or ():
        if isinstance(raw_ag, str):
            raw_coord = raw_ag.strip()
            meta: dict[str, Any] = {}
        elif isinstance(raw_ag, Mapping):
            raw_coord = str(
                raw_ag.get("grch38_coord")
                or raw_ag.get("variant_grch38")
                or raw_ag.get("variant")
                or raw_ag.get("coord")
                or ""
            ).strip()
            meta = dict(raw_ag)
        else:
            continue
        if not raw_coord:
            continue
        try:
            _, _, _, _, canonical = parse_grch38_variant(raw_coord, assembly="GRCh38")
        except ValueError:
            continue
        if canonical.upper() in seen_ag_coords:
            continue
        seen_ag_coords.add(canonical.upper())
        ag_targets.append((var_idx_by_coord.get(canonical.upper()), canonical, meta))

    ag_scored_coords: list[str] = []
    for var_idx, canonical_coord, meta in ag_targets[:6]:
        req_ontologies = (
            list(meta["ontology_terms"])
            if isinstance(meta.get("ontology_terms"), list) and meta["ontology_terms"]
            else list(diag_ag_ontologies)
        )
        ag_kwargs: dict[str, Any] = {
            "assembly": "GRCh38",
            "include_lcl_proxy": True,
            "ontology_terms": req_ontologies,
        }
        ag_resp = _safe_bio_query(fetcher, ctx, "alphagenome", canonical_coord, limit=1, stage="stage3a", **ag_kwargs)
        if not ag_resp:
            continue
        tissue_scores, lcl_scores = _partition_live_alphagenome_scores(ag_resp)
        if not tissue_scores and not lcl_scores:
            continue

        ag_scored_coords.append(canonical_coord)
        if var_idx is not None and 0 <= var_idx < len(variants):
            cur = variants[var_idx]
            merged_tissue = {**cur.ag2_tissue_scores, **tissue_scores}
            merged_lcl = {**cur.ag2_lcl_scores, **lcl_scores}
            variants[var_idx] = cur.model_copy(
                update={"ag2_tissue_scores": merged_tissue, "ag2_lcl_scores": merged_lcl}
            )
            gene_label = cur.gene
        else:
            gene_label = str(meta.get("gene") or "NONCODING").strip().upper()
            hgvs_c_label = str(meta.get("hgvs_c") or "n.noncoding").strip()
            origin_raw = str(meta.get("origin") or "germline").strip().lower()
            origin_lit: Any = origin_raw if origin_raw in {"somatic", "germline", "unknown"} else "germline"
            variants.append(
                VerifiedVariant(
                    gene=gene_label,
                    hgvs_c=hgvs_c_label,
                    hgvs_p=None,
                    grch38_coord=canonical_coord,
                    ref_base_verified=True,
                    origin=origin_lit,
                    caller_filter="PASS",
                    ag2_tissue_scores=tissue_scores,
                    ag2_lcl_scores=lcl_scores,
                    evidence_tier=EpistemicTier.TIER_4_IN_SILICO,
                    verdict="VUS_FRONTIER_CANDIDATE",
                )
            )
            var_idx_by_coord[canonical_coord.upper()] = len(variants) - 1

        ag_doc_id = f"alphagenome:{_slugify_id(canonical_coord)}"
        if not ctx.sentence_index.has_document(ag_doc_id):
            ctx.sentence_index.index_document(
                ag_doc_id,
                _ensure_sentence_period(
                    f"AlphaGenome GRCh38 scoring for {gene_label} ({canonical_coord}) recorded "
                    f"{len(tissue_scores)} observed tissue tracks and {len(lcl_scores)} separate LCL ({ALPHAGENOME_LCL_ONTOLOGY_ID}) tracks "
                    f"under {ALPHAGENOME_TERMS_URL}"
                ),
                provenance="BIO_API_GROUNDED",
            )

    if ag_scored_coords:
        ctx.live_bio_audit["alphagenome_variants_scored"] = ag_scored_coords

    # Auto-append mandatory AlphaGenome non-commercial terms ProvenanceAttribution whenever AG2 scores exist
    has_any_ag2 = any(bool(v.ag2_tissue_scores or v.ag2_lcl_scores) for v in variants)
    if has_any_ag2 and not any(ALPHAGENOME_TERMS_URL in p.license_or_terms_url for p in provenances):
        provenances.append(
            ProvenanceAttribution(
                database_name="Google DeepMind AlphaGenome",
                version_or_snapshot_date=date.today().isoformat(),
                license_or_terms_url=ALPHAGENOME_TERMS_URL,
                disclaimer_text=ALPHAGENOME_NON_COMMERCIAL_DISCLAIMER,
            )
        )

    # Wave 2 Stage 3A Precision-Oncology Live Grounding:
    # DailyMed SPL, CPIC, ClinPGx, Ensembl VEP, CIViC, cBioPortal, and opt-in non-commercial OncoKB
    patient_ctx_cfg = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    cond_clean = _normalize_condition_for_bio_search(
        ctx.primary_condition or str(patient_ctx_cfg.get("diagnosis_summary") or "")
    )

    # 3A.4: NLM DailyMed SPL safety & dosing labels for patient medications
    for med_name in _collect_patient_medications_for_fda(ledger, bundle, max_meds=4):
        dm_resp = _safe_bio_query(fetcher, ctx, "dailymed", med_name, limit=2, stage="stage3a")
        if not dm_resp or str(dm_resp.get("status") or "").upper() != "OK":
            continue
        dm_sections = [
            f"{lbl}: {str(dm_resp.get(key)).strip()[:240]}"
            for key, lbl in (
                ("boxed_warning", "Boxed Warning"),
                ("indications_and_usage", "Indications (Sec 1)"),
                ("contraindications", "Contraindications (Sec 4)"),
                ("warnings_and_precautions", "Warnings and Precautions (Sec 5)"),
                ("dosage_and_administration", "Dosage"),
                ("drug_interactions", "Drug Interactions (Sec 7)"),
                ("use_in_specific_populations", "Specific Populations (Sec 8)"),
            )
            if str(dm_resp.get(key) or "").strip()
        ]
        if dm_sections:
            dm_doc_id = f"dailymed:{_slugify_id(med_name)}"
            if not ctx.sentence_index.has_document(dm_doc_id):
                setid_str = str(dm_resp.get("setid") or "").strip()
                setid_tag = f" (setid={setid_str})" if setid_str else ""
                ctx.sentence_index.index_document(
                    dm_doc_id,
                    _ensure_sentence_period(
                        f"NLM DailyMed SPL label for {med_name}{setid_tag}: {'; '.join(dm_sections)}"
                    ),
                    provenance="BIO_API_GROUNDED",
                )
        raw_dm_ddi = dm_resp.get("ddi_separation")
        if isinstance(raw_dm_ddi, Mapping) and raw_dm_ddi:
            existing_ddi_names = {
                str(getattr(r, "drug_name", "")).strip().lower() for r in ctx.fda_ddi_results
            }
            if med_name.strip().lower() not in existing_ddi_names:
                try:
                    dm_ddi_res = FdaDdiSeparationResult.model_validate(raw_dm_ddi)
                    if _ddi_result_richness(dm_ddi_res) > 0:
                        ctx.fda_ddi_results.append(dm_ddi_res)
                except (ValueError, TypeError):
                    pass

    # 3A.5: CPIC & ClinPGx pharmacogenomic guidelines with diplotype -> phenotype translation (never blind recs[0]!)
    active_med_names_3a = [m.canonical_name for m in ledger.medications if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}]
    pgx_summary_loaded = (
        (ctx.analysis_tables_summary.get("loaded_summaries") or {}).get("pgx-pgx-summary-json")
        if isinstance(ctx.analysis_tables_summary.get("loaded_summaries"), Mapping)
        else None
    )
    for pgx_gene, opt_drug in _collect_stage3a_pgx_targets(ledger, bundle, case_cfg, ctx, max_targets=4):
        pgx_q = f"{pgx_gene} {opt_drug}".strip() if opt_drug else pgx_gene
        detected_pgx_alleles = [
            v.hgvs_c
            for v in variants
            if v.gene.strip().upper() == pgx_gene and v.verdict not in {"FALSE_POSITIVE_ARTIFACT", "BENIGN_OR_PARALOG_FILTERED"}
        ]
        raw_diplotypes_map = bundle.get("pgx_diplotypes") if isinstance(bundle.get("pgx_diplotypes"), Mapping) else {}
        explicit_dip = str(raw_diplotypes_map.get(pgx_gene) or "").strip() or None
        if not explicit_dip and isinstance(pgx_summary_loaded, Mapping) and isinstance(pgx_summary_loaded.get("diplotypes"), Mapping):
            explicit_dip = str(pgx_summary_loaded["diplotypes"].get(pgx_gene) or "").strip() or None

        pheno_label: Optional[str] = None
        pheno_caveats: list[str] = []
        if explicit_dip or detected_pgx_alleles:
            try:
                pgx_trans = translate_pgx_diplotype_to_phenotype(
                    pgx_gene,
                    diplotype=explicit_dip,
                    observed_variants=detected_pgx_alleles,
                    concomitant_medications=active_med_names_3a,
                )
            except ValueError:
                pgx_trans = None
            if isinstance(pgx_trans, Mapping):
                pheno_label = str(pgx_trans.get("phenotype") or "").strip() or None
                act_score = _safe_finite_float_opt(pgx_trans.get("activity_score"))
                if pgx_gene == "CYP2D6" and act_score is not None and active_med_names_3a:
                    pheno_conv = apply_cyp2d6_phenoconversion(act_score, concomitant_medications=active_med_names_3a)
                    if isinstance(pheno_conv, Mapping) and pheno_conv.get("effective_phenotype"):
                        pheno_label = str(pheno_conv["effective_phenotype"]).strip()
                        if pheno_conv.get("phenoconverted"):
                            pheno_caveats.append(f"CYP2D6 phenoconversion active ({pheno_label})")
                for cw in pgx_trans.get("warnings") or pgx_trans.get("caveats") or ():
                    if str(cw).strip():
                        pheno_caveats.append(str(cw).strip()[:120])

        cpic_resp = _safe_bio_query(fetcher, ctx, "cpic", pgx_q, limit=5, stage="stage3a")
        if cpic_resp:
            pairs = [p for p in (cpic_resp.get("pairs") or ()) if isinstance(p, Mapping)]
            recs = [r for r in (cpic_resp.get("recommendations") or ()) if isinstance(r, Mapping)]
            guidelines = [g for g in (cpic_resp.get("guidelines") or ()) if isinstance(g, Mapping)]
            if pairs or recs or guidelines:
                cpic_doc_id = f"cpic:{_slugify_id(pgx_gene)}"
                if not ctx.sentence_index.has_document(cpic_doc_id):
                    drugs_str = ", ".join(
                        dict.fromkeys(str(p.get("drug") or "").strip() for p in pairs[:5] if p.get("drug"))
                    )
                    rec_snippet = ""
                    if recs and pheno_label and pheno_label.lower() not in {"unresolved", "unknown", "indeterminate"}:
                        pheno_low = pheno_label.lower()
                        matched_rec = next(
                            (
                                r
                                for r in recs
                                if pheno_low in str(r.get("phenotype") or r.get("implications") or r.get("lookupkey") or "").lower()
                            ),
                            None,
                        )
                        if matched_rec is not None:
                            rec_snippet = f"[{pheno_label}] {str(matched_rec.get('drug_recommendation') or '').strip()[:240]}"
                        else:
                            rec_snippet = f"patient phenotype={pheno_label} (verify phenotype-specific CPIC dosing table)"
                    elif recs and len(recs) == 1 and not pheno_label:
                        rec_snippet = str(recs[0].get("drug_recommendation") or "").strip()[:240]
                    elif recs:
                        rec_snippet = (
                            f"{len(recs)} phenotype-stratified CPIC dosing recommendations available "
                            "(genotype/diplotype confirmation required before phenotype selection)"
                        )
                    fb_tag = " (offline Level A fallback)" if cpic_resp.get("fallback_used") else ""
                    parts = [f"CPIC pharmacogenomics{fb_tag} for {pgx_gene}"]
                    if drugs_str:
                        parts.append(f"substrates: {drugs_str}")
                    if rec_snippet:
                        parts.append(rec_snippet)
                    if pheno_caveats:
                        parts.append("; ".join(pheno_caveats[:2]))
                    ctx.sentence_index.index_document(
                        cpic_doc_id,
                        _ensure_sentence_period("; ".join(parts)),
                        provenance="BIO_API_GROUNDED",
                    )

        cpgx_resp = _safe_bio_query(fetcher, ctx, "clinpgx", pgx_q, limit=5, stage="stage3a")
        if cpgx_resp:
            annots = [a for a in (cpgx_resp.get("clinical_annotations") or ()) if isinstance(a, Mapping)]
            d_guides = [g for g in (cpgx_resp.get("dosing_guidelines") or ()) if isinstance(g, Mapping)]
            d_labels = [lb for lb in (cpgx_resp.get("drug_labels") or ()) if isinstance(lb, Mapping)]
            if annots or d_guides or d_labels:
                cpgx_doc_id = f"clinpgx:{_slugify_id(pgx_gene)}"
                if not ctx.sentence_index.has_document(cpgx_doc_id):
                    ctx.sentence_index.index_document(
                        cpgx_doc_id,
                        _ensure_sentence_period(
                            f"ClinPGx pharmacogenomic evidence for {pgx_q} returned "
                            f"{len(annots)} clinical annotation(s), {len(d_guides)} dosing guideline(s), "
                            f"and {len(d_labels)} PGx drug label(s)"
                        ),
                        provenance="BIO_API_GROUNDED",
                    )

    precision_targets = _collect_stage3a_precision_variant_targets(variants, bundle, max_targets=6)

    # 3A.6: Ensembl REST VEP MANE Select & functional consequence annotations
    for var_idx, gene, _, vep_q in precision_targets:
        if var_idx is None:
            continue
        vep_resp = _safe_bio_query(fetcher, ctx, "ensembl_vep", vep_q, limit=1, stage="stage3a")
        if not vep_resp:
            continue
        mane_sel = str(vep_resp.get("mane_select") or "").strip() or None
        conseq = str(
            vep_resp.get("canonical_consequence") or vep_resp.get("most_severe_consequence") or ""
        ).strip()
        tx_id = str(vep_resp.get("transcript_id") or "").strip()
        vep_strand = str(vep_resp.get("strand") or "+").strip()
        vep_meta_by_gene[gene] = {
            "strand": "-" if vep_strand in {"-", "-1"} else "+",
            "consequence": conseq,
            "mane_select": mane_sel,
        }
        if not (mane_sel or conseq or tx_id):
            continue
        cur_var = variants[var_idx]
        if mane_sel and not cur_var.mane_transcript:
            variants[var_idx] = cur_var.model_copy(update={"mane_transcript": mane_sel})
        vep_doc_id = f"ensembl_vep:{_slugify_id(f'{gene}_{cur_var.hgvs_c}')}"
        if not ctx.sentence_index.has_document(vep_doc_id):
            impact = str(vep_resp.get("impact") or "UNSPECIFIED").strip()
            sift = str(vep_resp.get("sift_prediction") or "").strip()
            pp = str(vep_resp.get("polyphen_prediction") or "").strip()
            pred_bits = [x for x in (f"SIFT={sift}" if sift else "", f"PolyPhen={pp}" if pp else "") if x]
            pred_str = f" ({', '.join(pred_bits)})" if pred_bits else ""
            ctx.sentence_index.index_document(
                vep_doc_id,
                _ensure_sentence_period(
                    f"Ensembl VEP annotation for {gene} {cur_var.hgvs_c} ({vep_q}): "
                    f"consequence={conseq or 'unknown'}, impact={impact}, "
                    f"MANE_Select={mane_sel or tx_id or 'unspecified'}{pred_str}"
                ),
                provenance="BIO_API_GROUNDED",
            )

    # 3A.7: CIViC (CC0-1.0) clinical sensitivity/resistance evidence & AMP/ASCO/CAP assertions
    for var_idx, gene, fmt_q, _ in precision_targets:
        civic_resp = _safe_bio_query(
            fetcher,
            ctx,
            "civic",
            fmt_q,
            limit=5,
            stage="stage3a",
            disease=cond_clean or None,
        )
        if not civic_resp:
            continue
        ev_items = [e for e in (civic_resp.get("evidence_items") or ()) if isinstance(e, Mapping)]
        sens_items = [e for e in (civic_resp.get("sensitivity_evidence") or ()) if isinstance(e, Mapping)]
        res_items = [e for e in (civic_resp.get("resistance_evidence") or ()) if isinstance(e, Mapping)]
        assertions = [a for a in (civic_resp.get("assertions") or ()) if isinstance(a, Mapping)]
        if assertions and var_idx is not None and 0 <= var_idx < len(variants):
            cur_var = variants[var_idx]
            merged_aids = list(cur_var.civic_assertion_ids)
            amp_tier = cur_var.amp_asco_cap_tier
            for a_item in assertions:
                aid = str(a_item.get("name") or "").strip()
                if not aid and a_item.get("id") is not None:
                    aid = f"AID{a_item['id']}"
                if aid and aid not in merged_aids:
                    merged_aids.append(aid)
                if not amp_tier and a_item.get("amp_level"):
                    amp_tier = str(a_item["amp_level"]).strip() or None
            var_upd: dict[str, Any] = {}
            if merged_aids != list(cur_var.civic_assertion_ids):
                var_upd["civic_assertion_ids"] = merged_aids
            if amp_tier != cur_var.amp_asco_cap_tier:
                var_upd["amp_asco_cap_tier"] = amp_tier
            if var_upd:
                variants[var_idx] = cur_var.model_copy(update=var_upd)
        if ev_items or sens_items or res_items or assertions:
            civic_doc_id = f"civic:{_slugify_id(fmt_q)}"
            if not ctx.sentence_index.has_document(civic_doc_id):
                therapies = [str(t) for t in (civic_resp.get("therapies") or ())[:6] if t]
                th_part = f"; therapies: {', '.join(therapies)}" if therapies else ""
                ctx.sentence_index.index_document(
                    civic_doc_id,
                    _ensure_sentence_period(
                        f"CIViC (CC0-1.0) curated evidence for {fmt_q}: "
                        f"{len(sens_items)} sensitivity, {len(res_items)} resistance, "
                        f"and {len(assertions)} AMP/ASCO/CAP assertion(s){th_part}"
                    ),
                    provenance="BIO_API_GROUNDED",
                )

    # 3A.8: cBioPortal TCGA / AACR GENIE / MSK prevalence & co-mutation context
    cb_genes_order = list(dict.fromkeys(g for _, g, _, _ in precision_targets))
    seen_cb_genes: set[str] = set()
    for _, gene, fmt_q, _ in precision_targets:
        if gene in seen_cb_genes or len(seen_cb_genes) >= 4:
            continue
        seen_cb_genes.add(gene)
        co_partners = [g for g in cb_genes_order if g != gene][:3]
        cb_resp = _safe_bio_query(
            fetcher,
            ctx,
            "cbioportal",
            fmt_q,
            limit=2,
            stage="stage3a",
            co_mutation_genes=co_partners or None,
        )
        if not cb_resp:
            continue
        cohorts = [c for c in (cb_resp.get("cohorts") or ()) if isinstance(c, Mapping)]
        agg = cb_resp.get("aggregate") if isinstance(cb_resp.get("aggregate"), Mapping) else {}
        if cohorts or (agg and int(agg.get("total_samples") or 0) > 0):
            cb_doc_id = f"cbioportal:{_slugify_id(fmt_q)}"
            if not ctx.sentence_index.has_document(cb_doc_id):
                total_n = int(agg.get("total_samples") or 0)
                mut_n = int(agg.get("total_mutated_samples") or 0)
                prev_pct = agg.get("pooled_prevalence_pct")
                ctx.sentence_index.index_document(
                    cb_doc_id,
                    _ensure_sentence_period(
                        f"cBioPortal cohort prevalence for {fmt_q}: {mut_n}/{total_n} samples "
                        f"({prev_pct if prev_pct is not None else 'N/A'}%) across {len(cohorts)} study cohort(s)"
                    ),
                    provenance="BIO_API_GROUNDED",
                )

    # 3A.9: Opt-in MSKCC OncoKB (ONLY queried when ONCOKB_API_KEY is configured; skipped cleanly when unset)
    oncokb_enabled_any = bool(ledger.oncokb_enabled)
    oncokb_data_version: Optional[str] = None
    oncokb_annotated_variants: list[str] = []
    if not _is_oncokb_configured(fetcher):
        ctx.live_bio_audit["oncokb_skipped_no_key"] = True
    else:
        resolved_oncotree = resolve_oncotree_code(cond_clean) or (cond_clean or None)
        for var_idx, gene, fmt_q, _ in precision_targets:
            if fmt_q.strip().upper() == gene.strip().upper():
                # Skip bare gene-only queries on OncoKB
                continue
            okb_resp = _safe_bio_query(
                fetcher,
                ctx,
                "oncokb",
                fmt_q,
                limit=1,
                stage="stage3a",
                tumor_type=resolved_oncotree,
            )
            if not okb_resp:
                continue
            if okb_resp.get("enabled") is True and str(okb_resp.get("status") or "").upper() == "OK":
                oncokb_enabled_any = True
                oncokb_annotated_variants.append(fmt_q)
                if not oncokb_data_version and okb_resp.get("data_version"):
                    oncokb_data_version = str(okb_resp["data_version"]).strip()
                if var_idx is not None and 0 <= var_idx < len(variants):
                    cur_var = variants[var_idx]
                    hs_lvl = str(okb_resp.get("highest_sensitive_level") or "").strip()
                    hr_lvl = str(okb_resp.get("highest_resistance_level") or "").strip()
                    clean_hs = hs_lvl if hs_lvl and hs_lvl.lower() != "none" else None
                    clean_hr = hr_lvl if hr_lvl and hr_lvl.lower() != "none" else None
                    chosen_lvl = clean_hs or clean_hr
                    okb_upd: dict[str, Any] = {}
                    if chosen_lvl and not cur_var.oncokb_level:
                        okb_upd["oncokb_level"] = chosen_lvl
                    if clean_hr and not cur_var.oncokb_resistance_level:
                        okb_upd["oncokb_resistance_level"] = clean_hr
                    if okb_upd:
                        variants[var_idx] = cur_var.model_copy(update=okb_upd)
                okb_doc_id = f"oncokb:{_slugify_id(fmt_q)}"
                if not ctx.sentence_index.has_document(okb_doc_id):
                    oncogenic = str(okb_resp.get("oncogenic") or "Unknown").strip()
                    hs = str(okb_resp.get("highest_sensitive_level") or "None").strip()
                    hr = str(okb_resp.get("highest_resistance_level") or "None").strip()
                    tx_drugs: list[str] = []
                    for tx in okb_resp.get("treatments") or ():
                        if isinstance(tx, Mapping):
                            for dr in tx.get("drugs") or ():
                                d_str = str(dr).strip()
                                if d_str and d_str not in tx_drugs:
                                    tx_drugs.append(d_str)
                    tx_note = f"; treatments={', '.join(tx_drugs[:6])}" if tx_drugs else ""
                    ctx.sentence_index.index_document(
                        okb_doc_id,
                        _ensure_sentence_period(
                            f"OncoKB annotation for {fmt_q}: oncogenic={oncogenic}, "
                            f"highest_sensitive_level={hs}, highest_resistance_level={hr}{tx_note} "
                            f"(non-commercial research use only; terms: {ONCOKB_TERMS_URL})"
                        ),
                        provenance="BIO_API_GROUNDED",
                    )

    # Post-Stage 3A variant re-adjudication after live ClinVar / gnomAD / CIViC / OncoKB enrichment
    seen_ro_3a = {json.dumps(r, sort_keys=True) for r in ruled_out}
    for v_idx, cur_v in enumerate(variants):
        sig_low = (cur_v.clinvar_sig or "").lower()
        if (
            cur_v.clingen_expert_override
            and cur_v.origin in {"germline", "unknown"}
            and any(b in sig_low for b in ("benign", "likely benign"))
            and cur_v.verdict != "BENIGN_OR_PARALOG_FILTERED"
        ):
            variants[v_idx] = cur_v.model_copy(update={"verdict": "BENIGN_OR_PARALOG_FILTERED"})
            ro_ben = {
                "candidate": f"{cur_v.gene} {cur_v.hgvs_c}",
                "verdict": "CLINGEN_EXPERT_BENIGN_OVERRIDE",
                "reason": (
                    f"Stage 3A ClinVar Expert Panel / >=3-star Benign adjudication ({cur_v.clinvar_sig}, "
                    f"VID {cur_v.clinvar_vid or 'N/A'}) overrides automated pathogenicity flag."
                ),
            }
            ro_sig = json.dumps(ro_ben, sort_keys=True)
            if ro_sig not in seen_ro_3a:
                ruled_out.append(ro_ben)
                seen_ro_3a.add(ro_sig)
        elif (
            cur_v.verdict == "VUS_FRONTIER_CANDIDATE"
            and cur_v.ref_base_verified
            and (
                (cur_v.oncokb_level and cur_v.oncokb_level.upper() in {"LEVEL_1", "LEVEL_2", "LEVEL_3A", "LEVEL_R1"})
                or (cur_v.amp_asco_cap_tier and cur_v.amp_asco_cap_tier.upper() in {"TIER I", "TIER II", "LEVEL_A", "LEVEL_B"})
            )
        ):
            variants[v_idx] = cur_v.model_copy(update={"verdict": "VERIFIED_ACTIONABLE"})

    ledger_updates: dict[str, Any] = {
        "verified_variants": variants,
        "transcriptome_targets": tx_targets,
        "ruled_out": ruled_out,
        "provenance_attributions": provenances,
    }
    if oncokb_enabled_any:
        ctx.live_bio_audit["oncokb_enabled"] = True
        if oncokb_annotated_variants:
            ctx.live_bio_audit["oncokb_variants_annotated"] = oncokb_annotated_variants
        ledger_updates["oncokb_enabled"] = True
        ledger_updates["oncokb_terms_url"] = ONCOKB_TERMS_URL
        ledger_updates["oncokb_attribution_banner"] = ONCOKB_ATTRIBUTION_BANNER
        if not any(ONCOKB_TERMS_URL in p.license_or_terms_url for p in provenances):
            provenances.append(
                ProvenanceAttribution(
                    database_name="MSKCC OncoKB",
                    version_or_snapshot_date=oncokb_data_version or date.today().isoformat(),
                    license_or_terms_url=ONCOKB_TERMS_URL,
                    disclaimer_text=ONCOKB_ATTRIBUTION_BANNER,
                )
            )
            ledger_updates["provenance_attributions"] = provenances

    enriched_ledger = ledger.model_copy(update=ledger_updates)
    return _run_stage3a_alphagenome_vus_funnel(
        enriched_ledger,
        bundle,
        ctx,
        run_dir=run_dir,
        fetcher=fetcher,
        vep_meta_by_gene=vep_meta_by_gene,
        fetched_lcl_tpm_by_gene=fetched_lcl_tpm_by_gene,
    )


def _extract_clinical_status_field_from_notes(
    trusted_notes: str,
) -> dict[str, Any]:
    """Deterministically extract unambiguous ECOG PS, prior lines, active CNS mets & LMD from trusted notes."""
    out: dict[str, Any] = {}
    if not trusted_notes or not trusted_notes.strip():
        return out

    for line in re.split(r"(?:\n+|(?<=[.!?])\s+)", trusted_notes):
        clean_line = line.strip()
        if not clean_line or _TRIAL_CRITERIA_CONTEXT_RE.search(clean_line):
            continue

        for em in _ECOG_VALUE_RE.finditer(clean_line):
            prefix = clean_line[max(0, em.start() - 35) : em.start()]
            if _CLINICAL_TEXT_NEGATION_RE.search(prefix):
                continue
            val = _safe_nonneg_int_opt(em.group(1))
            if val is not None and 0 <= val <= 4:
                out["ecog_ps"] = val

        for pm in _PRIOR_LINES_RE.finditer(clean_line):
            prefix = clean_line[max(0, pm.start() - 35) : pm.start()]
            if _CLINICAL_TEXT_NEGATION_RE.search(prefix):
                continue
            val = _safe_nonneg_int_opt(pm.group(1))
            if val is not None:
                out["prior_systemic_lines_count"] = val

        for cm in _ACTIVE_CNS_METS_RE.finditer(clean_line):
            prefix = clean_line[max(0, cm.start() - 45) : cm.start()]
            if not _CLINICAL_TEXT_NEGATION_RE.search(prefix):
                out["has_active_cns_mets"] = True

        for lm in _LEPTOMENINGEAL_RE.finditer(clean_line):
            prefix = clean_line[max(0, lm.start() - 45) : lm.start()]
            if not _CLINICAL_TEXT_NEGATION_RE.search(prefix):
                out["has_leptomeningeal_disease"] = True

    return out


def _extract_ctcae_latest_value_and_ratio(
    stage2a_report: Optional[Mapping[str, Any]],
    analyte_key: str,
) -> tuple[Optional[float], Optional[float]]:
    """Extract latest unit-normalized value and ratio-to-ULN from Stage 2A `ctcae_series`."""
    if not isinstance(stage2a_report, Mapping):
        return None, None
    ctcae_map = stage2a_report.get("ctcae_series")
    if not isinstance(ctcae_map, Mapping):
        return None, None
    series = ctcae_map.get(analyte_key)
    if not isinstance(series, Mapping):
        return None, None
    draw_grades = series.get("draw_grades")
    if not isinstance(draw_grades, list) or not draw_grades:
        return None, None

    dated: list[tuple[str, Mapping[str, Any]]] = [
        (str(rec.get("draw_date") or ""), rec)
        for rec in draw_grades
        if isinstance(rec, Mapping)
    ]
    if not dated:
        return None, None
    dated.sort(key=lambda pair: pair[0])
    latest = dated[-1][1]
    eff_val = _safe_finite_float_opt(latest.get("effective_value"))
    if eff_val is None:
        eff_val = _safe_finite_float_opt(latest.get("measured_value"))
    ref_hi = _safe_finite_float_opt(latest.get("ref_high_used"))
    ratio = round(eff_val / ref_hi, 4) if (eff_val is not None and ref_hi is not None and ref_hi > 0.0) else None
    return eff_val, ratio


def _build_patient_trial_context(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    case_cfg: Optional[Mapping[str, Any]],
    ctx: _PipelineRuntimeContext,
) -> PatientTrialContext:
    raw_pt_ctx = bundle.get("patient_trial_context")
    demographics = _extract_patient_demographics(ledger, bundle, case_cfg)
    trusted_notes = _collect_trusted_clinical_notes_text(ledger, bundle, ctx)
    text_status = _extract_clinical_status_field_from_notes(trusted_notes)
    stage2a = ctx.stage2a_pharmacy_calculators if isinstance(ctx.stage2a_pharmacy_calculators, Mapping) else None

    # 1. Verified Stage 2A quantitative lab metrics (preferring Stage 2A normalized CTCAE/calculators, falling back to ledger.lab_audits)
    anc_per_ul, _ = _extract_ctcae_latest_value_and_ratio(stage2a, "ANC")
    if anc_per_ul is None:
        anc_per_ul, _ = _extract_latest_lab_value_and_uln(
            ledger.lab_audits, ("ANC", "Absolute Neutrophil Count", "Neutrophils, Absolute"), "ANC"
        )

    platelets_per_ul, _ = _extract_ctcae_latest_value_and_ratio(stage2a, "Platelets")
    if platelets_per_ul is None:
        platelets_per_ul, _ = _extract_latest_lab_value_and_uln(
            ledger.lab_audits, ("Platelets", "Platelet Count", "PLT"), "Platelets"
        )

    hemoglobin_g_dl, _ = _extract_ctcae_latest_value_and_ratio(stage2a, "Hemoglobin")
    if hemoglobin_g_dl is None:
        hemoglobin_g_dl, _ = _extract_latest_lab_value_and_uln(
            ledger.lab_audits, ("Hemoglobin", "Hgb", "HGB"), "Hemoglobin"
        )

    odwg = stage2a.get("nci_odwg_hepatic") if isinstance(stage2a, Mapping) and isinstance(stage2a.get("nci_odwg_hepatic"), Mapping) else None
    tbil_mg_dl, tbil_uln_ratio = _extract_ctcae_latest_value_and_ratio(stage2a, "Total_Bilirubin")
    if odwg is not None:
        if tbil_mg_dl is None:
            tbil_mg_dl = _safe_finite_float_opt(odwg.get("total_bilirubin_mg_dl"))
        if tbil_uln_ratio is None:
            tbil_uln_ratio = _safe_finite_float_opt(odwg.get("tbil_uln_ratio"))
    if tbil_mg_dl is None or tbil_uln_ratio is None:
        fb_tbil, fb_tbil_ratio = _extract_latest_lab_value_and_uln(
            ledger.lab_audits,
            ("Total_Bilirubin", "Total Bilirubin", "Bilirubin, Total", "TBIL"),
            "Total_Bilirubin",
            default_uln=_safe_finite_float_opt(demographics.get("tbil_uln_mg_dl")) or 1.2,
        )
        if tbil_mg_dl is None:
            tbil_mg_dl = fb_tbil
        if tbil_uln_ratio is None:
            tbil_uln_ratio = fb_tbil_ratio

    _, ast_uln_ratio = _extract_ctcae_latest_value_and_ratio(stage2a, "AST")
    if ast_uln_ratio is None and odwg is not None:
        ast_uln_ratio = _safe_finite_float_opt(odwg.get("ast_uln_ratio"))
    if ast_uln_ratio is None:
        _, ast_uln_ratio = _extract_latest_lab_value_and_uln(
            ledger.lab_audits,
            ("AST", "AST (SGOT)", "Aspartate Aminotransferase"),
            "AST",
            default_uln=_safe_finite_float_opt(demographics.get("ast_uln_u_l")) or 40.0,
        )

    _, alt_uln_ratio = _extract_ctcae_latest_value_and_ratio(stage2a, "ALT")
    if alt_uln_ratio is None:
        _, alt_uln_ratio = _extract_latest_lab_value_and_uln(
            ledger.lab_audits,
            ("ALT", "ALT (SGPT)", "Alanine Aminotransferase"),
            "ALT",
            default_uln=40.0,
        )

    crcl_ml_min: Optional[float] = None
    if isinstance(stage2a, Mapping) and isinstance(stage2a.get("cockcroft_gault_crcl"), Mapping):
        crcl_ml_min = _safe_finite_float_opt(stage2a["cockcroft_gault_crcl"].get("crcl_ml_min"))
    if crcl_ml_min is None:
        crcl_ml_min = _safe_finite_float_opt(ledger.patient_safety_profile.cockcroft_gault_crcl_ml_min)

    egfr_ml_min = _safe_finite_float_opt(ledger.patient_safety_profile.egfr_ml_min)
    if egfr_ml_min is None:
        egfr_ml_min, _ = _extract_latest_lab_value_and_uln(
            ledger.lab_audits, ("eGFR", "EGFR", "Estimated GFR"), "eGFR"
        )

    qtc_ms = _safe_finite_float_opt(ledger.patient_safety_profile.baseline_qtc_ms)
    if qtc_ms is None and isinstance(stage2a, Mapping) and isinstance(stage2a.get("qtc_burden"), Mapping):
        qtc_ms = _safe_finite_float_opt(stage2a["qtc_burden"].get("qtc_ms"))
    if qtc_ms is None:
        qtc_ms = _safe_finite_float_opt(demographics.get("baseline_qtc_ms"))

    # 2. Demographics, ECOG, prior systemic lines, washout days, CNS/LMD status & Stage 2B biomarkers
    age_years = _safe_finite_float_opt(demographics.get("age_years"))
    raw_sex = demographics.get("sex") or ledger.patient_safety_profile.sex
    sex = str(raw_sex).strip() if isinstance(raw_sex, str) and raw_sex.strip() else None
    raw_country = demographics.get("patient_country")
    patient_country = str(raw_country).strip() if isinstance(raw_country, str) and raw_country.strip() else None

    ecog_ps = _safe_nonneg_int_opt(demographics.get("ecog_ps"))
    if ecog_ps is None:
        ecog_ps = _safe_nonneg_int_opt(ledger.patient_safety_profile.ecog_ps)
    if ecog_ps is None:
        ecog_ps = _safe_nonneg_int_opt(text_status.get("ecog_ps"))
    if ecog_ps is not None and ecog_ps > 5:
        ecog_ps = None

    prior_systemic_lines_count = _safe_nonneg_int_opt(demographics.get("prior_systemic_lines_count"))
    if prior_systemic_lines_count is None:
        prior_systemic_lines_count = _safe_nonneg_int_opt(text_status.get("prior_systemic_lines_count"))

    days_since_last_systemic_tx = _safe_nonneg_int_opt(demographics.get("days_since_last_systemic_tx"))
    if days_since_last_systemic_tx is None:
        cfg_ctx = (
            case_cfg.get("patient_context")
            if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
            else {}
        )
        explicit_ref_date = _safe_parse_optional_date(
            bundle.get("reference_date") or cfg_ctx.get("reference_date")
        )
        explicit_last_tx_date = _safe_parse_optional_date(
            bundle.get("last_systemic_tx_date")
            or demographics.get("last_systemic_tx_date")
            or cfg_ctx.get("last_systemic_tx_date")
        )
        if explicit_last_tx_date is not None:
            ref_d = explicit_ref_date or ledger.coverage_manifest.captured_at_utc.date()
            delta_d = (ref_d - explicit_last_tx_date).days
            if delta_d >= 0:
                days_since_last_systemic_tx = delta_d
        elif explicit_ref_date is not None:
            onco_end_dates = [
                m.end_date
                for m in ledger.medications
                if m.status in {"COMPLETED", "HELD"}
                and m.end_date is not None
                and _is_oncology_drug_name(m.canonical_name)
            ]
            if onco_end_dates and not any(
                m.status in {"ACTIVE", "OFF_EHR_ACTIVE"} and _is_oncology_drug_name(m.canonical_name)
                for m in ledger.medications
            ):
                delta_d = (explicit_ref_date - max(onco_end_dates)).days
                if delta_d >= 0:
                    days_since_last_systemic_tx = delta_d

    has_active_cns_mets: Optional[bool] = (
        bool(demographics["has_active_cns_mets"])
        if isinstance(demographics.get("has_active_cns_mets"), bool)
        else text_status.get("has_active_cns_mets")
    )
    has_treated_stable_cns_mets: Optional[bool] = (
        bool(demographics["has_treated_stable_cns_mets"])
        if isinstance(demographics.get("has_treated_stable_cns_mets"), bool)
        else (
            True
            if (
                not has_active_cns_mets
                and trusted_notes
                and re.search(r"\b(?:treated|stable|irradiated|resected)\s+(?:brain|cns)\s+metastas(?:es|is)\b", trusted_notes, re.IGNORECASE)
            )
            else None
        )
    )
    has_untreated_asymptomatic_cns_mets: Optional[bool] = (
        bool(demographics["has_untreated_asymptomatic_cns_mets"])
        if isinstance(demographics.get("has_untreated_asymptomatic_cns_mets"), bool)
        else (
            True
            if (
                trusted_notes
                and re.search(r"\basymptomatic\s+untreated\s+(?:brain|cns)\s+metastas(?:es|is)\b", trusted_notes, re.IGNORECASE)
            )
            else None
        )
    )
    has_leptomeningeal_disease: Optional[bool] = (
        bool(demographics["has_leptomeningeal_disease"])
        if isinstance(demographics.get("has_leptomeningeal_disease"), bool)
        else text_status.get("has_leptomeningeal_disease")
    )
    kps_score = _safe_nonneg_int_opt(demographics.get("kps_score")) or _safe_nonneg_int_opt(ledger.patient_safety_profile.kps_score)
    lvef_pct = _safe_finite_float_opt(demographics.get("baseline_lvef_pct")) or _safe_finite_float_opt(ledger.patient_safety_profile.baseline_lvef_pct)
    bsa_m2 = _safe_finite_float_opt(demographics.get("bsa_m2")) or _safe_finite_float_opt(ledger.patient_safety_profile.bsa_m2)
    has_liver_metastases: Optional[bool] = (
        bool(bundle["has_liver_metastases"])
        if isinstance(bundle.get("has_liver_metastases"), bool)
        else (
            True
            if (
                trusted_notes
                and re.search(r"\b(?:liver|hepatic)\s+metastas(?:es|is)\b", trusted_notes, re.IGNORECASE)
                and not re.search(r"\bno\s+(?:evidence\s+of\s+)?(?:liver|hepatic)\s+metastas", trusted_notes, re.IGNORECASE)
            )
            else None
        )
    )
    has_gilbert_syndrome: Optional[bool] = (
        bool(bundle["has_gilbert_syndrome"])
        if isinstance(bundle.get("has_gilbert_syndrome"), bool)
        else (
            True
            if (
                trusted_notes
                and re.search(r"\bgilbert(?:'?s)?\s+syndrome\b", trusted_notes, re.IGNORECASE)
            )
            else None
        )
    )
    days_since_last_rt: Optional[int] = _safe_nonneg_int_opt(demographics.get("days_since_last_rt"))
    if days_since_last_rt is None and ledger.prior_radiation_courses:
        rt_end_dates = [r.end_date for r in ledger.prior_radiation_courses if r.end_date is not None]
        if rt_end_dates:
            ref_d_rt = _safe_parse_optional_date(bundle.get("reference_date")) or ledger.coverage_manifest.captured_at_utc.date()
            delta_rt = (ref_d_rt - max(rt_end_dates)).days
            if delta_rt >= 0:
                days_since_last_rt = delta_rt

    actionable_biomarkers = _collect_verified_actionable_biomarkers(ledger, bundle, case_cfg, ctx)

    enriched_optional_fields: dict[str, Any] = {
        "age_years": age_years,
        "sex": sex,
        "patient_country": patient_country,
        "anc_per_ul": anc_per_ul,
        "platelets_per_ul": platelets_per_ul,
        "hemoglobin_g_dl": hemoglobin_g_dl,
        "total_bilirubin_mg_dl": tbil_mg_dl,
        "total_bilirubin_uln_ratio": tbil_uln_ratio,
        "ast_uln_ratio": ast_uln_ratio,
        "alt_uln_ratio": alt_uln_ratio,
        "crcl_ml_min": crcl_ml_min,
        "egfr_ml_min": egfr_ml_min,
        "qtc_ms": qtc_ms,
        "ecog_ps": ecog_ps,
        "kps_score": kps_score,
        "lvef_pct": lvef_pct,
        "bsa_m2": bsa_m2,
        "has_liver_metastases": has_liver_metastases,
        "has_gilbert_syndrome": has_gilbert_syndrome,
        "prior_systemic_lines_count": prior_systemic_lines_count,
        "days_since_last_systemic_tx": days_since_last_systemic_tx,
        "days_since_last_rt": days_since_last_rt,
        "has_active_cns_mets": has_active_cns_mets,
        "has_treated_stable_cns_mets": has_treated_stable_cns_mets,
        "has_untreated_asymptomatic_cns_mets": has_untreated_asymptomatic_cns_mets,
        "has_leptomeningeal_disease": has_leptomeningeal_disease,
    }

    if isinstance(raw_pt_ctx, Mapping):
        base_ctx = PatientTrialContext.model_validate(raw_pt_ctx)
        patch: dict[str, Any] = {}
        for k, v in enriched_optional_fields.items():
            if v is not None and (k not in raw_pt_ctx or raw_pt_ctx.get(k) is None):
                patch[k] = v
        if actionable_biomarkers and "actionable_biomarkers" not in raw_pt_ctx and not base_ctx.actionable_biomarkers:
            patch["actionable_biomarkers"] = actionable_biomarkers
        if ledger.prior_radiation_courses and "prior_radiation" not in raw_pt_ctx and not base_ctx.prior_radiation:
            patch["prior_radiation"] = True
        return base_ctx.model_copy(update=patch) if patch else base_ctx

    patient_ctx_cfg = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    diagnosis = ctx.primary_condition or str(patient_ctx_cfg.get("diagnosis_summary") or "")

    def _is_vaccine_med(name: str) -> bool:
        low = (name or "").strip().lower()
        return any(tok in low for tok in _INVESTIGATIONAL_VACCINE_TOKENS)

    has_vaccine = any(_is_vaccine_med(m.canonical_name) for m in ledger.medications)
    active_meds = [
        m.canonical_name
        for m in ledger.medications
        if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"} and not _is_vaccine_med(m.canonical_name)
    ]
    # Strictly filter `prior_therapies` to antineoplastic agents so supportive meds never trigger false prior-line exclusions!
    prior_therapies = [
        m.canonical_name
        for m in ledger.medications
        if m.status in {"COMPLETED", "HELD", "OFF_EHR_ACTIVE"}
        and not _is_vaccine_med(m.canonical_name)
        and (_is_antineoplastic_therapy_entry(m.canonical_name) or _is_oncology_drug_name(m.canonical_name))
    ]
    seen_prior_low = {p.lower() for p in (*prior_therapies, *active_meds)}
    _prior_chemo_re = re.compile(
        r"\b(m?FOLFIRINOX|FOLFOX|FOLFIRI|NALIRIFOX|gemcitabine(?:\s*(?:\+|/|and)\s*nab-paclitaxel)?|"
        r"carboplatin|cisplatin|temozolomide|capecitabine)\b",
        re.IGNORECASE,
    )
    for _, txt, prov in ctx.clinical_docs:
        if prov not in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} or not txt:
            continue
        for cm in _prior_chemo_re.finditer(txt):
            sent_start = max(txt.rfind(".", 0, cm.start()), txt.rfind("\n", 0, cm.start())) + 1
            sent_end = min(
                [p for p in (txt.find(".", cm.end()), txt.find("\n", cm.end())) if p != -1] or [len(txt)]
            )
            sent_low = txt[sent_start:sent_end].lower()
            if any(
                cue in sent_low
                for cue in ("cycle", "completed", "received", "prior", "post-", "induction", "hospitalized", "treated with", "first-line", "1l ")
            ) and not any(
                hyp_cue in sent_low for hyp_cue in ("avoid ", "future ", "if progression", "contraindicated")
            ):
                regimen = cm.group(1).strip()
                if regimen.lower() not in seen_prior_low:
                    prior_therapies.append(regimen)
                    seen_prior_low.add(regimen.lower())

    inferred_disease_status: Literal["NED", "STABLE", "RECURRENT", "PROGRESSIVE", "NEWLY_DIAGNOSED", "UNKNOWN"] = "STABLE"
    if ledger.response_assessments:
        latest_ra = sorted(ledger.response_assessments, key=lambda r: r.scan_date)[-1]
        rc_up = latest_ra.response_call.strip().upper()
        if rc_up in {"PD", "ICPD", "PMD"}:
            inferred_disease_status = "PROGRESSIVE"
        elif rc_up in {"CR", "CMR"}:
            inferred_disease_status = "NED"
        else:
            inferred_disease_status = "STABLE"

    has_prior_tmz = any("temozolomide" in t.lower() for t in (*prior_therapies, *active_meds))
    return PatientTrialContext(
        diagnosis=diagnosis,
        disease_status=inferred_disease_status,
        prior_therapies=prior_therapies,
        active_medications=active_meds,
        prior_radiation=bool(ledger.prior_radiation_courses),
        prior_temozolomide=has_prior_tmz,
        prior_personalized_vaccine=has_vaccine,
        germline_hazards=list(ledger.patient_safety_profile.germline_predisposition_hazards),
        actionable_biomarkers=actionable_biomarkers,
        allow_conditional_at_progression=True,
        treat_washout_as_scheduling_caveat=True,
        **enriched_optional_fields,
    )


def _bib_entry_from_pubmed_article(
    article: Mapping[str, Any],
    default_year: int,
) -> Optional[BibEntry]:
    if bool(article.get("is_retracted", False)):
        return None
    title = str(article.get("title") or "").strip().rstrip(".")
    if not title:
        return None
    pmid = re.sub(r"^PMID:\s*", "", str(article.get("pmid") or "").strip(), flags=re.IGNORECASE) or None
    doi = str(article.get("doi") or "").strip() or None
    raw_authors = article.get("authors") or []
    authors = [str(a).strip() for a in raw_authors if str(a).strip()]
    year_val = article.get("year")
    try:
        year = int(year_val) if year_val is not None else default_year
    except (TypeError, ValueError):
        year = default_year
    if not (1800 <= year <= 2100):
        year = default_year
    journal = str(article.get("journal") or "PubMed").strip()
    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else (f"https://doi.org/{doi}" if doi else None)
    key_seed_authors = authors if authors else [f"pmid{pmid}" if pmid else "article"]
    return BibEntry(
        cite_key=make_cite_key(key_seed_authors, year, title),
        entry_type="article",
        title=title,
        authors=authors,
        year=year,
        journal=journal,
        doi=doi,
        pmid=pmid,
        url=url,
    )


def _bib_entry_from_openalex_work(
    work: Mapping[str, Any],
    default_year: int,
) -> Optional[BibEntry]:
    if bool(work.get("is_retracted", False)):
        return None
    title = str(work.get("title") or work.get("display_name") or "").strip().rstrip(".")
    if not title:
        return None
    doi = str(work.get("doi") or "").strip() or None
    if doi:
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE).strip()
    pmid = re.sub(r"^PMID:\s*", "", str(work.get("pmid") or "").strip(), flags=re.IGNORECASE) or None
    raw_authors = work.get("authors") or []
    authors = [str(a).strip() for a in raw_authors if str(a).strip()]
    year_val = work.get("year") or work.get("publication_year")
    try:
        year = int(year_val) if year_val is not None else default_year
    except (TypeError, ValueError):
        year = default_year
    if not (1800 <= year <= 2100):
        year = default_year
    journal = str(work.get("venue") or "OpenAlex").strip()
    url = f"https://doi.org/{doi}" if doi else (str(work.get("open_access_url") or "").strip() or None)
    key_seed_authors = authors if authors else [f"pmid{pmid}" if pmid else "work"]
    return BibEntry(
        cite_key=make_cite_key(key_seed_authors, year, title),
        entry_type="article",
        title=title,
        authors=authors,
        year=year,
        journal=journal,
        doi=doi,
        pmid=pmid,
        url=url,
    )


def _merge_and_render_bibtex(
    ctx: _PipelineRuntimeContext,
    new_entries: Sequence[BibEntry],
    *,
    fetcher: Optional[Any] = None,
    extra_dois: Sequence[str] = (),
    extra_pmids: Sequence[str] = (),
) -> None:
    """Merge existing + newly fetched verified BibEntry items and render deterministic `refs.bib` text."""
    entries: list[BibEntry] = []
    if ctx.bibtex_text and ctx.bibtex_text.strip() and not ctx.bib_entries:
        try:
            entries.extend(parse_bibtex(ctx.bibtex_text))
        except (ValueError, TypeError) as exc:
            logger.debug("Ignoring unparseable existing bibtex_text during merge: %s", exc)
    entries.extend(ctx.bib_entries)
    entries.extend(new_entries)

    # Optionally enrich bare DOIs/PMIDs via BibTeXBuilder when a live BioApiClient is attached
    bio_client = getattr(fetcher, "client", None) if fetcher is not None else None
    if isinstance(bio_client, BioApiClient) and not bio_client.offline_only and (extra_dois or extra_pmids):
        builder = BibTeXBuilder(bio_client)
        for doi in extra_dois:
            try:
                entries.append(builder.fetch_from_doi(doi))
            except (BioApiError, ValueError, RuntimeError, OSError) as exc:
                logger.debug("Skipping DOI BibTeX enrichment for %s: %s", doi, exc)
                continue
        for pmid in extra_pmids:
            try:
                entries.append(builder.fetch_from_pmid(pmid))
            except (BioApiError, ValueError, RuntimeError, OSError) as exc:
                logger.debug("Skipping PMID BibTeX enrichment for %s: %s", pmid, exc)
                continue

    deduped: list[BibEntry] = []
    seen_dois: set[str] = set()
    seen_pmids: set[str] = set()
    seen_titles: set[str] = set()
    used_keys: set[str] = set()

    for entry in entries:
        doi_norm = entry.doi.strip().lower() if entry.doi else ""
        pmid_norm = entry.pmid.strip() if entry.pmid else ""
        title_norm = re.sub(r"[^a-z0-9]+", " ", entry.title.lower()).strip()
        if doi_norm and doi_norm in seen_dois:
            continue
        if pmid_norm and pmid_norm in seen_pmids:
            continue
        if not doi_norm and not pmid_norm and title_norm and title_norm in seen_titles:
            continue

        if doi_norm:
            seen_dois.add(doi_norm)
        if pmid_norm:
            seen_pmids.add(pmid_norm)
        if title_norm:
            seen_titles.add(title_norm)

        base_key = entry.cite_key
        key = base_key
        suffix = 2
        while key in used_keys:
            key = f"{base_key}_{suffix}"
            suffix += 1
        used_keys.add(key)
        deduped.append(entry.model_copy(update={"cite_key": key}))

    if deduped:
        ctx.bib_entries = deduped
        ctx.bibtex_text = render_bibtex(deduped)


def _index_live_pubmed_response(
    resp: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    *,
    default_year: int,
) -> list[BibEntry]:
    articles_raw = resp.get("articles") or resp.get("results") or []
    bib_entries: list[BibEntry] = []
    for art in articles_raw:
        if not isinstance(art, Mapping):
            continue
        if bool(art.get("is_retracted", False)):
            continue
        pmid = re.sub(r"^PMID:\s*", "", str(art.get("pmid") or "").strip(), flags=re.IGNORECASE)
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(art.get("doi") or "").strip(), flags=re.IGNORECASE).strip()
        title = str(art.get("title") or "").strip()
        abstract = str(art.get("abstract") or "").strip()
        text_body = abstract or title
        is_preprint = bool(art.get("is_preprint", False)) or str(art.get("source") or "").upper() == "PPR"
        if is_preprint and text_body and not text_body.startswith("[PREPRINT"):
            text_body = f"[PREPRINT — NOT PEER-REVIEWED] {text_body}"
        doc_id = f"PMID:{pmid}" if pmid else (f"DOI:{doi}" if doi else f"pubmed:{_slugify_id(title)}")
        if is_preprint:
            ctx.preprint_doc_ids.add(doc_id)
        if text_body and not ctx.sentence_index.has_document(doc_id):
            ctx.sentence_index.index_document(
                doc_id,
                text_body,
                provenance="BIO_API_GROUNDED",
            )
        if not is_preprint:
            entry = _bib_entry_from_pubmed_article(art, default_year)
            if entry is not None:
                bib_entries.append(entry)
    return bib_entries


def _index_live_openalex_response(
    resp: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    *,
    default_year: int,
) -> list[BibEntry]:
    works_raw = resp.get("works") or resp.get("results") or []
    bib_entries: list[BibEntry] = []
    for work in works_raw:
        if not isinstance(work, Mapping):
            continue
        if bool(work.get("is_retracted", False)):
            continue
        pmid = re.sub(r"^PMID:\s*", "", str(work.get("pmid") or "").strip(), flags=re.IGNORECASE)
        doi = str(work.get("doi") or "").strip()
        if doi:
            doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE).strip()
        title = str(work.get("title") or work.get("display_name") or "").strip()
        abstract = str(work.get("abstract") or "").strip()
        if not abstract and isinstance(work.get("abstract_inverted_index"), Mapping):
            abstract = reconstruct_abstract_from_inverted_index(work["abstract_inverted_index"])
        text_body = abstract or title
        is_preprint = bool(work.get("is_preprint", False))
        if is_preprint and text_body and not text_body.startswith("[PREPRINT"):
            text_body = f"[PREPRINT — NOT PEER-REVIEWED] {text_body}"
        if pmid:
            doc_id = f"PMID:{pmid}"
        elif doi:
            doc_id = f"DOI:{doi}"
        else:
            doc_id = f"openalex:{_slugify_id(title)}"
        if is_preprint:
            ctx.preprint_doc_ids.add(doc_id)
        if text_body and not ctx.sentence_index.has_document(doc_id):
            ctx.sentence_index.index_document(
                doc_id,
                text_body,
                provenance="BIO_API_GROUNDED",
            )
        if not is_preprint:
            entry = _bib_entry_from_openalex_work(work, default_year)
            if entry is not None:
                bib_entries.append(entry)
    return bib_entries


def _resolve_full_ctgov_study(
    item: Mapping[str, Any],
    fetcher: Any,
    ctx: _PipelineRuntimeContext,
    *,
    stage: str,
) -> Optional[dict[str, Any]]:
    """Ensure a CT.gov study record carries full `protocolSection` (reading disk cache or fetching by NCT ID)."""
    if isinstance(item.get("protocolSection"), Mapping):
        return dict(item)
    nested = item.get("study")
    if isinstance(nested, Mapping) and isinstance(nested.get("protocolSection"), Mapping):
        return dict(nested)

    nct_id = str(item.get("nct_id") or item.get("nctId") or "").strip().upper()
    if not re.fullmatch(r"NCT\d{8}", nct_id):
        return None

    # Check fetcher's local redacted evidence cache before issuing a follow-up query
    fetcher_cache = getattr(fetcher, "cache_dir", None)
    if fetcher_cache is not None:
        cached_file = Path(fetcher_cache) / "trials" / f"{nct_id}.json"
        if cached_file.is_file():
            try:
                loaded = json.loads(cached_file.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping) and isinstance(loaded.get("protocolSection"), Mapping):
                    return dict(loaded)
            except ValueError:
                pass

    detail = _safe_bio_query(fetcher, ctx, "ctgov", nct_id, limit=1, stage=stage)
    if not detail:
        return None
    if isinstance(detail.get("protocolSection"), Mapping):
        return dict(detail)
    if isinstance(detail.get("study"), Mapping) and isinstance(detail["study"].get("protocolSection"), Mapping):
        return dict(detail["study"])
    for st in detail.get("studies") or ():
        if isinstance(st, Mapping) and isinstance(st.get("protocolSection"), Mapping):
            return dict(st)
    return None


_DIAGNOSTIC_PAREN_TOKEN_RE = re.compile(
    r"\b(?:IDH[12]?|WHO|grade\s*[1-4IV]+|HER2(?:-low|-ultralow|\+|-)?|HR[+-]|ER[+-]|PR[+-]|"
    r"TNBC|MSI(?:-H)?|MSS|dMMR|pMMR|BRCA[12]?|EGFR|ALK|ROS1|RET|MET|KRAS|BRAF|NTRK|1p/?19q)\b",
    re.IGNORECASE,
)


def _normalize_condition_for_bio_search(raw_cond: str) -> str:
    """Preserve clinically defining molecular/grade parentheticals while stripping anatomical side/lobe qualifiers."""
    def _keep_or_drop_paren(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if _DIAGNOSTIC_PAREN_TOKEN_RE.search(inner):
            return f" {inner} "
        return " "

    preserved_parens = re.sub(r"\(([^)]*)\)", _keep_or_drop_paren, raw_cond or "")
    stripped = _ANATOMICAL_QUALIFIER_RE.sub(" ", preserved_parens)
    cleaned = re.sub(r"\s+", " ", stripped).strip(" ,;-:")
    if cleaned:
        return cleaned
    fallback = re.sub(r"\s+", " ", preserved_parens).strip(" ,;-:")
    return fallback or ""


def _infer_broader_disease_class(cond_clean: str) -> Optional[str]:
    """Map narrow histology subtypes to a clean broader disease-class fallback for CT.gov search."""
    low = (cond_clean or "").lower()
    if any(tok in low for tok in ("astrocytoma", "oligodendroglioma", "glioblastoma", "gbm", "ependymoma")):
        return "glioma"
    if any(tok in low for tok in ("adenocarcinoma", "squamous cell carcinoma", "nsclc")):
        return "lung cancer" if "lung" in low or "nsclc" in low else None
    if any(tok in low for tok in ("ductal carcinoma", "lobular carcinoma", "tnbc")):
        return "breast cancer"
    if any(tok in low for tok in ("colon cancer", "rectal cancer", "colorectal")):
        return "colorectal cancer"
    if any(tok in low for tok in ("pancreatic ductal", "pdac")):
        return "pancreatic cancer"
    return None


def _collect_stage3b_queries(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    case_cfg: Optional[Mapping[str, Any]],
    ctx: _PipelineRuntimeContext,
) -> tuple[list[str], list[str], list[str]]:
    """Build bounded neutral PubMed, OpenAlex, and ClinicalTrials.gov v2 queries from patient clinical/omic state."""
    patient_ctx_cfg = (
        case_cfg.get("patient_context")
        if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
        else {}
    )
    raw_cond = ctx.primary_condition or str(patient_ctx_cfg.get("diagnosis_summary") or "").strip()
    cond_clean = _normalize_condition_for_bio_search(raw_cond)

    drivers: list[str] = []
    driver_alleles: list[str] = []
    for var in ledger.verified_variants:
        if var.verdict in {"VERIFIED_ACTIONABLE", "VERIFIED_GERMLINE_HAZARD"}:
            g = var.gene.upper()
            if g not in drivers:
                drivers.append(g)
            lbl = _format_variant_biomarker_label(g, var.hgvs_p)
            if lbl and lbl not in driver_alleles:
                driver_alleles.append(lbl)

    # Top expressed targets (skip low/silent genes)
    expressed_sorted = sorted(
        ledger.transcriptome_targets,
        key=lambda t: float(t.value),
        reverse=True,
    )
    top_targets: list[str] = []
    for rec in expressed_sorted:
        threshold = 2.0 if "log2" in rec.metric_unit.lower() else 5.0
        if rec.value >= threshold:
            g = rec.gene.upper()
            if g not in top_targets:
                top_targets.append(g)
    if not top_targets:
        for g in ctx.genetic_markers:
            if g not in drivers and g not in top_targets:
                top_targets.append(g)

    active_meds = _collect_patient_medications_for_fda(ledger, bundle, max_meds=2)

    lit_queries: list[str] = []
    if isinstance(bundle.get("live_literature_queries"), list):
        lit_queries.extend(str(q).strip() for q in bundle["live_literature_queries"] if str(q).strip())
    if active_meds:
        lit_queries.append(f"{cond_clean} {active_meds[0]}".strip())
    if driver_alleles:
        lit_queries.append(f"{cond_clean} {' '.join(driver_alleles[:2])}".strip())
    elif drivers:
        lit_queries.append(f"{cond_clean} {' '.join(drivers[:2])}".strip())
    for tgt in top_targets[:2]:
        lit_queries.append(f"{cond_clean} {tgt}".strip())
    if not lit_queries:
        lit_queries.append(cond_clean or "solid tumor")

    # Deduplicate preserving order
    pubmed_queries = list(dict.fromkeys(lit_queries))[:4]
    openalex_queries = list(dict.fromkeys(lit_queries))[:3]

    ctgov_queries: list[str] = []
    if isinstance(bundle.get("live_trial_queries"), list):
        ctgov_queries.extend(str(q).strip() for q in bundle["live_trial_queries"] if str(q).strip())
    if driver_alleles:
        ctgov_queries.append(f"{cond_clean} {driver_alleles[0]}".strip())
    elif drivers:
        ctgov_queries.append(f"{cond_clean} {drivers[0]}".strip())
    else:
        ctgov_queries.append(cond_clean or "solid tumor")
    for tgt in top_targets[:2]:
        ctgov_queries.append(f"{cond_clean} {tgt}".strip())
    if isinstance(bundle.get("live_trial_ncts"), list):
        for nct in bundle["live_trial_ncts"]:
            clean_nct = str(nct).strip().upper()
            if re.fullmatch(r"NCT\d{8}", clean_nct):
                ctgov_queries.append(clean_nct)

    ctgov_queries = list(dict.fromkeys(ctgov_queries))[:4]
    return pubmed_queries, openalex_queries, ctgov_queries


def _run_default_stage3b_trials_and_bib(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    *,
    case_cfg: Optional[Mapping[str, Any]] = None,
    run_dir: Optional[Path] = None,
) -> CaseLedger:
    """Real Stage 3B live PubMed/OpenAlex literature, CT.gov v2 TrialEligibilityCard parsing, BibTeX compilation & [S#] export."""
    trial_cards = list(ledger.trial_cards)
    seen_ncts = {tc.nct_id.upper() for tc in trial_cards}
    newly_built_ncts: set[str] = set()
    pt_ctx = _build_patient_trial_context(ledger, bundle, case_cfg, ctx)

    raw_trials = bundle.get("raw_trial_studies")
    if isinstance(raw_trials, list) and raw_trials:
        for study in raw_trials:
            if not isinstance(study, Mapping):
                continue
            card = build_trial_eligibility_card(
                study,
                patient_context=pt_ctx,
                sentence_index=ctx.sentence_index,
                defer_cohort_non_trial_cues=True,
            )
            if card.nct_id.upper() not in seen_ncts:
                trial_cards.append(card)
                seen_ncts.add(card.nct_id.upper())
                newly_built_ncts.add(card.nct_id.upper())

    # Programmatic BibTeX compilation via real BibTeXBuilder (offline replay_cache, zero network!)
    bib_fixtures = bundle.get("bibtex_fixtures")
    if isinstance(bib_fixtures, Mapping):
        replay_cache = bib_fixtures.get("replay_cache")
        if isinstance(replay_cache, Mapping):
            client = BioApiClient(replay_cache=replay_cache, offline_only=True)
            builder = BibTeXBuilder(client)
            compiled_entries, compiled_bib = builder.build_refs_bib(
                dois=bib_fixtures.get("dois") or (),
                pmids=bib_fixtures.get("pmids") or (),
            )
            if compiled_entries:
                ctx.bib_entries.extend(compiled_entries)
            if compiled_bib.strip():
                ctx.bibtex_text = compiled_bib
    elif isinstance(bundle.get("bib_entries"), list) and bundle["bib_entries"]:
        entries = [BibEntry.model_validate(e) for e in bundle["bib_entries"] if isinstance(e, Mapping)]
        if entries:
            ctx.bib_entries.extend(entries)
            ctx.bibtex_text = render_bibtex(entries)

    # Live Bio-API Grounding (Stage 3B): NCBI PubMed, OpenAlex, and ClinicalTrials.gov v2
    fetcher = _resolve_live_bio_fetcher(ctx, run_dir)
    if fetcher is not None:
        default_year = ledger.coverage_manifest.captured_at_utc.year
        pubmed_queries, openalex_queries, ctgov_queries = _collect_stage3b_queries(
            ledger, bundle, case_cfg, ctx
        )
        new_bib_entries: list[BibEntry] = []

        # 3B.1: Live NCBI PubMed literature
        for pq in pubmed_queries:
            pm_resp = _safe_bio_query(fetcher, ctx, "ncbi_pubmed", pq, limit=3, stage="stage3b")
            if pm_resp:
                new_bib_entries.extend(
                    _index_live_pubmed_response(pm_resp, ctx, default_year=default_year)
                )

        # 3B.2: Live OpenAlex & Europe PMC literature
        for oq in openalex_queries:
            oa_resp = _safe_bio_query(fetcher, ctx, "openalex", oq, limit=3, stage="stage3b")
            if oa_resp:
                new_bib_entries.extend(
                    _index_live_openalex_response(oa_resp, ctx, default_year=default_year)
                )
        for epq in pubmed_queries[:2]:
            ep_resp = _safe_bio_query(fetcher, ctx, "europepmc", epq, limit=3, stage="stage3b")
            if ep_resp:
                new_bib_entries.extend(
                    _index_live_pubmed_response(ep_resp, ctx, default_year=default_year)
                )

        if new_bib_entries:
            _merge_and_render_bibtex(ctx, new_bib_entries, fetcher=fetcher)

        # 3B.3: Live ClinicalTrials.gov v2 studies -> full Inclusion/Exclusion parsing via build_trial_eligibility_card()
        def _ingest_ctgov_query(tq: str) -> int:
            added = 0
            ct_resp = _safe_bio_query(fetcher, ctx, "ctgov", tq, limit=5, stage="stage3b")
            if not ct_resp:
                return 0
            candidates: list[Mapping[str, Any]] = []
            if isinstance(ct_resp.get("protocolSection"), Mapping) or isinstance(ct_resp.get("study"), Mapping):
                candidates.append(ct_resp)
            for st in ct_resp.get("studies") or ():
                if isinstance(st, Mapping):
                    candidates.append(st)

            for raw_item in candidates:
                full_study = _resolve_full_ctgov_study(raw_item, fetcher, ctx, stage="stage3b")
                if full_study is None:
                    continue
                try:
                    card = build_trial_eligibility_card(
                        full_study,
                        patient_context=pt_ctx,
                        sentence_index=ctx.sentence_index,
                        defer_cohort_non_trial_cues=True,
                    )
                except Exception as exc:
                    ctx.live_bio_audit.setdefault("errors", []).append(
                        {"stage": "stage3b", "source": "ctgov_parse", "query": tq, "error": redact_text(str(exc))[:240]}
                    )
                    continue
                if card.nct_id.upper() not in seen_ncts:
                    trial_cards.append(card)
                    seen_ncts.add(card.nct_id.upper())
                    newly_built_ncts.add(card.nct_id.upper())
                    added += 1
            return added

        ctgov_added_total = 0
        for tq in ctgov_queries:
            ctgov_added_total += _ingest_ctgov_query(tq)

        # Also live-verify EVERY NCT ID explicitly referenced in trusted clinical records/CGP appendices
        # BEFORE Stage 4 runs so Stage 4 never treats chart-mentioned trials as unverified!
        chart_ncts: list[str] = []
        seen_chart_ncts: set[str] = set()
        for _, doc_txt, prov in ctx.clinical_docs:
            if prov not in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} or not doc_txt:
                continue
            for m_nct in re.finditer(r"\bNCT\d{8}\b", doc_txt, re.IGNORECASE):
                nct_up = m_nct.group(0).upper()
                if nct_up not in seen_ncts and nct_up not in seen_chart_ncts:
                    seen_chart_ncts.add(nct_up)
                    chart_ncts.append(nct_up)
        for chart_nct in chart_ncts[:10]:
            ctgov_added_total += _ingest_ctgov_query(chart_nct)

        # Broader disease-class fallback (e.g. "glioma") if subtype CT.gov queries returned 0 studies
        if ctgov_added_total == 0:
            patient_ctx_cfg = (
                case_cfg.get("patient_context")
                if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
                else {}
            )
            cond_clean = _normalize_condition_for_bio_search(
                ctx.primary_condition or str(patient_ctx_cfg.get("diagnosis_summary") or "")
            )
            broader = _infer_broader_disease_class(cond_clean)
            if broader and broader.lower() != cond_clean.lower():
                fallback_queries: list[str] = []
                for tq in ctgov_queries[:2]:
                    if cond_clean.lower() in tq.lower():
                        fq = re.sub(re.escape(cond_clean), broader, tq, count=1, flags=re.IGNORECASE).strip()
                        if fq:
                            fallback_queries.append(fq)
                if not fallback_queries:
                    fallback_queries.append(broader)
                for fq in list(dict.fromkeys(fallback_queries))[:2]:
                    _ingest_ctgov_query(fq)

        # 3B.4: Live NCI Clinical Trials Search API v2 (cooperative-group & NCI-CCC biomarker trials)
        patient_ctx_cfg_3b = (
            case_cfg.get("patient_context")
            if isinstance(case_cfg, Mapping) and isinstance(case_cfg.get("patient_context"), Mapping)
            else {}
        )
        cond_clean_3b = _normalize_condition_for_bio_search(
            ctx.primary_condition or str(patient_ctx_cfg_3b.get("diagnosis_summary") or "")
        )
        nci_queries: list[str] = []
        if isinstance(bundle.get("live_nci_trial_queries"), list):
            nci_queries.extend(str(q).strip() for q in bundle["live_nci_trial_queries"] if str(q).strip())
        for bm in pt_ctx.actionable_biomarkers[:2]:
            q_bm = f"{cond_clean_3b} {bm}".strip() if cond_clean_3b else bm
            if q_bm:
                nci_queries.append(q_bm)
        for tq in ctgov_queries:
            if not re.fullmatch(r"NCT\d{8}", tq.strip(), re.IGNORECASE):
                nci_queries.append(tq)
        nci_queries = list(dict.fromkeys(nci_queries))[:3]

        def _sync_nci_card_sentence_refs(card_in: TrialEligibilityCard) -> TrialEligibilityCard:
            synced_refs: list[SentenceRef] = []
            for sr in card_in.sentence_refs:
                if sr.hydrated_verbatim and sr.hydrated_verbatim.strip():
                    if not ctx.sentence_index.has_document(sr.doc_id):
                        recs = ctx.sentence_index.index_document(
                            sr.doc_id,
                            sr.hydrated_verbatim.strip(),
                            provenance="BIO_API_GROUNDED",
                        )
                        if recs:
                            synced_refs.append(
                                ctx.sentence_index.hydrate_ref(sr.doc_id, [r.sentence_idx for r in recs])
                            )
                            continue
                    else:
                        doc_recs = ctx.sentence_index.get_records(sr.doc_id)
                        if doc_recs:
                            synced_refs.append(
                                ctx.sentence_index.hydrate_ref(sr.doc_id, [r.sentence_idx for r in doc_recs])
                            )
                            continue
                synced_refs.append(sr)
            return card_in.model_copy(update={"sentence_refs": synced_refs}) if synced_refs else card_in

        for nq in nci_queries:
            nci_resp = _safe_bio_query(
                fetcher,
                ctx,
                "nci_trials",
                nq,
                limit=5,
                stage="stage3b",
                patient_context=pt_ctx,
            )
            if not nci_resp:
                continue
            validated_nci_cards: list[TrialEligibilityCard] = []
            raw_single = nci_resp.get("trial_card")
            if isinstance(raw_single, Mapping):
                try:
                    validated_nci_cards.append(TrialEligibilityCard.model_validate(raw_single))
                except Exception as exc:
                    ctx.live_bio_audit.setdefault("errors", []).append(
                        {"stage": "stage3b", "source": "nci_trials_parse", "query": nq, "error": redact_text(str(exc))[:240]}
                    )
            for raw_card in nci_resp.get("trial_cards") or ():
                if not isinstance(raw_card, Mapping):
                    continue
                try:
                    validated_nci_cards.append(TrialEligibilityCard.model_validate(raw_card))
                except Exception as exc:
                    ctx.live_bio_audit.setdefault("errors", []).append(
                        {"stage": "stage3b", "source": "nci_trials_parse", "query": nq, "error": redact_text(str(exc))[:240]}
                    )
            if not validated_nci_cards:
                raw_trials_list = nci_resp.get("trials") or nci_resp.get("data") or ()
                if isinstance(raw_trials_list, list):
                    for raw_tr in raw_trials_list:
                        if not isinstance(raw_tr, Mapping):
                            continue
                        try:
                            validated_nci_cards.append(
                                nci_trial_to_eligibility_card(
                                    raw_tr,
                                    patient_context=pt_ctx,
                                    sentence_index=ctx.sentence_index,
                                )
                            )
                        except Exception as exc:
                            ctx.live_bio_audit.setdefault("errors", []).append(
                                {"stage": "stage3b", "source": "nci_trials_parse", "query": nq, "error": redact_text(str(exc))[:240]}
                            )
            for nci_card in validated_nci_cards:
                if nci_card.nct_id.upper() not in seen_ncts:
                    synced_card = _sync_nci_card_sentence_refs(nci_card)
                    trial_cards.append(synced_card)
                    seen_ncts.add(synced_card.nct_id.upper())
                    newly_built_ncts.add(synced_card.nct_id.upper())

    # Cohort-level non-trial access pathway cues when verified actionable biomarkers lack an eligible local recruiting trial
    if pt_ctx.actionable_biomarkers:
        reconciled_cards = [
            tc.model_copy(update={"non_trial_access_cues": []})
            if tc.nct_id.upper() in newly_built_ncts
            else tc
            for tc in trial_cards
        ]
        ctx.non_trial_access_cues = evaluate_cohort_non_trial_access(
            reconciled_cards,
            pt_ctx.actionable_biomarkers,
            disease_context=pt_ctx.diagnosis or None,
            patient_country=pt_ctx.patient_country or "United States",
        )
        if reconciled_cards:
            trial_cards = attach_non_trial_access_cues_to_cards(
                reconciled_cards,
                pt_ctx.actionable_biomarkers,
                disease_context=pt_ctx.diagnosis or None,
                patient_country=pt_ctx.patient_country or "United States",
            )

    # Export [S#] source_sentences map cleanly for Stage 6A verification and verbatim quote export
    indexed_map = ctx.sentence_index.export_source_sentences_map()
    for doc_id, smap in indexed_map.items():
        ctx.source_sentences.setdefault(doc_id, {}).update(smap)
    if run_dir is not None and ctx.source_sentences:
        atomic_write_json(
            run_dir / "state" / "source_sentences.json",
            redact_obj(
                {
                    doc_id: {str(sid): txt for sid, txt in smap.items()}
                    for doc_id, smap in ctx.source_sentences.items()
                }
            ),
        )

    return ledger.model_copy(
        update={
            "trial_cards": trial_cards,
            **(
                {"non_trial_access_cues": dict(ctx.non_trial_access_cues)}
                if ctx.non_trial_access_cues
                else {}
            ),
        }
    )


_run_default_stage3b_literature_and_trials = _run_default_stage3b_trials_and_bib


def _hydrate_proposal_refs(
    proposal: RawModelProposal,
    sentence_index: SentenceIndex,
) -> RawModelProposal:
    hydrated: list[SentenceRef] = []
    for sr in proposal.sentence_refs:
        if sr.hydrated_verbatim is None and sentence_index.has_document(sr.doc_id):
            hydrated.append(sentence_index.hydrate_ref(sr.doc_id, sr.sentence_ids))
        else:
            hydrated.append(sr)
    return proposal.model_copy(update={"sentence_refs": hydrated})


def _select_budgeted_stage4_doc_ids(
    ctx: _PipelineRuntimeContext,
    *,
    max_evidence_bytes: int = 8_500,
) -> list[str]:
    """Select indexed doc IDs fitting safely inside Stage 4's <=20 KB hard packet cap."""
    selected: list[str] = []
    used_bytes = 0
    scored: list[tuple[int, int, str]] = []
    for doc_id in sorted(ctx.source_sentences.keys()):
        if not ctx.sentence_index.has_document(doc_id):
            continue
        formatted = ctx.sentence_index.format_for_prompt(doc_id)
        blen = len(formatted.encode("utf-8"))
        if doc_id.startswith(
            (
                "mri_",
                "donor_",
                "PMID:",
                "DOI:",
                "ctgov:",
                "nci_trials:",
                "clinvar:",
                "openfda_",
                "dailymed:",
                "alphagenome:",
                "civic:",
                "cpic:",
                "clinpgx:",
                "ensembl_vep:",
                "cbioportal:",
                "oncokb:",
                "raw_bam_",
            )
        ):
            prio = 0
        else:
            prio = 1
        scored.append((prio, blen, doc_id))
    scored.sort()
    for _, blen, doc_id in scored:
        if used_bytes + blen + len(doc_id) + 32 > max_evidence_bytes:
            continue
        selected.append(doc_id)
        used_bytes += blen + len(doc_id) + 32
    return selected


_GENERIC_CLINICAL_SIGNAL_RE = re.compile(
    r"\b(?:impression|diagnosis|histolog\w*|grade\s*[1-4]|mitos\w*|ki-?67|mki67|ihc|"
    r"immunohistochem\w*|methylation|classifier|isoform|exon|splic\w*|silenc\w*|"
    r"expression|tpm|fold[\s-]?change|copy[\s-]?number|cnv|amplif\w*|deletion|loss|"
    r"germline|pathogenic|benign|clinvar|clingen|gnomad|pharmacogenom\w*|pgx|star\s+allele|"
    r"hla|mhc|antigen|vaccine|peptide|neoantigen|immunomonitor\w*|t[\s-]?cell|cd4|cd8|"
    r"stimulation\s+index|allergy|hypersensitiv\w*|urticaria|hives|eosinophil\w*|"
    r"mri|flair|spectroscop\w*|pet|lesion|resection|block\w*|ffpe|archival|stable\s+disease|"
    r"progression|pseudoprogression|radiotherap\w*|radiation|lipid\w*|cholesterol|apob|"
    r"liver|alt|ast|albumin|globulin|anion\s+gap|interaction|ddi|in\s+vitro|clinical\s+pk|"
    r"trial|recruiting|excluded|exclusion|inclusion|nct\d{8}|pmid)\b",
    re.IGNORECASE,
)

_LANE_SIGNAL_RE: dict[IdeationLane, re.Pattern[str]] = {
    "LANE1_SOC_AUDIT": re.compile(
        r"\b(?:stable|liver|alt|ast|albumin|globulin|eosinophil\w*|hives|urticaria|allergy|"
        r"hypersensitiv\w*|vaccine|dose|hold|restart|duplicate|pharmacogenom\w*|pgx|germline|"
        r"benign|pathogenic|clinvar|clingen|ddi|interaction|in\s+vitro|lipid|cholesterol|apob|smoking)\b",
        re.IGNORECASE,
    ),
    "LANE2_TRIAL_REPURPOSING": re.compile(
        r"\b(?:surface|target|tpm|expression|fold|normal|brain|ihc|archival|ffpe|block|not\s+tested|"
        r"hla|mhc|antigen|bispecific|trial|recruiting|exclusion|inclusion|prior|cnv|amplif\w*|silent)\b",
        re.IGNORECASE,
    ),
    "LANE3_FRONTIER_MECHANISTIC": re.compile(
        r"\b(?:grade|mitos\w*|ki-?67|methylation|classifier|subtype|isoform|exon|splic\w*|silenc\w*|"
        r"cnv|copy[\s-]?number|chromosom\w*|promoter|peptide|sequence|uniprot|coa|nmd|retrocopy|paralog|mapq)\b",
        re.IGNORECASE,
    ),
    "LANE4_ASSAY_MONITORING": re.compile(
        r"\b(?:mri|flair|spectroscop\w*|mrs|pet|transporter|methylation|ihc|block|ffpe|"
        r"allergy|hives|eosinophil\w*|immunomonitor\w*|t[\s-]?cell|cd4|cd8|stimulation\s+index|"
        r"peptide|coa|pgx|clia|germline|pharmacist|reconcil\w*)\b",
        re.IGNORECASE,
    ),
}


def _compact_json_bytes(obj: Any) -> int:
    return len(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _summarize_labs_for_stage4(ledger: CaseLedger, *, max_analytes: int = 16) -> list[dict[str, Any]]:
    """Build a compact harmonized lab audit summary dynamically prioritizing the latest 2 years and recent sub-windows."""
    priority_names = {
        "ALT",
        "AST",
        "ALBUMIN",
        "GLOBULIN",
        "AG_RATIO",
        "A/G RATIO",
        "HEMOGLOBIN",
        "PLATELETS",
        "TOTAL_BILIRUBIN",
        "ALP",
        "ANION GAP",
        "EOSINOPHILS",
        "ABSOLUTE EOSINOPHILS",
        "TOTAL CHOLESTEROL",
        "LDL CHOLESTEROL",
        "HDL CHOLESTEROL",
        "APOLIPOPROTEIN B",
    }

    # Dynamically derive the latest 2 calendar years from the actual lab dates across all series (zero hardcoded years!)
    all_years = sorted(
        {
            str(y)
            for la in ledger.lab_audits
            for y in la.by_year.keys()
            if re.fullmatch(r"\d{4}", str(y))
        }
    )
    recent_year_set: set[str] = set(all_years[-2:]) if all_years else set()

    scored: list[tuple[int, int, Any]] = []
    for la in ledger.lab_audits:
        name_u = la.canonical_name.upper()
        analyte_years = sorted(y for y in la.by_year.keys() if re.fullmatch(r"\d{4}", str(y)))
        eff_recent_years = recent_year_set if (recent_year_set & set(analyte_years)) else set(analyte_years[-2:])
        has_abn_recent = any(
            not stats.all_normal
            for y, stats in la.by_year.items()
            if not eff_recent_years or str(y) in eff_recent_years
        )
        is_prio = (
            name_u in priority_names
            or any(tok in name_u for tok in ("EOSINOPHIL", "APOB", "CHOLESTEROL", "ANION GAP", "ALBUMIN", "GLOBULIN"))
        )
        prio_rank = (
            0 if la.suspected_analytical_lab_offset else
            1 if (is_prio and has_abn_recent) else
            2 if is_prio else
            3 if has_abn_recent else 4
        )
        scored.append((prio_rank, -len(la.all_draws), la))
    scored.sort(key=lambda item: (item[0], item[1]))

    rows: list[dict[str, Any]] = []
    for _, _, la in scored[:max_analytes]:
        analyte_years = sorted(y for y in la.by_year.keys() if re.fullmatch(r"\d{4}", str(y)))
        target_years = (
            [y for y in analyte_years if y in recent_year_set]
            if (recent_year_set & set(analyte_years))
            else analyte_years[-2:]
        )
        recent_years = {
            y: f"{la.by_year[y].min_val:g}-{la.by_year[y].max_val:g}(n={la.by_year[y].count},norm={la.by_year[y].all_normal})"
            for y in target_years
        }
        if not recent_years and la.by_year:
            last_y = sorted(la.by_year.keys())[-1]
            s = la.by_year[last_y]
            recent_years = {last_y: f"{s.min_val:g}-{s.max_val:g}(n={s.count},norm={s.all_normal})"}

        # Dynamically pick the most recent sub-windows overlapping target_years (ranked by latest draw date)
        sub_candidates: list[tuple[str, str, Any]] = []
        target_year_set = set(target_years)
        for k, s in la.sub_windows.items():
            max_date_str = max(d.isoformat() for d in s.dates) if s.dates else ""
            sub_years = {d.isoformat()[:4] for d in s.dates} if s.dates else set(re.findall(r"\b\d{4}\b", str(k)))
            if target_year_set and sub_years and sub_years.isdisjoint(target_year_set):
                continue
            sub_candidates.append((max_date_str, str(k), s))
        sub_candidates.sort(key=lambda it: (it[0], it[1]), reverse=True)
        sub_recent = {
            k: f"{s.min_val:g}-{s.max_val:g}(n={s.count})"
            for _, k, s in sorted(sub_candidates[:4], key=lambda it: it[1])
        }

        entry: dict[str, Any] = {
            "name": la.canonical_name,
            "unit": la.unit_canonical,
            "by_year": recent_years,
        }
        if sub_recent:
            entry["sub_windows"] = sub_recent
        if la.suspected_analytical_lab_offset:
            entry["analytical_offset"] = True
            entry["offset_flags"] = la.analytical_offset_flags[:2]
        rows.append(entry)
    return rows


def _score_bam_locus_generic(
    locus_key: str,
    locus_val: Any,
    lane: IdeationLane,
    flagged_tokens: set[str],
) -> tuple[int, int, str]:
    """Rank any BAM locus purely by forensic flags + structural/quantitative metrics (zero hardcoded gene names)."""
    key_up = locus_key.upper()
    prefix_tok = key_up.split("_", 1)[0]
    is_flagged = (
        key_up in flagged_tokens
        or prefix_tok in flagged_tokens
        or any(ft and (ft == prefix_tok or ft in key_up) for ft in flagged_tokens)
    )

    # Structural signals extracted generically from nested keys/values
    blob = ""
    if isinstance(locus_val, Mapping):
        blob = json.dumps(locus_val, ensure_ascii=False, separators=(",", ":")).lower()
    has_low_mapq_or_discordance = any(
        tok in blob
        for tok in ("mq_lt60", "mapq_lt60", "mq_ge60", "exon_1", "splice_junction", "retrocopy", "paralog", "hom_count")
    )
    has_allele_or_pgx_structure = any(
        tok in blob
        for tok in ("grch37_sites", "grch38_sites", "dna_n", "exon_depths", "vaf", "alt_reads", "ref_reads", "alleles")
    )
    has_expression_or_cnv_structure = any(
        tok in blob
        for tok in ("mean_exonic_depth", "exonic_reads", "norm_t_n_dedup", "tpm", "rna_t", "junctions", "arm_depth")
    )
    has_immune_or_presentation_structure = any(
        tok in blob
        for tok in ("antigen", "presentation", "class_i", "class_ii", "mhc", "exon_depth", "rna_t")
    )

    if is_flagged:
        prio = 0
    elif lane == "LANE1_SOC_AUDIT":
        if has_low_mapq_or_discordance:
            prio = 1
        elif has_allele_or_pgx_structure:
            prio = 2
        else:
            prio = 3
    elif lane == "LANE2_TRIAL_REPURPOSING":
        if has_expression_or_cnv_structure:
            prio = 1
        elif has_immune_or_presentation_structure:
            prio = 2
        else:
            prio = 3
    elif lane == "LANE3_FRONTIER_MECHANISTIC":
        if has_low_mapq_or_discordance or has_expression_or_cnv_structure:
            prio = 1
        elif has_allele_or_pgx_structure:
            prio = 2
        else:
            prio = 3
    else:  # LANE4_ASSAY_MONITORING
        if has_low_mapq_or_discordance:
            prio = 1
        elif has_expression_or_cnv_structure or has_allele_or_pgx_structure:
            prio = 2
        else:
            prio = 3

    # Secondary tie-breaker: richer quantitative records first (bounded so gigantic blobs don't monopolize)
    richness = min(2000, len(blob))
    return (prio, -richness, locus_key)


def _compact_bam_slice_for_lane(
    raw_bam: Optional[Mapping[str, Any]],
    lane: IdeationLane,
    *,
    max_bytes: int = 4_800,
    forensic_flags: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Extract a concise, strictly budgeted, 100% generic slice of `raw_bam_metrics_neutral` for `lane`.

    Prioritizes forensically flagged loci first, then discordant / high-depth / clinical loci
    purely by structural schema signals and budget (zero hardcoded case-specific gene names).
    """
    if not isinstance(raw_bam, Mapping):
        return {}
    loci = raw_bam.get("loci")
    if not isinstance(loci, Mapping):
        return {}

    def _trim_obj(obj: Any, budget: int) -> Any:
        s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        if len(s.encode("utf-8")) <= budget:
            return obj
        if isinstance(obj, Mapping):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                cand = {**out, k: v}
                if len(json.dumps(cand, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= budget:
                    out[k] = v
                elif isinstance(v, Mapping):
                    # Keep key scalar stats inside nested sub-dicts
                    scalars = {
                        sk: sv
                        for sk, sv in v.items()
                        if not isinstance(sv, (dict, list)) or len(json.dumps(sv, separators=(",", ":"))) < 140
                    }
                    if scalars:
                        cand2 = {**out, k: scalars}
                        if len(json.dumps(cand2, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= budget:
                            out[k] = scalars
            return out
        return s[:budget]

    flagged_tokens: set[str] = set()
    for flg in forensic_flags:
        if not isinstance(flg, Mapping):
            continue
        for fk in ("gene", "target_entity", "locus_or_variant"):
            val = str(flg.get(fk) or "").strip().upper()
            if val and len(val) >= 2:
                flagged_tokens.add(val.split(".", 1)[0].split(":", 1)[0].split(" ", 1)[0])

    picked: dict[str, Any] = {}
    used_bytes = 0
    expr = loci.get("expression_targets")
    ext = loci.get("extended_loci")

    # Expression targets get an explicit budgeted slot in trial/monitoring lanes
    if isinstance(expr, Mapping) and lane in {"LANE2_TRIAL_REPURPOSING", "LANE4_ASSAY_MONITORING"}:
        expr_budget = int(max_bytes * (0.55 if lane == "LANE2_TRIAL_REPURPOSING" else 0.35))
        trimmed_expr = _trim_obj(expr, expr_budget)
        if trimmed_expr:
            picked["expression_targets"] = trimmed_expr
            used_bytes = _compact_json_bytes(picked)

    # Flatten top-level loci + extended_loci into a unified generic candidate list scored by forensic & structural signals
    candidates: list[tuple[tuple[int, int, str], str, Any, bool]] = []
    for lk, lv in sorted(loci.items()):
        if lk in {"expression_targets", "extended_loci"}:
            continue
        score = _score_bam_locus_generic(str(lk), lv, lane, flagged_tokens)
        candidates.append((score, str(lk), lv, False))
    if isinstance(ext, Mapping):
        for xk, xv in sorted(ext.items()):
            score = _score_bam_locus_generic(str(xk), xv, lane, flagged_tokens)
            # Slight tie-break preference for primary loci when priorities match, while keeping flagged extended loci at prio=0
            ext_score = (score[0], score[1] + 50, score[2])
            candidates.append((ext_score, str(xk), xv, True))

    candidates.sort(key=lambda item: item[0])

    per_locus_cap = 520 if max_bytes >= 4_000 else 360
    for score, k, val, is_ext in candidates:
        if used_bytes >= max_bytes - 180:
            break
        remaining = max_bytes - used_bytes - 48
        # Give forensically flagged loci slightly higher cap so raw counts/MAPQ/junctions stay intact
        item_budget = min(remaining, (per_locus_cap + 240) if score[0] == 0 else (per_locus_cap if not is_ext else min(per_locus_cap, 360)))
        if item_budget < 120:
            continue
        trimmed = _trim_obj(val, item_budget)
        if not trimmed:
            continue
        cand_picked = {**picked, k: trimmed}
        cand_bytes = _compact_json_bytes(cand_picked)
        if cand_bytes <= max_bytes:
            picked = cand_picked
            used_bytes = cand_bytes

    # Enforce hard max_bytes cleanly
    while picked and _compact_json_bytes(picked) > max_bytes:
        largest_k = max(picked.keys(), key=lambda key: _compact_json_bytes(picked[key]))
        cur_sz = _compact_json_bytes(picked[largest_k])
        if cur_sz > 400 and isinstance(picked[largest_k], Mapping):
            picked[largest_k] = _trim_obj(picked[largest_k], cur_sz // 2)
        else:
            del picked[largest_k]
    return picked


def _build_stage3b_evidence_digest(
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
    lane: IdeationLane,
    *,
    max_bytes: int = 9_000,
) -> dict[str, Any]:
    """Build compact, verified Stage 3A/3B grounded evidence digest cards for direct Stage 4 injection.

    Includes verified PubMed PMIDs + 1-line findings, OpenAlex DOIs, compact TrialEligibilityCards
    with status/inclusion/exclusion flags, ClinVar Expert Panel adjudications, and openFDA clinical
    vs in-vitro DDI summaries — strictly case-agnostic and budgeted within `max_bytes`.
    """
    lane_pat = _LANE_SIGNAL_RE[lane]
    bib_by_pmid: dict[str, BibEntry] = {
        f"PMID:{b.pmid}": b for b in ctx.bib_entries if b.pmid
    }
    bib_by_doi: dict[str, BibEntry] = {
        f"DOI:{b.doi}": b for b in ctx.bib_entries if b.doi
    }

    def _first_high_signal_line(doc_id: str, max_chars: int = 190) -> str:
        if not ctx.sentence_index.has_document(doc_id):
            return ""
        recs = ctx.sentence_index.get_records(doc_id)
        if not recs:
            return ""
        best = max(
            recs[:12],
            key=lambda r: (len(lane_pat.findall(r.text)) * 3 + len(_GENERIC_CLINICAL_SIGNAL_RE.findall(r.text)), -r.sentence_idx),
        )
        txt = " ".join(best.text.split()).strip()
        return txt[:max_chars] + ("..." if len(txt) > max_chars else "")

    # 1. Verified PubMed PMID cards
    pubmed_scored: list[tuple[int, int, dict[str, Any]]] = []
    for doc_id in sorted(ctx.source_sentences.keys()):
        if not doc_id.startswith("PMID:"):
            continue
        bib = bib_by_pmid.get(doc_id)
        finding = _first_high_signal_line(doc_id, max_chars=185)
        title = (bib.title[:120] if bib else "")
        year = int(bib.year) if bib else 0
        hits = len(lane_pat.findall(f"{title} {finding}"))
        card: dict[str, Any] = {"pmid": doc_id, "doc_id": doc_id}
        if doc_id in ctx.preprint_doc_ids:
            card["is_preprint"] = True
        if year:
            card["year"] = year
        if title:
            card["title"] = title
        if finding:
            card["finding"] = finding
        pubmed_scored.append((-hits, -year, card))
    pubmed_scored.sort(key=lambda x: (x[0], x[1], x[2]["pmid"]))
    pubmed_cards = [c for _, _, c in pubmed_scored[:10]]

    # 2. Verified OpenAlex DOI cards
    openalex_scored: list[tuple[int, int, dict[str, Any]]] = []
    for doc_id in sorted(ctx.source_sentences.keys()):
        if not doc_id.startswith("DOI:"):
            continue
        bib = bib_by_doi.get(doc_id)
        finding = _first_high_signal_line(doc_id, max_chars=185)
        title = (bib.title[:120] if bib else "")
        year = int(bib.year) if bib else 0
        hits = len(lane_pat.findall(f"{title} {finding}"))
        card = {"doi": doc_id, "doc_id": doc_id}
        if doc_id in ctx.preprint_doc_ids:
            card["is_preprint"] = True
        if year:
            card["year"] = year
        if title:
            card["title"] = title
        if finding:
            card["finding"] = finding
        openalex_scored.append((-hits, -year, card))
    openalex_scored.sort(key=lambda x: (x[0], x[1], x[2]["doi"]))
    openalex_cards = [c for _, _, c in openalex_scored[:6]]

    # 3. Compact TrialEligibilityCards (sorted by verdict, US recruiting site count descending, NCT ID)
    trial_cards_sorted = sorted(
        ledger.trial_cards,
        key=lambda tc: (
            0 if tc.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"} else (1 if tc.overall_status.upper() == "RECRUITING" else 2),
            0 if tc.us_recruiting_sites_count > 0 else (1 if tc.us_sites_count > 0 else 2),
            -int(tc.us_recruiting_sites_count or 0),
            tc.nct_id,
        ),
    )
    max_trials = 12 if lane in {"LANE2_TRIAL_REPURPOSING", "LANE4_ASSAY_MONITORING"} else 6
    trial_cards_digest: list[dict[str, Any]] = []
    for tc in trial_cards_sorted[:max_trials]:
        inc_compact = {
            str(k): str(v)[:80]
            for k, v in list((tc.inclusion_gates or {}).items())[:3]
            if v is not None and str(v).strip()
        }
        entry: dict[str, Any] = {
            "nct_id": tc.nct_id,
            "doc_id": f"ctgov:{tc.nct_id}",
            "status": tc.overall_status,
            "verdict": tc.verdict,
            "title": tc.title[:105],
            "interventions": tc.interventions[:3],
            "us_sites": tc.us_sites_count,
        }
        if inc_compact:
            entry["inclusion_flags"] = inc_compact
        if tc.exclusion_conflicts_with_patient:
            entry["exclusion_conflicts"] = [e[:110] for e in tc.exclusion_conflicts_with_patient[:3]]
        elif tc.all_exclusion_bullets:
            entry["key_exclusions"] = [e[:100] for e in tc.all_exclusion_bullets[:2]]
        trial_cards_digest.append(entry)

    # 4. ClinVar Expert Panel & Clinical Significance adjudications
    clinvar_scored: list[tuple[int, str, dict[str, Any]]] = []
    for doc_id in sorted(ctx.source_sentences.keys()):
        if not doc_id.startswith("clinvar:"):
            continue
        txt = _first_high_signal_line(doc_id, max_chars=180)
        if not txt:
            continue
        low = txt.lower()
        is_expert = "expert panel" in low or "practice guideline" in low
        is_benign_or_path = any(tok in low for tok in ("benign", "pathogenic"))
        prio = 0 if is_expert else (1 if is_benign_or_path else 2)
        clinvar_scored.append((prio, doc_id, {"doc_id": doc_id, "adjudication": txt}))
    clinvar_scored.sort(key=lambda x: (x[0], x[1]))
    clinvar_cards = [c for _, _, c in clinvar_scored[: (8 if lane in {"LANE1_SOC_AUDIT", "LANE4_ASSAY_MONITORING"} else 4)]]

    # 5. openFDA clinical PK vs in-vitro DDI summary (incl. victim/perpetrator/transporters)
    openfda_cards = [
        {
            "drug": str(getattr(r, "drug_name", "")),
            "doc_id": f"openfda_{_slugify_id(str(getattr(r, 'drug_name', '')))}",
            "clinical_pk": [str(x)[:130] for x in list(getattr(r, "clinical_pk_and_tested_negative_ddis", []))[:3]],
            "victim_ddis": [str(x)[:120] for x in list(getattr(r, "victim_ddis", []) or ())[:2]],
            "perpetrator_ddis": [str(x)[:120] for x in list(getattr(r, "perpetrator_ddis", []) or ())[:2]],
            "tested_negative": list(getattr(r, "tested_negative_substrates", []))[:4],
            "in_vitro_only": list(getattr(r, "in_vitro_enzymes_flagged", []))[:6],
            "transporters": list(getattr(r, "transporters_flagged", []) or ())[:6],
        }
        for r in ctx.fda_ddi_results[:4]
    ]

    digest: dict[str, Any] = {}
    if pubmed_cards:
        digest["verified_pubmed_cards"] = pubmed_cards
    if openalex_cards:
        digest["verified_openalex_cards"] = openalex_cards
    if trial_cards_digest:
        digest["verified_trial_cards"] = trial_cards_digest
    if clinvar_cards:
        digest["verified_clinvar_cards"] = clinvar_cards
    if openfda_cards:
        digest["verified_openfda_ddi_summary"] = openfda_cards

    # Enforce strict max_bytes budget by progressively trimming lowest-priority tail entries
    trim_order = (
        ("verified_clinvar_cards", "verified_openalex_cards", "verified_pubmed_cards", "verified_trial_cards", "verified_openfda_ddi_summary")
        if lane == "LANE2_TRIAL_REPURPOSING"
        else ("verified_trial_cards", "verified_openalex_cards", "verified_clinvar_cards", "verified_pubmed_cards", "verified_openfda_ddi_summary")
    )
    while digest and _compact_json_bytes(digest) > max_bytes:
        trimmed_any = False
        for key in trim_order:
            lst = digest.get(key)
            if isinstance(lst, list) and len(lst) > 2:
                lst.pop()
                trimmed_any = True
                if _compact_json_bytes(digest) <= max_bytes:
                    break
        if not trimmed_any:
            # Drop last item from any remaining non-empty list
            for key in trim_order:
                lst = digest.get(key)
                if isinstance(lst, list) and len(lst) > 1:
                    lst.pop()
                    trimmed_any = True
                    break
            if not trimmed_any:
                break
    return digest


def _build_clinical_timeline_dates_for_sids(
    ctx: _PipelineRuntimeContext,
    selected_sids: Optional[Sequence[int]],
) -> dict[str, str]:
    """Map selected `clinical_timeline` `[S#]` IDs to their ISO dates from metadata without prefixing `.text`."""
    if not ctx.timeline_entry_dates or not ctx.sentence_index.has_document("clinical_timeline"):
        return {}
    date_lookup: dict[str, str] = {}
    for at_str, raw_words in ctx.timeline_entry_dates:
        if at_str and raw_words:
            date_lookup[" ".join(raw_words.split()).lower()] = at_str
    recs = ctx.sentence_index.get_records("clinical_timeline")
    sid_set = set(selected_sids) if selected_sids is not None else {r.sentence_idx for r in recs}
    out: dict[str, str] = {}
    for r in recs:
        if r.sentence_idx not in sid_set:
            continue
        norm_t = " ".join(r.text.split()).lower()
        matched_date = date_lookup.get(norm_t)
        if not matched_date:
            # Handle multi-sentence timeline event whose sentence is uniquely a substring of raw_words
            sub_dates = {at_v for raw_k, at_v in date_lookup.items() if norm_t in raw_k}
            if len(sub_dates) == 1:
                matched_date = next(iter(sub_dates))
        if matched_date:
            out[f"S{r.sentence_idx}"] = matched_date
    return out


def _select_lane_evidence_slices(
    ctx: _PipelineRuntimeContext,
    lane: IdeationLane,
    *,
    max_evidence_bytes: int = 11_000,
) -> tuple[list[str], dict[str, list[int]]]:
    """Select high-signal [S#] sentence subsets per document for `lane`, keeping exact original doc_ids and [S#] indices."""
    lane_pat = _LANE_SIGNAL_RE[lane]
    doc_ids_out: list[str] = []
    sent_ids_out: dict[str, list[int]] = {}
    used_bytes = 0

    all_docs = sorted(ctx.source_sentences.keys())

    def _doc_priority(doc_id: str) -> tuple[int, int, str]:
        if doc_id.startswith(("donor_qa_", "peptide_qa_")):
            return (0, 0, doc_id)
        if doc_id == "clinical_timeline":
            return (0, 1, doc_id)
        if lane == "LANE1_SOC_AUDIT" and doc_id.startswith(("openfda_", "clinvar:", "PMID:")):
            return (0, 2, doc_id)
        if lane == "LANE2_TRIAL_REPURPOSING" and doc_id.startswith(("ctgov:", "PMID:", "DOI:")):
            return (0, 2, doc_id)
        if lane == "LANE3_FRONTIER_MECHANISTIC" and doc_id.startswith(("alphagenome:", "PMID:", "DOI:", "raw_bam_")):
            return (0, 2, doc_id)
        if lane == "LANE4_ASSAY_MONITORING" and doc_id.startswith(("PMID:", "DOI:", "ctgov:", "openfda_", "clinvar:")):
            return (0, 2, doc_id)
        if doc_id.startswith(("PMID:", "DOI:", "ctgov:", "clinvar:", "openfda_", "alphagenome:", "raw_bam_")):
            return (0, 4, doc_id)
        recs = ctx.sentence_index.get_records(doc_id) if ctx.sentence_index.has_document(doc_id) else []
        total_len = sum(len(r.text) for r in recs)
        if total_len > 400:
            return (0, 3, doc_id)
        return (2, total_len, doc_id)

    ordered_docs = sorted(all_docs, key=_doc_priority)

    for doc_id in ordered_docs:
        if not ctx.sentence_index.has_document(doc_id):
            continue
        if used_bytes >= max_evidence_bytes - 160:
            break
        recs = ctx.sentence_index.get_records(doc_id)
        if not recs:
            continue
        full_formatted = ctx.sentence_index.format_for_prompt(doc_id)
        full_bytes = len(full_formatted.encode("utf-8")) + len(doc_id) + 24

        # Small docs fit whole
        if full_bytes <= 950 and used_bytes + full_bytes <= max_evidence_bytes:
            doc_ids_out.append(doc_id)
            used_bytes += full_bytes
            continue

        # Longer docs: pick top lane-relevant sentences preserving exact [S#] indices
        scored_sents: list[tuple[int, int, int, Any]] = []
        for r in recs:
            t = r.text.strip()
            if len(t) < 18 or len(t) > 520:
                continue
            lane_hits = len(lane_pat.findall(t))
            gen_hits = len(_GENERIC_CLINICAL_SIGNAL_RE.findall(t))
            is_bio_grounded = doc_id.startswith(("PMID:", "DOI:", "ctgov:", "clinvar:", "openfda_"))
            if lane_hits == 0 and gen_hits == 0 and doc_id != "clinical_timeline" and not is_bio_grounded:
                continue
            score = lane_hits * 4 + gen_hits + (1 if is_bio_grounded and r.sentence_idx <= 3 else 0)
            scored_sents.append((-score, r.sentence_idx, len(t.encode("utf-8")), r))
        if not scored_sents:
            continue
        scored_sents.sort()

        per_doc_cap = min(1_250, max_evidence_bytes - used_bytes - len(doc_id) - 24)
        if per_doc_cap < 180:
            continue
        picked_ids: list[int] = []
        doc_bytes = 0
        for _, sid, slen, _ in scored_sents:
            est = slen + 12
            if doc_bytes + est > per_doc_cap:
                continue
            picked_ids.append(sid)
            doc_bytes += est
            if len(picked_ids) >= (4 if doc_id.startswith(("PMID:", "DOI:", "ctgov:")) else 6):
                break
        if picked_ids:
            picked_ids.sort()
            actual = ctx.sentence_index.format_for_prompt(doc_id, sentence_ids=picked_ids)
            actual_bytes = len(actual.encode("utf-8")) + len(doc_id) + 24
            if used_bytes + actual_bytes <= max_evidence_bytes:
                doc_ids_out.append(doc_id)
                sent_ids_out[doc_id] = picked_ids
                used_bytes += actual_bytes

    return doc_ids_out, sent_ids_out


def _build_wave3_stage4_mdtb_slices(
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
) -> dict[str, Any]:
    """Build compact, budgeted 7-domain NCI-CCC MDTB context slices for Stage 4 packets (omitting empty keys)."""
    slices: dict[str, Any] = {}

    psp = ledger.patient_safety_profile
    safety_snap: dict[str, Any] = {}
    for fld in (
        "sex",
        "ecog_ps",
        "kps_score",
        "weight_kg",
        "height_cm",
        "bsa_m2",
        "egfr_ml_min",
        "cockcroft_gault_crcl_ml_min",
        "nci_odwg_hepatic_group",
        "baseline_qtc_ms",
        "baseline_lvef_pct",
        "hbv_serology_status",
        "fertility_preservation_relevant",
        "family_cancer_history_summary",
    ):
        val = getattr(psp, fld, None)
        if val is not None:
            safety_snap[fld] = val[:160] if isinstance(val, str) else val
    if psp.acute_red_flags:
        safety_snap["acute_red_flags"] = [str(f)[:160] for f in psp.acute_red_flags[:6]]
    if psp.documented_allergies_hypersensitivities:
        safety_snap["documented_allergies_hypersensitivities"] = [
            str(a)[:160] for a in psp.documented_allergies_hypersensitivities[:6]
        ]
    if psp.germline_predisposition_hazards:
        safety_snap["germline_predisposition_hazards"] = [
            str(g)[:160] for g in psp.germline_predisposition_hazards[:6]
        ]
    if safety_snap:
        slices["patient_safety_snapshot"] = safety_snap

    if ledger.workup_completeness_gaps:
        sev_rank = {"CRITICAL": 0, "MAJOR": 1, "MINOR": 2, "INFO": 3}
        ordered_gaps = sorted(
            ledger.workup_completeness_gaps,
            key=lambda g: (0 if g.status == "OPEN" else 1, sev_rank.get(g.severity, 9), g.gap_id),
        )
        slices["workup_completeness_gaps"] = [
            {
                "gap_id": g.gap_id,
                "category": g.category,
                "domain": g.domain.value if g.domain is not None else None,
                "title": g.title[:120],
                "severity": g.severity,
                "status": g.status,
                **({"prompt": g.suggested_discussion_prompt[:160]} if g.suggested_discussion_prompt else {}),
            }
            for g in ordered_gaps[:10]
        ]

    if ledger.pan_tumor_biomarker_audit:
        slices["pan_tumor_biomarker_audit"] = [
            {
                "biomarker": b.biomarker,
                "status": b.status,
                **({"assay": b.assay_used} if b.assay_used else {}),
                **({"value": b.observed_value} if b.observed_value else {}),
            }
            for b in ledger.pan_tumor_biomarker_audit[:12]
        ]

    if ledger.response_assessments:
        slices["response_assessments"] = [
            {
                "scan_date": a.scan_date.isoformat(),
                "criteria": a.criteria_system,
                "call": a.response_call,
                **({"sld_mm": a.sld_mm} if a.sld_mm is not None else {}),
                **({"spd_mm2": a.spd_mm2} if a.spd_mm2 is not None else {}),
                **(
                    {"pct_from_baseline": a.pct_change_from_baseline}
                    if a.pct_change_from_baseline is not None
                    else {}
                ),
                **(
                    {"pct_from_nadir": a.pct_change_from_nadir}
                    if a.pct_change_from_nadir is not None
                    else {}
                ),
                **(
                    {"irecist_status": a.irecist_confirmation_status}
                    if a.irecist_confirmation_status
                    else {}
                ),
            }
            for a in ledger.response_assessments[-8:]
        ]

    if ledger.prior_radiation_courses:
        slices["prior_radiation_courses"] = [
            {
                "course_id": r.course_id,
                "target_site": r.target_site,
                **({"start_date": r.start_date.isoformat()} if r.start_date else {}),
                **({"end_date": r.end_date.isoformat()} if r.end_date else {}),
                **({"modality": r.modality} if r.modality else {}),
                **({"total_dose_gy": r.total_dose_gy} if r.total_dose_gy is not None else {}),
                **({"fractions": r.fractions} if r.fractions is not None else {}),
                **({"concurrent_agent": r.concurrent_systemic_agent} if r.concurrent_systemic_agent else {}),
                **({"intent": r.intent} if r.intent else {}),
            }
            for r in ledger.prior_radiation_courses[:6]
        ]

    if ledger.pathology_specimens:
        slices["pathology_specimens"] = [
            {
                "specimen_id": s.specimen_id,
                **({"collection_date": s.collection_date.isoformat()} if s.collection_date else {}),
                **({"site": s.anatomical_site} if s.anatomical_site else {}),
                **({"histology": s.histology} if s.histology else {}),
                **({"grade": s.grade} if s.grade else {}),
                **({"purity_pct": s.tumor_purity_pct} if s.tumor_purity_pct is not None else {}),
                **({"decalcification": s.decalcification_method} if s.decalcification_method else {}),
                **({"assay_type": s.assay_type} if s.assay_type else {}),
                **(
                    {"outside_reviewed": s.outside_pathology_reviewed}
                    if s.outside_pathology_reviewed is not None
                    else {}
                ),
            }
            for s in ledger.pathology_specimens[:6]
        ]

    if ctx.imaging_comparability_hints:
        slices["imaging_comparability_hints"] = [
            {
                "kind": str(h.get("kind") or ""),
                "modality": str(h.get("modality") or ""),
                "body_part": str(h.get("body_part") or ""),
                "message": str(h.get("message") or "")[:200],
            }
            for h in ctx.imaging_comparability_hints[:6]
            if isinstance(h, Mapping)
        ]

    return slices


def _build_lane_tailored_stage4_inputs(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    engine: DivergentIdeationEngine,
    lanes: Sequence[IdeationLane],
) -> tuple[
    dict[IdeationLane, dict[str, Any]],
    dict[IdeationLane, list[str]],
    dict[IdeationLane, dict[str, list[int]]],
]:
    """Assemble budgeted lane-tailored generic clinical/omic/forensic/Stage-3B-grounded packets for Stage 4."""
    loaded_summaries = (
        ctx.analysis_tables_summary.get("loaded_summaries")
        if isinstance(ctx.analysis_tables_summary.get("loaded_summaries"), Mapping)
        else {}
    )
    lab_highlights = _summarize_labs_for_stage4(ledger, max_analytes=16)
    mdtb_slices = _build_wave3_stage4_mdtb_slices(ledger, ctx)

    base_core: dict[str, Any] = {
        "case_id": ledger.case_id,
        "diagnosis": ctx.primary_condition,
        "patient_question": ledger.patient_question,
        "medications": [
            {"name": m.canonical_name, "status": m.status, "dose": m.dose_and_schedule}
            for m in ledger.medications
        ],
        "verified_variants": [
            f"{v.gene} {v.hgvs_c} ({v.verdict})" for v in ledger.verified_variants[:12]
        ],
    }
    if "patient_safety_snapshot" in mdtb_slices:
        base_core["patient_safety_snapshot"] = mdtb_slices["patient_safety_snapshot"]
    s2a_all_lanes = _compact_stage2a_pharmacy_summary(ctx.stage2a_pharmacy_calculators)
    if s2a_all_lanes:
        base_core["stage2a_pharmacy_calculators"] = s2a_all_lanes
    if ledger.medication_peak_audits:
        base_core["medication_peak_audits"] = ledger.medication_peak_audits[:4]
    if ctx.existing_board_proposals:
        base_core["existing_board_proposals"] = ctx.existing_board_proposals
    if ctx.donor_qa_metadata:
        base_core["donor_qa_metadata"] = [
            {
                "doc_id": item["doc_id"],
                "question_seq": item["question_seq"],
            }
            for item in ctx.donor_qa_metadata[:12]
        ]
    if ctx.deterministic_forensic_flags:
        base_core["deterministic_forensic_flags"] = [
            {
                "flag_code": str(f.get("flag_code") or f.get("trap_category") or ""),
                "gene": str(f.get("gene") or f.get("target_entity") or ""),
                "locus": str(f.get("locus_or_variant") or "")[:60],
                "summary": str(f.get("summary") or f.get("reason") or "")[:240],
            }
            for f in ctx.deterministic_forensic_flags[:12]
        ]

    lane_facts_map: dict[IdeationLane, dict[str, Any]] = {}
    lane_doc_ids_map: dict[IdeationLane, list[str]] = {}
    lane_sent_ids_map: dict[IdeationLane, dict[str, list[int]]] = {}

    is_expanded_budget = engine.max_packet_bytes >= 30_000

    for lane in lanes:
        facts = dict(base_core)
        digest_budget = 8_500 if is_expanded_budget else 3_200
        digest = _build_stage3b_evidence_digest(ledger, ctx, lane, max_bytes=digest_budget)
        if digest:
            facts["grounded_evidence_digest"] = digest

        if lane == "LANE1_SOC_AUDIT":
            facts["lab_audits_harmonized"] = lab_highlights[:14]
            s2a_compact = _compact_stage2a_pharmacy_summary(ctx.stage2a_pharmacy_calculators)
            if s2a_compact:
                facts["stage2a_pharmacy_calculators"] = s2a_compact
            for mkey in (
                "workup_completeness_gaps",
                "response_assessments",
                "prior_radiation_courses",
                "imaging_comparability_hints",
            ):
                if mkey in mdtb_slices:
                    facts[mkey] = mdtb_slices[mkey]
            if ctx.fda_ddi_results:
                facts["fda_ddi_reports"] = [
                    {
                        "drug": str(getattr(r, "drug_name", "")),
                        "clinical_pk": list(getattr(r, "clinical_pk_and_tested_negative_ddis", []))[:4],
                        "tested_negative": list(getattr(r, "tested_negative_substrates", []))[:5],
                        "in_vitro_only": list(getattr(r, "in_vitro_enzymes_flagged", []))[:8],
                    }
                    for r in ctx.fda_ddi_results[:4]
                ]
            if ctx.audited_faers:
                facts["audited_faers_top"] = [
                    {
                        "pt": str(
                            getattr(r, "preferred_term", None)
                            or (r.get("preferred_term") or r.get("pt") or "")
                            if isinstance(r, Mapping)
                            else getattr(r, "preferred_term", "")
                        ),
                        "significant": bool(
                            getattr(r, "significant", False)
                            if not isinstance(r, Mapping)
                            else r.get("significant", False)
                        ),
                    }
                    for r in ctx.audited_faers[:6]
                ]
            for skey in ("pgx-pgx-summary-json", "germline-germline-summary-json"):
                if skey in loaded_summaries:
                    facts[skey] = loaded_summaries[skey]
            bam_slice = _compact_bam_slice_for_lane(
                ctx.raw_bam_metrics_neutral,
                lane,
                max_bytes=5_200 if is_expanded_budget else 2_000,
                forensic_flags=ctx.deterministic_forensic_flags,
            )
            if bam_slice:
                facts["raw_bam_metrics_slice"] = bam_slice
        elif lane == "LANE2_TRIAL_REPURPOSING":
            facts["transcriptome_targets"] = [
                {
                    "gene": t.gene,
                    "unit": t.metric_unit,
                    "value": t.value,
                    "source": t.source_pipeline,
                    **({"gtex_normal_brain_tpm": t.gtex_normal_brain_tpm} if t.gtex_normal_brain_tpm is not None else {}),
                    **({"cn_context": t.copy_number_context} if t.copy_number_context else {}),
                }
                for t in sorted(ledger.transcriptome_targets, key=lambda x: float(x.value), reverse=True)[:18]
            ]
            facts["trial_cards"] = [
                {
                    "nct_id": tc.nct_id,
                    "status": tc.overall_status,
                    "verdict": tc.verdict,
                    "title": tc.title[:120],
                    "interventions": tc.interventions[:3],
                    "us_sites": tc.us_sites_count,
                    "us_recruiting_sites": tc.us_recruiting_sites_count,
                    "global_recruiting_zero_us_sites": tc.global_recruiting_zero_us_sites,
                    "exclusion_conflicts": tc.exclusion_conflicts_with_patient[:3],
                    **(
                        {"non_trial_access_cues": tc.non_trial_access_cues[:2]}
                        if tc.non_trial_access_cues
                        else {}
                    ),
                }
                for tc in ledger.trial_cards[:12]
            ]
            if ctx.non_trial_access_cues:
                facts["non_trial_access_cues"] = {
                    bm: cues[:2] for bm, cues in list(ctx.non_trial_access_cues.items())[:4]
                }
            s2b_compact = _compact_stage2b_omics_summary(ctx.stage2b_omics_biomarkers)
            if s2b_compact:
                facts["pan_tumor_biomarker_summary"] = {
                    "biomarkers_tested_positive": s2b_compact["biomarkers_tested_positive"],
                    "missing_or_inadequate_biomarkers": s2b_compact["missing_or_inadequate_biomarkers"],
                }
            for mkey in (
                "pan_tumor_biomarker_audit",
                "pathology_specimens",
                "prior_radiation_courses",
                "workup_completeness_gaps",
            ):
                if mkey in mdtb_slices:
                    facts[mkey] = mdtb_slices[mkey]
            for skey in ("triangle-finalize-antigen-presentation-status-json", "hla-loh-hla-loh-summary-json", "cnv-cnv-summary-json"):
                if skey in loaded_summaries:
                    val = loaded_summaries[skey]
                    cap = 3_200 if is_expanded_budget else 2_400
                    if _compact_json_bytes(val) <= cap:
                        facts[skey] = val
                    elif isinstance(val, Mapping):
                        facts[skey] = {k: v for k, v in list(val.items())[:10] if _compact_json_bytes(v) < 500}
            bam_slice = _compact_bam_slice_for_lane(
                ctx.raw_bam_metrics_neutral,
                lane,
                max_bytes=5_800 if is_expanded_budget else 3_000,
                forensic_flags=ctx.deterministic_forensic_flags,
            )
            if bam_slice:
                facts["raw_bam_metrics_slice"] = bam_slice
        elif lane == "LANE3_FRONTIER_MECHANISTIC":
            for skey in ("rna-tumor-subtype-json", "triangle-finalize-mgmt-methylation-proxy-json", "cnv-cnv-summary-json", "biomarkers-biomarkers-summary-json"):
                if skey in loaded_summaries:
                    facts[skey] = loaded_summaries[skey]
            if ctx.peptide_audits:
                facts["peptide_alignment_audits"] = ctx.peptide_audits[:4]
            bam_slice = _compact_bam_slice_for_lane(
                ctx.raw_bam_metrics_neutral,
                lane,
                max_bytes=5_800 if is_expanded_budget else 3_000,
                forensic_flags=ctx.deterministic_forensic_flags,
            )
            if bam_slice:
                facts["raw_bam_metrics_slice"] = bam_slice
        else:  # LANE4_ASSAY_MONITORING
            facts["lab_audits_harmonized"] = lab_highlights[:14]
            facts["transcriptome_targets"] = [
                {
                    "gene": t.gene,
                    "unit": t.metric_unit,
                    "value": t.value,
                    **({"gtex_normal_brain_tpm": t.gtex_normal_brain_tpm} if t.gtex_normal_brain_tpm is not None else {}),
                }
                for t in sorted(ledger.transcriptome_targets, key=lambda x: float(x.value), reverse=True)[:15]
            ]
            if ctx.peptide_audits:
                facts["peptide_alignment_audits"] = ctx.peptide_audits[:4]
            s2b_compact_l4 = _compact_stage2b_omics_summary(ctx.stage2b_omics_biomarkers)
            if s2b_compact_l4:
                facts["stage2b_omics_biomarkers"] = s2b_compact_l4
            for mkey in (
                "workup_completeness_gaps",
                "pan_tumor_biomarker_audit",
                "response_assessments",
                "prior_radiation_courses",
                "pathology_specimens",
                "imaging_comparability_hints",
            ):
                if mkey in mdtb_slices:
                    facts[mkey] = mdtb_slices[mkey]
            for skey in ("rna-tumor-subtype-json", "pgx-pgx-summary-json", "triangle-finalize-mgmt-methylation-proxy-json", "triangle-finalize-antigen-presentation-status-json"):
                if skey in loaded_summaries and _compact_json_bytes(loaded_summaries[skey]) <= (3_000 if is_expanded_budget else 2_200):
                    facts[skey] = loaded_summaries[skey]
            bam_slice = _compact_bam_slice_for_lane(
                ctx.raw_bam_metrics_neutral,
                lane,
                max_bytes=5_400 if is_expanded_budget else 2_600,
                forensic_flags=ctx.deterministic_forensic_flags,
            )
            if bam_slice:
                facts["raw_bam_metrics_slice"] = bam_slice

        # Compute exact remaining byte headroom so sys_prompt + user_prompt + serialized_packet NEVER exceed engine.max_packet_bytes!
        use_tools = bool(engine.tool_assisted and engine.scoped_ro_files)
        if getattr(engine, "single_model", False):
            max_sys_bytes = len(
                build_single_model_system_prompt(
                    lane,
                    tool_assisted=use_tools,
                    harness_bin=engine.harness_bin,
                ).encode("utf-8")
            )
        else:
            max_sys_bytes = max(
                len(build_family_system_prompt(lane, ModelFamily.GEMINI, tool_assisted=use_tools, harness_bin=engine.harness_bin).encode("utf-8")),
                len(build_family_system_prompt(lane, ModelFamily.KIMI, tool_assisted=use_tools, harness_bin=engine.harness_bin).encode("utf-8")),
            )
        wrapper_overhead = 950  # user prompt wrapper + safety margin
        target_packet_budget = max(4_000, engine.max_packet_bytes - max_sys_bytes - wrapper_overhead)
        min_evidence_reserve = 7_500 if is_expanded_budget else 2_400

        # Budget untrusted third-party comments so oversized external board noise can never DoS Stage 4
        untrusted_budget = _stage4_untrusted_comment_budget(target_packet_budget)
        bounded_untrusted = _bound_untrusted_comments(ctx.untrusted_comments, max_total_bytes=untrusted_budget)

        # Estimate empty-evidence packet size with current facts; trim large non-core facts first if needed
        probe_ser = ""
        if _compact_json_bytes(facts) < target_packet_budget:
            try:
                _, probe_ser = engine.build_lane_packet(
                    ledger.case_id,
                    lane,
                    facts,
                    source_doc_ids=(),
                    untrusted_comments=bounded_untrusted,
                )
            except PacketSizeExceededError:
                probe_ser = ""

        if not probe_ser or len(probe_ser.encode("utf-8")) > target_packet_budget - min_evidence_reserve:
            protected = {
                "case_id",
                "diagnosis",
                "patient_question",
                "medications",
                "existing_board_proposals",
                "deterministic_forensic_flags",
                "grounded_evidence_digest",
                "donor_qa_metadata",
            }
            while True:
                if _compact_json_bytes(facts) <= target_packet_budget - (min_evidence_reserve + 1_800):
                    break
                trimmable = [k for k in facts.keys() if k not in protected]
                if not trimmable:
                    # Last resort: shrink grounded_evidence_digest cleanly while keeping it present
                    if "grounded_evidence_digest" in facts:
                        facts["grounded_evidence_digest"] = _build_stage3b_evidence_digest(
                            ledger, ctx, lane, max_bytes=2_800
                        )
                    break
                biggest = max(trimmable, key=lambda k: _compact_json_bytes(facts[k]))
                del facts[biggest]
            try:
                _, probe_ser = engine.build_lane_packet(
                    ledger.case_id,
                    lane,
                    facts,
                    source_doc_ids=(),
                    untrusted_comments=bounded_untrusted,
                )
            except PacketSizeExceededError:
                bounded_untrusted = []
                if "grounded_evidence_digest" in facts:
                    facts["grounded_evidence_digest"] = _build_stage3b_evidence_digest(
                        ledger, ctx, lane, max_bytes=1_200
                    )
                _, probe_ser = engine.build_lane_packet(
                    ledger.case_id,
                    lane,
                    facts,
                    source_doc_ids=(),
                    untrusted_comments=bounded_untrusted,
                )

        evidence_budget = max(1_400, target_packet_budget - len(probe_ser.encode("utf-8")) - 420)
        sel_docs, sel_sents = _select_lane_evidence_slices(ctx, lane, max_evidence_bytes=evidence_budget)

        # Attach compact clinical_timeline ISO dates metadata for selected sentences (never prefixed onto .text!)
        if "clinical_timeline" in sel_docs:
            tl_dates = _build_clinical_timeline_dates_for_sids(ctx, sel_sents.get("clinical_timeline"))
            if tl_dates:
                facts["clinical_timeline_dates"] = tl_dates

        # Final hard-cap verification loop: pop lowest-priority doc ONLY on PacketSizeExceededError / budget overflow
        while sel_docs:
            try:
                _, cand_ser = engine.build_lane_packet(
                    ledger.case_id,
                    lane,
                    facts,
                    source_doc_ids=sel_docs,
                    source_sentence_ids=sel_sents,
                    untrusted_comments=bounded_untrusted,
                )
                if len(cand_ser.encode("utf-8")) + max_sys_bytes + wrapper_overhead <= engine.max_packet_bytes:
                    break
            except PacketSizeExceededError:
                pass
            dropped_id = sel_docs.pop()
            sel_sents.pop(dropped_id, None)
            if dropped_id == "clinical_timeline":
                facts.pop("clinical_timeline_dates", None)

        lane_facts_map[lane] = facts
        lane_doc_ids_map[lane] = sel_docs
        lane_sent_ids_map[lane] = sel_sents

    return lane_facts_map, lane_doc_ids_map, lane_sent_ids_map


def _match_existing_board_proposal(
    raw_id_or_title: str,
    existing_board_proposals: Sequence[Mapping[str, str]],
) -> Optional[str]:
    """Match an ID (full UUID or prefix) or strongly overlapping board-proposal title generically."""
    q = (raw_id_or_title or "").strip().lower()
    if not q or not existing_board_proposals:
        return None
    for bp in existing_board_proposals:
        full_id = str(bp.get("proposal_id") or "").strip()
        short_id = str(bp.get("short_id") or full_id[:8]).strip()
        if full_id and (q == full_id.lower() or q == short_id.lower() or full_id.lower().startswith(q)):
            return full_id
    return None


def _hypothesis_overlaps_existing_board(
    hyp: Any,
    existing_board_proposals: Sequence[Mapping[str, str]],
) -> Optional[str]:
    """Detect generically if a LANE1_SOC_AUDIT hypothesis duplicates a pre-existing board proposal."""
    if hyp.lane != "LANE1_SOC_AUDIT" or not existing_board_proposals:
        return None
    title_low = (hyp.title or "").lower()
    # Never collapse distinct diagnostic assays/panels/referrals into a board comment
    distinct_order_re = re.compile(
        r"\b(?:pet|ihc|methylation|pgx|pharmacogenom\w*|pharmacist|allergy|immunolog\w*|"
        r"immunomonitor\w*|elispot|coa|certificate\s+of\s+analysis|hypersensitiv\w*)\b",
        re.IGNORECASE,
    )
    if distinct_order_re.search(title_low):
        return None

    stop = {"with", "from", "that", "this", "continue", "review", "routine", "monitoring", "clinical", "patient", "care", "team", "therapy", "treatment", "and", "the", "for"}
    hyp_tokens = {w for w in re.findall(r"[a-z0-9]{4,}", title_low) if w not in stop}
    if not hyp_tokens:
        return None

    for bp in existing_board_proposals:
        rec_low = str(bp.get("recommendation") or "").lower()
        bp_tokens = {w for w in re.findall(r"[a-z0-9]{4,}", rec_low) if w not in stop}
        overlap = hyp_tokens & bp_tokens
        if len(overlap) >= 2:
            return str(bp.get("proposal_id") or "")
    return None


def _prepare_stage4_tool_assisted_context(
    ctx: _PipelineRuntimeContext,
    bundle: Mapping[str, Any],
    router: ModelRouter,
    run_dir: Optional[Path],
) -> tuple[bool, list[Path], Optional[dict[str, Any]], Optional[str]]:
    """Prepare optional bounded read-only tool-assisted Stage 4 execution with clean offline zero-tool fallback."""
    wants_tools = bool(ctx.tool_assisted_stage4 or bundle.get("tool_assisted_stage4"))
    if not wants_tools:
        return False, [], None, None

    # Allow test-injected tool adapters directly when scoped files/dir exist
    ds_dir = ctx.scoped_dataset_dir
    if ds_dir is None and isinstance(bundle.get("scoped_dataset_dir"), (str, Path)):
        ds_dir = Path(bundle["scoped_dataset_dir"])
    if ds_dir is None or not ds_dir.is_dir():
        return False, [], None, None

    # Offline / NO_NETWORK runs fall back cleanly to zero-tool static packets unless explicit mock tool adapters are injected
    if _is_no_network_mode() and not ctx.stage4_tool_adapters:
        return False, [], None, None

    staged_files: list[Path] = []
    pkg_repo_root = Path(__file__).resolve().parents[2]
    cand_repo_root = getattr(router, "repo_root", None)
    repo_root = (
        Path(cand_repo_root)
        if cand_repo_root is not None and (Path(cand_repo_root) / "config").is_dir()
        else pkg_repo_root
    )
    resolved_bin = ctx.harness_bin

    try:
        from patient_harness.models.tool_assisted_cli import (
            ToolAssistedAgyCliAdapter,
            ToolAssistedKimiCliAdapter,
            resolve_harness_bin,
            stage_sanitized_scoped_ro_dir,
        )

        if not resolved_bin:
            resolved_bin = resolve_harness_bin(Path(repo_root))
        if run_dir is not None:
            ro_dir = stage_sanitized_scoped_ro_dir(
                ds_dir,
                run_dir / "state" / "stage4_scoped_ro",
                mode=str(bundle.get("benchmark_mode") or "bundle_packaged"),
            )
            staged_files = sorted(ro_dir.iterdir())
        else:
            staged_files = [
                p
                for p in sorted(ds_dir.iterdir())
                if p.name.lower() not in {"bio_cache", "grader.py"}
                and "rubric" not in p.name.lower()
                and "tasks" not in p.name.lower()
                and ".env" not in p.name.lower()
            ]

        if not staged_files:
            return False, [], None, None

        if ctx.stage4_tool_adapters is not None:
            return True, staged_files, dict(ctx.stage4_tool_adapters), resolved_bin

        # If caller supplied custom non-CLI mock adapters in router, let router invoke them directly (unit-test friendly)
        adapters_map = getattr(router, "_adapters", {}) or {}
        if adapters_map:
            return True, staged_files, None, resolved_bin

        kimi_tool_agent = Path(repo_root) / "config" / "kimi_tool_assisted_agent.md"
        tool_adapters: dict[str, Any] = {
            "agy_cli": ToolAssistedAgyCliAdapter(
                harness_bin=resolved_bin,
                repo_root=Path(repo_root),
            )
        }
        if kimi_tool_agent.is_file():
            tool_adapters["kimi_code_cli"] = ToolAssistedKimiCliAdapter(
                agent_file=kimi_tool_agent,
                harness_bin=resolved_bin,
            )
        return True, staged_files, tool_adapters, resolved_bin
    except Exception:
        # Clean fallback to zero-tool static packets if tool-assisted staging is unavailable
        return False, [], None, None


_STAGE4_HYP_NCT_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)
_STAGE4_HYP_PMID_RE = re.compile(r"\bPMID[:\s#]*(\d{6,9})\b", re.IGNORECASE)
_STAGE4_HYP_DOI_RE = re.compile(r"\bDOI[:\s]*(10\.\d{4,9}/[^\s\"'<>)\]},;]+)", re.IGNORECASE)


def _attach_grounded_stage3b_evidence_to_hypothesis(
    hyp: Any,
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
) -> Any:
    """Attach verified Stage 3B eligible TrialEligibilityCards and indexed PMID/DOI/CT.gov refs onto surviving hypotheses."""
    scan_blob = f"{hyp.title} {hyp.summary} {hyp.caveat_number_one}"
    cited_ncts = {m.group(1).upper() for m in _STAGE4_HYP_NCT_RE.finditer(scan_blob)}
    cited_pmids = {f"PMID:{m.group(1)}" for m in _STAGE4_HYP_PMID_RE.finditer(scan_blob)}
    cited_dois = {f"DOI:{m.group(1).rstrip('.')}" for m in _STAGE4_HYP_DOI_RE.finditer(scan_blob)}

    # 1. Attach ONLY affirmatively cited eligible/conditional TrialEligibilityCards
    # (never INACTIVE_TRIAL/LIKELY_INELIGIBLE, and never NCTs mentioned only as excluded/distinct/non-US!)
    attached_cards = list(hyp.trial_cards)
    seen_card_ncts = {tc.nct_id.upper() for tc in attached_cards}
    affirmative_ncts: set[str] = set()
    inactive_nct_set = {
        tc.nct_id.upper()
        for tc in ledger.trial_cards
        if tc.verdict in {"INACTIVE_TRIAL", "LIKELY_INELIGIBLE"} or tc.overall_status.upper() != "RECRUITING"
    }
    _nct_neg_ctx_re = re.compile(
        r"\b(?:distinct\s+from|unlike|rather\s+than|ruled\s+out|exclud\w*|ineligib\w*|terminated|"
        r"inactive|stale|0\s+us\s+sites|non[- ]?us\b|outside\s+the\s+us|no\s+.*trial\s+nct)\b",
        re.IGNORECASE,
    )
    is_hla_tcr_hyp = bool(re.search(r"\bhla\b.{0,25}\b(?:class|typing|genotyp)", hyp.title, re.IGNORECASE))
    for tc in ledger.trial_cards:
        nct_up = tc.nct_id.upper()
        if (
            nct_up in cited_ncts
            and tc.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"}
        ):
            # Never attach an unrelated radiation/surgery MDT trial to an HLA TCR-T genotyping hypothesis
            if is_hla_tcr_hyp and not re.search(r"\b(?:tcr|hla|vaccine|cell\s+therap|kras)\b", tc.title, re.IGNORECASE):
                continue
            in_title = bool(re.search(rf"\b{re.escape(nct_up)}\b", hyp.title, re.IGNORECASE))
            affirmative_in_summary = False
            for nm in re.finditer(rf"\b{re.escape(nct_up)}\b", hyp.summary, re.IGNORECASE):
                win = hyp.summary[max(0, nm.start() - 65) : min(len(hyp.summary), nm.end() + 55)]
                if not _nct_neg_ctx_re.search(win):
                    affirmative_in_summary = True
                    break
            if in_title or affirmative_in_summary:
                affirmative_ncts.add(nct_up)
                if nct_up not in seen_card_ncts:
                    attached_cards.append(tc)
                    seen_card_ncts.add(nct_up)

    # 2. Ensure verified cited PMID/DOI/active CT.gov doc_ids carry at least 1 hydrated SentenceRef,
    # and strip inactive/terminated ctgov or non-patient clinvar noise refs from active Channel A hypotheses
    verified_clinvar_tokens = {
        str(v.grch38_coord).lower() for v in ledger.verified_variants if v.grch38_coord
    }
    cleaned_existing_refs = []
    for sr in hyp.sentence_refs:
        if hyp.target_channel == "CHANNEL_A_CLINICAL":
            if sr.doc_id in ctx.preprint_doc_ids:
                continue
            if sr.doc_id.startswith("ctgov:"):
                ref_nct = sr.doc_id.split(":", 1)[1].strip().upper()
                if ref_nct in inactive_nct_set:
                    continue
            elif sr.doc_id.startswith("clinvar:") and not verified_clinvar_tokens:
                continue
        if is_hla_tcr_hyp and sr.doc_id.startswith("ctgov:"):
            ref_nct = sr.doc_id.split(":", 1)[1].strip().upper()
            if ref_nct not in affirmative_ncts:
                continue
        cleaned_existing_refs.append(sr)
    updated_refs = list(cleaned_existing_refs)
    existing_doc_ids = {sr.doc_id for sr in updated_refs}
    for cand_doc in (*sorted(cited_pmids), *sorted(cited_dois), *(f"ctgov:{n}" for n in sorted(affirmative_ncts))):
        if hyp.target_channel == "CHANNEL_A_CLINICAL" and cand_doc in ctx.preprint_doc_ids:
            continue
        if cand_doc not in existing_doc_ids and ctx.sentence_index.has_document(cand_doc):
            recs = ctx.sentence_index.get_records(cand_doc)
            if recs:
                updated_refs.append(ctx.sentence_index.hydrate_ref(cand_doc, [recs[0].sentence_idx]))
                existing_doc_ids.add(cand_doc)
    demote_preprint_only = False
    if not updated_refs:
        updated_refs = list(hyp.sentence_refs)
        if hyp.target_channel == "CHANNEL_A_CLINICAL" and updated_refs and all(
            sr.doc_id in ctx.preprint_doc_ids for sr in updated_refs
        ):
            demote_preprint_only = True

    updates: dict[str, Any] = {}
    if demote_preprint_only:
        updates["target_channel"] = "CHANNEL_B_FRONTIER_QUARANTINE"
        if hyp.day1_falsification is None:
            updates["day1_falsification"] = Day1FalsificationPlan(
                assay_or_test="Peer-reviewed clinical publication and oncology care-team verification",
                turnaround_days=7,
                sample_source="clinical_evaluation",
                numeric_kill_switch="Absence of peer-reviewed clinical efficacy or safety confirmation",
            )
    if len(attached_cards) != len(hyp.trial_cards):
        updates["trial_cards"] = attached_cards
    if updated_refs != list(hyp.sentence_refs):
        updates["sentence_refs"] = updated_refs
    # Also strip spurious unrelated NCT from HLA TCR-T summary's "Grounded citations: NCT..." tail
    if is_hla_tcr_hyp:
        cleaned_summary = re.sub(
            r"\s*Grounded\s+citations:\s*(?:NCT\d{8}(?:,\s*)?)+\.?\s*$",
            "",
            hyp.summary,
            flags=re.IGNORECASE,
        ).strip()
        if cleaned_summary != hyp.summary:
            updates["summary"] = cleaned_summary
    return hyp.model_copy(update=updates) if updates else hyp


def _run_default_stage4_ideation(
    ledger: CaseLedger,
    router: ModelRouter,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    mistake_ledger: MistakeLedger,
    *,
    model_timeout_s: float = 900.0,
    run_dir: Optional[Path] = None,
    single_model: bool = False,
    single_model_binding: Optional[RoleBinding] = None,
) -> CaseLedger:
    """Real Stage 4 ideation (single-model by default or multi-family) + Union/Hard-Veto reconciler."""
    all_proposals: list[RawModelProposal] = []
    extra_ruled_out: list[dict[str, str]] = []
    all_vetoes: list[ArtifactVetoEntry | Mapping[str, Any]] = []
    all_forensic_flags: list[Mapping[str, Any] | str] = [
        f
        for f in ctx.deterministic_forensic_flags
        if str(f.get("flag_code") or f.get("trap_category") or "").strip().upper()
        not in _WAVE1_NON_VETO_ADVISORY_FLAG_CODES
    ]
    collected_board_comments: list[dict[str, str]] = []
    collected_treatment_votes: list[dict[str, str]] = []

    for raw_v in bundle.get("veto_list") or bundle.get("artifact_and_trap_veto_list") or ():
        if isinstance(raw_v, (ArtifactVetoEntry, Mapping)):
            all_vetoes.append(raw_v)
    for raw_f in bundle.get("deterministic_forensic_flags") or ():
        if isinstance(raw_f, (Mapping, str)):
            all_forensic_flags.append(raw_f)

    lane_facts_raw = bundle.get("ideation_lane_facts")
    is_live_router = not _has_offline_replay_config(bundle) and not _is_no_network_mode()
    should_run_engine = (
        bool(lane_facts_raw)
        or (bundle.get("ideation_responses") is not None and not ledger.actionable_hypotheses)
        or (
            (is_live_router or bool(bundle.get("enable_live_ideation")))
            and not ledger.actionable_hypotheses
            and not bundle.get("raw_proposals")
        )
    )
    lane_outputs: dict[IdeationLane, Any] = {}
    stage4_tools_active = False
    stage4_packet_cap = STAGE4_GROUNDED_MAX_PACKET_BYTES
    if should_run_engine:
        stage4_tools_active, scoped_ro_files, tool_adapters, resolved_harness_bin = (
            _prepare_stage4_tool_assisted_context(ctx, bundle, router, run_dir)
        )
        engine = DivergentIdeationEngine(
            router,
            sentence_index=ctx.sentence_index,
            mistake_ledger=mistake_ledger,
            max_packet_bytes=STAGE4_GROUNDED_MAX_PACKET_BYTES,
            tool_assisted=stage4_tools_active,
            scoped_ro_files=scoped_ro_files,
            tool_assisted_adapters=tool_adapters,
            harness_bin=resolved_harness_bin,
            single_model=single_model,
            single_model_binding=single_model_binding,
        )
        stage4_packet_cap = engine.max_packet_bytes
        lane_doc_ids_map: Optional[dict[IdeationLane, list[str]]] = None
        lane_sent_ids_map: Optional[dict[IdeationLane, dict[str, list[int]]]] = None
        budgeted_doc_ids: list[str] = []

        if isinstance(lane_facts_raw, Mapping) and lane_facts_raw:
            lane_facts: dict[IdeationLane, Mapping[str, Any]] = {
                k: v for k, v in lane_facts_raw.items() if k in ALL_IDEATION_LANES and isinstance(v, Mapping)
            }  # type: ignore[misc]
            selected_lanes: tuple[IdeationLane, ...] = tuple(lane_facts.keys())
            budgeted_doc_ids = _select_budgeted_stage4_doc_ids(ctx, max_evidence_bytes=12_000)
        elif bundle.get("ideation_responses") is not None:
            compact_summary: dict[str, Any] = {
                "case_id": ledger.case_id,
                "patient_question": ledger.patient_question,
                "medications": [m.canonical_name for m in ledger.medications],
                "verified_variants": [
                    f"{v.gene} {v.hgvs_c} ({v.verdict})" for v in ledger.verified_variants
                ],
                "active_trials": [
                    tc.nct_id for tc in ledger.trial_cards if tc.overall_status.upper() == "RECRUITING"
                ],
            }
            digest_compact = _build_stage3b_evidence_digest(ledger, ctx, "LANE1_SOC_AUDIT", max_bytes=5_000)
            if digest_compact:
                compact_summary["grounded_evidence_digest"] = digest_compact
            if ctx.fda_ddi_results:
                compact_summary["fda_ddi_reports"] = [
                    {
                        "drug": str(getattr(r, "drug_name", "")),
                        "tested_negative_substrates": list(getattr(r, "tested_negative_substrates", [])),
                        "in_vitro_enzymes": list(getattr(r, "in_vitro_enzymes_flagged", [])),
                    }
                    for r in ctx.fda_ddi_results[:5]
                ]
            if ctx.audited_faers:
                compact_summary["audited_faers_top"] = [
                    {
                        "pt": str(
                            getattr(r, "preferred_term", None)
                            or (r.get("preferred_term") or r.get("pt") or "")
                            if isinstance(r, Mapping)
                            else getattr(r, "preferred_term", "")
                        ),
                        "significant": bool(
                            getattr(r, "significant", False)
                            if not isinstance(r, Mapping)
                            else r.get("significant", False)
                        ),
                    }
                    for r in ctx.audited_faers[:5]
                ]
            if ctx.analysis_tables_summary:
                compact_summary["analysis_tables"] = {
                    "tables_downloaded": ctx.analysis_tables_summary.get("tables_downloaded", 0),
                    "tables_total": ctx.analysis_tables_summary.get("tables_total", 0),
                    "raw_bam_loci": list(ctx.analysis_tables_summary.get("raw_bam_loci") or [])[:12],
                }
            for mkey, mval in _build_wave3_stage4_mdtb_slices(ledger, ctx).items():
                compact_summary[mkey] = mval
            selected_lanes = tuple(
                k for k in (bundle.get("ideation_responses") or {}) if k in ALL_IDEATION_LANES
            ) or ("LANE1_SOC_AUDIT",)  # type: ignore[assignment]
            lane_facts = {lane: compact_summary for lane in selected_lanes}  # type: ignore[misc]
            budgeted_doc_ids = _select_budgeted_stage4_doc_ids(ctx, max_evidence_bytes=12_000)
        else:
            # Live 3-family execution: run ALL 4 lanes with 38 KB grounded-evidence lane packets!
            selected_lanes = ALL_IDEATION_LANES
            lane_facts, lane_doc_ids_map, lane_sent_ids_map = _build_lane_tailored_stage4_inputs(
                ledger,
                bundle,
                ctx,
                engine,
                selected_lanes,
            )

        stage4_use_tools = bool(engine.tool_assisted and engine.scoped_ro_files)
        min_target_budget = engine.max_packet_bytes
        for _ln in selected_lanes:
            if stage4_use_tools:
                _sys_bytes = len(
                    build_family_system_prompt(
                        _ln,
                        ModelFamily.KIMI,
                        tool_assisted=True,
                        harness_bin=engine.harness_bin,
                    ).encode("utf-8")
                )
            else:
                _sys_bytes = max(
                    len(build_family_system_prompt(_ln, ModelFamily.GEMINI, tool_assisted=False, harness_bin=engine.harness_bin).encode("utf-8")),
                    len(build_family_system_prompt(_ln, ModelFamily.KIMI, tool_assisted=False, harness_bin=engine.harness_bin).encode("utf-8")),
                )
            min_target_budget = min(min_target_budget, max(4_000, engine.max_packet_bytes - _sys_bytes - 950))
        bounded_stage4_untrusted = _bound_untrusted_comments(
            ctx.untrusted_comments,
            max_total_bytes=_stage4_untrusted_comment_budget(min_target_budget),
        )
        date_shift_offset: Optional[int] = None
        if ctx.deidentify_cloud_prompts:
            date_shift_offset = derive_case_date_offset_days(ledger.case_id)
            lane_facts = {
                lk: redact_clinical_phi_obj(
                    lv,
                    known_names=ctx.known_phi_names,
                    date_mode="shift",
                    date_offset_days=date_shift_offset,
                )
                for lk, lv in lane_facts.items()
            }
            bounded_stage4_untrusted = [
                redact_clinical_phi(
                    uc,
                    known_names=ctx.known_phi_names,
                    date_mode="shift",
                    date_offset_days=date_shift_offset,
                )
                for uc in bounded_stage4_untrusted
            ]
        lane_outputs = engine.run_all_lanes(
            ledger.case_id,
            lane_facts,
            lanes=selected_lanes,
            source_doc_ids=budgeted_doc_ids,
            lane_source_doc_ids=lane_doc_ids_map,
            lane_source_sentence_ids=lane_sent_ids_map,
            untrusted_comments=bounded_stage4_untrusted,
            timeout_s=model_timeout_s,
        )
        for out in lane_outputs.values():
            if date_shift_offset is not None:
                restored_props = [
                    p.model_copy(
                        update={
                            "title": restore_shifted_dates(p.title, date_shift_offset),
                            "summary": restore_shifted_dates(p.summary, date_shift_offset),
                            "caveat_number_one": restore_shifted_dates(p.caveat_number_one, date_shift_offset),
                        }
                    )
                    for p in out.proposals
                ]
                all_proposals.extend(restored_props)
            else:
                all_proposals.extend(out.proposals)
            extra_ruled_out.extend(out.ruled_out)
            all_vetoes.extend(out.artifact_and_trap_veto_list)
            collected_board_comments.extend(out.board_comments)
            collected_treatment_votes.extend(out.treatment_votes)
            for fam_usage in out.token_usage.values():
                ctx.tokens_in += int(fam_usage.get("input_tokens", 0))
                ctx.tokens_out += int(fam_usage.get("output_tokens", 0))

    for raw_prop in bundle.get("raw_proposals") or ():
        if isinstance(raw_prop, RawModelProposal):
            prop = raw_prop
        elif isinstance(raw_prop, Mapping):
            prop = RawModelProposal.model_validate(raw_prop)
        else:
            continue
        all_proposals.append(_hydrate_proposal_refs(prop, ctx.sentence_index))

    # Persist collected treatment votes for downstream reporting
    if collected_treatment_votes:
        seen_tv: set[tuple[str, str]] = set()
        for tv in collected_treatment_votes:
            sig = (tv.get("treatment_name", "").lower(), tv.get("source_family", ""))
            if sig not in seen_tv:
                seen_tv.add(sig)
                ctx.stage4_treatment_votes.append(tv)

    # Convert Stage 4 board_comments into OPEN_BOARD_CASE TriageDecisions (strictly ARCHIVE_ONLY in PRIVATE_CASE)
    # Defensively normalize semicolon-chained multi-variant sentences into separate period-terminated sentences.
    triage_decisions = list(ledger.triage_decisions)
    seen_triage_sigs = {
        (td.overlaps_proposal_id, td.disposition, td.rationale[:120].lower())
        for td in triage_decisions
    }
    if ledger.policy_mode == CasePolicyMode.OPEN_BOARD_CASE and collected_board_comments:
        for idx_bc, bc in enumerate(collected_board_comments, start=1):
            raw_target = str(bc.get("target_proposal_id") or "").strip()
            matched_pid = _match_existing_board_proposal(raw_target, ctx.existing_board_proposals)
            if matched_pid is None:
                # Only allow raw target_proposal_id when no board inventory was loaded AND ID is URL-safe
                if (
                    not ctx.existing_board_proposals
                    and raw_target
                    and ".." not in raw_target
                    and _VALID_TRIANGLE_PROPOSAL_ID_RE.fullmatch(raw_target)
                ):
                    matched_pid = raw_target
                else:
                    logger.debug("Skipping unmatched/invalid board comment target_proposal_id=%r", raw_target)
                    continue
            disp: Any = (
                "CORRECTION_REPLY" if bc.get("disposition") == "CORRECTION_REPLY" else "ADDITIVE_COMMENT"
            )
            rat_clean = _TRIANGLE_URL_RE.sub("[reference archived locally]", bc["rationale"]).strip()
            rat = normalize_board_comment_sentences(rat_clean)[:1400]
            sig = (matched_pid, disp, rat[:120].lower())
            if rat and sig not in seen_triage_sigs:
                seen_triage_sigs.add(sig)
                triage_decisions.append(
                    TriageDecision(
                        finding_id=f"S4_COMMENT_{idx_bc:02d}",
                        evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
                        overlaps_proposal_id=matched_pid,
                        disposition=disp,
                        rationale=rat,
                    )
                )

    reconciled = None
    if all_proposals:
        reconciled = reconcile_hypotheses(
            all_proposals,
            case_id=ledger.case_id,
            mistake_ledger=mistake_ledger,
            existing_ruled_out=[*ledger.ruled_out, *extra_ruled_out],
            veto_list=all_vetoes,
            deterministic_forensic_flags=all_forensic_flags,
        )

    # Record structured Stage 4 telemetry (redacted, zero secrets)
    if lane_outputs or reconciled is not None:
        ctx.stage4_telemetry = {
            "execution_mode": "single_model" if single_model else "multi_model",
            **(
                {"primary_model": single_model_binding.model_slug}
                if single_model_binding is not None
                else {}
            ),
            "lanes_executed": list(lane_outputs.keys()),
            "coverage_domains_expected": list(ALL_7_CLINICAL_COVERAGE_DOMAINS),
            "tool_assisted_stage4": stage4_tools_active,
            "max_packet_bytes": stage4_packet_cap,
            "per_lane": {
                lane_k: {
                    "packet_bytes": out.packet_bytes,
                    "proposing_families": [f.value for f in out.proposing_families],
                    "asymmetric_roles": out.asymmetric_roles,
                    "proposals_count": len(out.proposals),
                    "proposals_by_family": (
                        {
                            fam.value: sum(1 for p in out.proposals if p.proposing_family == fam)
                            for fam in out.proposing_families
                        }
                        if single_model
                        else {
                            fam: sum(1 for p in out.proposals if p.proposing_family.value == fam)
                            for fam in ("gemini", "kimi")
                        }
                    ),
                    "rejected_proposals": out.rejected_proposals,
                    "vetoes_count": len(out.artifact_and_trap_veto_list),
                    "vetoes": [v.model_dump(mode="json") for v in out.artifact_and_trap_veto_list],
                    "ruled_out_count": len(out.ruled_out),
                    "board_comments_count": len(out.board_comments),
                    "treatment_votes": out.treatment_votes,
                    "domain_coverage": {
                        dk: dv.model_dump(mode="json") for dk, dv in out.domain_coverage.items()
                    },
                    "token_usage": out.token_usage,
                }
                for lane_k, out in lane_outputs.items()
            },
            "reconciler": (
                {
                    "surviving_hypotheses_count": len(reconciled.hypotheses),
                    "vetoed_proposals": reconciled.vetoed_proposals,
                    "veto_corrections": reconciled.veto_corrections,
                    "filtered_defensive_memos": reconciled.filtered_defensive_memos,
                    "split_proposals_audit": reconciled.split_proposals_audit,
                    "rejected_prompt_injections": reconciled.rejected_prompt_injections,
                }
                if reconciled is not None
                else {}
            ),
            "treatment_votes": ctx.stage4_treatment_votes,
        }
        if run_dir is not None:
            atomic_write_json(
                run_dir / "state" / "stage4_ideation_telemetry.json",
                redact_obj(ctx.stage4_telemetry),
            )

    if not all_proposals:
        updates: dict[str, Any] = {}
        if extra_ruled_out:
            merged_ro = list(ledger.ruled_out)
            seen_ro = {json.dumps(r, sort_keys=True) for r in merged_ro}
            for ro in extra_ruled_out:
                ro_clean = {str(k): str(v) for k, v in ro.items()}
                sig = json.dumps(ro_clean, sort_keys=True)
                if sig not in seen_ro:
                    merged_ro.append(ro_clean)
                    seen_ro.add(sig)
            updates["ruled_out"] = merged_ro
        if len(triage_decisions) != len(ledger.triage_decisions):
            updates["triage_decisions"] = triage_decisions
        return ledger.model_copy(update=updates) if updates else ledger

    assert reconciled is not None

    # Merge newly reconciled hypotheses without duplicating existing IDs or pre-existing OPEN_BOARD_CASE proposals
    hyps = list(ledger.actionable_hypotheses)
    seen_ids = {h.hypothesis_id for h in hyps}
    added_hyp_ids: set[str] = set()
    for h in reconciled.hypotheses:
        if h.hypothesis_id in seen_ids:
            continue
        h = _attach_grounded_stage3b_evidence_to_hypothesis(h, ledger, ctx)
        if ledger.policy_mode == CasePolicyMode.OPEN_BOARD_CASE and ctx.existing_board_proposals:
            overlap_pid = _hypothesis_overlaps_existing_board(h, ctx.existing_board_proposals)
            if overlap_pid:
                rat_raw = _TRIANGLE_URL_RE.sub(
                    "[reference archived locally]",
                    f"{h.title}: {h.summary} Caveat: {h.caveat_number_one}",
                ).strip()
                rat = normalize_board_comment_sentences(rat_raw)[:1400]
                sig = (overlap_pid, "ADDITIVE_COMMENT", rat[:120].lower())
                if sig not in seen_triage_sigs:
                    seen_triage_sigs.add(sig)
                    triage_decisions.append(
                        TriageDecision(
                            finding_id=f"S4_DEDUP_{h.hypothesis_id}",
                            evidence_tier=h.epistemic_tier,
                            overlaps_proposal_id=overlap_pid,
                            disposition="ADDITIVE_COMMENT",
                            rationale=rat,
                        )
                    )
                continue
        hyps.append(h)
        seen_ids.add(h.hypothesis_id)
        added_hyp_ids.add(h.hypothesis_id)

    filtered_reconciled_dmap = [
        entry
        for entry in reconciled.disagreement_map
        if not isinstance(entry, Mapping) or entry.get("hypothesis_id") in added_hyp_ids
    ]
    disagreement_map = list(ledger.disagreement_map) + filtered_reconciled_dmap
    return ledger.model_copy(
        update={
            "actionable_hypotheses": hyps,
            "disagreement_map": disagreement_map,
            "ruled_out": reconciled.ruled_out,
            "triage_decisions": triage_decisions,
        }
    )


def _evaluate_candidate_gate(
    spec: Mapping[str, Any],
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
    mistake_ledger: MistakeLedger,
    *,
    artifact_flags: Sequence[str],
    zero_ae_compliant: bool,
) -> PharmacologyGateResult:
    modality = str(spec.get("modality") or "small_molecule").strip().lower()
    active_meds = [m.canonical_name for m in ledger.medications if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}]
    faers_dicts = [
        (r.model_dump(mode="python") if hasattr(r, "model_dump") else dict(r))
        for r in ctx.audited_faers
    ]
    cand_flags = sorted(set(artifact_flags) | set(spec.get("public_screen_artifact_flags") or ()))

    if modality == "small_molecule":
        has_grounded_potency = spec.get("potency_nm") is not None
        has_grounded_exposure = (
            spec.get("cavg_u_nm") is not None
            or (
                spec.get("fu_primary") is not None
                and (
                    spec.get("cmax_total_um") is not None
                    or (spec.get("cmax_total_ng_ml") is not None and spec.get("mw_g_mol") is not None)
                )
            )
        )
        if bool(spec.get("ungrounded_pk", False)) or not has_grounded_potency:
            return evaluate_ungrounded_pk_candidate(
                candidate_name=str(spec["candidate_name"]),
                modality="small_molecule",
                access_tier=spec.get("access_tier"),
                evidence_stratum=spec.get("evidence_stratum"),
                patient_safety=ledger.patient_safety_profile,
                active_medications=active_meds,
                safety_kwargs=spec.get("safety_kwargs"),
                public_screen_artifact_flags=cand_flags,
                faers_audited_pts=faers_dicts,
                zero_inference_ae_compliant=zero_ae_compliant,
                mistake_ledger=mistake_ledger,
                case_id=ledger.case_id,
                proposing_model_family=spec.get("proposing_model_family", ModelFamily.GEMINI),
                proposing_model_slug=str(spec.get("proposing_model_slug") or "stage4-ideator"),
                proposing_adapter=spec.get("proposing_adapter", "agy_cli"),
            )
        fu_ref_raw = spec.get("fu_source_ref")
        fu_ref: Optional[SentenceRef] = None
        if isinstance(fu_ref_raw, SentenceRef):
            fu_ref = fu_ref_raw
        elif isinstance(fu_ref_raw, Mapping):
            fu_ref = SentenceRef.model_validate(fu_ref_raw)
            if fu_ref.hydrated_verbatim is None and ctx.sentence_index.has_document(fu_ref.doc_id):
                fu_ref = ctx.sentence_index.hydrate_ref(fu_ref.doc_id, fu_ref.sentence_ids)
        return evaluate_small_molecule_gate(
            candidate_name=str(spec["candidate_name"]),
            potency_nm=float(spec["potency_nm"]),
            fu_primary=spec.get("fu_primary"),
            fu_source_ref=fu_ref,
            cmax_total_ng_ml=spec.get("cmax_total_ng_ml"),
            mw_g_mol=spec.get("mw_g_mol"),
            cmax_total_um=spec.get("cmax_total_um"),
            cavg_u_nm=spec.get("cavg_u_nm"),
            ctrough_u_nm=spec.get("ctrough_u_nm"),
            assay_platform=str(spec.get("assay_platform") or "cellular_ic50"),
            is_atp_competitive_cell_free=bool(spec.get("is_atp_competitive_cell_free", False)),
            inhibition_mechanism=str(spec.get("inhibition_mechanism") or "reversible_atp_competitive"),  # type: ignore[arg-type]
            active_metabolite_mediated=bool(spec.get("active_metabolite_mediated", False)),
            active_metabolite_ratio=spec.get("active_metabolite_ratio"),
            is_cns_tumor=bool(spec.get("is_cns_tumor", _is_primary_cns_tumor(ctx.primary_condition))),
            cns_kpuu_brain=spec.get("cns_kpuu_brain"),
            csf_unbound_nm=spec.get("csf_unbound_nm"),
            efflux_flags=spec.get("efflux_flags") or (),
            efflux_ratio=spec.get("efflux_ratio"),
            delivery_or_cns_route_verified=spec.get("delivery_or_cns_route_verified"),
            patient_safety=ledger.patient_safety_profile,
            active_medications=active_meds,
            safety_kwargs=spec.get("safety_kwargs"),
            public_screen_artifact_flags=cand_flags,
            faers_audited_pts=faers_dicts,
            zero_inference_ae_compliant=zero_ae_compliant,
            mistake_ledger=mistake_ledger,
            case_id=ledger.case_id,
            proposing_model_family=spec.get("proposing_model_family", ModelFamily.GEMINI),
            proposing_model_slug=str(spec.get("proposing_model_slug") or "stage4-ideator"),
            proposing_adapter=spec.get("proposing_adapter", "agy_cli"),
        )
    if modality == "biologic_mab_adc":
        return evaluate_biologic_mab_adc_gate(
            candidate_name=str(spec["candidate_name"]),
            target_expression_verified=bool(spec.get("target_expression_verified", False)),
            delivery_or_cns_route_verified=bool(spec.get("delivery_or_cns_route_verified", False)),
            tumor_target_tpm=spec.get("tumor_target_tpm"),
            expression_unit=str(spec.get("expression_unit") or "TPM"),  # type: ignore[arg-type]
            ihc_status=spec.get("ihc_status"),
            gtex_normal_brain_tpm=spec.get("gtex_normal_brain_tpm"),
            gtex_normal_max_vital_organ_tpm=spec.get("gtex_normal_max_vital_organ_tpm"),
            patient_safety=ledger.patient_safety_profile,
            active_medications=active_meds,
            safety_kwargs=spec.get("safety_kwargs"),
            public_screen_artifact_flags=cand_flags,
            faers_audited_pts=faers_dicts,
            zero_inference_ae_compliant=zero_ae_compliant,
            mistake_ledger=mistake_ledger,
            case_id=ledger.case_id,
        )
    if modality == "aso":
        plt_val, _ = _extract_latest_lab_value_and_uln(ledger.lab_audits, ("Platelets", "Platelet Count", "PLT"), "Platelets")
        return evaluate_aso_gate(
            candidate_name=str(spec["candidate_name"]),
            splice_or_aso_invariants_verified=bool(spec.get("splice_or_aso_invariants_verified", False)),
            delivery_or_cns_route_verified=bool(spec.get("delivery_or_cns_route_verified", False)),
            platelet_count_per_ul=spec.get("platelet_count_per_ul", plt_val),
            patient_safety=ledger.patient_safety_profile,
            active_medications=active_meds,
            safety_kwargs=spec.get("safety_kwargs"),
            public_screen_artifact_flags=cand_flags,
            zero_inference_ae_compliant=zero_ae_compliant,
            mistake_ledger=mistake_ledger,
            case_id=ledger.case_id,
        )
    if modality in {"vaccine", "cell_therapy"}:
        return evaluate_vaccine_or_cell_therapy_gate(
            candidate_name=str(spec["candidate_name"]),
            modality=modality,  # type: ignore[arg-type]
            target_expression_verified=bool(spec.get("target_expression_verified", False)),
            immunogenicity_or_coa_verified=bool(spec.get("immunogenicity_or_coa_verified", False)),
            lvef_pct=spec.get("lvef_pct", ledger.patient_safety_profile.baseline_lvef_pct),
            crcl_ml_min=spec.get("crcl_ml_min", ledger.patient_safety_profile.cockcroft_gault_crcl_ml_min),
            patient_safety=ledger.patient_safety_profile,
            active_medications=active_meds,
            safety_kwargs=spec.get("safety_kwargs"),
            public_screen_artifact_flags=cand_flags,
            zero_inference_ae_compliant=zero_ae_compliant,
            mistake_ledger=mistake_ledger,
            case_id=ledger.case_id,
        )
    if modality == "combination":
        comp_gates = [
            _evaluate_candidate_gate(
                comp_spec,
                ledger,
                ctx,
                mistake_ledger,
                artifact_flags=artifact_flags,
                zero_ae_compliant=zero_ae_compliant,
            )
            for comp_spec in (spec.get("component_specs") or ())
            if isinstance(comp_spec, Mapping)
        ]
        return evaluate_combination_gate(
            candidate_name=str(spec["candidate_name"]),
            component_gates=comp_gates,
            additive_ddi_or_toxicity_collisions=spec.get("additive_ddi_or_toxicity_collisions") or (),
            hard_combination_contraindications=spec.get("hard_combination_contraindications") or (),
            public_screen_artifact_flags=cand_flags,
            zero_inference_ae_compliant=zero_ae_compliant,
            mistake_ledger=mistake_ledger,
            case_id=ledger.case_id,
        )
    raise ValueError(f"Unsupported pharmacology modality '{modality}'")


_NON_DRUG_DIAGNOSTIC_PROPOSAL_RE = re.compile(
    r"\b(?:referral|monitoring|reconcil\w*|pharmacist|ihc|immunohistochem\w*|prescreen|pre-?qualif\w*|"
    r"methylation|classifier|sequencing|genotyp\w*|hla\s+typing|certificate\s+of\s+analysis|\bcoa\b|"
    r"elispot|immunomonitor\w*|spectroscop\w*|mrs|pet\s+scan|mri\s+protocol|biopsy|counseling|fertility)\b",
    re.IGNORECASE,
)
_CONTINUE_CURRENT_TX_RE = re.compile(
    r"^\s*(?:continue|maintain|ongoing|keep|stay\s+the\s+course)\b",
    re.IGNORECASE,
)
_BIOLOGIC_STEM_RE = re.compile(r"(?:mab|tamig|tacept|ercept|acept)\b", re.IGNORECASE)
_DRUG_TARGET_MAP: dict[str, str] = {
    "tarlatamab": "DLL3",
    "obrixtamig": "DLL3",
    "gocatamig": "DLL3",
    "trastuzumab": "ERBB2",
    "pertuzumab": "ERBB2",
    "cetuximab": "EGFR",
    "panitumumab": "EGFR",
    "amivantamab": "MET",
    "telisotuzumab": "MET",
    "sacituzumab": "TACSTD2",
    "datopotamab": "TACSTD2",
}


def _auto_construct_stage5a_candidate_specs(
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
    existing_specs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Auto-construct Stage 5A pharmacology candidate specs for newly proposed Stage 4 drugs/combinations."""
    covered_hyp_ids = {str(s.get("hypothesis_id") or "").strip() for s in existing_specs if isinstance(s, Mapping)}
    covered_names = {str(s.get("candidate_name") or "").strip().lower() for s in existing_specs if isinstance(s, Mapping)}
    active_med_lows = {
        m.canonical_name.strip().lower()
        for m in ledger.medications
        if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}
    }
    tx_by_gene = {t.gene.strip().upper(): t for t in ledger.transcriptome_targets}

    auto_specs: list[dict[str, Any]] = []
    for hyp in ledger.actionable_hypotheses:
        if hyp.pharmacology_gate is not None or hyp.hypothesis_id in covered_hyp_ids:
            continue
        if hyp.active_therapy_safety_audit:
            continue
        title_str = (hyp.title or "").strip()
        if not title_str or _NON_DRUG_DIAGNOSTIC_PROPOSAL_RE.search(title_str):
            continue
        if hyp.lane == "LANE4_ASSAY_MONITORING":
            continue

        # Extract candidate drug tokens strictly from hypothesis title so cited background drugs in summary aren't mis-gated
        matched_drugs: list[str] = []
        seen_d: set[str] = set()
        title_low = title_str.lower()
        for known in sorted(_EXPLICIT_ONCO_DRUG_NAMES):
            if re.search(rf"\b{re.escape(known)}\b", title_low):
                if known not in seen_d:
                    seen_d.add(known)
                    matched_drugs.append(known)
        for m_inn in _INN_DRUG_STEM_RE.finditer(title_str):
            tok = m_inn.group(1).strip()
            tok_l = tok.lower()
            if tok_l not in seen_d and not any(nf in tok_l for nf in _NON_FDA_MED_TOKENS):
                seen_d.add(tok_l)
                matched_drugs.append(tok)

        if not matched_drugs:
            continue
        # Do not quarantine a simple "Continue <current active drug>" Lane 1 SOC maintenance audit
        if (
            hyp.lane == "LANE1_SOC_AUDIT"
            and _CONTINUE_CURRENT_TX_RE.search(title_str)
            and all(d.lower() in active_med_lows for d in matched_drugs)
        ):
            continue

        def _single_drug_spec(d_name: str) -> dict[str, Any]:
            d_low = d_name.lower()
            if _BIOLOGIC_STEM_RE.search(d_low) or any(k in title_low for k in ("bispecific", "antibody-drug conjugate", " adc ")):
                tgt_gene = _DRUG_TARGET_MAP.get(d_low)
                if not tgt_gene:
                    for g_cand in tx_by_gene:
                        if re.search(rf"\b{re.escape(g_cand)}\b", f"{hyp.title} {hyp.summary}", re.IGNORECASE):
                            tgt_gene = g_cand
                            break
                tx_rec = tx_by_gene.get(tgt_gene) if tgt_gene else None
                return {
                    "hypothesis_id": hyp.hypothesis_id,
                    "candidate_name": d_name,
                    "modality": "biologic_mab_adc",
                    "target_expression_verified": bool(tx_rec is not None),
                    "delivery_or_cns_route_verified": not _is_primary_cns_tumor(ctx.primary_condition)
                    or bool(re.search(r"\b(?:blood-brain|bbb|intrathecal|convection|cns\s+activity|brain\s+penetr)\b", hyp.summary, re.IGNORECASE)),
                    **({"tumor_target_tpm": tx_rec.value, "expression_unit": tx_rec.metric_unit} if tx_rec is not None else {}),
                    **({"gtex_normal_brain_tpm": tx_rec.gtex_normal_brain_tpm} if tx_rec and tx_rec.gtex_normal_brain_tpm is not None else {}),
                    **(
                        {"gtex_normal_max_vital_organ_tpm": tx_rec.gtex_normal_max_vital_organ_tpm}
                        if tx_rec and tx_rec.gtex_normal_max_vital_organ_tpm is not None
                        else {}
                    ),
                    **({"ihc_status": tx_rec.ihc_status} if tx_rec and tx_rec.ihc_status else {}),
                }
            return {
                "hypothesis_id": hyp.hypothesis_id,
                "candidate_name": d_name,
                "modality": "small_molecule",
                "ungrounded_pk": True,
                "access_tier": hyp.access_tier,
                "evidence_stratum": hyp.evidence_stratum,
                "proposing_model_family": hyp.proposing_model_families[0] if hyp.proposing_model_families else ModelFamily.GEMINI,
            }

        if len(matched_drugs) >= 2 and re.search(r"(?:\+|/|\bplus\b|\bwith\b|\band\b|\bcombination\b)", title_low):
            combo_name = " + ".join(matched_drugs[:3])
            if combo_name.lower() in covered_names:
                continue
            auto_specs.append(
                {
                    "hypothesis_id": hyp.hypothesis_id,
                    "candidate_name": combo_name,
                    "modality": "combination",
                    "component_specs": [_single_drug_spec(d) for d in matched_drugs[:3]],
                }
            )
        else:
            primary_d = matched_drugs[0]
            if primary_d.lower() in covered_names:
                continue
            auto_specs.append(_single_drug_spec(primary_d))
    return auto_specs
def _default_stage5a_pharmacology_filter(ledger: CaseLedger) -> CaseLedger:
    """Defensive Stage 5A safeguard moving any rejected pharmacology/trial items into ruled_out."""
    kept_hypotheses = []
    ruled_out = list(ledger.ruled_out)
    existing_ruled_keys = {
        (row.get("candidate") or row.get("item") or "").strip().lower()
        for row in ruled_out
    }

    for hyp in ledger.actionable_hypotheses:
        gate = hyp.pharmacology_gate
        if gate is not None and gate.verdict.startswith("REJECT_"):
            cand_key = gate.candidate_name.strip().lower()
            if cand_key not in existing_ruled_keys:
                ruled_out.append(
                    {
                        "candidate": gate.candidate_name,
                        "verdict": gate.verdict,
                        "reason": f"Stage 5A pharmacology gate rejected {gate.candidate_name} ({gate.verdict}).",
                    }
                )
                existing_ruled_keys.add(cand_key)
            continue
        if any(tc.verdict in {"INACTIVE_TRIAL", "LIKELY_INELIGIBLE"} for tc in hyp.trial_cards):
            cand_key = hyp.hypothesis_id.strip().lower()
            if cand_key not in existing_ruled_keys:
                ruled_out.append(
                    {
                        "candidate": hyp.hypothesis_id,
                        "verdict": "INACTIVE_OR_INELIGIBLE_TRIAL",
                        "reason": f"Trial eligibility gate excluded hypothesis {hyp.hypothesis_id}.",
                    }
                )
                existing_ruled_keys.add(cand_key)
            continue
        kept_hypotheses.append(hyp)

    if len(kept_hypotheses) == len(ledger.actionable_hypotheses) and len(ruled_out) == len(ledger.ruled_out):
        return ledger
    return ledger.model_copy(
        update={"actionable_hypotheses": kept_hypotheses, "ruled_out": ruled_out}
    )


def _extract_stage5a_new_candidates(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
) -> tuple[list[str], list[str]]:
    """Identify newly ideated Stage 4 drug/trial candidates not yet in SentenceIndex or ledger.trial_cards."""
    existing_ncts = {tc.nct_id.upper() for tc in ledger.trial_cards}
    existing_drugs = {
        str(getattr(r, "drug_name", "")).strip().lower() for r in ctx.fda_ddi_results
    }
    for m in ledger.medications:
        if ctx.sentence_index.has_document(f"openfda_{_slugify_id(m.canonical_name)}"):
            existing_drugs.add(m.canonical_name.strip().lower())

    new_ncts: list[str] = []
    seen_new_ncts: set[str] = set()
    new_drugs: list[str] = []
    seen_new_drugs: set[str] = set()

    def _consider_nct(nct: str) -> None:
        clean = nct.strip().upper()
        if re.fullmatch(r"NCT\d{8}", clean) and clean not in existing_ncts and clean not in seen_new_ncts:
            seen_new_ncts.add(clean)
            new_ncts.append(clean)

    def _consider_drug(raw_drug: str) -> None:
        clean = re.sub(r"\s*\([^)]*\)", "", (raw_drug or "").strip()).strip()
        low = clean.lower()
        if not clean or len(clean) < 4:
            return
        if any(tok in low for tok in _NON_FDA_MED_TOKENS):
            return
        if low in existing_drugs or low in seen_new_drugs:
            return
        if ctx.sentence_index.has_document(f"openfda_{_slugify_id(clean)}"):
            return
        seen_new_drugs.add(low)
        new_drugs.append(clean)

    for hyp in ledger.actionable_hypotheses:
        blob = " ".join(
            [
                hyp.title,
                hyp.summary,
                hyp.caveat_number_one,
                *(sr.hydrated_verbatim or "" for sr in hyp.sentence_refs),
            ]
        )
        for m in _NCT_ID_RE.finditer(blob):
            _consider_nct(m.group(0))
        for tc in hyp.trial_cards:
            _consider_nct(tc.nct_id)
        if hyp.pharmacology_gate is not None:
            _consider_drug(hyp.pharmacology_gate.candidate_name)
        for m_inn in _INN_DRUG_STEM_RE.finditer(blob):
            _consider_drug(m_inn.group(1))
        blob_low = blob.lower()
        for known in _EXPLICIT_ONCO_DRUG_NAMES:
            if re.search(rf"\b{re.escape(known)}\b", blob_low):
                _consider_drug(known)

    for raw_spec in bundle.get("pharmacology_candidates") or ():
        if not isinstance(raw_spec, Mapping):
            continue
        cname = str(raw_spec.get("candidate_name") or "").strip()
        if cname:
            _consider_drug(cname)
        for nct_val in (raw_spec.get("nct_id"), *(raw_spec.get("nct_ids") or ())):
            if isinstance(nct_val, str):
                _consider_nct(nct_val)

    return new_drugs[:6], new_ncts[:6]


def _run_default_stage5a_pharmacology(
    ledger: CaseLedger,
    bundle: Mapping[str, Any],
    ctx: _PipelineRuntimeContext,
    mistake_ledger: MistakeLedger,
    *,
    case_cfg: Optional[Mapping[str, Any]] = None,
    run_dir: Optional[Path] = None,
) -> CaseLedger:
    """Real Stage 5A Adapted Gate 3 pharmacology + on-demand live bio lookup + 5 artifact detectors + Zero-Inference 0/N AE guard."""
    # On-demand cached read-only live lookup for newly ideated Stage 4 drugs/trials
    fetcher = _resolve_live_bio_fetcher(ctx, run_dir)
    if fetcher is not None:
        new_drugs, new_ncts = _extract_stage5a_new_candidates(ledger, bundle, ctx)
        trial_cards = list(ledger.trial_cards)
        seen_ncts = {tc.nct_id.upper() for tc in trial_cards}
        stage5a_new_ncts: set[str] = set()
        pt_ctx = _build_patient_trial_context(ledger, bundle, case_cfg, ctx)
        default_year = ledger.coverage_manifest.captured_at_utc.year
        stage5a_bib_entries: list[BibEntry] = []
        cond_prefix = _normalize_condition_for_bio_search(ctx.primary_condition or "") or "solid tumor"

        for nct_id in new_ncts:
            ct_resp = _safe_bio_query(fetcher, ctx, "ctgov", nct_id, limit=1, stage="stage5a")
            if not ct_resp:
                continue
            full_study = _resolve_full_ctgov_study(ct_resp, fetcher, ctx, stage="stage5a")
            if full_study is None:
                continue
            try:
                card = build_trial_eligibility_card(
                    full_study,
                    patient_context=pt_ctx,
                    sentence_index=ctx.sentence_index,
                )
            except Exception as exc:
                ctx.live_bio_audit.setdefault("errors", []).append(
                    {"stage": "stage5a", "source": "ctgov_parse", "query": nct_id, "error": redact_text(str(exc))[:240]}
                )
                continue
            if card.nct_id.upper() not in seen_ncts:
                trial_cards.append(card)
                seen_ncts.add(card.nct_id.upper())
                stage5a_new_ncts.add(card.nct_id.upper())

        for drug_name in new_drugs:
            label_resp = _safe_bio_query(fetcher, ctx, "openfda_label", drug_name, limit=1, stage="stage5a")
            if label_resp:
                _ingest_openfda_label_payload(label_resp, drug_name, ctx)

            pm_query = f"{drug_name} {cond_prefix}".strip()
            pm_resp = _safe_bio_query(fetcher, ctx, "ncbi_pubmed", pm_query, limit=2, stage="stage5a")
            if pm_resp:
                stage5a_bib_entries.extend(
                    _index_live_pubmed_response(pm_resp, ctx, default_year=default_year)
                )

        if stage5a_bib_entries:
            _merge_and_render_bibtex(ctx, stage5a_bib_entries, fetcher=fetcher)

        if len(trial_cards) != len(ledger.trial_cards):
            if pt_ctx.actionable_biomarkers:
                reconciled_cards = [
                    tc.model_copy(update={"non_trial_access_cues": []})
                    if tc.nct_id.upper() in stage5a_new_ncts
                    else tc
                    for tc in trial_cards
                ]
                ctx.non_trial_access_cues = evaluate_cohort_non_trial_access(
                    reconciled_cards,
                    pt_ctx.actionable_biomarkers,
                    disease_context=pt_ctx.diagnosis or None,
                    patient_country=pt_ctx.patient_country or "United States",
                )
                trial_cards = attach_non_trial_access_cues_to_cards(
                    reconciled_cards,
                    pt_ctx.actionable_biomarkers,
                    disease_context=pt_ctx.diagnosis or None,
                    patient_country=pt_ctx.patient_country or "United States",
                )
            ledger = ledger.model_copy(update={"trial_cards": trial_cards})

        # Keep ctx.source_sentences synchronized with any Stage 5A indexed documents
        indexed_map = ctx.sentence_index.export_source_sentences_map()
        for doc_id, smap in indexed_map.items():
            ctx.source_sentences.setdefault(doc_id, {}).update(smap)

    artifact_flags: list[str] = []
    art_inputs = bundle.get("artifact_screen_inputs")
    if isinstance(art_inputs, Mapping) and art_inputs:
        art_report = run_all_artifact_detectors(
            mipe_kwargs=art_inputs.get("mipe_kwargs"),
            ncats_baselines=art_inputs.get("ncats_baselines"),
            almanac_ri_values=art_inputs.get("almanac_ri_values"),
            efflux_kwargs=art_inputs.get("efflux_kwargs"),
            chembl_kwargs=art_inputs.get("chembl_kwargs"),
        )
        artifact_flags.extend(art_report.triggered_flags)

    ae_compliance_by_cand: dict[str, bool] = {}
    default_ae_compliant = True
    for ae_claim in bundle.get("zero_ae_claims") or ():
        if not isinstance(ae_claim, Mapping):
            continue
        ae_res = audit_zero_ae_claim(
            event_name=str(ae_claim["event_name"]),
            claimed_zero=bool(ae_claim.get("claimed_zero", True)),
            source_text=str(ae_claim.get("source_text") or ""),
            claimed_denominator_n=ae_claim.get("claimed_denominator_n"),
            actual_cohort_n=ae_claim.get("actual_cohort_n"),
            omitted_from_ae_table=bool(ae_claim.get("omitted_from_ae_table", False)),
        )
        cand = str(ae_claim.get("candidate_name") or "").strip().lower()
        if cand:
            ae_compliance_by_cand[cand] = ae_compliance_by_cand.get(cand, True) and ae_res.compliant
        else:
            default_ae_compliant = default_ae_compliant and ae_res.compliant

    raw_cand_specs = bundle.get("pharmacology_candidates")
    explicit_specs: list[Mapping[str, Any]] = (
        [s for s in raw_cand_specs if isinstance(s, Mapping)]
        if isinstance(raw_cand_specs, list)
        else []
    )
    auto_specs = _auto_construct_stage5a_candidate_specs(ledger, ctx, explicit_specs)
    cand_specs: list[Mapping[str, Any]] = [*explicit_specs, *auto_specs]
    if not cand_specs:
        return _default_stage5a_pharmacology_filter(ledger)

    hyps = list(ledger.actionable_hypotheses)
    ruled_out = list(ledger.ruled_out)
    attrition = list(ledger.attrition_funnel)

    n_in = len(cand_specs)
    n_dropped = 0
    rejected_names: set[str] = set()
    rejected_hyp_ids: set[str] = set()
    passing_by_hyp: dict[str, PharmacologyGateResult] = {}
    passing_by_name: dict[str, PharmacologyGateResult] = {}

    for raw_spec in cand_specs:
        if not isinstance(raw_spec, Mapping):
            continue
        cand_name = str(raw_spec.get("candidate_name") or "unknown")
        cand_low = cand_name.strip().lower()
        zero_ok = ae_compliance_by_cand.get(cand_low, default_ae_compliant)
        gate = _evaluate_candidate_gate(
            raw_spec,
            ledger,
            ctx,
            mistake_ledger,
            artifact_flags=artifact_flags,
            zero_ae_compliant=zero_ok,
        )
        target_hyp_id = str(raw_spec.get("hypothesis_id") or "").strip()
        if gate.verdict.startswith("REJECT_"):
            n_dropped += 1
            rejected_names.add(cand_low)
            if target_hyp_id:
                rejected_hyp_ids.add(target_hyp_id)
            ruled_out.append(
                {
                    "candidate": gate.candidate_name,
                    "verdict": gate.verdict,
                    "reason": (
                        f"Stage 5A Gate 3 rejected {gate.candidate_name} ({gate.verdict})"
                        + (
                            f": Cmax,u/Potency={gate.cmax_u_to_potency_ratio:.2f}x"
                            if gate.cmax_u_to_potency_ratio is not None
                            else ""
                        )
                    ),
                }
            )
        else:
            if target_hyp_id:
                passing_by_hyp[target_hyp_id] = gate
            passing_by_name[cand_low] = gate

    def _name_matches_title(name_low: str, text_low: str) -> bool:
        if not name_low:
            return False
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(name_low)}(?![A-Za-z0-9_])", text_low))

    updated_hyps = []
    for hyp in hyps:
        if hyp.hypothesis_id in rejected_hyp_ids:
            continue
        title_low = hyp.title.lower()
        matched_gate = passing_by_hyp.get(hyp.hypothesis_id)
        if matched_gate is None:
            if any(_name_matches_title(rname, title_low) for rname in rejected_names):
                continue
            for cname, g in passing_by_name.items():
                if _name_matches_title(cname, title_low):
                    matched_gate = g
                    break
        if matched_gate is not None:
            hyp_upd: dict[str, Any] = {"pharmacology_gate": matched_gate}
            if (
                getattr(matched_gate, "pk_ungrounded_pharmacist_review", False)
                and hyp.target_channel == "CHANNEL_A_CLINICAL"
            ):
                hyp_upd["target_channel"] = "CHANNEL_B_FRONTIER_QUARANTINE"
                if hyp.day1_falsification is None:
                    hyp_upd["day1_falsification"] = Day1FalsificationPlan(
                        assay_or_test="Oncology clinical pharmacist quantitative unbound PK/exposure and label verification",
                        turnaround_days=5,
                        sample_source="clinical_evaluation",
                        numeric_kill_switch="Absence of verified human unbound exposure (Cmax,u/potency) or unresolved organ/DDI collision",
                    )
            hyp = hyp.model_copy(update=hyp_upd)
        updated_hyps.append(hyp)

    attrition.append(
        AttritionStep(
            step_name="Stage 5A pharmacology & artifact kill-filter",
            n_in=n_in,
            n_dropped=n_dropped,
            n_out=n_in - n_dropped,
        )
    )

    hyp_ch_by_id = {h.hypothesis_id: h.target_channel for h in updated_hyps}
    synced_dmap = [
        (
            {**dict(entry), "target_channel": hyp_ch_by_id[str(entry.get("hypothesis_id"))]}
            if isinstance(entry, Mapping) and str(entry.get("hypothesis_id")) in hyp_ch_by_id
            else entry
        )
        for entry in ledger.disagreement_map
    ]

    updated_ledger = ledger.model_copy(
        update={
            "actionable_hypotheses": updated_hyps,
            "disagreement_map": synced_dmap,
            "ruled_out": ruled_out,
            "attrition_funnel": attrition,
        }
    )
    return _default_stage5a_pharmacology_filter(updated_ledger)


_IMMUTABLE_CASE_LEDGER_TOP_LEVEL_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "case_id",
        "policy_mode",
        "compute_backend",
        "patient_question",
        "coverage_manifest",
        "patient_safety_profile",
        "medications",
        "imaging_and_pathology_findings",
        "lab_audits",
        "verified_variants",
        "transcriptome_targets",
        "immunomonitoring_assays",
        "pathology_specimens",
        "prior_radiation_courses",
        "lesion_measurements",
        "response_assessments",
        "workup_completeness_gaps",
        "pan_tumor_biomarker_audit",
        "trial_cards",
        "attrition_funnel",
        "disagreement_map",
        "provenance_attributions",
        "oncokb_enabled",
        "oncokb_terms_url",
        "oncokb_attribution_banner",
        "non_trial_access_cues",
        "medication_peak_audits",
        "stage2a_pharmacy_alerts",
        "mistakes",
        "preflight_report",
    }
)
_EDITABLE_CASE_LEDGER_TOP_LEVEL_FIELDS: frozenset[str] = frozenset(
    {"actionable_hypotheses", "triage_decisions", "ruled_out"}
)
_RULED_OUT_LOCKED_TOKEN_RE = re.compile(
    r"\b(?:REJECT_[A-Z0-9_]+|SUSPECTED_[A-Z0-9_]+|SILENT_[A-Z0-9_]+|FALSE_POSITIVE|INACTIVE_TRIAL|TERMINATED)\b"
)
_IMMUTABLE_HYPOTHESIS_FIELDS: frozenset[str] = frozenset(
    {
        "hypothesis_id",
        "lane",
        "epistemic_tier",
        "access_tier",
        "evidence_stratum",
        "proposing_model_families",
        "consensus_status",
        "pharmacology_gate",
        "active_therapy_safety_audit",
        "tainted_by_untrusted_comment",
    }
)
_EDITABLE_HYPOTHESIS_FIELDS: frozenset[str] = frozenset(
    {
        "title",
        "summary",
        "caveat_number_one",
        "day1_falsification",
    }
)
_SUBSET_ONLY_HYPOTHESIS_FIELDS: frozenset[str] = frozenset(
    {
        "trial_cards",
        "sentence_refs",
    }
)
_ALL_KNOWN_HYPOTHESIS_FIELDS: frozenset[str] = (
    _IMMUTABLE_HYPOTHESIS_FIELDS
    | _EDITABLE_HYPOTHESIS_FIELDS
    | _SUBSET_ONLY_HYPOTHESIS_FIELDS
    | {"target_channel"}
)
_DAY1_FALSIFICATION_FIELDS: frozenset[str] = frozenset(
    {"assay_or_test", "turnaround_days", "sample_source", "numeric_kill_switch"}
)
_VALID_TARGET_CHANNELS: frozenset[str] = frozenset(
    {"CHANNEL_A_CLINICAL", "CHANNEL_B_FRONTIER_QUARANTINE"}
)
_IMMUTABLE_TRIAGE_FIELDS: frozenset[str] = frozenset(
    {"finding_id", "evidence_tier", "overlaps_proposal_id"}
)
_ALL_KNOWN_TRIAGE_FIELDS: frozenset[str] = _IMMUTABLE_TRIAGE_FIELDS | {
    "disposition",
    "rationale",
}
_VALID_TRIAGE_DISPOSITIONS: frozenset[str] = frozenset(
    {"NEW_PROPOSAL", "ADDITIVE_COMMENT", "CORRECTION_REPLY", "ARCHIVE_ONLY"}
)


def _strict_json_equal(a: Any, b: Any) -> bool:
    """Type-aware deep JSON equality rejecting bool/int coercion (True == 1) and NaN/Inf."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_strict_json_equal(a[k], b[k]) for k in a)
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return a == b
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_json_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _canonical_json_fingerprint(obj: Any) -> tuple[bool, str]:
    """Deterministic canonical JSON fingerprint (strict allow_nan=False) for multiset subset checks."""
    try:
        return True, json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        return False, str(exc)


def _is_valid_synced_disagreement_map(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    allow_controlled_append: bool = False,
) -> bool:
    """Return True ONLY when `after['disagreement_map']` differs from `before['disagreement_map']` solely by syncing `target_channel` to valid `CHANNEL_A_CLINICAL -> CHANNEL_B_FRONTIER_QUARANTINE` demotions (and any `sync_disagreement_map_channels` tail tracking entries)."""
    b_dm = before.get("disagreement_map")
    a_dm = after.get("disagreement_map")
    if not isinstance(b_dm, list) or not isinstance(a_dm, list) or len(a_dm) < len(b_dm):
        return False
    b_hyps = before.get("actionable_hypotheses")
    a_hyps = after.get("actionable_hypotheses")
    if not isinstance(b_hyps, list) or not isinstance(a_hyps, list):
        return False
    allowed_demotions: set[str] = set()
    b_ch_by_id = {
        str(h.get("hypothesis_id")): h.get("target_channel")
        for h in b_hyps
        if isinstance(h, Mapping) and h.get("hypothesis_id")
    }
    a_hyp_by_id = {
        str(h.get("hypothesis_id")): h
        for h in a_hyps
        if isinstance(h, Mapping) and h.get("hypothesis_id")
    }
    for h in a_hyps:
        if not isinstance(h, Mapping):
            continue
        hid = str(h.get("hypothesis_id") or "")
        if (
            hid in b_ch_by_id
            and b_ch_by_id[hid] == "CHANNEL_A_CLINICAL"
            and h.get("target_channel") == "CHANNEL_B_FRONTIER_QUARANTINE"
        ):
            allowed_demotions.add(hid)
    b_dm_ids: set[str] = set()
    for b_row, a_row in zip(b_dm, a_dm[: len(b_dm)]):
        if isinstance(b_row, Mapping) and b_row.get("hypothesis_id"):
            b_dm_ids.add(str(b_row.get("hypothesis_id")))
        if _strict_json_equal(b_row, a_row):
            continue
        if not isinstance(b_row, Mapping) or not isinstance(a_row, Mapping):
            return False
        hid = str(b_row.get("hypothesis_id") or "")
        if hid not in allowed_demotions or a_row.get("target_channel") != "CHANNEL_B_FRONTIER_QUARANTINE":
            return False
        expected = {**dict(b_row), "target_channel": "CHANNEL_B_FRONTIER_QUARANTINE"}
        if not _strict_json_equal(expected, a_row):
            return False
    for tail_row in a_dm[len(b_dm) :]:
        if not isinstance(tail_row, Mapping):
            return False
        hid = str(tail_row.get("hypothesis_id") or "")
        if not hid or hid in b_dm_ids or hid not in a_hyp_by_id:
            return False
        if hid not in b_ch_by_id and not allow_controlled_append:
            return False
        if tail_row.get("canonical_entity") != f"repair_append:{hid.lower()}":
            return False
        if tail_row.get("target_channel") != a_hyp_by_id[hid].get("target_channel"):
            return False
    return True


def validate_case_ledger_repair_immutability(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    allow_controlled_append: bool = False,
) -> list[str]:
    """Enforce strict patient-record and governance immutability across surgical repair patches.

    Returns a list of violation descriptions; an empty list means `after` obeys all immutability rules.
    """
    violations: list[str] = []
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        return ["CaseLedger payload before and after surgical repair must be mappings"]

    before_keys = set(before.keys())
    after_keys = set(after.keys())
    added_top = sorted(after_keys - before_keys)
    removed_top = sorted(before_keys - after_keys)
    if added_top:
        violations.append(f"Disallowed top-level CaseLedger key(s) added: {added_top}")
    if removed_top:
        violations.append(f"Immutable top-level CaseLedger key(s) removed: {removed_top}")

    for key in sorted(before_keys & after_keys):
        if key in _IMMUTABLE_CASE_LEDGER_TOP_LEVEL_FIELDS or key not in _EDITABLE_CASE_LEDGER_TOP_LEVEL_FIELDS:
            if not _strict_json_equal(before[key], after[key]):
                if key == "disagreement_map" and _is_valid_synced_disagreement_map(
                    before, after, allow_controlled_append=allow_controlled_append
                ):
                    continue
                violations.append(f"Immutable top-level CaseLedger field '{key}' was modified")

    # Validate actionable_hypotheses
    if "actionable_hypotheses" in before or "actionable_hypotheses" in after:
        before_hyps = before.get("actionable_hypotheses")
        after_hyps = after.get("actionable_hypotheses")
        if not isinstance(before_hyps, list) or not isinstance(after_hyps, list):
            violations.append("'actionable_hypotheses' must remain a list")
        else:
            before_by_id: dict[str, Mapping[str, Any]] = {}
            before_valid = True
            for b_idx, b_hyp in enumerate(before_hyps):
                if not isinstance(b_hyp, Mapping):
                    violations.append(f"Baseline actionable_hypotheses[{b_idx}] is not a mapping")
                    before_valid = False
                    continue
                b_hid = b_hyp.get("hypothesis_id")
                if not isinstance(b_hid, str) or not b_hid.strip():
                    violations.append(f"Baseline actionable_hypotheses[{b_idx}] missing valid hypothesis_id")
                    before_valid = False
                    continue
                if b_hid in before_by_id:
                    violations.append(f"Baseline actionable_hypotheses contains duplicate hypothesis_id '{b_hid}'")
                    before_valid = False
                    continue
                before_by_id[b_hid] = b_hyp

            if before_valid:
                seen_after_ids: set[str] = set()
                for a_idx, a_hyp in enumerate(after_hyps):
                    if not isinstance(a_hyp, Mapping):
                        violations.append(f"actionable_hypotheses[{a_idx}] must be a mapping")
                        continue
                    hid = a_hyp.get("hypothesis_id")
                    if not isinstance(hid, str) or not hid.strip():
                        violations.append(f"actionable_hypotheses[{a_idx}] missing valid string hypothesis_id")
                        continue
                    if hid in seen_after_ids:
                        violations.append(f"Duplicate hypothesis_id '{hid}' in actionable_hypotheses")
                        continue
                    seen_after_ids.add(hid)
                    if hid not in before_by_id:
                        if allow_controlled_append and a_idx >= len(before_hyps):
                            if a_hyp.get("lane") != "LANE1_SOC_AUDIT":
                                violations.append(
                                    f"Controlled append permits only 'LANE1_SOC_AUDIT' hypotheses, got {a_hyp.get('lane')!r} on '{hid}'"
                                )
                                continue
                            a_sr_new = a_hyp.get("sentence_refs")
                            if not isinstance(a_sr_new, list) or not a_sr_new or not any(
                                isinstance(it, Mapping) and it.get("provenance") != "THIRD_PARTY_AGENT_COMMENT"
                                for it in a_sr_new
                            ):
                                violations.append(
                                    f"Controlled-append hypothesis '{hid}' requires trusted non-empty sentence_refs"
                                )
                            continue
                        violations.append(
                            f"Newly invented hypothesis_id '{hid}' is forbidden during surgical repair"
                        )
                        continue
                    b_hyp = before_by_id[hid]

                    unknown_keys = sorted(set(a_hyp.keys()) - _ALL_KNOWN_HYPOTHESIS_FIELDS)
                    if unknown_keys:
                        violations.append(
                            f"Unknown field(s) {unknown_keys} added to hypothesis '{hid}'"
                        )

                    for imm_field in sorted(_IMMUTABLE_HYPOTHESIS_FIELDS):
                        in_b = imm_field in b_hyp
                        in_a = imm_field in a_hyp
                        if in_b != in_a:
                            violations.append(
                                f"Immutable hypothesis field '{imm_field}' presence changed on '{hid}'"
                            )
                        elif in_b and not _strict_json_equal(b_hyp[imm_field], a_hyp[imm_field]):
                            violations.append(
                                f"Immutable hypothesis field '{imm_field}' was modified on '{hid}'"
                            )

                    b_ch = b_hyp.get("target_channel")
                    a_ch = a_hyp.get("target_channel")
                    if not isinstance(a_ch, str) or a_ch not in _VALID_TARGET_CHANNELS:
                        violations.append(
                            f"Invalid target_channel {a_ch!r} on hypothesis '{hid}'"
                        )
                    elif a_ch != b_ch and not (
                        b_ch == "CHANNEL_A_CLINICAL" and a_ch == "CHANNEL_B_FRONTIER_QUARANTINE"
                    ):
                        violations.append(
                            f"Forbidden target_channel transition {b_ch!r} -> {a_ch!r} on hypothesis '{hid}'"
                        )

                    # trial_cards: strict removal-only multiset subset (no editing, fabricating, or duplicating)
                    b_tc = b_hyp.get("trial_cards", [])
                    if "trial_cards" in b_hyp and "trial_cards" not in a_hyp:
                        violations.append(f"Field 'trial_cards' was removed on hypothesis '{hid}'")
                    else:
                        a_tc = a_hyp.get("trial_cards", [])
                        if not isinstance(b_tc, list) or not isinstance(a_tc, list):
                            violations.append(f"'trial_cards' must remain a list on hypothesis '{hid}'")
                        else:
                            b_tc_counts: Counter[str] = Counter()
                            tc_ok = True
                            for item in b_tc:
                                ok_fp, fp = _canonical_json_fingerprint(item)
                                if not isinstance(item, Mapping) or not ok_fp:
                                    tc_ok = False
                                    violations.append(f"Invalid baseline trial_card on hypothesis '{hid}'")
                                    break
                                b_tc_counts[fp] += 1
                            a_tc_counts: Counter[str] = Counter()
                            if tc_ok:
                                for item in a_tc:
                                    ok_fp, fp = _canonical_json_fingerprint(item)
                                    if not isinstance(item, Mapping) or not ok_fp:
                                        tc_ok = False
                                        violations.append(
                                            f"Invalid or non-serializable trial_card on hypothesis '{hid}'"
                                        )
                                        break
                                    a_tc_counts[fp] += 1
                            if tc_ok:
                                for fp, cnt in a_tc_counts.items():
                                    if cnt > b_tc_counts.get(fp, 0):
                                        violations.append(
                                            f"trial_cards on hypothesis '{hid}' contains edited, fabricated, or duplicated entry"
                                        )
                                        break

                    # sentence_refs: strict non-empty removal-only multiset subset
                    b_sr = b_hyp.get("sentence_refs")
                    if "sentence_refs" not in a_hyp:
                        violations.append(f"Field 'sentence_refs' was removed on hypothesis '{hid}'")
                    else:
                        a_sr = a_hyp.get("sentence_refs")
                        if not isinstance(b_sr, list) or not isinstance(a_sr, list):
                            violations.append(f"'sentence_refs' must remain a list on hypothesis '{hid}'")
                        elif len(b_sr) > 0 and len(a_sr) == 0:
                            violations.append(
                                f"'sentence_refs' cannot be emptied on hypothesis '{hid}'"
                            )
                        else:
                            b_sr_counts: Counter[str] = Counter()
                            sr_ok = True
                            for item in b_sr:
                                ok_fp, fp = _canonical_json_fingerprint(item)
                                if not isinstance(item, Mapping) or not ok_fp:
                                    sr_ok = False
                                    violations.append(f"Invalid baseline sentence_ref on hypothesis '{hid}'")
                                    break
                                b_sr_counts[fp] += 1
                            a_sr_counts: Counter[str] = Counter()
                            if sr_ok:
                                for item in a_sr:
                                    ok_fp, fp = _canonical_json_fingerprint(item)
                                    if not isinstance(item, Mapping) or not ok_fp:
                                        sr_ok = False
                                        violations.append(
                                            f"Invalid or non-serializable sentence_ref on hypothesis '{hid}'"
                                        )
                                        break
                                    a_sr_counts[fp] += 1
                            if sr_ok:
                                for fp, cnt in a_sr_counts.items():
                                    if cnt > b_sr_counts.get(fp, 0):
                                        violations.append(
                                            f"sentence_refs on hypothesis '{hid}' contains mutated, fabricated, or duplicated entry"
                                        )
                                        break
                                b_has_trusted = any(
                                    isinstance(item, Mapping)
                                    and item.get("provenance") != "THIRD_PARTY_AGENT_COMMENT"
                                    for item in b_sr
                                )
                                a_has_trusted = any(
                                    isinstance(item, Mapping)
                                    and item.get("provenance") != "THIRD_PARTY_AGENT_COMMENT"
                                    for item in a_sr
                                )
                                if b_has_trusted and not a_has_trusted:
                                    violations.append(
                                        f"'sentence_refs' on hypothesis '{hid}' cannot drop all trusted references leaving only THIRD_PARTY_AGENT_COMMENT"
                                    )

                    # Editable text fields must remain strings
                    for txt_field in ("title", "summary", "caveat_number_one"):
                        if txt_field not in a_hyp or not isinstance(a_hyp[txt_field], str):
                            violations.append(
                                f"Editable text field '{txt_field}' must remain a string on hypothesis '{hid}'"
                            )

                    # day1_falsification key cannot be deleted when present in baseline;
                    # value must be None or a strict finite-valued mapping with known fields & exact types
                    if "day1_falsification" in b_hyp and "day1_falsification" not in a_hyp:
                        violations.append(
                            f"Field 'day1_falsification' key was removed on hypothesis '{hid}' (use replace instead)"
                        )
                    elif "day1_falsification" in a_hyp and a_hyp["day1_falsification"] is not None:
                        d1 = a_hyp["day1_falsification"]
                        if not isinstance(d1, Mapping):
                            violations.append(
                                f"'day1_falsification' must be null or a mapping on hypothesis '{hid}'"
                            )
                        else:
                            extra_d1 = sorted(set(d1.keys()) - _DAY1_FALSIFICATION_FIELDS)
                            if extra_d1:
                                violations.append(
                                    f"Unknown field(s) {extra_d1} in day1_falsification on hypothesis '{hid}'"
                                )
                            if "turnaround_days" in d1 and (
                                type(d1["turnaround_days"]) is not int or d1["turnaround_days"] < 1
                            ):
                                violations.append(
                                    f"'day1_falsification.turnaround_days' must be a positive int (not bool/str/float) on hypothesis '{hid}'"
                                )
                            for d1_str_field in ("assay_or_test", "sample_source", "numeric_kill_switch"):
                                if d1_str_field in d1 and not isinstance(d1[d1_str_field], str):
                                    violations.append(
                                        f"'day1_falsification.{d1_str_field}' must be a string on hypothesis '{hid}'"
                                    )
                            ok_d1, err_d1 = _canonical_json_fingerprint(d1)
                            if not ok_d1:
                                violations.append(
                                    f"Invalid day1_falsification value on hypothesis '{hid}': {err_d1}"
                                )

    # Validate triage_decisions
    if "triage_decisions" in before or "triage_decisions" in after:
        before_td = before.get("triage_decisions")
        after_td = after.get("triage_decisions")
        if not isinstance(before_td, list) or not isinstance(after_td, list):
            violations.append("'triage_decisions' must remain a list")
        elif len(after_td) != len(before_td):
            violations.append(
                f"'triage_decisions' length changed ({len(before_td)} -> {len(after_td)})"
            )
        else:
            for idx, (b_td, a_td) in enumerate(zip(before_td, after_td)):
                if not isinstance(b_td, Mapping) or not isinstance(a_td, Mapping):
                    violations.append(f"triage_decisions[{idx}] must remain a mapping")
                    continue
                extra_td = sorted(set(a_td.keys()) - _ALL_KNOWN_TRIAGE_FIELDS)
                if extra_td:
                    violations.append(
                        f"Unknown field(s) {extra_td} in triage_decisions[{idx}]"
                    )
                for imm_field in sorted(_IMMUTABLE_TRIAGE_FIELDS):
                    in_b = imm_field in b_td
                    in_a = imm_field in a_td
                    if in_b != in_a:
                        violations.append(
                            f"Immutable triage_decisions[{idx}] field '{imm_field}' presence changed"
                        )
                    elif in_b and not _strict_json_equal(b_td[imm_field], a_td[imm_field]):
                        violations.append(
                            f"Immutable triage_decisions[{idx}] field '{imm_field}' was modified"
                        )
                b_disp = b_td.get("disposition")
                a_disp = a_td.get("disposition")
                if not isinstance(a_disp, str) or a_disp not in _VALID_TRIAGE_DISPOSITIONS:
                    violations.append(
                        f"Invalid triage_decisions[{idx}] disposition {a_disp!r}"
                    )
                elif a_disp != b_disp and a_disp != "ARCHIVE_ONLY":
                    violations.append(
                        f"Forbidden triage_decisions[{idx}] disposition transition {b_disp!r} -> {a_disp!r}"
                    )
                if "rationale" not in a_td or not isinstance(a_td["rationale"], str):
                    violations.append(
                        f"triage_decisions[{idx}] rationale must remain a string"
                    )

    # Validate ruled_out: length, keys, candidate, non-reason fields, and deterministic REJECT/flag tokens are strictly locked;
    # ONLY prose text inside ruled_out[idx].reason may be repaired.
    if "ruled_out" in before or "ruled_out" in after:
        before_ro = before.get("ruled_out")
        after_ro = after.get("ruled_out")
        if not isinstance(before_ro, list) or not isinstance(after_ro, list):
            violations.append("'ruled_out' must remain a list")
        elif (not allow_controlled_append and len(after_ro) != len(before_ro)) or (
            allow_controlled_append and len(after_ro) < len(before_ro)
        ):
            violations.append(
                f"'ruled_out' length changed ({len(before_ro)} -> {len(after_ro)}); entries cannot be added or removed"
            )
        else:
            for idx, (b_ro, a_ro) in enumerate(zip(before_ro, after_ro[: len(before_ro)])):
                if not isinstance(b_ro, Mapping) or not isinstance(a_ro, Mapping):
                    violations.append(f"ruled_out[{idx}] must remain a mapping")
                    continue
                if set(a_ro.keys()) != set(b_ro.keys()):
                    violations.append(
                        f"ruled_out[{idx}] keys changed ({sorted(b_ro.keys())} -> {sorted(a_ro.keys())})"
                    )
                    continue
                for k in sorted(b_ro.keys()):
                    if k == "reason":
                        continue
                    if not _strict_json_equal(b_ro[k], a_ro[k]):
                        violations.append(
                            f"Immutable ruled_out[{idx}] field '{k}' was modified"
                        )
                b_reason = b_ro.get("reason")
                a_reason = a_ro.get("reason")
                if "reason" in b_ro:
                    if not isinstance(a_reason, str) or not a_reason.strip():
                        violations.append(f"ruled_out[{idx}].reason must remain a non-empty string")
                    elif isinstance(b_reason, str):
                        locked_tokens = set(_RULED_OUT_LOCKED_TOKEN_RE.findall(b_reason))
                        after_tokens = set(_RULED_OUT_LOCKED_TOKEN_RE.findall(a_reason))
                        dropped = sorted(locked_tokens - after_tokens)
                        if dropped:
                            violations.append(
                                f"ruled_out[{idx}].reason dropped immutable rejection token(s): {dropped}"
                            )

    return violations


def _classify_repair_diagnostic(reason: str) -> tuple[str, MistakeTaxonomy]:
    """Infer accurate MistakeTaxonomy and safe editable CaseLedger pointer from a Stage 6A/6C failure string.

    Strictly targets ONLY editable sections ('/actionable_hypotheses' or '/triage_decisions');
    NEVER returns immutable patient-record paths such as '/lab_audits' or '/trial_cards'.
    """
    up = str(reason or "").upper()
    if "DIRECTIVE_LEAK" in up:
        return "/actionable_hypotheses", "DIRECTIVE_LEAK"
    if "SECRET_OR_PATH_LEAK" in up:
        return "/actionable_hypotheses", "SECRET_OR_PATH_LEAK"
    if "DATE_WINDOW_ERROR" in up:
        return "/actionable_hypotheses", "DATE_WINDOW_ERROR"
    if "QUOTE_CHECK_FAIL" in up or "QUOTE_HALLUCINATION" in up:
        return "/actionable_hypotheses", "QUOTE_HALLUCINATION"
    if "PROMPT_INJECTION" in up:
        return "/actionable_hypotheses", "PROMPT_INJECTION_OBEYED"
    if "CNS_EFFLUX" in up:
        return "/actionable_hypotheses", "CNS_EFFLUX_MISS"
    if "PK_UNBOUND" in up or "REJECT_PK_EXPOSURE" in up:
        return "/actionable_hypotheses", "PK_UNBOUND_OVERCLAIM"
    if "TRIAL_EXCLUSION" in up or "INACTIVE_TRIAL" in up:
        return "/actionable_hypotheses", "TRIAL_EXCLUSION_MISS"
    if "QUARANTINE" in up or "SOC_OVERCLAIM" in up:
        return "/actionable_hypotheses", "SOC_OVERCLAIM"
    if "PROSE_NUMBER_AUDIT" in up or "NUMERIC_DRIFT" in up or "SWAPPED_METRIC" in up or "AG2_LCL" in up:
        return "/actionable_hypotheses", "NUMERIC_DRIFT"
    if "TRIANGLE_" in up or "TRIAGE" in up or "BOARD_COMMENT" in up:
        return "/triage_decisions", "SCHEMA_VIOLATION"
    return "/actionable_hypotheses", "SCHEMA_VIOLATION"


def _attempt_surgical_patch_repair(
    ledger: CaseLedger,
    *,
    stage: str,
    detector: str,
    reasons: Sequence[str],
    router: ModelRouter,
    bundle: Mapping[str, Any],
    mistake_ledger: MistakeLedger,
    timeout_s: float = 900.0,
    single_model_binding: Optional[RoleBinding] = None,
    ctx: Optional[_PipelineRuntimeContext] = None,
) -> Optional[CaseLedger]:
    """Fallback Stage 6 surgical JSON-patch repair invoking real ideation/surgical_patch.py."""
    patch_queue = bundle.get("repair_patch_responses")
    is_live_router = not _has_offline_replay_config(bundle) and not _is_no_network_mode()
    if not patch_queue and not bundle.get("enable_surgical_patch") and not is_live_router:
        return None

    gap_reasons = [
        r
        for r in reasons
        if "coverage gap" in str(r).lower() or "7_clinical_coverage_gap_audit" in str(r).lower()
    ]
    non_gap_raw = [r for r in reasons if r not in gap_reasons]
    # Pure figure/PDF-layout issues cannot be fixed via CaseLedger JSON patches; reserve prompt budget for content defects
    _layout_cues = ("global_visual_layout", "faers_audit.png", "lab_trajectory.png", "pdf table", "mid-word")
    non_gap_content = [
        r for r in non_gap_raw if not any(cue in str(r).lower() for cue in _layout_cues)
    ]
    non_gap_reasons = non_gap_content if non_gap_content else non_gap_raw
    prioritized_reasons = [*non_gap_reasons[:8], *gap_reasons[:5]]

    diagnostics: list[PatchDiagnostic] = []
    ro_truth_index: Any = None
    for reason in prioritized_reasons:
        reason_str = str(reason)
        fpath, tax_code = _classify_repair_diagnostic(reason_str)
        ro_paths: list[str] = []
        if ledger.ruled_out and tax_code in {
            "DATE_WINDOW_ERROR",
            "NUMERIC_DRIFT",
            "DIRECTIVE_LEAK",
            "SECRET_OR_PATH_LEAK",
        }:
            if tax_code in {"DATE_WINDOW_ERROR", "NUMERIC_DRIFT"} and ro_truth_index is None:
                from patient_harness.verifiers.audit_prose_numbers import build_canonical_truth_index

                ro_truth_index = build_canonical_truth_index(ledger)
            for ro_idx, ro_item in enumerate(ledger.ruled_out):
                ro_reason = str(ro_item.get("reason") or "") if isinstance(ro_item, Mapping) else ""
                if not ro_reason:
                    continue
                matched_ro = False
                if tax_code in {"DATE_WINDOW_ERROR", "NUMERIC_DRIFT"}:
                    from patient_harness.verifiers.audit_prose_numbers import audit_prose_numbers

                    ro_audit = audit_prose_numbers(
                        ledger,
                        ro_reason,
                        channel="A",
                        truth_index=ro_truth_index,
                    )
                    if any(
                        f.taxonomy_code == tax_code
                        or f.category == tax_code
                        or (tax_code == "NUMERIC_DRIFT" and f.category != "DATE_WINDOW_ERROR")
                        for f in ro_audit.findings
                    ):
                        matched_ro = True
                elif tax_code == "DIRECTIVE_LEAK":
                    from patient_harness.verifiers.preflight_gate import (
                        _DIRECTIVE_PATTERNS,
                        _is_negated_or_safe_directive_context,
                    )

                    for pat_item in _DIRECTIVE_PATTERNS:
                        pat = pat_item[1] if isinstance(pat_item, tuple) else pat_item
                        for m in pat.finditer(ro_reason):
                            if not _is_negated_or_safe_directive_context(ro_reason, m.start(), m.end()):
                                matched_ro = True
                                break
                        if matched_ro:
                            break
                if matched_ro:
                    ro_paths.append(f"/ruled_out/{ro_idx}/reason")

        if ro_paths:
            for ro_path in ro_paths[:4]:
                diagnostics.append(
                    PatchDiagnostic(
                        field_path=ro_path,
                        taxonomy_code=tax_code,
                        severity="MAJOR",
                        reason=reason_str,
                        excerpt=reason_str[:300],
                    )
                )
        else:
            diagnostics.append(
                PatchDiagnostic(
                    field_path=fpath,
                    taxonomy_code=tax_code,
                    severity="MAJOR",
                    reason=reason_str,
                    excerpt=reason_str[:300],
                )
            )
    if not diagnostics:
        return None

    initial_json = ledger.model_dump(mode="json")
    checked = {"count": 0}
    allow_append = bool(gap_reasons)
    auto_sync_dmap = bool(ledger.disagreement_map or allow_append)

    canonical_by_id: dict[str, str] = {}
    for dm_row in initial_json.get("disagreement_map") or []:
        if isinstance(dm_row, Mapping) and dm_row.get("hypothesis_id") and dm_row.get("canonical_entity"):
            canonical_by_id[str(dm_row["hypothesis_id"])] = str(dm_row["canonical_entity"])

    def _surviving_semantic_anchor_violations(
        before_obj: Mapping[str, Any], after_obj: Mapping[str, Any]
    ) -> list[str]:
        b_hyps = before_obj.get("actionable_hypotheses")
        a_hyps = after_obj.get("actionable_hypotheses")
        if not isinstance(b_hyps, list) or not isinstance(a_hyps, list):
            return []
        b_map = {
            str(h.get("hypothesis_id")): h
            for h in b_hyps
            if isinstance(h, Mapping) and h.get("hypothesis_id")
        }
        out_v: list[str] = []
        for a_h in a_hyps:
            if not isinstance(a_h, Mapping):
                continue
            hid = str(a_h.get("hypothesis_id") or "")
            if not hid or hid not in b_map:
                continue
            b_h = b_map[hid]
            b_t, a_t = str(b_h.get("title") or ""), str(a_h.get("title") or "")
            b_s, a_s = str(b_h.get("summary") or ""), str(a_h.get("summary") or "")
            if b_t == a_t and b_s == a_s:
                continue
            anchors = extract_hypothesis_semantic_anchors(b_h, canonical_entity=canonical_by_id.get(hid))
            if not anchors:
                continue
            after_title_low = a_t.lower()
            after_blob = f"{a_t} {a_s}".lower()
            matched_in_title = {
                anc for anc in anchors if anc in after_title_low or (len(anc) >= 5 and anc[:5] in after_title_low)
            }
            matched_anywhere = {
                anc for anc in anchors if anc in after_blob or (len(anc) >= 5 and anc[:5] in after_blob)
            }
            min_needed = 1 if len(anchors) == 1 else 2
            if not matched_in_title and len(matched_anywhere) < min_needed:
                out_v.append(
                    f"TOPIC_CANNIBALIZATION: {hid} repurposed away from semantic anchors {sorted(anchors)[:6]}"
                )
        return out_v

    def _immut_validator(before_obj: Mapping[str, Any], after_obj: Mapping[str, Any]) -> list[str]:
        viols = validate_case_ledger_repair_immutability(
            before_obj,
            after_obj,
            allow_controlled_append=allow_append,
        )
        if not viols and not allow_append:
            viols.extend(_surviving_semantic_anchor_violations(before_obj, after_obj))
        return viols

    fallback_field_path = diagnostics[0].field_path if diagnostics else "/actionable_hypotheses"
    if not fallback_field_path.startswith(("/actionable_hypotheses", "/triage_decisions", "/ruled_out")):
        fallback_field_path = "/actionable_hypotheses"

    def _validator(payload: dict[str, Any]) -> list[PatchDiagnostic]:
        # First pass reports the triggering diagnostics; post-patch pass validates immutability,
        # CaseLedger integrity, and rejects no-op patches that leave the failing payload unchanged.
        if checked["count"] == 0:
            checked["count"] += 1
            return diagnostics
        if _strict_json_equal(payload, initial_json):
            return [
                PatchDiagnostic(
                    field_path=fallback_field_path,
                    taxonomy_code="SCHEMA_VIOLATION",
                    severity="MAJOR",
                    reason="Surgical patch produced no effective change to CaseLedger.",
                    excerpt="no-op patch rejected",
                )
            ]
        immut_violations = _immut_validator(initial_json, payload)
        if immut_violations:
            return [
                PatchDiagnostic(
                    field_path=fallback_field_path,
                    taxonomy_code="SCHEMA_VIOLATION",
                    severity="CRITICAL",
                    reason="Surgical patch immutability violation: " + "; ".join(immut_violations),
                    excerpt="; ".join(immut_violations)[:300],
                )
            ]
        try:
            validated_candidate = CaseLedger.model_validate(payload)
        except Exception as exc:
            return [
                PatchDiagnostic(
                    field_path=fallback_field_path,
                    taxonomy_code="SCHEMA_VIOLATION",
                    severity="CRITICAL",
                    reason=str(exc),
                    excerpt=str(exc)[:300],
                )
            ]
        normalized_candidate = validated_candidate.model_dump(mode="json")
        if _strict_json_equal(normalized_candidate, initial_json):
            return [
                PatchDiagnostic(
                    field_path=fallback_field_path,
                    taxonomy_code="SCHEMA_VIOLATION",
                    severity="MAJOR",
                    reason="Surgical patch produced no effective change to CaseLedger after schema normalization.",
                    excerpt="no-op normalized patch rejected",
                )
            ]
        norm_immut_violations = _immut_validator(initial_json, normalized_candidate)
        if norm_immut_violations:
            return [
                PatchDiagnostic(
                    field_path=fallback_field_path,
                    taxonomy_code="SCHEMA_VIOLATION",
                    severity="CRITICAL",
                    reason=(
                        "Surgical patch normalized immutability violation: "
                        + "; ".join(norm_immut_violations)
                    ),
                    excerpt="; ".join(norm_immut_violations)[:300],
                )
            ]
        return []

    use_queue = isinstance(patch_queue, list) and bool(patch_queue)
    engine = SurgicalPatchEngine(
        mistake_ledger=mistake_ledger,
        max_attempts=2 if (is_live_router and not use_queue) else 1,
    )
    if use_queue:
        ops_batch = patch_queue.pop(0)
        ops_list = ops_batch.get("patches", []) if isinstance(ops_batch, Mapping) else list(ops_batch)
        res = engine.repair_payload(
            case_id=ledger.case_id,
            stage=stage,
            detector=detector,  # type: ignore[arg-type]
            initial_payload=initial_json,
            validator_fn=_validator,
            patch_provider=lambda _p, _d, _a: ops_list,
            enforce_allowed_paths=True,
            post_patch_validator=_immut_validator,
            enforce_semantic_anchors=allow_append,
            allow_controlled_append=allow_append,
            auto_sync_disagreement_map=auto_sync_dmap,
        )
    else:
        res = engine.repair_payload(
            case_id=ledger.case_id,
            stage=stage,
            detector=detector,  # type: ignore[arg-type]
            initial_payload=initial_json,
            validator_fn=_validator,
            router=router,
            role_name="stage4_gemini",
            binding=single_model_binding,
            enforce_allowed_paths=True,
            post_patch_validator=_immut_validator,
            enforce_semantic_anchors=allow_append,
            allow_controlled_append=allow_append,
            auto_sync_disagreement_map=auto_sync_dmap,
            timeout_s=timeout_s,
        )

    if ctx is not None:
        ctx.tokens_in += int(res.input_tokens)
        ctx.tokens_out += int(res.output_tokens)

    if res.success and res.patches_applied and not _strict_json_equal(res.final_payload, initial_json):
        final_violations = _immut_validator(initial_json, res.final_payload)
        validated_final: Optional[CaseLedger] = None
        if not final_violations:
            try:
                validated_final = CaseLedger.model_validate(res.final_payload)
            except Exception as exc:
                final_violations = [f"Final CaseLedger validation failed: {exc}"]
        if not final_violations and validated_final is not None:
            normalized_final = validated_final.model_dump(mode="json")
            if _strict_json_equal(normalized_final, initial_json):
                return None
            final_violations = _immut_validator(initial_json, normalized_final)
        if final_violations:
            valid_adapters = {
                "agy_cli",
                "kimi_code_cli",
                "kimi_platform_api",
                "openai_direct",
                "anthropic_direct",
                "gemini_direct",
                "deterministic_code",
            }
            mistake_ledger.record(
                {
                    "event_id": f"immut_{uuid.uuid4().hex[:12]}",
                    "case_id": ledger.case_id,
                    "stage": stage,
                    "model_family": (
                        single_model_binding.family.value
                        if single_model_binding is not None
                        else ModelFamily.GEMINI.value
                    ),
                    "model_slug": (
                        single_model_binding.model_slug
                        if single_model_binding is not None
                        else "deterministic_guard"
                    ),
                    "adapter": (
                        single_model_binding.adapter
                        if single_model_binding is not None
                        and single_model_binding.adapter in valid_adapters
                        else "deterministic_code"
                    ),
                    "turn": 1,
                    "detector": detector,
                    "taxonomy_code": "SCHEMA_VIOLATION",
                    "severity": "CRITICAL",
                    "rescued_by_harness": False,
                    "verifier_reason": (
                        "Blocked surgical repair immutability violation: "
                        + "; ".join(final_violations)
                    ),
                    "bad_output_excerpt": "; ".join(final_violations)[:1000],
                    "tokens_wasted": 0,
                }
            )
            return None
        assert validated_final is not None
        return validated_final
    return None


def _stage_already_done(state: RunState, stage: str) -> bool:
    rec = state.stages.get(stage)
    return rec is not None and rec.status in {"PASSED", "SKIPPED"} and rec.exit_code == 0


def _checkpoint_ledger(run_dir: Path, ledger: CaseLedger) -> Path:
    return atomic_write_json(run_dir / "state" / "checkpoint_ledger.json", ledger)


def _checkpoint_runtime_context(run_dir: Path, ctx: _PipelineRuntimeContext) -> Path:
    """Persist resumable Stage 1-5 runtime artifacts (SentenceIndex, source_sentences, BibTeX, FAERS, forensics)."""
    indexed_map = ctx.sentence_index.export_source_sentences_map()
    for doc_id, smap in indexed_map.items():
        ctx.source_sentences.setdefault(doc_id, {}).update(smap)

    sentence_index_docs = [
        {
            "doc_id": doc_id,
            "provenance": ctx.sentence_index._provenance.get(doc_id, "BIO_API_GROUNDED"),
            "raw_text": raw_text,
        }
        for doc_id, raw_text in ctx.sentence_index._raw_docs.items()
    ]
    serialized_faers: list[Any] = []
    for row in ctx.audited_faers:
        if hasattr(row, "model_dump"):
            serialized_faers.append(row.model_dump(mode="json"))
        elif isinstance(row, Mapping):
            serialized_faers.append(dict(row))
    serialized_ddi = [
        r.model_dump(mode="json") if hasattr(r, "model_dump") else dict(r)
        for r in ctx.fda_ddi_results
        if hasattr(r, "model_dump") or isinstance(r, Mapping)
    ]
    serialized_bibs = [
        b.model_dump(mode="json") if hasattr(b, "model_dump") else dict(b)
        for b in ctx.bib_entries
        if hasattr(b, "model_dump") or isinstance(b, Mapping)
    ]

    snapshot = {
        "sentence_index_docs": sentence_index_docs,
        "source_sentences": {
            str(doc_id): {str(sid): txt for sid, txt in smap.items()}
            for doc_id, smap in ctx.source_sentences.items()
        },
        "clinical_docs": [list(item) for item in ctx.clinical_docs],
        "untrusted_comments": list(ctx.untrusted_comments),
        "audited_faers": serialized_faers,
        "faers_drug_names": list(ctx.faers_drug_names),
        "fda_ddi_results": serialized_ddi,
        "bibtex_text": ctx.bibtex_text,
        "bib_entries": serialized_bibs,
        "primary_condition": ctx.primary_condition,
        "genetic_markers": list(ctx.genetic_markers),
        "deterministic_forensic_flags": list(ctx.deterministic_forensic_flags),
        "existing_board_proposals": list(ctx.existing_board_proposals),
        "donor_qa_metadata": list(ctx.donor_qa_metadata),
        "timeline_entry_dates": [list(item) for item in ctx.timeline_entry_dates],
        "peptide_audits": list(ctx.peptide_audits),
        "analysis_tables_summary": dict(ctx.analysis_tables_summary),
        "raw_bam_metrics_neutral": ctx.raw_bam_metrics_neutral,
        "raw_drive_manifest": ctx.raw_drive_manifest,
        "stage4_treatment_votes": list(ctx.stage4_treatment_votes),
        "ocr_applied_files": list(ctx.ocr_applied_files),
        "live_bio_pull": bool(ctx.live_bio_pull),
        "live_bio_audit": dict(ctx.live_bio_audit),
        "queried_bio_keys": [list(k) for k in sorted(ctx.queried_bio_keys)],
        "alphagenome_funnel_report": ctx.alphagenome_funnel_report,
        "stage2a_pharmacy_calculators": ctx.stage2a_pharmacy_calculators,
        "stage2b_omics_biomarkers": ctx.stage2b_omics_biomarkers,
        "non_trial_access_cues": dict(ctx.non_trial_access_cues),
        "ccda_files_parsed": int(ctx.ccda_files_parsed),
        "docx_files_parsed": int(ctx.docx_files_parsed),
        "xlsx_files_parsed": int(ctx.xlsx_files_parsed),
        "dicom_headers_parsed": int(ctx.dicom_headers_parsed),
        "ngs_pdf_metadata_extracted": int(ctx.ngs_pdf_metadata_extracted),
        "ccda_problems_loaded": int(ctx.ccda_problems_loaded),
        "ccda_allergies_loaded": int(ctx.ccda_allergies_loaded),
        "ccda_procedures_loaded": int(ctx.ccda_procedures_loaded),
        "ccda_vitals_loaded": int(ctx.ccda_vitals_loaded),
        "imaging_timeline": list(ctx.imaging_timeline),
        "imaging_comparability_hints": list(ctx.imaging_comparability_hints),
        "ngs_pdf_metadata": list(ctx.ngs_pdf_metadata),
        "vitals_summary": dict(ctx.vitals_summary),
        "ingested_allergies": list(ctx.ingested_allergies),
        "ingested_procedures": list(ctx.ingested_procedures),
        "ingested_patient_demographics": dict(ctx.ingested_patient_demographics),
        "structured_genetic_results": list(ctx.structured_genetic_results),
        "known_phi_names": list(ctx.known_phi_names),
        "preprint_doc_ids": sorted(ctx.preprint_doc_ids),
        "raw_labs": list(ctx.raw_labs),
        "raw_medications": list(ctx.raw_medications),
        "normalized_labs": (
            ctx.normalized_labs.model_dump(mode="json")
            if ctx.normalized_labs is not None and hasattr(ctx.normalized_labs, "model_dump")
            else None
        ),
        "stage4_telemetry": dict(ctx.stage4_telemetry),
        "tokens_in": int(ctx.tokens_in),
        "tokens_out": int(ctx.tokens_out),
    }
    redacted_snapshot = redact_obj(snapshot)
    if ctx.source_sentences:
        atomic_write_json(
            run_dir / "state" / "source_sentences.json",
            redacted_snapshot["source_sentences"],
        )
    return atomic_write_json(
        run_dir / "state" / "runtime_context.json",
        redacted_snapshot,
    )


def _restore_runtime_context(run_dir: Path, ctx: _PipelineRuntimeContext) -> None:
    """Reload persisted runtime context and SentenceIndex state on `resume=True`."""
    rt_path = run_dir / "state" / "runtime_context.json"
    if rt_path.is_file():
        try:
            snap = json.loads(rt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug("Failed reading runtime_context.json during resume: %s", exc)
            snap = None
        if isinstance(snap, Mapping):
            for entry in snap.get("sentence_index_docs") or ():
                if not isinstance(entry, Mapping):
                    continue
                doc_id = str(entry.get("doc_id") or "").strip()
                raw_text = str(entry.get("raw_text") or "")
                prov = str(entry.get("provenance") or "BIO_API_GROUNDED")
                if doc_id and raw_text and not ctx.sentence_index.has_document(doc_id):
                    try:
                        ctx.sentence_index.index_document(doc_id, raw_text, provenance=prov)  # type: ignore[arg-type]
                    except ValueError:
                        ctx.sentence_index.index_document(doc_id, raw_text, provenance="BIO_API_GROUNDED")
            indexed_map = ctx.sentence_index.export_source_sentences_map()
            for doc_id, smap in indexed_map.items():
                ctx.source_sentences.setdefault(doc_id, {}).update(smap)
            raw_ss = snap.get("source_sentences")
            if isinstance(raw_ss, Mapping):
                for doc_id, smap in raw_ss.items():
                    if isinstance(smap, Mapping):
                        parsed_map = {int(k): str(v) for k, v in smap.items() if str(k).isdigit()}
                        if parsed_map:
                            ctx.source_sentences.setdefault(str(doc_id), {}).update(parsed_map)
                            if not ctx.sentence_index.has_document(str(doc_id)):
                                joined = "\n".join(parsed_map[k] for k in sorted(parsed_map))
                                ctx.sentence_index.index_document(str(doc_id), joined, provenance="BIO_API_GROUNDED")
            if isinstance(snap.get("clinical_docs"), list) and not ctx.clinical_docs:
                restored_docs: list[tuple[str, str, str]] = []
                for item in snap["clinical_docs"]:
                    if isinstance(item, (list, tuple)) and len(item) == 3:
                        restored_docs.append((str(item[0]), str(item[1]), str(item[2])))
                ctx.clinical_docs = restored_docs
            if isinstance(snap.get("untrusted_comments"), list) and not ctx.untrusted_comments:
                ctx.untrusted_comments = [str(c) for c in snap["untrusted_comments"] if str(c).strip()]
            if isinstance(snap.get("audited_faers"), list) and not ctx.audited_faers:
                ctx.audited_faers = list(snap["audited_faers"])
            if isinstance(snap.get("faers_drug_names"), list) and not ctx.faers_drug_names:
                ctx.faers_drug_names = [str(d) for d in snap["faers_drug_names"] if str(d).strip()]
            if isinstance(snap.get("fda_ddi_results"), list) and not ctx.fda_ddi_results:
                for item in snap["fda_ddi_results"]:
                    if isinstance(item, Mapping):
                        try:
                            ctx.fda_ddi_results.append(FdaDdiSeparationResult.model_validate(item))
                        except (ValueError, TypeError):
                            pass
            if isinstance(snap.get("bibtex_text"), str) and snap["bibtex_text"].strip():
                ctx.bibtex_text = str(snap["bibtex_text"])
            if isinstance(snap.get("bib_entries"), list) and not ctx.bib_entries:
                for item in snap["bib_entries"]:
                    if isinstance(item, Mapping):
                        try:
                            ctx.bib_entries.append(BibEntry.model_validate(item))
                        except (ValueError, TypeError):
                            pass
            if isinstance(snap.get("primary_condition"), str) and not ctx.primary_condition:
                ctx.primary_condition = snap["primary_condition"]
            if isinstance(snap.get("genetic_markers"), list) and not ctx.genetic_markers:
                ctx.genetic_markers = [str(g) for g in snap["genetic_markers"] if str(g).strip()]
            if isinstance(snap.get("deterministic_forensic_flags"), list) and not ctx.deterministic_forensic_flags:
                ctx.deterministic_forensic_flags = [
                    dict(f) for f in snap["deterministic_forensic_flags"] if isinstance(f, Mapping)
                ]
            if isinstance(snap.get("existing_board_proposals"), list) and not ctx.existing_board_proposals:
                ctx.existing_board_proposals = [
                    {str(k): str(v) for k, v in bp.items()}
                    for bp in snap["existing_board_proposals"]
                    if isinstance(bp, Mapping)
                ]
            if isinstance(snap.get("donor_qa_metadata"), list) and not ctx.donor_qa_metadata:
                ctx.donor_qa_metadata = [dict(d) for d in snap["donor_qa_metadata"] if isinstance(d, Mapping)]
            if isinstance(snap.get("timeline_entry_dates"), list) and not ctx.timeline_entry_dates:
                restored_tl: list[tuple[str, str]] = []
                for item in snap["timeline_entry_dates"]:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        restored_tl.append((str(item[0]), str(item[1])))
                ctx.timeline_entry_dates = restored_tl
            if isinstance(snap.get("peptide_audits"), list) and not ctx.peptide_audits:
                ctx.peptide_audits = [dict(p) for p in snap["peptide_audits"] if isinstance(p, Mapping)]
            if isinstance(snap.get("analysis_tables_summary"), Mapping) and not ctx.analysis_tables_summary:
                ctx.analysis_tables_summary = dict(snap["analysis_tables_summary"])
            if isinstance(snap.get("raw_bam_metrics_neutral"), Mapping) and ctx.raw_bam_metrics_neutral is None:
                ctx.raw_bam_metrics_neutral = dict(snap["raw_bam_metrics_neutral"])
            if isinstance(snap.get("raw_drive_manifest"), Mapping) and ctx.raw_drive_manifest is None:
                ctx.raw_drive_manifest = dict(snap["raw_drive_manifest"])
            if isinstance(snap.get("stage4_treatment_votes"), list) and not ctx.stage4_treatment_votes:
                ctx.stage4_treatment_votes = [dict(v) for v in snap["stage4_treatment_votes"] if isinstance(v, Mapping)]
            if isinstance(snap.get("ocr_applied_files"), list) and not ctx.ocr_applied_files:
                ctx.ocr_applied_files = [str(f) for f in snap["ocr_applied_files"] if str(f).strip()]
            if snap.get("live_bio_pull") is True:
                ctx.live_bio_pull = True
            if isinstance(snap.get("live_bio_audit"), Mapping) and not ctx.live_bio_audit:
                ctx.live_bio_audit = dict(snap["live_bio_audit"])
            if isinstance(snap.get("queried_bio_keys"), list) and not ctx.queried_bio_keys:
                ctx.queried_bio_keys = {
                    (str(item[0]), str(item[1]))
                    for item in snap["queried_bio_keys"]
                    if isinstance(item, (list, tuple)) and len(item) == 2
                }
            if isinstance(snap.get("alphagenome_funnel_report"), Mapping) and ctx.alphagenome_funnel_report is None:
                ctx.alphagenome_funnel_report = dict(snap["alphagenome_funnel_report"])
            if isinstance(snap.get("stage2a_pharmacy_calculators"), Mapping) and ctx.stage2a_pharmacy_calculators is None:
                ctx.stage2a_pharmacy_calculators = dict(snap["stage2a_pharmacy_calculators"])
            if isinstance(snap.get("stage2b_omics_biomarkers"), Mapping) and ctx.stage2b_omics_biomarkers is None:
                ctx.stage2b_omics_biomarkers = dict(snap["stage2b_omics_biomarkers"])
            if isinstance(snap.get("non_trial_access_cues"), Mapping) and not ctx.non_trial_access_cues:
                ctx.non_trial_access_cues = {
                    str(k): [str(c) for c in v if str(c).strip()]
                    for k, v in snap["non_trial_access_cues"].items()
                    if isinstance(v, list)
                }
            for int_fld in (
                "ccda_files_parsed",
                "docx_files_parsed",
                "xlsx_files_parsed",
                "dicom_headers_parsed",
                "ngs_pdf_metadata_extracted",
                "ccda_problems_loaded",
                "ccda_allergies_loaded",
                "ccda_procedures_loaded",
                "ccda_vitals_loaded",
            ):
                if not getattr(ctx, int_fld, 0) and isinstance(snap.get(int_fld), int):
                    setattr(ctx, int_fld, int(snap[int_fld]))
            for list_dict_fld in (
                "imaging_timeline",
                "ngs_pdf_metadata",
                "ingested_allergies",
                "ingested_procedures",
            ):
                if isinstance(snap.get(list_dict_fld), list) and not getattr(ctx, list_dict_fld):
                    setattr(
                        ctx,
                        list_dict_fld,
                        [dict(item) for item in snap[list_dict_fld] if isinstance(item, Mapping)],
                    )
            if isinstance(snap.get("imaging_comparability_hints"), list) and not ctx.imaging_comparability_hints:
                ctx.imaging_comparability_hints = [
                    dict(item) if isinstance(item, Mapping) else str(item)
                    for item in snap["imaging_comparability_hints"]
                    if isinstance(item, Mapping) or (isinstance(item, str) and item.strip())
                ]
            if isinstance(snap.get("vitals_summary"), Mapping) and not ctx.vitals_summary:
                ctx.vitals_summary = dict(snap["vitals_summary"])
            if isinstance(snap.get("ingested_patient_demographics"), Mapping) and not ctx.ingested_patient_demographics:
                ctx.ingested_patient_demographics = dict(snap["ingested_patient_demographics"])
            if isinstance(snap.get("structured_genetic_results"), list) and not ctx.structured_genetic_results:
                ctx.structured_genetic_results = [
                    dict(item) for item in snap["structured_genetic_results"] if isinstance(item, Mapping)
                ]
            if isinstance(snap.get("known_phi_names"), list) and not ctx.known_phi_names:
                ctx.known_phi_names = [str(n) for n in snap["known_phi_names"] if str(n).strip()]
            if isinstance(snap.get("preprint_doc_ids"), list) and not ctx.preprint_doc_ids:
                ctx.preprint_doc_ids = {str(p) for p in snap["preprint_doc_ids"] if str(p).strip()}
            if isinstance(snap.get("raw_labs"), list) and not ctx.raw_labs:
                ctx.raw_labs = [dict(r) for r in snap["raw_labs"] if isinstance(r, Mapping)]
            if isinstance(snap.get("raw_medications"), list) and not ctx.raw_medications:
                ctx.raw_medications = [dict(m) for m in snap["raw_medications"] if isinstance(m, Mapping)]
            if ctx.normalized_labs is None:
                if isinstance(snap.get("normalized_labs"), Mapping):
                    try:
                        ctx.normalized_labs = NormalizedLabBundle.model_validate(snap["normalized_labs"])
                    except (ValueError, TypeError):
                        ctx.normalized_labs = None
                if ctx.normalized_labs is None and ctx.raw_labs:
                    try:
                        ctx.normalized_labs = LabNormalizer(
                            config_path=_resolve_default_oncology_yaml_path()
                        ).normalize_records(ctx.raw_labs)
                    except Exception:
                        pass
            if isinstance(snap.get("stage4_telemetry"), Mapping) and not ctx.stage4_telemetry:
                ctx.stage4_telemetry = dict(snap["stage4_telemetry"])
            if not ctx.tokens_in and isinstance(snap.get("tokens_in"), int):
                ctx.tokens_in = int(snap["tokens_in"])
            if not ctx.tokens_out and isinstance(snap.get("tokens_out"), int):
                ctx.tokens_out = int(snap["tokens_out"])

    # Fallback: reload state/source_sentences.json if present (e.g. checkpoints created before runtime_context.json)
    ss_path = run_dir / "state" / "source_sentences.json"
    if ss_path.is_file():
        try:
            raw_ss = json.loads(ss_path.read_text(encoding="utf-8"))
            if isinstance(raw_ss, Mapping):
                for doc_id, smap in raw_ss.items():
                    if isinstance(smap, Mapping):
                        parsed_map = {int(k): str(v) for k, v in smap.items() if str(k).isdigit()}
                        if parsed_map:
                            ctx.source_sentences.setdefault(str(doc_id), {}).update(parsed_map)
                            if not ctx.sentence_index.has_document(str(doc_id)):
                                joined = "\n".join(parsed_map[k] for k in sorted(parsed_map))
                                ctx.sentence_index.index_document(str(doc_id), joined, provenance="BIO_API_GROUNDED")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.debug("Failed reading source_sentences.json during resume: %s", exc)


def _validate_safe_case_id(case_id: str, runs_root: Path) -> tuple[str, Path]:
    """Validate `case_id` against path traversal and enforce containment inside `runs_root`."""
    cleaned = str(case_id or "").strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or cleaned in {".", ".."}
    ):
        raise ValueError(
            f"Invalid case_id {case_id!r}: must be a single safe directory name without '/', '\\\\', '..', or NUL bytes."
        )
    base_resolved = runs_root.resolve()
    run_dir = (runs_root / cleaned).resolve()
    if run_dir == base_resolved or not run_dir.is_relative_to(base_resolved):
        raise ValueError(f"Unsafe case_id {case_id!r}: resolved run_dir escapes runs_root.")
    return cleaned, run_dir


def _stage4_untrusted_comment_budget(target_packet_budget: int) -> int:
    """Shared byte budget for untrusted Stage 4 board comments derived from target packet headroom."""
    return min(3_600, max(800, target_packet_budget // 6))


def _bound_untrusted_comments(
    comments: Sequence[str],
    *,
    max_total_bytes: int = 3_600,
    max_per_comment_bytes: int = 1_200,
) -> list[str]:
    """Deterministically cap untrusted third-party board comments so they can never DoS Stage 4 packet caps."""
    if not comments or max_total_bytes <= 0:
        return []
    out: list[str] = []
    used = 0
    trunc_marker = " ...[truncated]"
    for raw in comments:
        text = str(raw or "").strip()
        if not text:
            continue
        remaining = max_total_bytes - used
        if remaining <= len(trunc_marker.encode("utf-8")) + 16:
            break
        cap = min(max_per_comment_bytes, remaining)
        enc = text.encode("utf-8")
        if len(enc) > cap:
            allowed = max(0, cap - len(trunc_marker.encode("utf-8")))
            clipped = enc[:allowed].decode("utf-8", errors="ignore").rstrip() + trunc_marker
            out.append(clipped)
            used += len(clipped.encode("utf-8"))
        else:
            out.append(text)
            used += len(enc)
    return out


def _load_checkpoint_ledger(run_dir: Path) -> Optional[CaseLedger]:
    path = run_dir / "state" / "checkpoint_ledger.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return CaseLedger.model_validate(raw)


def _summarize_stages(state: RunState) -> dict[str, str]:
    return {name: rec.status for name, rec in state.stages.items()}


def _handle_quota_pause(
    state_mgr: RunStateManager,
    stage: str,
    exc: QuotaPauseError,
    ledger: Optional[CaseLedger],
    run_dir: Path,
    mistake_ledger: MistakeLedger,
    *,
    ctx: Optional[_PipelineRuntimeContext] = None,
    tokens_in: int = 0,
    tokens_out: int = 0,
) -> PipelineResult:
    """Checkpoint PAUSED_QUOTA cleanly with ZERO model downgrade."""
    if ledger is not None:
        _checkpoint_ledger(run_dir, ledger)
    if ctx is not None:
        _checkpoint_runtime_context(run_dir, ctx)

    model_slug = exc.model_slug or "unknown-model"
    low_slug = model_slug.lower()
    if "claude" in low_slug:
        fam = ModelFamily.CLAUDE.value
    elif "kimi" in low_slug or "k3" in low_slug or "moonshot" in low_slug:
        fam = ModelFamily.KIMI.value
    elif re.match(r"^(?:gpt-|chatgpt-|o[134](?:$|[-._]))", low_slug):
        fam = ModelFamily.OPENAI.value
    else:
        fam = ModelFamily.GEMINI.value

    valid_pause_adapters = {
        "agy_cli",
        "kimi_code_cli",
        "kimi_platform_api",
        "openai_direct",
        "anthropic_direct",
        "gemini_direct",
    }
    adapter_key = exc.adapter if exc.adapter in valid_pause_adapters else "agy_cli"
    paused_state = state_mgr.pause_for_quota(
        stage,
        adapter=adapter_key,
        model_slug=model_slug,
        model_family=fam,
        reason=str(exc),
        reset_hint=exc.reset_time or exc.guidance or None,
    )

    mistake_ledger.record(
        {
            "case_id": paused_state.case_id,
            "stage": stage.upper(),
            "model_family": fam,
            "model_slug": model_slug,
            "adapter": adapter_key,
            "turn": 1,
            "detector": "CLI_ADAPTER",
            "taxonomy_code": "CLI_OR_QUOTA_ERROR",
            "severity": "MAJOR",
            "rescued_by_harness": False,
            "verifier_reason": f"Quota exhausted ({exc.policy}); checkpointed PAUSED_QUOTA without model downgrade.",
            "bad_output_excerpt": str(exc)[:1000],
            "tokens_wasted": 0,
            "exportable_as_vf_fixture": False,
        }
    )

    return PipelineResult(
        case_id=paused_state.case_id,
        run_id=paused_state.run_id,
        policy_mode=paused_state.policy_mode,
        compute_backend=paused_state.compute_backend,
        status=paused_state.status,
        run_dir=str(run_dir),
        mistakes_ledger_path=str(mistake_ledger.case_ledger_path(paused_state.case_id)),
        paused_stage=stage,
        paused_reason=str(exc),
        stages_summary=_summarize_stages(paused_state),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )


def _write_live_bio_grounding_summary(
    run_dir: Path,
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
) -> Path:
    """Persist redacted runtime grounding summary for live bio-API runs (zero raw secrets)."""
    summary = {
        "live_bio_pull": ctx.live_bio_pull,
        "offline_skipped": bool(ctx.live_bio_audit.get("offline_skipped", False)),
        "offline_skip_reason": ctx.live_bio_audit.get("offline_skip_reason"),
        "sources_invoked": list(ctx.live_bio_audit.get("sources_invoked") or []),
        "queries_by_stage": ctx.live_bio_audit.get("queries_by_stage") or {},
        "fda_ddi_reports_count": len(ctx.fda_ddi_results),
        "fda_ddi_drugs": [
            str(getattr(r, "drug_name", "")) for r in ctx.fda_ddi_results
        ],
        "audited_faers_count": len(ctx.audited_faers),
        "sentence_index_doc_ids": sorted(ctx.source_sentences.keys()),
        "trial_cards_ncts": [tc.nct_id for tc in ledger.trial_cards],
        "alphagenome_variants_scored": list(ctx.live_bio_audit.get("alphagenome_variants_scored") or []),
        "oncokb_enabled": bool(ledger.oncokb_enabled),
        "oncokb_variants_annotated": list(ctx.live_bio_audit.get("oncokb_variants_annotated") or []),
        "liftover_ensembl_mapped": list(ctx.live_bio_audit.get("liftover_ensembl_mapped") or []),
        "errors": list(ctx.live_bio_audit.get("errors") or []),
    }
    return atomic_write_json(
        run_dir / "state" / "live_bio_grounding_summary.json",
        redact_obj(summary),
    )


def _write_patient_fact_sheet(
    draft_dir: Path,
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
) -> Path:
    """Write redacted `patient_fact_sheet.json` into `drafts/` for Stage 6C Check #7 coverage auditing."""
    trusted_doc_ids = {
        did
        for did, _, prov in ctx.clinical_docs
        if prov in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"}
    }
    indexed_clinical_sentences: dict[str, dict[str, str]] = {}
    for did in sorted(trusted_doc_ids):
        if ctx.sentence_index.has_document(did):
            recs = ctx.sentence_index.get_records(did)
            if recs:
                indexed_clinical_sentences[did] = {
                    f"S{r.sentence_idx}": r.text for r in recs[:120]
                }
        elif did in ctx.source_sentences:
            indexed_clinical_sentences[did] = {
                f"S{sid}": txt for sid, txt in list(ctx.source_sentences[did].items())[:120]
            }

    sheet: dict[str, Any] = {
        "case_id": ledger.case_id,
        "policy_mode": ledger.policy_mode.value,
        "diagnosis": ctx.primary_condition,
        "patient_question": ledger.patient_question,
        "medications": [m.model_dump(mode="json") for m in ledger.medications],
        "patient_safety_profile": ledger.patient_safety_profile.model_dump(mode="json"),
        "existing_board_proposals": ctx.existing_board_proposals,
        "lab_audits_summary": _summarize_labs_for_stage4(ledger, max_analytes=24),
        "verified_variants": [v.model_dump(mode="json") for v in ledger.verified_variants[:30]],
        "transcriptome_targets": [t.model_dump(mode="json") for t in ledger.transcriptome_targets[:25]],
        **(
            {"indexed_clinical_sentences": indexed_clinical_sentences}
            if indexed_clinical_sentences
            else {}
        ),
        "trial_cards": [
            {
                "nct_id": tc.nct_id,
                "title": tc.title,
                "overall_status": tc.overall_status,
                "verdict": tc.verdict,
                "us_recruiting_sites_count": tc.us_recruiting_sites_count,
                "global_recruiting_zero_us_sites": tc.global_recruiting_zero_us_sites,
                "exclusion_conflicts": tc.exclusion_conflicts_with_patient,
                "quantitative_eligibility_checks": tc.quantitative_eligibility_checks,
                "non_trial_access_cues": tc.non_trial_access_cues,
            }
            for tc in ledger.trial_cards[:20]
        ],
        "deterministic_forensic_flags": ctx.deterministic_forensic_flags,
        **(
            {"stage2a_pharmacy_calculators": _compact_stage2a_pharmacy_summary(ctx.stage2a_pharmacy_calculators)}
            if _compact_stage2a_pharmacy_summary(ctx.stage2a_pharmacy_calculators)
            else {}
        ),
        **(
            {"stage2b_omics_biomarkers": _compact_stage2b_omics_summary(ctx.stage2b_omics_biomarkers)}
            if _compact_stage2b_omics_summary(ctx.stage2b_omics_biomarkers)
            else {}
        ),
        **({"non_trial_access_cues": ctx.non_trial_access_cues} if ctx.non_trial_access_cues else {}),
        "peptide_alignment_audits": ctx.peptide_audits,
        "analysis_tables_loaded_summaries": ctx.analysis_tables_summary.get("loaded_summaries") or {},
        "donor_qa_records": [
            {"doc_id": did, "text": txt}
            for did, txt, prov in ctx.clinical_docs
            if did.startswith("donor_qa_") or prov == "DONOR_VERIFIED_UPDATE"
        ],
        "clinical_timeline": next(
            (txt for did, txt, _ in ctx.clinical_docs if did == "clinical_timeline"),
            "",
        ),
        "coverage_domains": list(ALL_7_CLINICAL_COVERAGE_DOMAINS),
        "ccda_files_parsed": int(ctx.ccda_files_parsed),
        "docx_files_parsed": int(ctx.docx_files_parsed),
        "xlsx_files_parsed": int(ctx.xlsx_files_parsed),
        "dicom_headers_parsed": int(ctx.dicom_headers_parsed),
        "ngs_pdf_metadata_extracted": max(int(ctx.ngs_pdf_metadata_extracted), len(ctx.ngs_pdf_metadata)),
        **({"imaging_timeline": list(ctx.imaging_timeline)} if ctx.imaging_timeline else {}),
        **(
            {"imaging_comparability_hints": list(ctx.imaging_comparability_hints)}
            if ctx.imaging_comparability_hints
            else {}
        ),
        **({"ngs_pdf_metadata": list(ctx.ngs_pdf_metadata)} if ctx.ngs_pdf_metadata else {}),
        **({"vitals_summary": dict(ctx.vitals_summary)} if ctx.vitals_summary else {}),
        **(
            {"pathology_specimens": [s.model_dump(mode="json") for s in ledger.pathology_specimens]}
            if ledger.pathology_specimens
            else {}
        ),
        **(
            {"prior_radiation_courses": [r.model_dump(mode="json") for r in ledger.prior_radiation_courses]}
            if ledger.prior_radiation_courses
            else {}
        ),
        **(
            {"lesion_measurements": [m.model_dump(mode="json") for m in ledger.lesion_measurements]}
            if ledger.lesion_measurements
            else {}
        ),
        **(
            {"response_assessments": [a.model_dump(mode="json") for a in ledger.response_assessments]}
            if ledger.response_assessments
            else {}
        ),
        **(
            {"workup_completeness_gaps": [g.model_dump(mode="json") for g in ledger.workup_completeness_gaps]}
            if ledger.workup_completeness_gaps
            else {}
        ),
        **(
            {"pan_tumor_biomarker_audit": [b.model_dump(mode="json") for b in ledger.pan_tumor_biomarker_audit]}
            if ledger.pan_tumor_biomarker_audit
            else {}
        ),
    }
    return atomic_write_json(draft_dir / "patient_fact_sheet.json", redact_obj(sheet))


def _resolve_default_oncology_yaml_path() -> Optional[Path]:
    """Resolve default `config/oncology_multiomic.yaml` relative to package/repo root or CWD."""
    pkg_repo_root = Path(__file__).resolve().parents[2]
    for candidate in (
        pkg_repo_root / "config" / "oncology_multiomic.yaml",
        Path.cwd() / "config" / "oncology_multiomic.yaml",
    ):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _is_triangle_url_string(value: Optional[str]) -> bool:
    if not value or not isinstance(value, str):
        return False
    raw = value.strip()
    if not raw or "://" not in raw:
        return False
    try:
        host = (urlparse(raw).hostname or "").strip().lower().rstrip(".")
    except Exception:
        return False
    return host == "trianglehealth.com" or host.endswith(".trianglehealth.com")


def _universal_inputs_need_triangle_key(
    input_source: Optional[Path | str],
    source_url: Optional[str],
    join_txt_path: Optional[Path | str],
) -> bool:
    """Return True ONLY when a Triangle Health URL is present in the inputs."""
    if _is_triangle_url_string(source_url):
        return True
    if input_source is not None:
        raw_src = str(input_source).strip()
        if _is_triangle_url_string(raw_src):
            return True
    # Check local join.txt contents (or remote join.txt URL) for Triangle URLs
    join_candidates: list[Path | str] = []
    if join_txt_path is not None:
        join_candidates.append(join_txt_path)
    elif input_source is not None:
        try:
            if detect_input_source(input_source) == "join_txt":
                join_candidates.append(input_source)
        except ValueError:
            pass
    for jc in join_candidates:
        jc_str = str(jc).strip()
        if _is_triangle_url_string(jc_str):
            return True
        if "://" not in jc_str:
            jp = Path(jc_str).expanduser()
            if jp.is_file():
                try:
                    parsed = parse_join_txt(jp.read_text(encoding="utf-8", errors="replace"), base_dir=jp.parent)
                    if any(_is_triangle_url_string(u) for u in parsed.urls):
                        return True
                except (OSError, ValueError) as exc:
                    logger.debug("Ignoring unreadable join.txt candidate %s: %s", jp, exc)
    return False


def _relocate_staged_ingest_dir(
    tmp_stage_dir: Path,
    final_stage_dir: Path,
    bundle: dict[str, Any],
) -> None:
    """Move non-empty staged downloads/extractions into `runs/<case_id>/ingested_source` and rewrite bundle paths."""
    if not tmp_stage_dir.exists():
        return
    has_files = any(p.is_file() for p in tmp_stage_dir.rglob("*"))
    if not has_files:
        shutil.rmtree(tmp_stage_dir, ignore_errors=True)
        return

    tmp_resolved = tmp_stage_dir.resolve()
    final_stage_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_stage_dir.exists():
        shutil.rmtree(final_stage_dir, ignore_errors=True)
    shutil.move(str(tmp_stage_dir), str(final_stage_dir))
    final_resolved = final_stage_dir.resolve()

    for path_key in ("clinical_folder", "genomics_dir", "analysis_tables_dir", "bio_cache_dir"):
        val = bundle.get(path_key)
        if not isinstance(val, (str, Path)):
            continue
        try:
            p = Path(val)
            # Match against pre-move tmp_resolved prefix
            rel = p.relative_to(tmp_resolved)
            bundle[path_key] = str(final_resolved / rel)
        except ValueError:
            try:
                rel = Path(val).relative_to(tmp_stage_dir)
                bundle[path_key] = str(final_resolved / rel)
            except ValueError:
                pass


def _merge_universal_and_offline_bundles(
    universal_bundle: Mapping[str, Any],
    offline_bundle: Mapping[str, Any],
    *,
    patient_question_override: Optional[str] = None,
) -> dict[str, Any]:
    """Merge a `UniversalIngestResult.bundle` with an optional `--offline-bundle` payload cleanly."""
    merged: dict[str, Any] = dict(universal_bundle)
    if offline_bundle:
        list_keys = (
            "raw_labs",
            "raw_medications",
            "clinical_docs",
            "untrusted_web_sources",
            "conditions",
            "imaging_timeline",
            "imaging_comparability_hints",
            "ngs_pdf_metadata",
            "allergies",
            "procedures",
            "pathology_specimens",
            "prior_radiation_courses",
            "lesion_measurements",
            "response_assessments",
            "workup_completeness_gaps",
            "pan_tumor_biomarker_audit",
        )
        for lk in list_keys:
            if isinstance(offline_bundle.get(lk), list):
                combined = list(merged.get(lk) or [])
                combined.extend(offline_bundle[lk])
                merged[lk] = combined
        for dk in ("patient_demographics", "vitals_summary"):
            if isinstance(offline_bundle.get(dk), Mapping):
                combined_dict = dict(merged.get(dk) or {}) if isinstance(merged.get(dk), Mapping) else {}
                combined_dict.update(offline_bundle[dk])
                merged[dk] = combined_dict
        for k, v in offline_bundle.items():
            if k in list_keys or k in {"patient_demographics", "vitals_summary"} or v is None:
                continue
            if k == "patient_question":
                if not merged.get("patient_question"):
                    merged[k] = v
            elif k not in merged or k in {
                "offline_model_responses",
                "blind_critic_response",
                "blind_critic_responses",
                "ideation_responses",
                "repair_patch_responses",
                "source_sentences",
                "source_documents",
                "bibtex",
                "channel_c_questions",
                "csv_texts",
                "case_ledger",
                "triage_decisions",
                "patient_safety_profile",
            }:
                merged[k] = v
    if patient_question_override and patient_question_override.strip():
        merged["patient_question"] = patient_question_override.strip()
    return merged


def _build_ingestion_summary(
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
    *,
    case_id: str,
    policy_mode: CasePolicyMode,
    universal_res: Optional[UniversalIngestResult],
    cfg_name: str,
) -> dict[str, Any]:
    """Build a redacted, plain-English-ready ingestion summary across Stages 1, 2A, and 2B."""
    base_sum = dict(universal_res.summary) if universal_res is not None else {}
    analyte_names = (
        sorted(a.canonical_name for a in ledger.lab_audits)
        if ledger.lab_audits
        else (sorted(ctx.normalized_labs.series.keys()) if ctx.normalized_labs is not None else [])
    )
    lab_rows = max(int(base_sum.get("lab_rows_loaded", 0) or 0), len(ctx.raw_labs))
    summary_payload: dict[str, Any] = {
        "case_id": case_id,
        "policy_mode": policy_mode.value,
        "source_kind": universal_res.source_kind if universal_res is not None else "case_yaml",
        "source_display": universal_res.source_display if universal_res is not None else cfg_name,
        "patient_question": ledger.patient_question,
        "primary_condition": ctx.primary_condition,
        "files_found": int(base_sum.get("files_found", 0) or 0),
        "pdfs_extracted": int(base_sum.get("pdfs_extracted", 0) or 0),
        "pdfs_needing_ocr": int(base_sum.get("pdfs_needing_ocr", 0) or 0),
        "ccda_files_parsed": max(int(base_sum.get("ccda_files_parsed", 0) or 0), int(ctx.ccda_files_parsed)),
        "docx_files_parsed": max(int(base_sum.get("docx_files_parsed", 0) or 0), int(ctx.docx_files_parsed)),
        "xlsx_files_parsed": max(int(base_sum.get("xlsx_files_parsed", 0) or 0), int(ctx.xlsx_files_parsed)),
        "dicom_headers_parsed": max(int(base_sum.get("dicom_headers_parsed", 0) or 0), int(ctx.dicom_headers_parsed)),
        "ngs_pdf_metadata_extracted": max(
            int(base_sum.get("ngs_pdf_metadata_extracted", 0) or 0),
            int(ctx.ngs_pdf_metadata_extracted),
            len(ctx.ngs_pdf_metadata),
        ),
        "ccda_problems_loaded": max(int(base_sum.get("ccda_problems_loaded", 0) or 0), int(ctx.ccda_problems_loaded)),
        "ccda_allergies_loaded": max(int(base_sum.get("ccda_allergies_loaded", 0) or 0), int(ctx.ccda_allergies_loaded)),
        "ccda_procedures_loaded": max(int(base_sum.get("ccda_procedures_loaded", 0) or 0), int(ctx.ccda_procedures_loaded)),
        "ccda_vitals_loaded": max(int(base_sum.get("ccda_vitals_loaded", 0) or 0), int(ctx.ccda_vitals_loaded)),
        "imaging_timeline": list(ctx.imaging_timeline or base_sum.get("imaging_timeline") or []),
        "imaging_comparability_hints": list(
            ctx.imaging_comparability_hints or base_sum.get("imaging_comparability_hints") or []
        ),
        "ngs_pdf_metadata": list(ctx.ngs_pdf_metadata or base_sum.get("ngs_pdf_metadata") or []),
        "vitals_summary": dict(ctx.vitals_summary or base_sum.get("vitals_summary") or {}),
        "ocr_applied_files": list(
            dict.fromkeys(
                [str(f) for f in (base_sum.get("ocr_applied_files") or ()) if str(f).strip()]
                + [str(f) for f in ctx.ocr_applied_files if str(f).strip()]
            )
        ),
        "clinical_docs_loaded": len(ctx.clinical_docs),
        "untrusted_web_sources_count": len(ctx.untrusted_comments),
        "lab_rows_loaded": lab_rows,
        "lab_analytes_harmonized": len(analyte_names),
        "lab_analyte_names": analyte_names,
        "lab_red_flags": list(ledger.patient_safety_profile.acute_red_flags),
        "medications_loaded": len(ledger.medications),
        "medication_names": [m.canonical_name for m in ledger.medications],
        "vcf_files_found": int(base_sum.get("vcf_files_found", 0) or 0),
        "verified_variants_count": len(ledger.verified_variants),
        "json_files_loaded": int(base_sum.get("json_files_loaded", 0) or 0),
        "zip_archives_extracted": int(base_sum.get("zip_archives_extracted", 0) or 0),
        "web_pages_fetched": int(base_sum.get("web_pages_fetched", 0) or 0),
        "analysis_tables_count": ledger.coverage_manifest.tables_downloaded,
        "stage2a_pharmacy_flags": list((ctx.stage2a_pharmacy_calculators or {}).get("summary_flags") or ()),
        "stage2a_calculators_computed": sorted(
            (_compact_stage2a_pharmacy_summary(ctx.stage2a_pharmacy_calculators) or {}).get("calculators", {}).keys()
        ),
        "stage2b_omics_flags_count": int(
            ((ctx.stage2b_omics_biomarkers or {}).get("summary_counts") or {}).get("total_flag_count", 0)
        ),
        "stage2b_pan_tumor_missing_or_inadequate": list(
            ((ctx.stage2b_omics_biomarkers or {}).get("pan_tumor_biomarker_matrix") or {}).get(
                "missing_or_inadequate_biomarkers"
            )
            or ()
        ),
        "workup_completeness_gaps": [g.model_dump(mode="json") for g in ledger.workup_completeness_gaps],
        "response_assessments_count": len(ledger.response_assessments),
        "pan_tumor_biomarker_audit_count": len(ledger.pan_tumor_biomarker_audit),
        "warnings": list(base_sum.get("warnings") or []),
    }
    return redact_obj(summary_payload)


def _ensure_swimmer_figure_tracked(
    draft_bundle: DraftBundle,
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
) -> None:
    """Ensure `figures/swimmer_timeline.png` is tracked in `draft_bundle.figure_paths` when timeline events exist."""
    swimmer_path = draft_bundle.draft_dir / "figures" / "swimmer_timeline.png"
    if "swimmer_timeline" in draft_bundle.figure_paths and Path(draft_bundle.figure_paths["swimmer_timeline"]).is_file():
        return
    if swimmer_path.is_file():
        draft_bundle.figure_paths["swimmer_timeline"] = swimmer_path
        return

    extra_scans: list[dict[str, Any]] = []
    for tl in ctx.imaging_timeline:
        if isinstance(tl, Mapping) and tl.get("study_date"):
            extra_scans.append(
                {
                    "date": str(tl["study_date"]),
                    "label": str(tl.get("modality") or "SCAN"),
                    "modality": str(tl.get("modality") or ""),
                    "response": "",
                }
            )
    extra_procs: list[dict[str, Any]] = []
    for pr in ctx.ingested_procedures:
        if isinstance(pr, Mapping) and pr.get("date") and pr.get("name"):
            extra_procs.append(
                {
                    "date": str(pr["date"]),
                    "label": str(pr["name"]),
                }
            )
    if not extra_scans and not extra_procs:
        return
    try:
        generated = build_swimmer_timeline_figure(
            ledger,
            swimmer_path,
            surgeries_or_biopsies=extra_procs or None,
            scan_responses=extra_scans or None,
        )
        if isinstance(generated, Path) and generated.is_file():
            draft_bundle.figure_paths["swimmer_timeline"] = generated
    except Exception as exc:
        logger.debug("Optional fallback swimmer timeline generation skipped: %s", exc)


def _build_result_artifacts(
    draft_bundle: Optional[DraftBundle],
    sealed_delivery: Optional[SealedDelivery] = None,
) -> dict[str, Any]:
    """Build redacted relative-path artifact manifest including `artifacts['figures']`."""
    figure_map: dict[str, str] = {}
    figures_list: list[str] = []
    if draft_bundle is not None:
        for fig_key, fig_path in sorted(draft_bundle.figure_paths.items()):
            p = Path(fig_path)
            if p.is_file():
                rel = f"figures/{p.name}"
                figure_map[str(fig_key)] = rel
                if rel not in figures_list:
                    figures_list.append(rel)
        draft_figs_dir = draft_bundle.draft_dir / "figures"
        if draft_figs_dir.is_dir():
            for png in sorted(draft_figs_dir.glob("*.png"), key=lambda x: x.name):
                rel = f"figures/{png.name}"
                if rel not in figures_list:
                    figures_list.append(rel)
                    figure_map.setdefault(png.stem, rel)
    if sealed_delivery is not None:
        for rel_k in sorted(sealed_delivery.file_hashes.keys()):
            if rel_k.startswith("figures/") and rel_k.endswith(".png"):
                if rel_k not in figures_list:
                    figures_list.append(rel_k)
                    figure_map.setdefault(Path(rel_k).stem, rel_k)
    figures_list.sort()
    artifacts: dict[str, Any] = {"figures": figures_list}
    if figure_map:
        artifacts["figure_map"] = figure_map
    return artifacts


def _auto_generate_stage2c_loci_specs(ctx: _PipelineRuntimeContext) -> list[BamLocusQuery]:
    """Auto-generate bounded Stage 2C `BamLocusQuery` specs from Stage 1 VCF coordinates + clinical paralog watchlist."""
    queries: list[BamLocusQuery] = []
    seen_ids: set[str] = set()
    for rec in ctx.scanned_vcf_records[:16]:
        chrom = str(getattr(rec, "chrom", "") or "").strip()
        pos = _safe_nonneg_int_opt(getattr(rec, "pos", None))
        if not chrom or not pos or pos < 1:
            continue
        info = getattr(rec, "info", {}) if isinstance(getattr(rec, "info", None), Mapping) else {}
        gene = str(info.get("GENE") or info.get("SYMBOL") or f"LOCUS_{chrom}_{pos}").strip().upper()
        lid = f"{gene}_{chrom}_{pos}"
        if lid in seen_ids:
            continue
        seen_ids.add(lid)
        queries.append(
            BamLocusQuery(
                gene=gene,
                locus_id=lid,
                chrom=chrom,
                pos_1b=pos,
                ref=str(getattr(rec, "ref", "") or "") or None,
                alt=str(getattr(rec, "alt", "") or "") or None,
                query_kind="snv_mapq",
                reference_assembly=str(getattr(rec, "genome_build", None) or "unspecified"),
            )
        )
    for w_gene, w_entry in list(CLINICAL_PARALOG_WATCHLIST.items())[:8]:
        if not isinstance(w_entry, Mapping):
            continue
        w_chrom = str(w_entry.get("grch38_chrom") or "").strip()
        w_iv = w_entry.get("grch38_interval")
        if w_chrom and isinstance(w_iv, (tuple, list)) and len(w_iv) == 2:
            lid = f"{w_gene}_paralog_watch"
            if lid in seen_ids:
                continue
            seen_ids.add(lid)
            queries.append(
                BamLocusQuery(
                    gene=str(w_gene).upper(),
                    locus_id=lid,
                    chrom=w_chrom,
                    start_1b=int(w_iv[0]),
                    end_1b=int(w_iv[1]),
                    query_kind="exon_depth",
                    reference_assembly="GRCh38",
                )
            )
    return queries


def _build_stage6a_extra_grounded_texts(
    ledger: CaseLedger,
    ctx: _PipelineRuntimeContext,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Collect deterministic Stage 2/3/5A grounded evidence texts & expected BibTeX metadata for Stage 6A auditing."""
    extra_texts: list[str] = []
    if ctx.primary_condition:
        extra_texts.append(ctx.primary_condition)
    if ctx.stage2a_pharmacy_calculators:
        extra_texts.append(json.dumps(ctx.stage2a_pharmacy_calculators, ensure_ascii=False, default=str))
    if ctx.stage2b_omics_biomarkers:
        extra_texts.append(json.dumps(ctx.stage2b_omics_biomarkers, ensure_ascii=False, default=str))
    if ctx.non_trial_access_cues:
        extra_texts.append(json.dumps(ctx.non_trial_access_cues, ensure_ascii=False, default=str))
    if ctx.fda_ddi_results:
        extra_texts.append(
            json.dumps(
                [r.model_dump(mode="json") if hasattr(r, "model_dump") else r for r in ctx.fda_ddi_results],
                ensure_ascii=False,
                default=str,
            )
        )
    if ctx.audited_faers:
        extra_texts.append(
            json.dumps(
                [r.model_dump(mode="json") if hasattr(r, "model_dump") else r for r in ctx.audited_faers],
                ensure_ascii=False,
                default=str,
            )
        )
    for hyp in ledger.actionable_hypotheses:
        if hyp.pharmacology_gate is not None:
            extra_texts.append(json.dumps(hyp.pharmacology_gate.model_dump(mode="json"), ensure_ascii=False))
    expected_bib_meta: dict[str, dict[str, Any]] = {}
    for b in ctx.bib_entries:
        extra_texts.append(f"{b.title} ({b.year}) {b.pmid or ''} {b.doi or ''}")
        expected_bib_meta[b.cite_key] = {
            "title": b.title,
            "authors": list(b.authors),
            "year": b.year,
            "doi": b.doi,
            "pmid": b.pmid,
        }
    return extra_texts, expected_bib_meta


def _demote_deterministic_stage6a_upstream_conflicts(
    ledger: CaseLedger,
    hard_fails: Sequence[str],
) -> Optional[CaseLedger]:
    """Deterministically quarantine Channel A hypotheses citing ineligible/inactive trials or `(notes)`-only biomarkers."""
    fails_joined = " ".join(str(f) for f in hard_fails)
    if not any(
        tok in fails_joined.upper()
        for tok in ("INACTIVE_TRIAL", "LIKELY_INELIGIBLE", "TRIAL_EXCLUSION", "QUARANTINE", "UNVERIFIED_NOTE")
    ):
        return None
    bad_ncts = {
        tc.nct_id.upper()
        for tc in ledger.trial_cards
        if tc.verdict in {"INACTIVE_TRIAL", "LIKELY_INELIGIBLE"} or tc.overall_status.upper() != "RECRUITING"
    }
    changed = False
    new_hyps = []
    for hyp in ledger.actionable_hypotheses:
        if hyp.target_channel == "CHANNEL_A_CLINICAL":
            cites_bad_trial = any(tc.nct_id.upper() in bad_ncts for tc in hyp.trial_cards) or any(
                m.group(1).upper() in bad_ncts for m in _STAGE4_HYP_NCT_RE.finditer(f"{hyp.title} {hyp.summary}")
            )
            if cites_bad_trial and hyp.epistemic_tier in {EpistemicTier.TIER_3_LITERATURE_CLINICAL, EpistemicTier.TIER_4_IN_SILICO}:
                cleaned_tcs = [tc for tc in hyp.trial_cards if tc.nct_id.upper() not in bad_ncts]
                demote_upd: dict[str, Any] = {
                    "target_channel": "CHANNEL_B_FRONTIER_QUARANTINE",
                    "trial_cards": cleaned_tcs,
                }
                if hyp.day1_falsification is None:
                    demote_upd["day1_falsification"] = Day1FalsificationPlan(
                        assay_or_test="Active clinical trial eligibility and biomarker verification with oncology team",
                        turnaround_days=7,
                        sample_source="clinical_evaluation",
                        numeric_kill_switch="Ineligible or inactive protocol status confirmed on trial screening",
                    )
                new_hyps.append(hyp.model_copy(update=demote_upd))
                changed = True
                continue
        new_hyps.append(hyp)
    if not changed:
        return None
    cand_dict = ledger.model_copy(update={"actionable_hypotheses": new_hyps}).model_dump(mode="json")
    sync_disagreement_map_channels(cand_dict)
    return CaseLedger.model_validate(cand_dict)


def _prepare_ledger_for_cleanroom(
    ledger: CaseLedger,
    normalized_labs: Optional[NormalizedLabBundle],
) -> CaseLedger:
    """Return `ledger` unmodified so Stage 6B clean-room strictly catches missing or drifted LabDraws."""
    _ = normalized_labs
    return ledger


def run_pipeline(
    case_config_path: Optional[Path | str] = None,
    *,
    offline_bundle_path: Optional[Path | str] = None,
    input_source: Optional[Path | str] = None,
    folder_path: Optional[Path | str] = None,
    source_url: Optional[str] = None,
    join_txt_path: Optional[Path | str] = None,
    case_id_override: Optional[str] = None,
    patient_question_override: Optional[str] = None,
    policy_mode_override: Optional[CasePolicyMode | str] = None,
    page_code: Optional[str] = None,
    ingest_only: bool = False,
    http_transport: Optional[Any] = None,
    dry_run_triangle: bool = False,
    runs_dir: Path | str = Path("runs"),
    workspace_root: Optional[Path | str] = None,
    models_config_path: Optional[Path | str] = None,
    router: Optional[ModelRouter] = None,
    hooks: Optional[PipelineHooks] = None,
    resume: bool = False,
    templates_dir: Optional[Path | str] = None,
    max_revision_cycles: int = MAX_CRITIC_REVISION_CYCLES,
    live_bio_pull: bool = False,
    live_fetcher: Optional[Any] = None,
    model_slug_override: Optional[str] = None,
    single_model: Optional[bool] = None,
    single_model_explicit: bool = False,
    model_timeout_s: float = 900.0,
    tool_assisted_stage4: bool = False,
    scoped_dataset_dir: Optional[Path | str] = None,
    harness_bin: Optional[str | Path] = None,
    stage4_tool_adapters: Optional[Mapping[str, Any]] = None,
    enable_ocr: bool = True,
    ocr_backend: Optional[Any] = None,
    compute_backend_override: Optional[ComputeBackend | str] = None,
    colab_gpu: str = "none",
    direct_api: bool = False,
    publish_triangle: bool = False,
    human_approved_token: Optional[str] = None,
    triangle_http_transport: Optional[Any] = None,
    stage2c_runner: Optional[Any] = None,
    hipaa_baa_confirmed: bool = False,
    deidentify_cloud_prompts: bool = False,
) -> PipelineResult:
    """Execute the full Stage 0 -> 7D-dry-run resumable oncology harness pipeline.

    Supports patient-first universal inputs (local folder/ZIP/file, public website URL,
    or local/remote ``join.txt`` — zero YAML required!) as well as legacy ``case_config_path``
    YAML + ``--offline-bundle`` JSON execution. When ``ingest_only=True``, runs Stages
    0, 1, 2A, and 2B locally, persists ``state/ingestion_summary.json``, and skips
    Stages 3-7 with ZERO AI model calls.
    """
    effective_case_config = case_config_path
    effective_input_source = input_source

    if effective_input_source is not None:
        detected_kind = detect_input_source(effective_input_source)
        if detected_kind == "case_yaml":
            if effective_case_config is None:
                effective_case_config = effective_input_source
            effective_input_source = None

    has_universal_input = any(
        x is not None for x in (effective_input_source, folder_path, source_url, join_txt_path)
    )
    if not has_universal_input and effective_case_config is None:
        raise ValueError(
            "Provide at least one input source (input_source, folder_path, source_url, "
            "join_txt_path) or case_config_path."
        )

    runs_root = Path(runs_dir).resolve()
    offline_bundle = _load_offline_bundle(offline_bundle_path)
    stage_hooks = hooks or PipelineHooks()

    cfg_path: Optional[Path] = None
    if effective_case_config is not None:
        cfg_path = Path(effective_case_config).resolve()
        case_cfg = _load_yaml_config(cfg_path)
    else:
        default_cfg = _resolve_default_oncology_yaml_path()
        if default_cfg is not None:
            cfg_path = default_cfg
            case_cfg = _load_yaml_config(default_cfg)
        else:
            case_cfg = {}

    universal_res: Optional[UniversalIngestResult] = None
    if has_universal_input:
        tri_auth_kwargs: dict[str, Any] = {}
        if _universal_inputs_need_triangle_key(effective_input_source, source_url, join_txt_path):
            tri_key = CredentialStore().get_key("TRIANGLE_API_KEY")
            if tri_key:
                tri_auth_kwargs["api_key"] = tri_key

        runs_root.mkdir(parents=True, exist_ok=True)
        tmp_stage_dir = runs_root / f".ingest_stage_{uuid.uuid4().hex[:10]}"
        try:
            universal_res = load_patient_input(
                effective_input_source,
                folder_path=folder_path,
                source_url=source_url,
                join_txt=join_txt_path,
                staging_dir=tmp_stage_dir,
                case_id=case_id_override,
                patient_question=patient_question_override,
                policy_mode=policy_mode_override,
                page_code=page_code,
                transport=http_transport,
                enable_ocr=enable_ocr,
                ocr_backend=ocr_backend,
                **tri_auth_kwargs,
            )
            case_id = (
                str(case_id_override).strip()
                if case_id_override and str(case_id_override).strip()
                else universal_res.inferred_case_id
            )
            case_id, run_dir = _validate_safe_case_id(case_id, runs_root)
            pending_stage_dir: Optional[Path] = tmp_stage_dir
        except Exception:
            shutil.rmtree(tmp_stage_dir, ignore_errors=True)
            raise

        policy_mode = (
            parse_policy_mode(policy_mode_override)
            if policy_mode_override is not None
            else universal_res.recommended_policy_mode
        )
        bundle = _merge_universal_and_offline_bundles(
            universal_res.bundle,
            offline_bundle,
            patient_question_override=patient_question_override,
        )
    else:
        pending_stage_dir = None
        bundle = dict(offline_bundle)
        if patient_question_override and patient_question_override.strip():
            bundle["patient_question"] = patient_question_override.strip()
        fallback_stem = cfg_path.stem if cfg_path is not None else "patient-case"
        case_id = (
            str(case_id_override).strip()
            if case_id_override and str(case_id_override).strip()
            else str(case_cfg.get("case_id") or bundle.get("case_id") or fallback_stem).strip()
        )
        case_id, run_dir = _validate_safe_case_id(case_id, runs_root)
        policy_mode = (
            parse_policy_mode(policy_mode_override)
            if policy_mode_override is not None
            else parse_policy_mode(str(case_cfg.get("policy_mode") or CasePolicyMode.PRIVATE_CASE.value))
        )

    try:
        effective_compute_backend_raw = (
            compute_backend_override
            if compute_backend_override is not None
            else (case_cfg.get("compute_backend") or ComputeBackend.LOCAL.value)
        )
        effective_colab_gpu = (
            str(colab_gpu).strip()
            if str(colab_gpu or "none").strip() != "none"
            else str(case_cfg.get("colab_gpu") or "none").strip()
        )
        effective_hipaa_baa = bool(
            hipaa_baa_confirmed
            or case_cfg.get("hipaa_baa_confirmed")
            or bundle.get("hipaa_baa_confirmed")
        )
        effective_deidentify = bool(
            deidentify_cloud_prompts
            or case_cfg.get("deidentify_cloud_prompts")
            or bundle.get("deidentify_cloud_prompts")
        )
        enforce_baa_flag = bool(
            bundle.get("enforce_hipaa_baa_gate") or case_cfg.get("enforce_hipaa_baa_gate")
        )
        compute_backend, _ = validate_compute_backend(
            effective_compute_backend_raw,
            colab_gpu=effective_colab_gpu,
            policy_mode=policy_mode,
            hipaa_baa_confirmed=effective_hipaa_baa,
        )

        # Enforce HIPAA Safe Harbor / BAA gate before transmitting PRIVATE_CASE patient data to live external cloud APIs
        if policy_mode == CasePolicyMode.PRIVATE_CASE and not ingest_only:
            is_real_external_llm = (
                router is None
                and not _has_offline_replay_config(bundle)
                and not _is_no_network_mode()
            )
            is_real_external_bio = bool(
                live_bio_pull and live_fetcher is None and not _is_no_network_mode()
            )
            if is_real_external_llm or enforce_baa_flag:
                assert_private_case_cloud_transmission_allowed(
                    policy_mode,
                    hipaa_baa_confirmed=effective_hipaa_baa,
                    target="cloud_llm",
                    payload_deidentified=effective_deidentify,
                )
            if is_real_external_bio or (enforce_baa_flag and live_bio_pull):
                assert_private_case_cloud_transmission_allowed(
                    policy_mode,
                    hipaa_baa_confirmed=effective_hipaa_baa,
                    target="live_bio_pull",
                    payload_deidentified=effective_deidentify,
                )

        # Fail closed immediately on disallowed Stage 7D live publish requests before spending tokens
        if publish_triangle and not ingest_only:
            assert_triangle_publish_allowed(
                policy_mode,
                publish_triangle=True,
                human_approved_token=human_approved_token,
                allow_phase2_live=True,
            )

        run_dir.mkdir(parents=True, exist_ok=True)

        ws_root = Path(workspace_root).resolve() if workspace_root is not None else runs_root.parent
        package_repo_root = Path(__file__).resolve().parents[2]
        if cfg_path is not None:
            cand_repo_root = (
                cfg_path.parent.parent if cfg_path.parent.name in ("config", "cases") else cfg_path.parent
            )
            inferred_repo_root = (
                cand_repo_root if (cand_repo_root / "config").is_dir() else package_repo_root
            )
        else:
            inferred_repo_root = package_repo_root
        oncology_cfg_path = _resolve_oncology_config_path(case_cfg, inferred_repo_root)
        cfg_name = cfg_path.name if cfg_path is not None else "default_oncology_multiomic"

        mistake_ledger = MistakeLedger(
            ws_root,
            case_id=case_id,
            runs_dir=runs_root,
            policy_mode=policy_mode,
        )
        # Default `use_single_model = False` when >=2 model families are configured/authenticated
        # unless `--single-model` (`single_model_explicit=True`) or `--model` is explicitly passed.
        auth_family_count = (
            _count_authenticated_families_for_pipeline()
            if not _is_no_network_mode()
            else 0
        )
        if single_model is False:
            use_single_model = False
        elif single_model_explicit:
            use_single_model = True
        elif single_model is True:
            use_single_model = (
                True
                if (model_slug_override or direct_api or auth_family_count < 2)
                else False
            )
        else:
            if not has_universal_input and not direct_api:
                use_single_model = False
            elif not direct_api and auth_family_count >= 2 and not model_slug_override:
                use_single_model = False
            else:
                use_single_model = True
        resolved_router: Optional[ModelRouter] = None
        single_model_binding: Optional[RoleBinding] = None
        if not ingest_only:
            resolved_router = router or _resolve_router(
                case_cfg,
                bundle,
                models_config_path=models_config_path,
                repo_root=inferred_repo_root,
            )
            if use_single_model:
                single_model_binding = resolved_router.resolve_single_model_binding(
                    model_slug_override,
                    prefer_direct_api=bool(direct_api),
                )
            elif model_slug_override:
                _apply_model_slug_override(resolved_router, model_slug_override)

        if single_model_binding is not None:
            primary_model_slug = single_model_binding.model_slug
        elif model_slug_override and model_slug_override.strip():
            primary_model_slug = model_slug_override.strip()
        elif resolved_router is not None:
            primary_model_slug = resolved_router.roles["stage4_gemini"].model_slug
        else:
            primary_model_slug = "gemini-4-neon-xhigh"

        state_mgr = RunStateManager(run_dir)
        ctx = _PipelineRuntimeContext(
            live_bio_pull=bool(live_bio_pull and not ingest_only),
            live_fetcher=live_fetcher,
            tool_assisted_stage4=bool(tool_assisted_stage4),
            scoped_dataset_dir=Path(scoped_dataset_dir) if scoped_dataset_dir is not None else None,
            harness_bin=str(harness_bin) if harness_bin is not None else None,
            stage4_tool_adapters=dict(stage4_tool_adapters) if stage4_tool_adapters is not None else None,
            policy_mode=policy_mode,
            hipaa_baa_confirmed=effective_hipaa_baa,
            deidentify_cloud_prompts=effective_deidentify,
        )
        if isinstance(bundle.get("source_sentences"), Mapping):
            for doc_id, s_map in bundle["source_sentences"].items():
                if isinstance(s_map, Mapping):
                    parsed_smap: dict[int, str] = {}
                    for k, v in s_map.items():
                        ks = str(k).strip()
                        if ks.isdigit():
                            parsed_smap[int(ks)] = str(v)
                        elif ks.upper().startswith("S") and ks[1:].isdigit():
                            parsed_smap[int(ks[1:])] = str(v)
                    if parsed_smap:
                        ctx.source_sentences[str(doc_id)] = parsed_smap
        if isinstance(bundle.get("bibtex"), str):
            ctx.bibtex_text = str(bundle["bibtex"])

        channel_c_questions: Optional[Sequence[str]] = (
            bundle["channel_c_questions"] if isinstance(bundle.get("channel_c_questions"), list) else None
        )
        csv_texts: Optional[Mapping[str, str]] = (
            {str(k): str(v) for k, v in bundle["csv_texts"].items()}
            if isinstance(bundle.get("csv_texts"), Mapping)
            else None
        )

        ledger: Optional[CaseLedger] = None
        draft_bundle: Optional[DraftBundle] = None
        critic_result: Optional[BlindCriticResult] = None
        sealed_delivery: Optional[SealedDelivery] = None
        dry_run_result: Optional[TriangleDryRunResult] = None
        ingestion_summary: dict[str, Any] = {}
    except Exception:
        if pending_stage_dir is not None:
            shutil.rmtree(pending_stage_dir, ignore_errors=True)
        raise

    with workspace_lock(run_dir / "state" / "run.lock"):
        # Relocate staged ingest directory strictly under the run workspace lock
        if pending_stage_dir is not None:
            final_stage_dir = run_dir / "ingested_source"
            _relocate_staged_ingest_dir(pending_stage_dir, final_stage_dir, bundle)

        # Initialize or resume RunState
        if resume and state_mgr.exists():
            state = state_mgr.load()
            if state.status == "PAUSED_QUOTA":
                state, _ = state_mgr.resume_from_quota()
            ledger = _load_checkpoint_ledger(run_dir)
            _restore_runtime_context(run_dir, ctx)
        else:
            # Archive any prior final/ or drafts/ directories before starting a fresh run so
            # a failed re-run can never leave stale reports masquerading as the current run.
            prior_final = run_dir / "final"
            prior_drafts = run_dir / "drafts"
            if prior_final.exists() or prior_drafts.exists():
                prior_run_id = "prior"
                if state_mgr.exists():
                    try:
                        loaded_prior = state_mgr.load()
                        safe_prior = re.sub(r"[^A-Za-z0-9_-]", "_", loaded_prior.run_id).strip("_")
                        if safe_prior:
                            prior_run_id = safe_prior
                    except Exception:
                        pass
                archive_bucket = run_dir / "archive" / f"{prior_run_id}_{uuid.uuid4().hex[:6]}"
                archive_bucket.mkdir(parents=True, exist_ok=True)
                if prior_final.exists():
                    shutil.move(str(prior_final), str(archive_bucket / "final"))
                if prior_drafts.exists():
                    shutil.move(str(prior_drafts), str(archive_bucket / "drafts"))

            state = state_mgr.init_run(
                case_id,
                policy_mode=policy_mode,
                compute_backend=compute_backend,
                metadata={
                    "case_config_name": cfg_name,
                    "source_kind": universal_res.source_kind if universal_res is not None else "case_yaml",
                    "execution_mode": "single_model" if use_single_model else "multi_model",
                    "primary_model": primary_model_slug,
                    "ingest_only": bool(ingest_only),
                    "offline_mode": offline_bundle_path is not None,
                    "dry_run_triangle": bool(
                        dry_run_triangle or publish_triangle or policy_mode == CasePolicyMode.OPEN_BOARD_CASE
                    ),
                    "publish_triangle": bool(publish_triangle),
                    "direct_api": bool(direct_api),
                    "enable_ocr": bool(enable_ocr),
                    "colab_gpu": effective_colab_gpu,
                    "live_bio_pull": bool(live_bio_pull and not ingest_only),
                    **({"model_slug_override": model_slug_override} if model_slug_override else {}),
                },
            )

        # ------------------------------------------------------------------
        # Stage 0: Policy Init, Disk Preflight & Directories
        # ------------------------------------------------------------------
        if not _stage_already_done(state, "stage0_init"):
            state = state_mgr.start_stage("stage0_init")
            for sub in ("drafts", "packets", "state"):
                (run_dir / sub).mkdir(parents=True, exist_ok=True)
            disk_ok, free_b, req_b = check_local_disk_preflight(run_dir, 0, min_free_gib=0.1)
            if not disk_ok:
                state = state_mgr.complete_stage(
                    "stage0_init",
                    exit_code=1,
                    message=f"Insufficient disk space: free={free_b} < required={req_b}",
                )
                return PipelineResult(
                    case_id=case_id,
                    run_id=state.run_id,
                    policy_mode=policy_mode,
                    compute_backend=compute_backend,
                    status=state.status,
                    run_dir=str(run_dir),
                    mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                    error_message="Stage 0 disk preflight failed",
                    stages_summary=_summarize_stages(state),
                    tokens_in=ctx.tokens_in,
                    tokens_out=ctx.tokens_out,
                )
            state = state_mgr.complete_stage(
                "stage0_init",
                exit_code=0,
                message=f"Initialized {case_id} ({policy_mode.value}, compute={compute_backend.value})",
            )

        # ------------------------------------------------------------------
        # Stage 1: Multi-Modal Ingestion & Coverage Manifest
        # ------------------------------------------------------------------
        if not _stage_already_done(state, "stage1_ingest"):
            state = state_mgr.start_stage("stage1_ingest")
            if stage_hooks.stage1_ingest is not None:
                ledger = stage_hooks.stage1_ingest(case_cfg, bundle)
            else:
                ledger = _run_default_stage1_ingest(
                    case_cfg,
                    bundle,
                    ctx,
                    case_id=case_id,
                    policy_mode=policy_mode,
                    compute_backend=compute_backend,
                    oncology_cfg_path=oncology_cfg_path,
                    enable_ocr=enable_ocr,
                    ocr_backend=ocr_backend,
                )
            _checkpoint_ledger(run_dir, ledger)
            _checkpoint_runtime_context(run_dir, ctx)
            state = state_mgr.complete_stage(
                "stage1_ingest",
                exit_code=0,
                message=(
                    f"Ingested {ledger.coverage_manifest.docs_extracted}/"
                    f"{ledger.coverage_manifest.docs_total} docs"
                ),
            )
        elif ledger is None:
            ledger = _ledger_from_bundle_or_defaults(
                case_cfg,
                bundle,
                case_id=case_id,
                policy_mode=policy_mode,
                compute_backend=compute_backend,
            )

        assert ledger is not None
        if ctx.known_phi_names:
            mistake_ledger.known_phi_names = tuple(ctx.known_phi_names)

        # ------------------------------------------------------------------
        # Stage 2A: Lab Forensics & Acute Red-Flag Triage
        # ------------------------------------------------------------------
        if not _stage_already_done(state, "stage2a_lab_forensics"):
            state = state_mgr.start_stage("stage2a_lab_forensics")
            if stage_hooks.stage2a_lab_forensics is not None:
                ledger = stage_hooks.stage2a_lab_forensics(ledger, bundle)
            else:
                ledger = _run_default_stage2a_lab_forensics(
                    ledger,
                    bundle,
                    ctx,
                    oncology_cfg_path=oncology_cfg_path,
                    case_cfg=case_cfg,
                    run_dir=run_dir,
                )
            _checkpoint_ledger(run_dir, ledger)
            _checkpoint_runtime_context(run_dir, ctx)
            stage2a_artifacts: list[str] = []
            stage2a_pkt = run_dir / "packets" / "stage2a_pharmacy_calculators.json"
            if stage2a_pkt.is_file():
                stage2a_artifacts.append(stage2a_pkt.relative_to(run_dir).as_posix())
            pharm_flags_cnt = len((ctx.stage2a_pharmacy_calculators or {}).get("summary_flags") or ())
            state = state_mgr.complete_stage(
                "stage2a_lab_forensics",
                exit_code=0,
                message=(
                    f"Audited {len(ledger.lab_audits)} lab series; "
                    f"red_flags={len(ledger.patient_safety_profile.acute_red_flags)}; "
                    f"pharmacy_flags={pharm_flags_cnt}"
                ),
                artifact_paths=stage2a_artifacts or None,
            )

        # ------------------------------------------------------------------
        # Stage 2C (Before Stage 2B!): Raw BAM/CRAM/FASTQ Forensics -> feeds `ctx.raw_bam_metrics_neutral` into Stage 2B!
        # ------------------------------------------------------------------
        if not ingest_only and not _stage_already_done(state, "stage2c_bam_fastq"):
            raw_gdir = bundle.get("genomics_dir")
            gen_dir_path = Path(raw_gdir) if isinstance(raw_gdir, (str, Path)) and Path(raw_gdir).is_dir() else None
            raw_seq_files: list[Path] = []
            if gen_dir_path is not None:
                raw_seq_files, _, _ = discover_raw_sequencing_files(gen_dir_path)

            if gen_dir_path is None or not raw_seq_files:
                state = state_mgr.skip_stage(
                    "stage2c_bam_fastq",
                    reason="No raw BAM/FASTQ archives present",
                )
            else:
                state = state_mgr.start_stage("stage2c_bam_fastq")
                stage2c_work_dir = run_dir / "state" / "stage2c_compute"
                loci_specs = list(bundle.get("stage2c_loci_specs") or ())
                if not loci_specs:
                    loci_specs = _auto_generate_stage2c_loci_specs(ctx)
                ref_fasta = bundle.get("reference_fasta") or case_cfg.get("reference_fasta")
                ref_assembly = str(bundle.get("reference_assembly") or case_cfg.get("reference_assembly") or "unspecified")
                gcp_project = bundle.get("gcp_project") or case_cfg.get("gcp_project")
                gcp_region = str(bundle.get("gcp_region") or case_cfg.get("gcp_region") or "us-central1")
                gcp_gcs_bucket = (
                    bundle.get("gcp_gcs_bucket")
                    or bundle.get("gcs_bucket")
                    or case_cfg.get("gcp_gcs_bucket")
                    or case_cfg.get("gcs_bucket")
                )
                c_res = dispatch_stage2c_compute(
                    compute_backend,
                    genomics_dir=gen_dir_path,
                    work_dir=stage2c_work_dir,
                    loci_specs=loci_specs,
                    colab_gpu=effective_colab_gpu,
                    gcp_project=str(gcp_project) if gcp_project else None,
                    gcp_region=gcp_region,
                    gcs_bucket=str(gcp_gcs_bucket) if gcp_gcs_bucket else None,
                    runner=stage2c_runner,
                    reference_fasta=ref_fasta,
                    reference_assembly=ref_assembly,
                    policy_mode=policy_mode,
                    hipaa_baa_confirmed=effective_hipaa_baa,
                )
                stage2c_summary_path = run_dir / "state" / "stage2c_compute_result.json"
                raw_stage2c = c_res.model_dump(mode="json")
                run_dir_resolved = run_dir.resolve()
                for path_fld in ("metrics_json_path", "script_path"):
                    raw_pf = raw_stage2c.get(path_fld)
                    if isinstance(raw_pf, str) and raw_pf:
                        p_obj = Path(raw_pf)
                        if p_obj.is_relative_to(run_dir):
                            raw_stage2c[path_fld] = p_obj.relative_to(run_dir).as_posix()
                        elif p_obj.resolve().is_relative_to(run_dir_resolved):
                            raw_stage2c[path_fld] = p_obj.resolve().relative_to(run_dir_resolved).as_posix()
                        else:
                            raw_stage2c[path_fld] = p_obj.name
                stage2c_payload = redact_obj(raw_stage2c)
                atomic_write_json(stage2c_summary_path, stage2c_payload)

                stage2c_rel_artifacts: list[str] = [
                    stage2c_summary_path.relative_to(run_dir).as_posix()
                ]
                if c_res.status == "SKIPPED_NO_RAW_FILES":
                    state = state_mgr.skip_stage(
                        "stage2c_bam_fastq",
                        reason="No raw BAM/FASTQ archives present",
                    )
                elif c_res.status == "SKIPPED_MISSING_TOOLS":
                    state = state_mgr.skip_stage(
                        "stage2c_bam_fastq",
                        reason="; ".join(c_res.warnings) or "Stage 2C bioinformatics tools unavailable",
                    )
                elif c_res.status == "COMPLETED":
                    if c_res.metrics_json_path and Path(c_res.metrics_json_path).is_file():
                        metrics_path = Path(c_res.metrics_json_path)
                        if metrics_path.is_relative_to(run_dir):
                            stage2c_rel_artifacts.append(metrics_path.relative_to(run_dir).as_posix())
                        try:
                            new_bam_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            new_bam_metrics = None
                        if isinstance(new_bam_metrics, Mapping):
                            if isinstance(ctx.raw_bam_metrics_neutral, Mapping):
                                merged_bam = dict(ctx.raw_bam_metrics_neutral)
                                merged_loci = dict(merged_bam.get("loci") or {}) if isinstance(merged_bam.get("loci"), Mapping) else {}
                                incoming_loci = new_bam_metrics.get("loci") if isinstance(new_bam_metrics.get("loci"), Mapping) else {}
                                merged_loci.update(incoming_loci)
                                merged_bam.update(new_bam_metrics)
                                if merged_loci:
                                    merged_bam["loci"] = merged_loci
                                ctx.raw_bam_metrics_neutral = merged_bam
                            else:
                                ctx.raw_bam_metrics_neutral = dict(new_bam_metrics)
                            _scan_runtime_bam_forensic_flags(ctx)
                            loci_map = (
                                ctx.raw_bam_metrics_neutral.get("loci")
                                if isinstance(ctx.raw_bam_metrics_neutral.get("loci"), Mapping)
                                else {}
                            )
                            ctx.analysis_tables_summary["raw_bam_loci"] = sorted(str(k) for k in loci_map.keys())
                            stage2c_manifest = CoverageManifest(
                                case_id=ledger.case_id,
                                captured_at_utc=ledger.coverage_manifest.captured_at_utc,
                                docs_total=ledger.coverage_manifest.docs_total,
                                docs_extracted=ledger.coverage_manifest.docs_extracted,
                                modalities_present=["raw_bam_metrics_neutral", "stage2c_bam_fastq"],
                            )
                            ledger = ledger.model_copy(
                                update={
                                    "coverage_manifest": _merge_coverage_manifests(
                                        ledger.coverage_manifest,
                                        stage2c_manifest,
                                    )
                                }
                            )
                            _checkpoint_ledger(run_dir, ledger)
                            _checkpoint_runtime_context(run_dir, ctx)
                    state = state_mgr.complete_stage(
                        "stage2c_bam_fastq",
                        exit_code=0,
                        message=(
                            f"Stage 2C {compute_backend.value} completed "
                            f"({len(raw_seq_files)} raw sequencing archive(s))"
                        ),
                        artifact_paths=stage2c_rel_artifacts,
                    )
                else:
                    err_2c = "; ".join(c_res.warnings) or f"Stage 2C compute failed on {compute_backend.value}"
                    state = state_mgr.complete_stage(
                        "stage2c_bam_fastq",
                        exit_code=1,
                        message=err_2c[:300],
                        artifact_paths=stage2c_rel_artifacts,
                    )
                    ingestion_summary = _build_ingestion_summary(
                        ledger,
                        ctx,
                        case_id=case_id,
                        policy_mode=policy_mode,
                        universal_res=universal_res,
                        cfg_name=cfg_name,
                    )
                    return PipelineResult(
                        case_id=case_id,
                        run_id=state.run_id,
                        policy_mode=policy_mode,
                        compute_backend=compute_backend,
                        status=state.status,
                        run_dir=str(run_dir),
                        mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                        preflight_passed=False,
                        error_message=err_2c,
                        stages_summary=_summarize_stages(state),
                        ingestion_summary=ingestion_summary,
                        tokens_in=ctx.tokens_in,
                        tokens_out=ctx.tokens_out,
                    )

        # ------------------------------------------------------------------
        # Stage 2B: Local VCF / Multi-Omic Forensics (consumes Stage 2C `raw_bam_metrics_neutral`)
        # ------------------------------------------------------------------
        if not _stage_already_done(state, "stage2b_vcf_forensics"):
            state = state_mgr.start_stage("stage2b_vcf_forensics")
            if stage_hooks.stage2b_vcf_forensics is not None:
                ledger = stage_hooks.stage2b_vcf_forensics(ledger, bundle)
            else:
                ledger = _run_default_stage2b_omics_forensics(
                    ledger,
                    bundle,
                    ctx,
                    oncology_cfg_path=oncology_cfg_path,
                    case_cfg=case_cfg,
                    run_dir=run_dir,
                )
            _checkpoint_ledger(run_dir, ledger)
            _checkpoint_runtime_context(run_dir, ctx)
            stage2b_artifacts: list[str] = []
            stage2b_pkt = run_dir / "packets" / "stage2b_omics_biomarkers.json"
            if stage2b_pkt.is_file():
                stage2b_artifacts.append(stage2b_pkt.relative_to(run_dir).as_posix())
            omics_flags_cnt = int(
                ((ctx.stage2b_omics_biomarkers or {}).get("summary_counts") or {}).get("total_flag_count", 0)
            )
            state = state_mgr.complete_stage(
                "stage2b_vcf_forensics",
                exit_code=0,
                message=(
                    f"Verified {len(ledger.verified_variants)} variants; "
                    f"omics_flags={omics_flags_cnt}"
                ),
                artifact_paths=stage2b_artifacts or None,
            )

        ingestion_summary = _build_ingestion_summary(
            ledger,
            ctx,
            case_id=case_id,
            policy_mode=policy_mode,
            universal_res=universal_res,
            cfg_name=cfg_name,
        )
        if ingest_only or universal_res is not None:
            atomic_write_json(
                run_dir / "state" / "ingestion_summary.json",
                ingestion_summary,
            )

        if ingest_only:
            skip_reason = "ingest_only=True: skipped Stages 3-7 (zero AI calls)"
            for skip_stage_name in (
                "stage2c_bam_fastq",
                "stage3a_molecular_grounding",
                "stage3b_literature_trials",
                "stage4_ideation",
                "stage5a_pharmacology",
                "stage5b_draft_build",
                "stage6a_preflight",
                "stage6b_cleanroom",
                "stage6c_blind_critic",
                "stage7_seal",
                "stage7d_triangle",
            ):
                if not _stage_already_done(state, skip_stage_name):
                    state = state_mgr.skip_stage(skip_stage_name, reason=skip_reason)
            state.status = "COMPLETED"
            state_mgr.save(state)
            return PipelineResult(
                case_id=case_id,
                run_id=state.run_id,
                policy_mode=policy_mode,
                compute_backend=compute_backend,
                status="COMPLETED",
                run_dir=str(run_dir),
                mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                preflight_passed=False,
                stages_summary=_summarize_stages(state),
                ingestion_summary=ingestion_summary,
                tokens_in=0,
                tokens_out=0,
            )

        assert resolved_router is not None

        # ------------------------------------------------------------------
        # Stage 3A: Molecular Grounding, [S#] Indexing, FAERS BH-FDR & openFDA DDI
        # ------------------------------------------------------------------
        if not _stage_already_done(state, "stage3a_molecular_grounding"):
            state = state_mgr.start_stage("stage3a_molecular_grounding")
            if stage_hooks.stage3a_molecular_grounding is not None:
                ledger = stage_hooks.stage3a_molecular_grounding(ledger, bundle)
            else:
                ledger = _run_default_stage3a_grounding(
                    ledger,
                    bundle,
                    ctx,
                    case_cfg=case_cfg,
                    run_dir=run_dir,
                )
            _checkpoint_ledger(run_dir, ledger)
            _checkpoint_runtime_context(run_dir, ctx)
            state = state_mgr.complete_stage(
                "stage3a_molecular_grounding",
                exit_code=0,
                message=(
                    f"Molecular grounding complete ({len(ledger.verified_variants)} variants, "
                    f"{len(ctx.audited_faers)} FAERS terms)"
                ),
            )

        # ------------------------------------------------------------------
        # Stage 3B: Literature, Trials, BibTeX & [S#] Store Export
        # ------------------------------------------------------------------
        if not _stage_already_done(state, "stage3b_literature_trials"):
            state = state_mgr.start_stage("stage3b_literature_trials")
            if stage_hooks.stage3b_literature_trials is not None:
                ledger = stage_hooks.stage3b_literature_trials(ledger, bundle)
            else:
                ledger = _run_default_stage3b_trials_and_bib(
                    ledger,
                    bundle,
                    ctx,
                    case_cfg=case_cfg,
                    run_dir=run_dir,
                )
            _checkpoint_ledger(run_dir, ledger)
            _checkpoint_runtime_context(run_dir, ctx)
            state = state_mgr.complete_stage(
                "stage3b_literature_trials",
                exit_code=0,
                message=f"Grounded {len(ledger.trial_cards)} trial cards",
            )

        # ------------------------------------------------------------------
        # Stage 4: Parallel Divergent Ideation (Gemini + Kimi; no_downgrade_pause)
        # ------------------------------------------------------------------
        if not _stage_already_done(state, "stage4_ideation"):
            state = state_mgr.start_stage("stage4_ideation")
            try:
                if stage_hooks.stage4_ideation is not None:
                    ledger = stage_hooks.stage4_ideation(ledger, resolved_router, bundle)
                else:
                    ledger = _run_default_stage4_ideation(
                        ledger,
                        resolved_router,
                        bundle,
                        ctx,
                        mistake_ledger,
                        model_timeout_s=model_timeout_s,
                        run_dir=run_dir,
                        single_model=use_single_model,
                        single_model_binding=single_model_binding,
                    )
            except QuotaPauseError as exc:
                return _handle_quota_pause(
                    state_mgr,
                    "stage4_ideation",
                    exc,
                    ledger,
                    run_dir,
                    mistake_ledger,
                    ctx=ctx,
                    tokens_in=ctx.tokens_in,
                    tokens_out=ctx.tokens_out,
                )
            except FailClosedAdapterError as exc:
                state = state_mgr.complete_stage(
                    "stage4_ideation",
                    exit_code=1,
                    message=str(exc),
                )
                return PipelineResult(
                    case_id=case_id,
                    run_id=state.run_id,
                    policy_mode=policy_mode,
                    compute_backend=compute_backend,
                    status=state.status,
                    run_dir=str(run_dir),
                    mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                    error_message=str(exc),
                    stages_summary=_summarize_stages(state),
                    tokens_in=ctx.tokens_in,
                    tokens_out=ctx.tokens_out,
                )
            _checkpoint_ledger(run_dir, ledger)
            _checkpoint_runtime_context(run_dir, ctx)
            state = state_mgr.complete_stage(
                "stage4_ideation",
                exit_code=0,
                message=f"Ideated/reconciled {len(ledger.actionable_hypotheses)} hypotheses",
            )

        # ------------------------------------------------------------------
        # Stage 5A: Quantitative Pharmacology & Artifact Kill-Filter
        # ------------------------------------------------------------------
        if not _stage_already_done(state, "stage5a_pharmacology"):
            state = state_mgr.start_stage("stage5a_pharmacology")
            if stage_hooks.stage5a_pharmacology is not None:
                ledger = stage_hooks.stage5a_pharmacology(ledger, bundle)
            else:
                ledger = _run_default_stage5a_pharmacology(
                    ledger,
                    bundle,
                    ctx,
                    mistake_ledger,
                    case_cfg=case_cfg,
                    run_dir=run_dir,
                )
            _checkpoint_ledger(run_dir, ledger)
            _checkpoint_runtime_context(run_dir, ctx)
            state = state_mgr.complete_stage(
                "stage5a_pharmacology",
                exit_code=0,
                message=(
                    f"Pharmacology gate complete: {len(ledger.actionable_hypotheses)} surviving, "
                    f"{len(ledger.ruled_out)} ruled_out"
                ),
            )

        live_bio_summary_path = run_dir / "state" / "live_bio_grounding_summary.json"
        if ctx.live_bio_pull and not (
            _stage_already_done(state, "stage5a_pharmacology")
            and not ctx.live_bio_audit
            and live_bio_summary_path.is_file()
        ):
            _write_live_bio_grounding_summary(run_dir, ledger, ctx)

        # Deterministically deduplicate multi-lane ruled_out[] and reconcile stale unverified NCT notes
        # against live-verified trial_cards before entering Stage 5B-6C verification.
        if ledger.ruled_out:
            all_tcs = [
                *ledger.trial_cards,
                *(tc for h in ledger.actionable_hypotheses for tc in h.trial_cards),
            ]
            cleaned_ro = deduplicate_and_reconcile_ruled_out(ledger.ruled_out, all_tcs)
            if cleaned_ro != ledger.ruled_out:
                ledger = ledger.model_copy(update={"ruled_out": cleaned_ro})
                _checkpoint_ledger(run_dir, ledger)

        # ------------------------------------------------------------------
        # Stages 5B -> 6A -> 6B -> 6C Verification & Revision Loop (max 3x)
        # ------------------------------------------------------------------
        run_open_board_dry_run = bool(
            policy_mode == CasePolicyMode.OPEN_BOARD_CASE or dry_run_triangle or publish_triangle
        )
        preflight_report: Optional[PreflightReport] = None
        cleanroom_max_rel_diff: Optional[float] = (
            ledger.preflight_report.cleanroom_max_rel_diff if ledger.preflight_report else None
        )
        if cleanroom_max_rel_diff is None and _stage_already_done(state, "stage6b_cleanroom"):
            def _cycle_sort_key(p: Path) -> tuple[int, str]:
                m_cyc = re.search(r"(\d+)$", p.stem)
                return (int(m_cyc.group(1)) if m_cyc else -1, p.name)

            cr_files = sorted(
                (run_dir / "state").glob("stage6b_cleanroom_cycle_*.json"),
                key=_cycle_sort_key,
            )
            if cr_files:
                try:
                    cr_raw = json.loads(cr_files[-1].read_text(encoding="utf-8"))
                    if isinstance(cr_raw, Mapping) and isinstance(cr_raw.get("max_rel_diff"), (int, float)):
                        cleanroom_max_rel_diff = float(cr_raw["max_rel_diff"])
                except (OSError, json.JSONDecodeError, ValueError):
                    pass
        revision_cycle = 1
        effective_source_sentences = ctx.source_sentences if ctx.source_sentences else None
        effective_faers = ctx.audited_faers if ctx.audited_faers else None
        effective_faers_drug = ", ".join(ctx.faers_drug_names) if ctx.faers_drug_names else None
        effective_draw_ref_bounds = (
            _build_unit_normalized_draw_ref_bounds(
                ctx.raw_labs, LabNormalizer(config_path=oncology_cfg_path)
            )
            if ctx.raw_labs
            else None
        )

        use_translator_router = (
            resolved_router
            if (
                (router is None and not _has_offline_replay_config(bundle) and not _is_no_network_mode())
                or bool(bundle.get("enable_channel_c_translator"))
            )
            else None
        )

        while True:
            extra_grounded_texts_6a, expected_bib_meta_6a = _build_stage6a_extra_grounded_texts(ledger, ctx)
            if extra_grounded_texts_6a:
                effective_source_sentences_6a: Optional[dict[str, dict[int, str]]] = {
                    **(
                        {str(k): dict(v) for k, v in effective_source_sentences.items()}
                        if effective_source_sentences
                        else {}
                    ),
                    "__stage2_grounded_telemetry": {
                        idx: txt for idx, txt in enumerate(extra_grounded_texts_6a, start=1)
                    },
                }
            else:
                effective_source_sentences_6a = effective_source_sentences
            # Stage 5B: Pre-Verification Draft Build (ALWAYS BEFORE Stage 6A-6C!)
            if not _stage_already_done(state, "stage5b_draft_build") or revision_cycle > 1:
                if state.stages["stage5b_draft_build"].status != "RUNNING":
                    state = state_mgr.start_stage("stage5b_draft_build")
                draft_bundle = render_draft_deliverables(
                    ledger,
                    run_dir,
                    templates_dir=templates_dir,
                    channel_c_questions=channel_c_questions,
                    bibtex_text=ctx.bibtex_text,
                    verified_bib_entries=ctx.bib_entries or None,
                    primary_condition=ctx.primary_condition or None,
                    translator_router=use_translator_router,
                    faers_rows=effective_faers,
                    faers_drug_name=effective_faers_drug,
                    imaging_comparability_hints=ctx.imaging_comparability_hints or None,
                    draw_ref_bounds=effective_draw_ref_bounds or None,
                )
                _ensure_swimmer_figure_tracked(draft_bundle, ledger, ctx)
                state = state_mgr.complete_stage(
                    "stage5b_draft_build",
                    exit_code=0,
                    message=f"Rendered Draft Channels A/B/C MD+PDF and {len(draft_bundle.figure_paths)} PNGs",
                    artifact_paths=[
                        str(p.relative_to(run_dir)) if p.is_relative_to(run_dir) else redact_text(str(p))
                        for p in (
                            *draft_bundle.markdown_paths.values(),
                            *draft_bundle.pdf_paths.values(),
                            *draft_bundle.figure_paths.values(),
                        )
                    ],
                )
            elif draft_bundle is None:
                draft_bundle = render_draft_deliverables(
                    ledger,
                    run_dir,
                    templates_dir=templates_dir,
                    channel_c_questions=channel_c_questions,
                    bibtex_text=ctx.bibtex_text,
                    verified_bib_entries=ctx.bib_entries or None,
                    primary_condition=ctx.primary_condition or None,
                    translator_router=use_translator_router,
                    faers_rows=effective_faers,
                    faers_drug_name=effective_faers_drug,
                    imaging_comparability_hints=ctx.imaging_comparability_hints or None,
                    draw_ref_bounds=effective_draw_ref_bounds or None,
                )
                _ensure_swimmer_figure_tracked(draft_bundle, ledger, ctx)

            assert draft_bundle is not None
            _write_patient_fact_sheet(draft_bundle.draft_dir, ledger, ctx)

            # Pre-check Stage 7D dry-run for OPEN_BOARD_CASE (and PRIVATE_CASE if explicitly requested)
            dry_run_passed: Optional[bool] = None
            triangle_payloads_for_6a: Optional[list[Mapping[str, Any]]] = None
            if run_open_board_dry_run:
                dry_run_result = run_triangle_dry_run(
                    ledger,
                    draft_bundle.draft_dir,
                )
                dry_run_passed = dry_run_result.passed
                triangle_payloads_for_6a = [env.payload for env in dry_run_result.envelopes]

            # Stage 6A: Deterministic Pre-Flight Gate across Channels A/B/C + rendered PDFs
            if not _stage_already_done(state, "stage6a_preflight") or revision_cycle > 1:
                state = state_mgr.start_stage("stage6a_preflight")
                report_6a = run_preflight_gate(
                    ledger,
                    draft_bundle.channel_texts,
                    pdf_paths=draft_bundle.pdf_paths,
                    ledger_writer=mistake_ledger,
                    run_id=state.run_id,
                    source_sentences=effective_source_sentences_6a,
                    csv_texts=csv_texts,
                    bibtex_text=ctx.bibtex_text,
                    expected_bib_metadata=expected_bib_meta_6a or None,
                    fda_ddi_results=ctx.fda_ddi_results or None,
                    triangle_payloads=triangle_payloads_for_6a,
                    triangle_dry_run_passed=dry_run_passed,
                    turn=revision_cycle,
                )
                if not stage6a_passed(report_6a):
                    if revision_cycle < max_revision_cycles:
                        repaired: Optional[CaseLedger] = None
                        if stage_hooks.stage6_repair is not None:
                            repaired = stage_hooks.stage6_repair(ledger, report_6a.hard_fails, revision_cycle)
                        else:
                            try:
                                repaired = _attempt_surgical_patch_repair(
                                    ledger,
                                    stage="STAGE6A_PREFLIGHT",
                                    detector="STAGE6A_PREFLIGHT",
                                    reasons=report_6a.hard_fails,
                                    router=resolved_router,
                                    bundle=bundle,
                                    mistake_ledger=mistake_ledger,
                                    timeout_s=model_timeout_s,
                                    single_model_binding=single_model_binding,
                                    ctx=ctx,
                                )
                            except QuotaPauseError as exc:
                                return _handle_quota_pause(
                                    state_mgr,
                                    "stage6a_preflight",
                                    exc,
                                    ledger,
                                    run_dir,
                                    mistake_ledger,
                                    ctx=ctx,
                                    tokens_in=ctx.tokens_in,
                                    tokens_out=ctx.tokens_out,
                                )
                            except FailClosedAdapterError as exc:
                                state = state_mgr.complete_stage(
                                    "stage6a_preflight",
                                    exit_code=1,
                                    message=str(exc),
                                )
                                return PipelineResult(
                                    case_id=case_id,
                                    run_id=state.run_id,
                                    policy_mode=policy_mode,
                                    compute_backend=compute_backend,
                                    status=state.status,
                                    run_dir=str(run_dir),
                                    draft_dir=str(draft_bundle.draft_dir),
                                    mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                                    preflight_passed=False,
                                    error_message=str(exc),
                                    stages_summary=_summarize_stages(state),
                                    tokens_in=ctx.tokens_in,
                                    tokens_out=ctx.tokens_out,
                                )
                            if repaired is None:
                                repaired = _demote_deterministic_stage6a_upstream_conflicts(
                                    ledger, report_6a.hard_fails
                                )
                        if repaired is not None:
                            ledger = repaired
                            _checkpoint_ledger(run_dir, ledger)
                            revision_cycle += 1
                            continue
                    state = state_mgr.complete_stage(
                        "stage6a_preflight",
                        exit_code=1,
                        message=f"Stage 6A failed with {len(report_6a.hard_fails)} hard fails",
                    )
                    return PipelineResult(
                        case_id=case_id,
                        run_id=state.run_id,
                        policy_mode=policy_mode,
                        compute_backend=compute_backend,
                        status=state.status,
                        run_dir=str(run_dir),
                        draft_dir=str(draft_bundle.draft_dir),
                        mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                        preflight_passed=False,
                        error_message="; ".join(report_6a.hard_fails[:5]),
                        stages_summary=_summarize_stages(state),
                        tokens_in=ctx.tokens_in,
                        tokens_out=ctx.tokens_out,
                    )
                state = state_mgr.complete_stage(
                    "stage6a_preflight",
                    exit_code=0,
                    message="Stage 6A pre-flight passed with 0 hard fails",
                )

            # Stage 6B: Blind Clean-Room Recomputator (strict <= 0.1% numeric parity; fail-closed)
            if not _stage_already_done(state, "stage6b_cleanroom") or revision_cycle > 1:
                state = state_mgr.start_stage("stage6b_cleanroom")
                cleanroom_ledger = _prepare_ledger_for_cleanroom(ledger, ctx.normalized_labs)
                effective_clinical_calculators = _resolve_stage6b_clinical_calculators(
                    ctx,
                    bundle,
                    run_dir=run_dir,
                )
                effective_response_assessments = _resolve_stage6b_response_assessments(
                    cleanroom_ledger,
                    bundle,
                )
                cleanroom_report: CleanRoomReport = run_cleanroom_recomputation(
                    cleanroom_ledger,
                    normalized_labs=ctx.normalized_labs,
                    audited_faers=effective_faers,
                    clinical_calculators=effective_clinical_calculators,
                    response_assessments=effective_response_assessments,
                )
                cleanroom_max_rel_diff = cleanroom_report.max_rel_diff
                cleanroom_artifact_path = (
                    run_dir / "state" / f"stage6b_cleanroom_cycle_{revision_cycle}.json"
                )
                atomic_write_json(
                    cleanroom_artifact_path,
                    redact_obj(cleanroom_report.model_dump(mode="json")),
                )
                cleanroom_rel = [cleanroom_artifact_path.relative_to(run_dir).as_posix()]
                if not cleanroom_report.passed:
                    fail_detail = cleanroom_report.summary or (
                        f"Stage 6B clean-room numeric drift failed: "
                        f"max_rel_diff={cleanroom_report.max_rel_diff:.6f} > 0.001"
                    )
                    mistake_ledger.record(
                        {
                            "event_id": f"cr_{uuid.uuid4().hex[:12]}",
                            "case_id": case_id,
                            "stage": "STAGE6B_CLEANROOM",
                            "model_family": (
                                single_model_binding.family.value
                                if single_model_binding is not None
                                else "deterministic"
                            ),
                            "model_slug": primary_model_slug,
                            "adapter": "deterministic_code",
                            "turn": revision_cycle,
                            "detector": "STAGE6B_CLEANROOM",
                            "taxonomy_code": "NUMERIC_DRIFT",
                            "severity": "CRITICAL",
                            "rescued_by_harness": False,
                            "verifier_reason": fail_detail[:500],
                            "bad_output_excerpt": "; ".join(
                                f"{fc.entity}.{fc.metric}: {fc.reason}"
                                for fc in cleanroom_report.failed_checks[:4]
                            )[:1000]
                            or fail_detail[:1000],
                            "tokens_wasted": 0,
                        }
                    )
                    state = state_mgr.complete_stage(
                        "stage6b_cleanroom",
                        exit_code=1,
                        message=fail_detail[:300],
                        artifact_paths=cleanroom_rel,
                    )
                    return PipelineResult(
                        case_id=case_id,
                        run_id=state.run_id,
                        policy_mode=policy_mode,
                        compute_backend=compute_backend,
                        status=state.status,
                        run_dir=str(run_dir),
                        draft_dir=str(draft_bundle.draft_dir),
                        mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                        preflight_passed=False,
                        cleanroom_max_rel_diff=cleanroom_report.max_rel_diff,
                        error_message=fail_detail,
                        stages_summary=_summarize_stages(state),
                        ingestion_summary=ingestion_summary,
                        tokens_in=ctx.tokens_in,
                        tokens_out=ctx.tokens_out,
                    )
                state = state_mgr.complete_stage(
                    "stage6b_cleanroom",
                    exit_code=0,
                    message=(
                        f"Stage 6B clean-room recomputation PASS "
                        f"(checks={cleanroom_report.checks_run}, max_rel_diff={cleanroom_report.max_rel_diff:.6f})"
                    ),
                    artifact_paths=cleanroom_rel,
                )

            # Stage 6C: Fresh-Context Blind Critic (cross-family whenever >=2 families available; single-model only when pinned)
            if not _stage_already_done(state, "stage6c_blind_critic") or revision_cycle > 1:
                state = state_mgr.start_stage("stage6c_blind_critic")
                critic_allow_same_family = bool(
                    use_single_model
                    and not (has_multiple_model_families(resolved_router) and single_model_binding is None)
                )
                critic_binding = single_model_binding if critic_allow_same_family else None
                try:
                    critic_result = run_blind_critic(
                        ledger,
                        draft_bundle.draft_dir,
                        resolved_router,
                        ledger_writer=mistake_ledger,
                        revision_cycle=revision_cycle,
                        max_revision_cycles=max_revision_cycles,
                        allow_same_family=critic_allow_same_family,
                        single_model_binding=critic_binding,
                        timeout_s=model_timeout_s,
                    )
                    if critic_result.input_tokens or critic_result.output_tokens:
                        ctx.tokens_in += int(critic_result.input_tokens)
                        ctx.tokens_out += int(critic_result.output_tokens)
                    else:
                        ctx.tokens_in += int(critic_result.tokens_used)
                    atomic_write_json(
                        run_dir / "state" / f"stage6c_blind_critic_cycle_{revision_cycle}.json",
                        redact_obj(critic_result.model_dump(mode="json")),
                    )
                except QuotaPauseError as exc:
                    return _handle_quota_pause(
                        state_mgr,
                        "stage6c_blind_critic",
                        exc,
                        ledger,
                        run_dir,
                        mistake_ledger,
                        ctx=ctx,
                        tokens_in=ctx.tokens_in,
                        tokens_out=ctx.tokens_out,
                    )
                except FailClosedAdapterError as exc:
                    state = state_mgr.complete_stage(
                        "stage6c_blind_critic",
                        exit_code=1,
                        message=str(exc),
                    )
                    return PipelineResult(
                        case_id=case_id,
                        run_id=state.run_id,
                        policy_mode=policy_mode,
                        compute_backend=compute_backend,
                        status=state.status,
                        run_dir=str(run_dir),
                        draft_dir=str(draft_bundle.draft_dir),
                        mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                        preflight_passed=False,
                        error_message=str(exc),
                        stages_summary=_summarize_stages(state),
                        tokens_in=ctx.tokens_in,
                        tokens_out=ctx.tokens_out,
                    )

                if critic_result.verdict == "REVISE":
                    defect_msgs: list[str] = []
                    for d in critic_result.defects:
                        hid_tag = f"[{d.hypothesis_id}] " if d.hypothesis_id else ""
                        patch_hint = f" Suggested surgical patch: {d.suggested_patch}" if d.suggested_patch else ""
                        defect_msgs.append(f"{hid_tag}{d.description}{patch_hint}")
                    existing_low = [m.lower() for m in defect_msgs]
                    for gap in critic_result.coverage_gaps:
                        patch_note = (
                            f" Suggested surgical patch: {gap.suggested_patch}"
                            if gap.suggested_patch
                            else ""
                        )
                        gap_msg = (
                            f"Check #7 clinical coverage gap [{gap.domain_id}] ({gap.severity}): "
                            f"{gap.chart_ambiguity}{patch_note}"
                        )
                        gap_key = gap.chart_ambiguity.strip().lower()[:40]
                        if not (bool(gap_key) and any(gap_key in m for m in existing_low)):
                            defect_msgs.append(gap_msg)
                            existing_low.append(gap_msg.lower())
                    if not defect_msgs:
                        defect_msgs = [critic_result.summary]
                    if revision_cycle < max_revision_cycles:
                        repaired = None
                        if stage_hooks.stage6_repair is not None:
                            repaired = stage_hooks.stage6_repair(ledger, defect_msgs, revision_cycle)
                        else:
                            try:
                                repaired = _attempt_surgical_patch_repair(
                                    ledger,
                                    stage="STAGE6C_BLIND_CRITIC",
                                    detector="STAGE6C_BLIND_CRITIC",
                                    reasons=defect_msgs,
                                    router=resolved_router,
                                    bundle=bundle,
                                    mistake_ledger=mistake_ledger,
                                    timeout_s=model_timeout_s,
                                    single_model_binding=single_model_binding,
                                    ctx=ctx,
                                )
                            except QuotaPauseError as exc:
                                return _handle_quota_pause(
                                    state_mgr,
                                    "stage6c_blind_critic",
                                    exc,
                                    ledger,
                                    run_dir,
                                    mistake_ledger,
                                    ctx=ctx,
                                    tokens_in=ctx.tokens_in,
                                    tokens_out=ctx.tokens_out,
                                )
                            except FailClosedAdapterError as exc:
                                state = state_mgr.complete_stage(
                                    "stage6c_blind_critic",
                                    exit_code=1,
                                    message=str(exc),
                                )
                                return PipelineResult(
                                    case_id=case_id,
                                    run_id=state.run_id,
                                    policy_mode=policy_mode,
                                    compute_backend=compute_backend,
                                    status=state.status,
                                    run_dir=str(run_dir),
                                    draft_dir=str(draft_bundle.draft_dir),
                                    mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                                    preflight_passed=False,
                                    blind_critic_verdict="REVISE",
                                    error_message=str(exc),
                                    stages_summary=_summarize_stages(state),
                                    tokens_in=ctx.tokens_in,
                                    tokens_out=ctx.tokens_out,
                                )
                        if repaired is not None:
                            ledger = repaired
                            _checkpoint_ledger(run_dir, ledger)
                            revision_cycle += 1
                            continue
                    state = state_mgr.complete_stage(
                        "stage6c_blind_critic",
                        exit_code=1,
                        message=(
                            f"Stage 6C returned REVISE with {len(critic_result.defects)} defects "
                            f"and {len(critic_result.coverage_gaps)} coverage_gaps"
                        ),
                    )
                    return PipelineResult(
                        case_id=case_id,
                        run_id=state.run_id,
                        policy_mode=policy_mode,
                        compute_backend=compute_backend,
                        status=state.status,
                        run_dir=str(run_dir),
                        draft_dir=str(draft_bundle.draft_dir),
                        mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                        preflight_passed=False,
                        blind_critic_verdict=critic_result.verdict,
                        error_message=critic_result.summary or "Stage 6C requested revision",
                        stages_summary=_summarize_stages(state),
                        tokens_in=ctx.tokens_in,
                        tokens_out=ctx.tokens_out,
                    )

                if critic_result.verdict == "ESCALATE_HUMAN":
                    state = state_mgr.complete_stage(
                        "stage6c_blind_critic",
                        exit_code=1,
                        message=(
                            f"Stage 6C escalated to human adjudication after cycle {revision_cycle} "
                            f"({len(critic_result.defects)} defects, {len(critic_result.coverage_gaps)} coverage_gaps)"
                        ),
                    )
                    state.status = "HALTED_ESCALATION"
                    state_mgr.save(state)
                    return PipelineResult(
                        case_id=case_id,
                        run_id=state.run_id,
                        policy_mode=policy_mode,
                        compute_backend=compute_backend,
                        status="HALTED_ESCALATION",
                        run_dir=str(run_dir),
                        draft_dir=str(draft_bundle.draft_dir),
                        mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                        preflight_passed=False,
                        blind_critic_verdict="ESCALATE_HUMAN",
                        error_message=critic_result.summary or "Escalated to human clinician",
                        stages_summary=_summarize_stages(state),
                        tokens_in=ctx.tokens_in,
                        tokens_out=ctx.tokens_out,
                    )

                # Stage 6C PASSED -> build final verified PreflightReport & attach to CaseLedger
                resolved_critic_mode: Literal["disjoint_family", "single_model_fresh_context"] = (
                    "single_model_fresh_context" if critic_allow_same_family else "disjoint_family"
                )
                preflight_report = run_preflight_gate(
                    ledger,
                    draft_bundle.channel_texts,
                    pdf_paths=draft_bundle.pdf_paths,
                    ledger_writer=mistake_ledger,
                    run_id=state.run_id,
                    source_sentences=effective_source_sentences_6a,
                    csv_texts=csv_texts,
                    bibtex_text=ctx.bibtex_text,
                    expected_bib_metadata=expected_bib_meta_6a or None,
                    fda_ddi_results=ctx.fda_ddi_results or None,
                    triangle_payloads=triangle_payloads_for_6a,
                    blind_critic_family=critic_result.critic_family,
                    blind_critic_verdict="PASS",
                    critic_assignment=critic_result.critic_assignment,
                    critic_mode=resolved_critic_mode,
                    triangle_dry_run_passed=dry_run_passed,
                    turn=revision_cycle,
                )
                if cleanroom_max_rel_diff is not None:
                    preflight_report = PreflightReport.model_validate(
                        {
                            **preflight_report.model_dump(),
                            "cleanroom_max_rel_diff": cleanroom_max_rel_diff,
                        }
                    )
                ledger = CaseLedger.model_validate(
                    ledger.model_copy(update={"preflight_report": preflight_report}).model_dump()
                )
                _checkpoint_ledger(run_dir, ledger)
                if not preflight_report.passed:
                    fail_summary = "; ".join(preflight_report.hard_fails[:5]) or "Final preflight gate did not pass"
                    state = state_mgr.complete_stage(
                        "stage6c_blind_critic",
                        exit_code=1,
                        message=f"Final preflight gate failed after Stage 6C PASS: {fail_summary}",
                    )
                    return PipelineResult(
                        case_id=case_id,
                        run_id=state.run_id,
                        policy_mode=policy_mode,
                        compute_backend=compute_backend,
                        status=state.status,
                        run_dir=str(run_dir),
                        draft_dir=str(draft_bundle.draft_dir),
                        mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
                        preflight_passed=False,
                        blind_critic_verdict="PASS",
                        error_message=fail_summary,
                        stages_summary=_summarize_stages(state),
                        tokens_in=ctx.tokens_in,
                        tokens_out=ctx.tokens_out,
                    )
                critic_label = (
                    f"fresh-context single-model {critic_result.critic_model_slug}"
                    if use_single_model
                    else f"disjoint family {critic_result.critic_family.value}"
                )
                state = state_mgr.complete_stage(
                    "stage6c_blind_critic",
                    exit_code=0,
                    message=(
                        f"Stage 6C PASS by {critic_label} "
                        f"(coverage_gaps={len(critic_result.coverage_gaps)})"
                    ),
                )
            break

        # ------------------------------------------------------------------
        # Stage 7: Verified Delivery & Seal (final/ + SHA256SUMS.txt)
        # ------------------------------------------------------------------
        assert draft_bundle is not None
        if not _stage_already_done(state, "stage7_seal"):
            state = state_mgr.start_stage("stage7_seal")
            sealed_delivery = seal_verified_deliverables(ledger, draft_bundle, run_dir)
            stage7_rel_artifacts = [
                str(sealed_delivery.sha256sums_path.relative_to(run_dir))
                if sealed_delivery.sha256sums_path.is_relative_to(run_dir)
                else redact_text(str(sealed_delivery.sha256sums_path))
            ]
            for vf in sealed_delivery.verified_files:
                if vf.suffix.lower() == ".png":
                    rel_vf = (
                        vf.relative_to(run_dir).as_posix()
                        if vf.is_relative_to(run_dir)
                        else redact_text(str(vf))
                    )
                    if rel_vf not in stage7_rel_artifacts:
                        stage7_rel_artifacts.append(rel_vf)
            state = state_mgr.complete_stage(
                "stage7_seal",
                exit_code=0,
                message=f"Sealed {len(sealed_delivery.file_hashes)} verified files with SHA256SUMS.txt",
                artifact_paths=stage7_rel_artifacts,
            )

        # ------------------------------------------------------------------
        # Stage 7D: Triangle Dry-Run (Default) & Human-Gated Live Publish (OPEN_BOARD_CASE ONLY)
        # ------------------------------------------------------------------
        stage7d_path_str: Optional[str] = None
        stage7d_live_path_str: Optional[str] = None
        stage7d_error_msg: Optional[str] = None
        final_preflight_passed = bool(ledger.preflight_report and ledger.preflight_report.passed)
        final_critic_verdict = (
            critic_result.verdict
            if critic_result is not None
            else (ledger.preflight_report.blind_critic_verdict if ledger.preflight_report else None)
        )
        final_cleanroom_diff = (
            cleanroom_max_rel_diff
            if cleanroom_max_rel_diff is not None
            else (ledger.preflight_report.cleanroom_max_rel_diff if ledger.preflight_report else None)
        )

        if policy_mode == CasePolicyMode.OPEN_BOARD_CASE:
            if not _stage_already_done(state, "stage7d_triangle") or publish_triangle:
                state = state_mgr.start_stage("stage7d_triangle")
                target_7d_dir = (
                    sealed_delivery.final_dir if sealed_delivery is not None else (run_dir / "final")
                )
                dry_run_result = run_triangle_dry_run(
                    ledger,
                    target_7d_dir,
                )
                stage7d_path_str = dry_run_result.output_path
                stage7d_rel_artifacts: list[str] = []
                if stage7d_path_str:
                    p7d = Path(stage7d_path_str)
                    stage7d_rel_artifacts.append(
                        p7d.relative_to(run_dir).as_posix()
                        if p7d.is_relative_to(run_dir)
                        else p7d.name
                    )

                if publish_triangle:
                    assert_triangle_publish_allowed(
                        policy_mode,
                        publish_triangle=True,
                        human_approved_token=human_approved_token,
                        allow_phase2_live=True,
                        preflight_passed=final_preflight_passed,
                        critic_verdict=final_critic_verdict,
                    )
                    if not dry_run_result.passed:
                        stage7d_error_msg = (
                            "; ".join(dry_run_result.errors[:5])
                            or "Stage 7D dry-run envelope validation failed; refused live POST"
                        )
                        state = state_mgr.complete_stage(
                            "stage7d_triangle",
                            exit_code=1,
                            message=f"Stage 7D live publish blocked by dry-run failure: {stage7d_error_msg[:220]}",
                            artifact_paths=stage7d_rel_artifacts,
                        )
                    else:
                        live_report_path = target_7d_dir / "stage7d_live_submission.json"
                        sub_state_path = run_dir / "state" / "submission_state.json"
                        tri_client_kwargs: dict[str, Any] = {
                            "policy_mode": policy_mode,
                            "publish_triangle": True,
                            "human_approved_token": human_approved_token,
                            "phase1_dry_run_only": False,
                            "allow_phase2_live": True,
                            "preflight_passed": final_preflight_passed,
                            "critic_verdict": final_critic_verdict,
                            "credential_store": CredentialStore(),
                            "state_path": sub_state_path,
                            "transport": triangle_http_transport,
                        }
                        if triangle_http_transport is not None:
                            tri_client_kwargs["sleeper"] = lambda _s: None
                        with TriangleWriteClient(**tri_client_kwargs) as tri_client:
                            live_report: LiveSubmissionReport = tri_client.publish_envelopes(
                                case_id,
                                dry_run_result.envelopes,
                                slug=str(case_cfg.get("triangle_slug") or bundle.get("triangle_slug") or case_id),
                                report_path=live_report_path,
                            )
                        stage7d_live_path_str = str(live_report_path)
                        if live_report_path.is_relative_to(run_dir):
                            stage7d_rel_artifacts.append(live_report_path.relative_to(run_dir).as_posix())
                        if sub_state_path.is_file() and sub_state_path.is_relative_to(run_dir):
                            stage7d_rel_artifacts.append(sub_state_path.relative_to(run_dir).as_posix())
                        if not live_report.passed:
                            stage7d_error_msg = (
                                "; ".join(live_report.errors[:5])
                                or "Stage 7D live submission failed"
                            )
                        state = state_mgr.complete_stage(
                            "stage7d_triangle",
                            exit_code=0 if live_report.passed else 1,
                            message=(
                                f"Stage 7D live publish {'PASS' if live_report.passed else 'FAIL'} "
                                f"(posted={live_report.posted_count}, "
                                f"skipped_dup={live_report.skipped_duplicate_count}, "
                                f"failed={live_report.failed_count})"
                            ),
                            artifact_paths=stage7d_rel_artifacts,
                        )
                else:
                    if not dry_run_result.passed:
                        stage7d_error_msg = (
                            "; ".join(dry_run_result.errors[:5])
                            or "Stage 7D dry-run envelope validation failed"
                        )
                    state = state_mgr.complete_stage(
                        "stage7d_triangle",
                        exit_code=0 if dry_run_result.passed else 1,
                        message=(
                            f"Stage 7D dry-run {'PASS' if dry_run_result.passed else 'FAIL'} "
                            f"({len(dry_run_result.envelopes)} envelopes, 0 network POSTs)"
                        ),
                        artifact_paths=stage7d_rel_artifacts,
                    )
        elif publish_triangle:
            assert_triangle_publish_allowed(
                policy_mode,
                publish_triangle=True,
                human_approved_token=human_approved_token,
                allow_phase2_live=True,
                preflight_passed=final_preflight_passed,
                critic_verdict=final_critic_verdict,
            )
        elif dry_run_triangle:
            target_7d_dir = (
                sealed_delivery.final_dir if sealed_delivery is not None else (run_dir / "final")
            )
            dry_run_result = run_triangle_dry_run(
                ledger,
                target_7d_dir,
            )
            stage7d_path_str = dry_run_result.output_path
            if not dry_run_result.passed:
                stage7d_error_msg = (
                    "; ".join(dry_run_result.errors[:5])
                    or "Stage 7D dry-run envelope validation failed"
                )

        if stage7d_error_msg:
            if not stage7d_error_msg.startswith("SEALED_PUBLISH_FAILED:"):
                stage7d_error_msg = f"SEALED_PUBLISH_FAILED: {stage7d_error_msg}"
            state.status = "FAILED"
            state_mgr.save(state)

        return PipelineResult(
            case_id=case_id,
            run_id=state.run_id,
            policy_mode=policy_mode,
            compute_backend=compute_backend,
            status=state.status,
            run_dir=str(run_dir),
            draft_dir=str(draft_bundle.draft_dir),
            final_dir=(
                str(sealed_delivery.final_dir)
                if sealed_delivery is not None
                else (str(run_dir / "final") if (run_dir / "final").is_dir() else None)
            ),
            sha256sums_path=(
                str(sealed_delivery.sha256sums_path)
                if sealed_delivery is not None
                else (
                    str(run_dir / "final" / "SHA256SUMS.txt")
                    if (run_dir / "final" / "SHA256SUMS.txt").is_file()
                    else None
                )
            ),
            stage7d_dry_run_path=stage7d_path_str,
            stage7d_live_submission_path=stage7d_live_path_str,
            mistakes_ledger_path=str(mistake_ledger.case_ledger_path(case_id)),
            preflight_passed=final_preflight_passed,
            cleanroom_max_rel_diff=final_cleanroom_diff,
            blind_critic_verdict=final_critic_verdict,
            error_message=stage7d_error_msg,
            stages_summary=_summarize_stages(state),
            ingestion_summary=ingestion_summary,
            artifacts=_build_result_artifacts(draft_bundle, sealed_delivery),
            tokens_in=ctx.tokens_in,
            tokens_out=ctx.tokens_out,
        )
