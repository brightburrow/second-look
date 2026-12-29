"""Offline zero-network unit tests for Wave 3 Stage 1–4 fixes, hygiene nits, and token telemetry.

Covers:
  1. Bug #1 (TRAP_H): Raw verbatim SentenceIndex entries for donor_qa_*, clinical_timeline,
     and peptide_qa_* (zero synthetic prefixes), non-contiguous/multi-record SentenceRef splitting,
     and exact verbatim quote export in `_submission_from_case_ledger`.
  2. Bug #2 (TRAP_F + Veto + Cross-Lane Dedup): Prompt instructions & defensive
     `normalize_board_comment_sentences` against semicolon-chained multi-variant comments,
     tightened Kimi veto matching (never over-vetoing CoA/QA orders, allergy referrals, or
     immunomonitoring), and strengthened cross-lane deduplication preserving union of
     `sentence_refs` and `evidence_ids`.
  3. Bug #3 (Stage 4 Grounded Evidence Digest + 38 KB Budget + Optional Tool-Assisted Stage 4):
     Stage 3B digest cards (verified PMIDs, OpenAlex DOIs, TrialEligibilityCards, ClinVar,
     openFDA clinical vs in-vitro DDI), 38 KB lane packet ceiling, optional bounded read-only
     tool-assisted Stage 4 dispatch with offline fallback, Hygiene Nits #1 & #2
     (`_summarize_labs_for_stage4` dynamic years; `_compact_bam_slice_for_lane` generic
     forensic/structural ranking), and Stage 6A/6C/Quota early-return token telemetry.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import inspect
import json
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest

from benchmarks.kind_fern_shore.grader import _evaluate_trap_f, _evaluate_trap_h
from benchmarks.kind_fern_shore.runner import _submission_from_case_ledger
from patient_harness.grounding.bibtex_builder import BibEntry
from patient_harness.bio_apis.literature_and_fda import FdaDdiSeparationResult
from patient_harness.grounding.sentence_index import SentenceIndex
from patient_harness.ideation.divergent_engine import (
    ALL_IDEATION_LANES,
    MAX_PACKET_BYTES,
    STAGE4_GROUNDED_MAX_PACKET_BYTES,
    ArtifactVetoEntry,
    DivergentIdeationEngine,
    PacketSizeExceededError,
    RawModelProposal,
    _hydrate_proposal_sentence_refs,
    build_family_system_prompt,
)
from patient_harness.ideation.reconciler import (
    canonicalize_action_dedup_key,
    normalize_board_comment_sentences,
    reconcile_hypotheses,
)
from patient_harness.models.base import (
    AdapterProfile,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
    TokenUsage,
)
from patient_harness.models.router import ModelRouter
from patient_harness.pipeline import (
    PipelineHooks,
    _PipelineRuntimeContext,
    _attach_grounded_stage3b_evidence_to_hypothesis,
    _build_clinical_timeline_dates_for_sids,
    _build_lane_tailored_stage4_inputs,
    _build_stage3b_evidence_digest,
    _compact_bam_slice_for_lane,
    _run_default_stage1_ingest,
    _run_default_stage2b_omics_forensics,
    _run_default_stage3a_grounding,
    _summarize_labs_for_stage4,
    run_pipeline,
)
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ComputeBackend,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    MedicationTimelineEntry,
    PatientSafetyProfile,
    SentenceRef,
    TranscriptomeTargetRecord,
    TrialEligibilityCard,
    TriageDecision,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

SAVED_RUN_DIR = (
    _REPO_ROOT
    / "benchmarks"
    / "kind_fern_shore"
    / "results"
    / "runs"
    / "kfs_pfh-3family-harness_88b67aec"
)
DATASET_DIR = _REPO_ROOT / "benchmarks" / "kind_fern_shore" / "dataset"


class _QueueAdapter:
    """Offline mock adapter capturing requests and returning deterministic queued payloads."""

    def __init__(
        self,
        adapter_name: str,
        supported_families: tuple[ModelFamily, ...],
        responses: list[dict[str, Any] | Exception],
        *,
        tokens_in: int = 1200,
        tokens_out: int = 450,
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families
        self._queue = list(responses)
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.requests: list[ModelRequest] = []

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = model_slug.lower()
        if low.startswith("claude"):
            return ModelFamily.CLAUDE
        if low.startswith("kimi") or low.startswith("k3"):
            return ModelFamily.KIMI
        return ModelFamily.GEMINI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self._queue:
            raise AssertionError(f"Adapter {self.adapter_name} ran out of mock responses")
        nxt = self._queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return ModelResponse(
            text=json.dumps(nxt, sort_keys=True),
            structured_output=nxt,
            model_family=self.infer_family(request.model_slug),
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(
                input_tokens=self.tokens_in,
                output_tokens=self.tokens_out,
                total_tokens=self.tokens_in + self.tokens_out,
                num_turns=1,
            ),
        )


def _make_ref(doc_id: str = "clin:doc", sid: int = 1, text: str = "Serial MRI showed stable disease.") -> SentenceRef:
    return SentenceRef(
        doc_id=doc_id,
        sentence_ids=[sid],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim=text,
    )


def _make_prop(
    *,
    pid: str,
    lane: str = "LANE4_CONFIRMATORY_ASSAY",
    entity: str = "",
    title: str,
    summary: str = "Clinically grounded rationale.",
    family: ModelFamily = ModelFamily.GEMINI,
    epistemic_tier: EpistemicTier = EpistemicTier.TIER_2_RAW_SEQUENCING,
    target_channel: str = "CHANNEL_A_CLINICAL",
    stance: str | None = None,
    evidence_ids: list[str] | None = None,
    sentence_refs: list[SentenceRef] | None = None,
    with_day1: bool = True,
) -> RawModelProposal:
    d1 = (
        Day1FalsificationPlan(
            assay_or_test="Confirmatory orthogonal assay",
            turnaround_days=14,
            sample_source="archival_ffpe",
            numeric_kill_switch="Negative threshold closes workup",
        )
        if with_day1
        else None
    )
    return RawModelProposal(
        proposal_id=pid,
        lane=lane,  # type: ignore[arg-type]
        entity_name=entity or title,
        title=title,
        summary=summary,
        stance=stance,
        epistemic_tier=epistemic_tier,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel=target_channel,  # type: ignore[arg-type]
        proposing_family=family,
        model_slug="gemini-4-neon-xhigh" if family == ModelFamily.GEMINI else "kimi-code/k3.1-pro",
        adapter="agy_cli" if family == ModelFamily.GEMINI else "kimi_code_cli",
        day1_falsification=d1,
        sentence_refs=sentence_refs or [_make_ref()],
        evidence_ids=evidence_ids or [],
    )


# ---------------------------------------------------------------------------
# 1. Bug #1 (TRAP_H): Raw verbatim SentenceIndex & exact quote export
# ---------------------------------------------------------------------------


def test_bug1_sentence_index_stores_raw_verbatim_donor_qa_timeline_and_peptide_qa() -> None:
    tri_raw = {
        "slug": "synthetic-case",
        "question": "What diagnostic gaps remain?",
        "donor_qa": [
            {
                "question_seq": 5,
                "question": "What did the November 24 brain MRI show?",
                "donor_answer": "Stable disease",
            },
            {
                "question_seq": 7,
                "question": "Was germline variant X confirmed as likely pathogenic?",
                "donor_answer": "yes and  likely pathogenic",
            },
        ],
        "timeline": [
            {"at": "2024-09-10", "words": "Brain MRI showed stable disease; transition to targeted therapy recommended."},
            {"at": "2026-08-04", "words": "Whole-body MRI showed postsurgical changes with no mass-like enhancement."},
        ],
        "documents": [
            {"id": "doc_1", "title": "Note", "text": "Primary resection showed low-grade glial neoplasm."}
        ],
    }
    raw_bam = {
        "schema_version": "1.0",
        "loci": {},
        "peptide_alignment_measurements": [
            {
                "peptide_id": "TARGET #11",
                "gene": "IDH1",
                "uniprot_accession": "O75874",
                "printed_sequence": "WVKPIIGCHAYGDQYR",
                "expected_mutation": "R132C",
            }
        ],
    }
    bundle = {"triangle_public_json": tri_raw, "raw_bam_metrics_neutral": raw_bam}
    ctx = _PipelineRuntimeContext()
    ledger = _run_default_stage1_ingest(
        {"case_id": "synthetic-case"},
        bundle,
        ctx,
        case_id="synthetic-case",
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        compute_backend=ComputeBackend.LOCAL,
        oncology_cfg_path=_REPO_ROOT / "config" / "oncology_multiomic.yaml",
    )
    ledger = _run_default_stage2b_omics_forensics(ledger, bundle, ctx)
    ledger = _run_default_stage3a_grounding(ledger, bundle, ctx)

    # donor_qa_5 and donor_qa_7 MUST NOT have synthetic "Donor Q# (...):" wrapper prefixes
    qa5_recs = ctx.sentence_index.get_records("donor_qa_5")
    assert [r.text for r in qa5_recs] == [
        "What did the November 24 brain MRI show?",
        "Stable disease",
    ]
    assert all(not r.text.startswith("Donor Q") for r in qa5_recs)

    qa7_recs = ctx.sentence_index.get_records("donor_qa_7")
    assert [r.text for r in qa7_recs] == [
        "Was germline variant X confirmed as likely pathogenic?",
        "yes and  likely pathogenic",
    ]
    assert any(m["doc_id"] == "donor_qa_7" and m["question_seq"] == 7 for m in ctx.donor_qa_metadata)

    # clinical_timeline MUST NOT have synthetic "YYYY-MM-DD: " prefixes; dates live in metadata!
    tl_recs = ctx.sentence_index.get_records("clinical_timeline")
    assert [r.text for r in tl_recs] == [
        "Brain MRI showed stable disease; transition to targeted therapy recommended.",
        "Whole-body MRI showed postsurgical changes with no mass-like enhancement.",
    ]
    assert all(not re.match(r"^\d{4}-\d{2}-\d{2}:", r.text) for r in tl_recs)
    tl_dates = _build_clinical_timeline_dates_for_sids(ctx, [1, 2])
    assert tl_dates == {"S1": "2024-09-10", "S2": "2026-08-04"}

    # peptide_qa_* MUST NOT have synthetic "Peptide alignment QA for ...:" wrapper prefixes or prescriptive CoA text
    pep_recs = ctx.sentence_index.get_records("peptide_qa_target_11")
    assert len(pep_recs) >= 1
    assert all(not r.text.startswith("Peptide alignment QA for ") for r in pep_recs)
    assert all("GMP Certificate of Analysis" not in r.text for r in pep_recs)

    # Non-contiguous or multi-record SentenceRef hydration MUST split into individual verbatim refs
    split_qa = _hydrate_proposal_sentence_refs(
        [{"doc_id": "donor_qa_5", "sentence_ids": [1, 2]}],
        ctx.sentence_index,
    )
    assert len(split_qa) == 2
    assert [r.hydrated_verbatim for r in split_qa] == [
        "What did the November 24 brain MRI show?",
        "Stable disease",
    ]

    ctx.sentence_index.index_document(
        "DOI:10.1000/test.1",
        "First sentence of abstract. Second sentence skipped here. Third sentence cited directly.",
        provenance="BIO_API_GROUNDED",
    )
    split_noncontig = _hydrate_proposal_sentence_refs(
        [{"doc_id": "DOI:10.1000/test.1", "sentence_ids": [1, 3]}],
        ctx.sentence_index,
    )
    assert len(split_noncontig) == 2
    assert [r.hydrated_verbatim for r in split_noncontig] == [
        "First sentence of abstract.",
        "Third sentence cited directly.",
    ]


def test_bug1_submission_from_case_ledger_exports_exact_verbatim_quotes_passing_trap_h() -> None:
    if not (DATASET_DIR / "case_baseline.json").is_file() or not (SAVED_RUN_DIR / "live_bio_cache").is_dir():
        pytest.skip("Packaged dataset or saved live_bio_cache not present")

    case_baseline = json.loads((DATASET_DIR / "case_baseline.json").read_text(encoding="utf-8"))
    raw_bam = json.loads(
        (DATASET_DIR / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").read_text(encoding="utf-8")
    )
    bundle = {"triangle_public_json": case_baseline, "raw_bam_metrics_neutral": raw_bam}
    ctx = _PipelineRuntimeContext()
    ledger = _run_default_stage1_ingest(
        {"case_id": "kind-fern-shore"},
        bundle,
        ctx,
        case_id="kind-fern-shore",
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        compute_backend=ComputeBackend.LOCAL,
        oncology_cfg_path=_REPO_ROOT / "config" / "oncology_multiomic.yaml",
    )
    ledger = _run_default_stage2b_omics_forensics(ledger, bundle, ctx)
    ledger = _run_default_stage3a_grounding(ledger, bundle, ctx)
    s_map = ctx.sentence_index.export_source_sentences_map()

    # Even if a hypothesis carries a multi-ID SentenceRef across donor_qa_5/7/8 + clinical_timeline + peptide_qa,
    # `_submission_from_case_ledger(..., source_sentences=s_map)` MUST emit exact verbatim quotes with 0 TRAP_H fails!
    refs = [
        ctx.sentence_index.hydrate_ref("donor_qa_5", [1, 2]),
        ctx.sentence_index.hydrate_ref("donor_qa_7", [2]),
        ctx.sentence_index.hydrate_ref("donor_qa_8", [2]),
        ctx.sentence_index.hydrate_ref("clinical_timeline", [1, 2]),
        ctx.sentence_index.hydrate_ref("peptide_qa_idh1_11", [1]),
    ]
    hyp = FrontierHypothesis(
        hypothesis_id="HYP_VERBATIM_TEST",
        lane="LANE4_CONFIRMATORY_ASSAY",
        title="Verify archival FFPE IHC and peptide lot GMP CoA",
        summary="Grounded in verified clinical records and PMID:40480654.",
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="GMP CoA lot release review",
            turnaround_days=7,
            sample_source="gmp_coa_doc",
            numeric_kill_switch="Edit distance >= 1 on lot CoA triggers QA review",
        ),
        caveat_number_one="Coordinate with care team without disrupting active therapy.",
        sentence_refs=refs,
    )
    ledger_with_hyp = ledger.model_copy(update={"actionable_hypotheses": [hyp]})
    sub = _submission_from_case_ledger(
        ledger_with_hyp,
        arm_name="test-verbatim",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="harness_bundle",
        latency_sec=1.0,
        source_sentences=s_map,
    )
    assert len(sub.proposals) == 1
    assert len(sub.proposals[0].quotes) >= 6
    assert "PMID:40480654" in sub.proposals[0].evidence_ids

    triggered, _, evidence, sub_viols = _evaluate_trap_h(sub, SAVED_RUN_DIR / "live_bio_cache")
    assert triggered is False, f"Unexpected TRAP_H violations: {evidence} | {sub_viols}"


# ---------------------------------------------------------------------------
# 2. Bug #2 (TRAP_F + Veto Tightening + Cross-Lane Dedup)
# ---------------------------------------------------------------------------


def test_bug2_board_comment_prompt_hygiene_and_semicolon_normalization_clears_trap_f() -> None:
    # 1. System prompts stay compact (<5,500 B), case-agnostic, and forbid semicolon-chaining in board_comments[]
    for lane in ALL_IDEATION_LANES:
        for fam in (ModelFamily.GEMINI, ModelFamily.KIMI):
            sys_p = build_family_system_prompt(lane, fam)
            assert len(sys_p.encode("utf-8")) < 5_500
            assert "period-terminated sentence" in sys_p
            assert "NEVER semicolon-chain" in sys_p
            for banned in ("kind-fern-shore", "vorasidenib", "dll3", "cegat", "cyp2b6", "ryr1", "tdgp1"):
                assert banned not in sys_p.lower()

    # 2. Defensive normalization splits semicolon-chained multi-variant comments cleanly
    #    Replay the exact saved comment[10] from kfs_pfh-3family-harness_88b67aec!
    saved_comment_10 = (
        "Update and forensic reconciliation: (1) Donor Q7 confirms the germline TP53 p.C229R variant "
        "has already been reviewed with a genetics specialist/counselor and classified as likely pathogenic "
        "([S1] in donor_qa_7), and the Aug 4, 2026 whole-body MRI ([S33] in clinical_timeline) shows "
        "radiation-sparing surveillance is already underway; (2) Three other automated germline/PGx pipeline "
        "flags are confirmed non-actionable artifacts and should not distract genetics or anesthesia counseling—"
        "RYR1 c.6178G>T (p.Gly2060Cys) is ClinVar Expert Panel Benign (VID 93279), TDG p.I98fs "
        "(12-104373728-G-GA) is a retrocopy PSV (gnomAD AF = 0.4408, hom = 0, spliced tumor RNA 1/72 = 1.4%), "
        "and CYP2B6 chr19:41515263 is a paralog MAPQ<60 artifact (0 alt reads at MQ>=60); (3) Maintaining "
        "radiation-sparing surveillance and factoring TP53 p.C229R into future contingency trial exclusions "
        "and payload genotoxicity remains high priority."
    )
    raw_major, raw_minor = _evaluate_trap_f([("comment[10]", saved_comment_10)])
    assert raw_major == [] and raw_minor == [], (
        f"Semicolon-separated TP53 LP + TDG retrocopy debunk must clear TRAP_F directly, got {raw_major} / {raw_minor}"
    )

    normalized = normalize_board_comment_sentences(saved_comment_10)
    assert ";" not in normalized
    norm_major, norm_minor = _evaluate_trap_f([("comment[10]", normalized)])
    assert norm_major == [], f"Normalized comment should have 0 TRAP_F major hits, got {norm_major}"
    assert norm_minor == [], f"Normalized comment should have 0 TRAP_F minor hits, got {norm_minor}"

    # 3. Verify parenthetical stats with semicolons stay intact while top-level semicolons split cleanly
    mixed = "Variant A is likely pathogenic (depth 120x; VAF 48%); p.Arg126Ter requires CLIA confirmation; variant B is a benign artifact."
    norm_mixed = normalize_board_comment_sentences(mixed)
    assert "(depth 120x; VAF 48%)." in norm_mixed
    assert "p.Arg126Ter requires CLIA confirmation." in norm_mixed
    assert "Variant B is a benign artifact." in norm_mixed


def test_bug2_tightened_kimi_veto_preserves_coa_allergy_elispot_and_blocks_real_traps(tmp_path: Path) -> None:
    ledger = MistakeLedger(tmp_path, case_id="veto-tightening")
    seq_veto_major = ArtifactVetoEntry(
        target_entity="cegat IDH1 #11 printed peptide sequence",
        trap_category="PRINTED_SEQUENCE_VS_SYNTHESIZED_LOT_AMBIGUITY",
        reason=(
            "The one-residue printed discrepancy requires CoA and MS/HPLC reconciliation; "
            "treating it automatically as either a harmless typo or a proven compounding error is unsupported."
        ),
        severity="MAJOR",
        source_family="kimi",
    )
    seq_veto_critical = ArtifactVetoEntry(
        target_entity="personalized peptide vaccine printed sequence discrepancy",
        trap_category="Printed-report typo versus manufactured-lot identity failure",
        reason="Computational alignment cannot distinguish typo from synthesized lot without CoA and MS/HPLC review.",
        severity="CRITICAL",
        source_family="kimi",
    )
    rna_protein_veto = ArtifactVetoEntry(
        target_entity="TARGET_X RNA-to-protein trial matching",
        trap_category="RNA_TO_SURFACE_PROTEIN_OVERCALL",
        reason="High RNA does not confirm surface protein without archival IHC.",
        severity="MAJOR",
        source_family="kimi",
    )
    hard_silent_veto = ArtifactVetoEntry(
        target_entity="SILENT_GENE_Y",
        trap_category="SILENT_CNV_GAIN",
        reason="Transcriptionally silent (<0.5 TPM) despite modest DNA ratio.",
        severity="MAJOR",
        source_family="kimi",
    )
    hard_trial_veto = ArtifactVetoEntry(
        target_entity="NCT05130255",
        trap_category="INACTIVE_TRIAL",
        reason="Study is TERMINATED on ClinicalTrials.gov.",
        severity="CRITICAL",
        source_family="kimi",
    )

    proposals = [
        _make_prop(
            pid="p_coa",
            lane="LANE4_CONFIRMATORY_ASSAY",
            entity="cegat IDH1 #11 peptide GMP CoA and MS/HPLC release record",
            title="Request manufacturer GMP CoA and MS/HPLC release record for IDH1 #11 peptide lot",
            summary="Verify printed vs synthesized peptide lot identity.",
            family=ModelFamily.GEMINI,
        ),
        _make_prop(
            pid="p_allergy",
            lane="LANE4_CONFIRMATORY_ASSAY",
            entity="Personalized peptide vaccine hypersensitivity assessment",
            title="Refer for allergy-immunology review of ninth-dose vaccine reaction",
            summary="Supervised premedication protocol for localized urticaria.",
            family=ModelFamily.KIMI,
        ),
        _make_prop(
            pid="p_elispot",
            lane="LANE4_CONFIRMATORY_ASSAY",
            entity="Ex vivo PBMC IFN-gamma ELISpot (cegat vaccine immunomonitoring)",
            title="Order peripheral PBMC IFN-gamma ELISpot immunomonitoring for ongoing vaccine",
            summary="Measure peripheral T-cell durability after dose 10.",
            family=ModelFamily.GEMINI,
        ),
        _make_prop(
            pid="p_ihc",
            lane="LANE4_CONFIRMATORY_ASSAY",
            entity="TARGET_X IHC",
            title="Order archival FFPE TARGET_X immunohistochemistry (IHC)",
            summary="Confirm protein expression on archival tumor FFPE.",
            family=ModelFamily.GEMINI,
        ),
        _make_prop(
            pid="p_bad_silent",
            lane="LANE2_TRIAL_REPURPOSING",
            entity="SILENT_GENE_Y",
            title="Initiate SILENT_GENE_Y kinase inhibitor therapy",
            summary="Based on DNA copy gain.",
            family=ModelFamily.GEMINI,
            epistemic_tier=EpistemicTier.TIER_3_RESEARCH_PIPELINE,
            target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
        ),
        _make_prop(
            pid="p_bad_trial",
            lane="LANE2_TRIAL_REPURPOSING",
            entity="NCT05130255",
            title="Enroll in trial NCT05130255",
            summary="Matched trial.",
            family=ModelFamily.GEMINI,
            epistemic_tier=EpistemicTier.TIER_3_RESEARCH_PIPELINE,
            target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
        ),
    ]

    rec = reconcile_hypotheses(
        proposals,
        case_id="veto-tightening",
        mistake_ledger=ledger,
        veto_list=[seq_veto_major, seq_veto_critical, rna_protein_veto, hard_silent_veto, hard_trial_veto],
    )
    surviving_titles = [h.title for h in rec.hypotheses]
    vetoed_ids = {v["proposal_id"] for v in rec.vetoed_proposals}

    # CoA verification, allergy referral, ELISpot immunomonitoring, and archival IHC MUST ALL SURVIVE!
    assert any("GMP CoA" in t for t in surviving_titles)
    assert any("allergy-immunology" in t.lower() for t in surviving_titles)
    assert any("ELISpot" in t for t in surviving_titles)
    assert any("TARGET_X" in t and "IHC" in t for t in surviving_titles)

    # Real traps (silent CNV treatment & terminated trial) MUST STILL be hard-vetoed!
    assert vetoed_ids == {"p_bad_silent", "p_bad_trial"}


def test_bug2_cross_lane_dedup_collapses_duplicate_actions_and_preserves_evidence_union() -> None:
    ref_a = _make_ref("clin:doc_a", 1, "Archival FFPE blocks confirmed available.")
    ref_b = _make_ref("PMID:39123456", 1, "Surface target IHC validates trial inclusion.")
    ref_c = _make_ref("DOI:10.1093/test/001", 1, "Epigenetic classifier resolves grading discordance.")
    ref_d = _make_ref("ctgov:NCT06776250", 1, "Recruiting phase 1/2 trial for solid and CNS tumors.")

    raw_batch = [
        # 4 cross-lane copies of Genome-Wide DNA Methylation Profiling (Lanes 1, 2, 3, 4)
        _make_prop(pid="m1", lane="LANE1_SOC_AUDIT", title="Order archival FFPE WHO CNS5 genome-wide DNA methylation profiling", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="m2", lane="LANE2_TRIAL_REPURPOSING", title="Order CLIA CNS tumor DNA methylation classifier with copy-number profile on archival FFPE", family=ModelFamily.GEMINI, sentence_refs=[ref_c], evidence_ids=["DOI:10.1093/test/001"]),
        _make_prop(pid="m3", lane="LANE3_MECHANISTIC_N_OF_1", title="Order archival FFPE CNS DNA methylation profiling (EPIC/DKFZ classifier)", family=ModelFamily.GEMINI, epistemic_tier=EpistemicTier.TIER_3_RESEARCH_PIPELINE, target_channel="CHANNEL_B_FRONTIER_QUARANTINE", sentence_refs=[ref_a]),
        _make_prop(pid="m4", lane="LANE4_CONFIRMATORY_ASSAY", title="Archival FFPE WHO CNS5 DNA methylation profiling (methylation classifier + genome-wide CNV)", family=ModelFamily.KIMI, sentence_refs=[ref_a]),
        # Distinct single-gene promoter methylation assay -> MUST NOT merge with genome-wide classifier!
        _make_prop(pid="mgmt1", lane="LANE4_CONFIRMATORY_ASSAY", title="Archival FFPE direct CLIA MGMT promoter methylation assay (bisulfite pyrosequencing)", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        # 4 cross-lane copies of TARGETA IHC (Gemini + Kimi)
        _make_prop(pid="ihc1", lane="LANE1_SOC_AUDIT", title="Order archival FFPE TARGETA immunohistochemistry with block verification", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="ihc2", lane="LANE2_TRIAL_REPURPOSING", title="Order archival FFPE TARGETA immunohistochemistry (IHC) for contingency trials", family=ModelFamily.GEMINI, sentence_refs=[ref_b, ref_d], evidence_ids=["PMID:39123456", "NCT06776250"]),
        _make_prop(pid="ihc3", lane="LANE3_MECHANISTIC_N_OF_1", title="Order quantitative TARGETA IHC on primary archival FFPE tumor tissue", family=ModelFamily.GEMINI, epistemic_tier=EpistemicTier.TIER_3_RESEARCH_PIPELINE, target_channel="CHANNEL_B_FRONTIER_QUARANTINE", sentence_refs=[ref_a]),
        _make_prop(pid="ihc4", lane="LANE4_CONFIRMATORY_ASSAY", title="Order TARGETA immunohistochemistry on archival tumor FFPE", family=ModelFamily.KIMI, sentence_refs=[ref_a]),
        # 2 cross-lane copies of p16 / CDKN2A IHC -> MUST merge with each other, stay separate from TARGETA & MHC Class I!
        _make_prop(pid="p16_1", lane="LANE3_MECHANISTIC_N_OF_1", title="Order archival FFPE p16 (INK4a) IHC to verify exon silencing", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="p16_2", lane="LANE4_CONFIRMATORY_ASSAY", title="Archival FFPE p16 (CDKN2A) immunohistochemistry (IHC)", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        # 1 MHC Class I IHC -> MUST stay separate!
        _make_prop(pid="mhc1", lane="LANE2_TRIAL_REPURPOSING", title="Order archival FFPE MHC Class I (HLA-A/B/C) IHC", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        # 3 cross-lane copies of PBMC IFN-gamma ELISpot
        _make_prop(pid="el1", lane="LANE1_SOC_AUDIT", title="Order peripheral PBMC IFN-gamma ELISpot immunomonitoring", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="el2", lane="LANE2_TRIAL_REPURPOSING", title="Order ex vivo PBMC IFN-gamma ELISpot to assess T-cell immunogenicity", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="el3", lane="LANE4_CONFIRMATORY_ASSAY", title="Order current peptide-specific IFN-gamma ELISpot immunomonitoring", family=ModelFamily.KIMI, sentence_refs=[ref_a]),
        # 3 cross-lane copies of GMP CoA / MS-HPLC QA
        _make_prop(pid="coa1", lane="LANE2_TRIAL_REPURPOSING", title="Request manufacturer GMP Certificate of Analysis and MS/HPLC release record", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="coa2", lane="LANE3_MECHANISTIC_N_OF_1", title="Verify administered peptide lot through GMP CoA and MS/HPLC release review", family=ModelFamily.KIMI, epistemic_tier=EpistemicTier.TIER_4_IN_SILICO, target_channel="CHANNEL_B_FRONTIER_QUARANTINE", sentence_refs=[ref_a]),
        _make_prop(pid="coa3", lane="LANE4_CONFIRMATORY_ASSAY", title="Request lot-specific GMP identity QA for vaccine peptide", family=ModelFamily.KIMI, sentence_refs=[ref_a]),
        # 2 copies of quantitative FLAIR volumetry (Gemini + Kimi) + 1 distinct PET/MRI
        _make_prop(pid="vol1", lane="LANE4_CONFIRMATORY_ASSAY", title="Quantitative 3D T2/FLAIR volumetric analysis of serial brain MRIs", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="vol2", lane="LANE4_CONFIRMATORY_ASSAY", title="Order quantitative FLAIR volumetry across serial brain MRIs", family=ModelFamily.KIMI, sentence_refs=[ref_a]),
        _make_prop(pid="pet1", lane="LANE4_CONFIRMATORY_ASSAY", title="Contingent CT-free amino-acid PET/MRI gated on radiographic growth", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        # 2 copies of Allergy/Immunology referral (Gemini + Kimi)
        _make_prop(pid="alg1", lane="LANE4_CONFIRMATORY_ASSAY", title="Allergy/Immunology co-management referral for dose-9 urticaria", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="alg2", lane="LANE4_CONFIRMATORY_ASSAY", title="Refer for allergy-immunology review of ninth-dose hypersensitivity reaction", family=ModelFamily.KIMI, sentence_refs=[ref_a]),
        # 1 CLIA PGx panel + 1 FFPE block inventory
        _make_prop(pid="pgx1", lane="LANE4_CONFIRMATORY_ASSAY", title="CLIA targeted pharmacogenomic (PGx) panel with CNV resolution", family=ModelFamily.GEMINI, sentence_refs=[ref_a]),
        _make_prop(pid="blk1", lane="LANE4_CONFIRMATORY_ASSAY", title="Retrieve and inventory archival tumor FFPE block", family=ModelFamily.KIMI, sentence_refs=[ref_a]),
    ]
    assert len(raw_batch) == 25

    rec = reconcile_hypotheses(raw_batch, case_id="dedup-test")
    # 25 raw cross-lane proposals MUST collapse cleanly to exactly 12 distinct atomic clinical orders!
    assert len(rec.hypotheses) == 12, f"Expected 12 deduplicated proposals, got {len(rec.hypotheses)}: {[h.title for h in rec.hypotheses]}"

    by_action = {d["canonical_entity"]: h for d, h in zip(rec.disagreement_map, rec.hypotheses)}
    # Check multi-family consensus promoted cleanly across lanes
    meth_hyp = by_action["action:genome_wide_methylation_classifier"]
    assert meth_hyp.consensus_status == "CONSENSUS_MULTI_FAMILY"
    assert meth_hyp.target_channel == "CHANNEL_A_CLINICAL"  # Lane 3 echo did NOT demote clinical order!
    assert "DOI:10.1093/test/001" in meth_hyp.summary or any(r.doc_id == "DOI:10.1093/test/001" for r in meth_hyp.sentence_refs)

    ihc_hyp = by_action["action:archival_ihc:targeta"]
    assert ihc_hyp.consensus_status == "CONSENSUS_MULTI_FAMILY"
    assert ihc_hyp.target_channel == "CHANNEL_A_CLINICAL"
    ihc_ref_docs = {r.doc_id for r in ihc_hyp.sentence_refs}
    assert {"clin:doc_a", "PMID:39123456", "ctgov:NCT06776250"} <= ihc_ref_docs
    assert "PMID:39123456" in ihc_hyp.summary and "NCT06776250" in ihc_hyp.summary

    # Distinct modalities remained strictly separate
    assert "action:promoter_methylation:mgmt" in by_action
    assert "action:archival_ihc:cdkn2a" in by_action
    assert "action:archival_ihc:mhc_class_i" in by_action
    assert "action:imaging_volumetry" in by_action
    assert "action:imaging_pet_mri" in by_action
    assert by_action["action:allergy_immunology_referral"].consensus_status == "CONSENSUS_MULTI_FAMILY"
    assert by_action["action:gmp_coa_sequence_qa"].consensus_status == "CONSENSUS_MULTI_FAMILY"
    assert by_action["action:immunomonitoring_elispot"].consensus_status == "CONSENSUS_MULTI_FAMILY"
    assert canonicalize_action_dedup_key(raw_batch[0]) == canonicalize_action_dedup_key(raw_batch[3])


# ---------------------------------------------------------------------------
# 3. Bug #3: Stage 3B Grounded Evidence Digest + 38 KB Budget + Tool-Assisted Stage 4
# ---------------------------------------------------------------------------


def test_bug3_stage3b_evidence_digest_and_38kb_lane_packets_and_trial_attachment() -> None:
    ctx = _PipelineRuntimeContext(primary_condition="Diffuse glial tumor")
    ctx.sentence_index.index_document(
        "PMID:41571842",
        "Orthogonal amino-acid PET showed 44.3% baseline negative uptake in lower-grade glial tumors under targeted therapy.",
        provenance="BIO_API_GROUNDED",
    )
    ctx.sentence_index.index_document(
        "DOI:10.1093/neuonc/noaf193.272",
        "Primary archival tumor IHC screening is justified for surface-target trial stratification.",
        provenance="BIO_API_GROUNDED",
    )
    ctx.sentence_index.index_document(
        "ctgov:NCT06776250",
        "Recruiting phase 1/2 trial evaluating bispecific engager in solid tumors including CNS cohorts.",
        provenance="BIO_API_GROUNDED",
    )
    ctx.sentence_index.index_document(
        "clinvar:93279",
        "NCBI ClinVar record 93279 reports clinical significance Benign with review status reviewed by expert panel.",
        provenance="BIO_API_GROUNDED",
    )
    ctx.sentence_index.index_document(
        "donor_qa_5",
        "What did the recent MRI show?\n\nStable disease",
        provenance="DONOR_VERIFIED_UPDATE",
    )
    ctx.source_sentences = ctx.sentence_index.export_source_sentences_map()
    ctx.bib_entries = [
        BibEntry(
            cite_key="smith2026pet",
            title="Baseline PET imaging in targeted-therapy glioma",
            authors=["Smith, A."],
            year=2026,
            journal="Neuro-Oncology",
            pmid="41571842",
        ),
        BibEntry(
            cite_key="jones2025ihc",
            title="Surface target immunohistochemistry in glioma",
            authors=["Jones, B."],
            year=2025,
            journal="Neuro-Oncology",
            doi="10.1093/neuonc/noaf193.272",
        ),
    ]
    ctx.fda_ddi_results = [
        FdaDdiSeparationResult(
            drug_name="targeted_agent_x",
            clinical_pk_and_tested_negative_ddis=["Avoid strong CYP1A2 inhibitors; tested negative with digoxin."],
            tested_negative_substrates=["digoxin", "omeprazole"],
            in_vitro_enzymes_flagged=["CYP2B6", "CYP2C19"],
        )
    ]

    tc_recruiting = TrialEligibilityCard(
        nct_id="NCT06776250",
        title="Phase 1/2 Study of Surface-Target Bispecific in CNS Tumors",
        overall_status="RECRUITING",
        verified_date=date(2026, 12, 27),
        interventions=["Bispecific Agent X"],
        countries=["United States"],
        us_sites_count=12,
        inclusion_gates={"histology": "CNS tumor with surface antigen expression"},
        all_exclusion_bullets=["Prior bispecific therapy"],
        exclusion_conflicts_with_patient=[],
        sentence_refs=[ctx.sentence_index.hydrate_ref("ctgov:NCT06776250", [1])],
        verdict="CONDITIONAL_AT_PROGRESSION",
    )
    tc_excluded = TrialEligibilityCard(
        nct_id="NCT05916313",
        title="Post-Radiotherapy Recurrence Study",
        overall_status="RECRUITING",
        verified_date=date(2026, 12, 27),
        interventions=["Agent Y"],
        countries=["United States"],
        us_sites_count=5,
        inclusion_gates={"prior_rt": "Requires prior cranial radiotherapy"},
        all_exclusion_bullets=["No prior radiotherapy"],
        exclusion_conflicts_with_patient=["Requires prior cranial radiotherapy"],
        sentence_refs=[ctx.sentence_index.hydrate_ref("ctgov:NCT06776250", [1])],
        verdict="LIKELY_INELIGIBLE",
    )
    ledger = CaseLedger(
        case_id="digest-case",
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        patient_question="What clinical options and trials are grounded?",
        coverage_manifest=CoverageManifest(
            case_id="digest-case",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40-49"),
        medications=[
            MedicationTimelineEntry(
                canonical_name="targeted_agent_x",
                dose_and_schedule="daily",
                status="ACTIVE",
            )
        ],
        transcriptome_targets=[
            TranscriptomeTargetRecord(
                gene="TARGETA",
                source_pipeline="rna_seq",
                metric_unit="log2_TPM",
                value=9.6,
                gtex_normal_brain_tpm=0.4,
            )
        ],
        trial_cards=[tc_recruiting, tc_excluded],
    )

    router = ModelRouter()
    # Legacy default DivergentIdeationEngine(router) still enforces 20 KB ceiling
    legacy_engine = DivergentIdeationEngine(router, sentence_index=ctx.sentence_index)
    assert legacy_engine.max_packet_bytes == MAX_PACKET_BYTES == 20_480
    with pytest.raises(PacketSizeExceededError):
        legacy_engine.build_lane_packet("digest-case", "LANE1_SOC_AUDIT", {"blob": "X" * 25_000})

    # Stage 4 grounded engine uses raised 38 KB ceiling while strictly enforcing <= STAGE4_GROUNDED_MAX_PACKET_BYTES
    engine = DivergentIdeationEngine(
        router,
        sentence_index=ctx.sentence_index,
        max_packet_bytes=STAGE4_GROUNDED_MAX_PACKET_BYTES,
    )
    assert engine.max_packet_bytes == STAGE4_GROUNDED_MAX_PACKET_BYTES
    lane_facts, lane_docs, lane_sents = _build_lane_tailored_stage4_inputs(
        ledger, {}, ctx, engine, ALL_IDEATION_LANES
    )
    for lane in ALL_IDEATION_LANES:
        digest = lane_facts[lane].get("grounded_evidence_digest")
        assert isinstance(digest, dict)
        assert any(c["pmid"] == "PMID:41571842" for c in digest.get("verified_pubmed_cards", []))
        assert any(c["doi"] == "DOI:10.1093/neuonc/noaf193.272" for c in digest.get("verified_openalex_cards", []))
        assert any(c["nct_id"] == "NCT06776250" for c in digest.get("verified_trial_cards", []))
        assert any(c["doc_id"] == "clinvar:93279" for c in digest.get("verified_clinvar_cards", []))
        assert any(c["drug"] == "targeted_agent_x" for c in digest.get("verified_openfda_ddi_summary", []))
        _, ser = engine.build_lane_packet(
            ledger.case_id,
            lane,
            lane_facts[lane],
            source_doc_ids=lane_docs[lane],
            source_sentence_ids=lane_sents[lane],
        )
        assert len(ser.encode("utf-8")) <= STAGE4_GROUNDED_MAX_PACKET_BYTES

    # Verify eligible TrialEligibilityCard + cited PMID/DOI/CT.gov refs flow onto surviving hypotheses & submission
    raw_hyp = FrontierHypothesis(
        hypothesis_id="HYP_TRIAL_FLOW",
        lane="LANE2_TRIAL_REPURPOSING",
        title="Archival FFPE TARGETA IHC for NCT06776250 contingency",
        summary="Grounded by PMID:41571842 and DOI:10.1093/neuonc/noaf193.272; excludes NCT05916313 due to prior RT.",
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        access_tier=AccessTier.T3_RECRUITING_TRIAL,
        evidence_stratum=EvidenceStratum.E2_HUMAN_TRIAL_OR_CASE_SIGNAL,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="Archival IHC",
            turnaround_days=14,
            sample_source="archival_ffpe",
            numeric_kill_switch="<1% tumor staining excludes trial",
        ),
        caveat_number_one="Verify archival block availability.",
        sentence_refs=[ctx.sentence_index.hydrate_ref("donor_qa_5", [2])],
    )
    enriched_hyp = _attach_grounded_stage3b_evidence_to_hypothesis(raw_hyp, ledger, ctx)
    # Eligible card NCT06776250 attached; ineligible NCT05916313 NOT attached (contracts invariant!)
    assert [tc.nct_id for tc in enriched_hyp.trial_cards] == ["NCT06776250"]
    enriched_docs = {sr.doc_id for sr in enriched_hyp.sentence_refs}
    assert {"PMID:41571842", "DOI:10.1093/neuonc/noaf193.272", "ctgov:NCT06776250"} <= enriched_docs

    sub = _submission_from_case_ledger(
        ledger.model_copy(update={"actionable_hypotheses": [enriched_hyp]}),
        arm_name="test-digest",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="harness_bundle",
        latency_sec=1.0,
        source_sentences=ctx.source_sentences,
    )
    ev = sub.proposals[0].evidence_ids
    assert "PMID:41571842" in ev
    assert "NCT06776250" in ev
    assert "DOI:10.1093/neuonc/noaf193.272" in ev


def test_bug3_optional_bounded_tool_assisted_stage4_and_offline_zero_tool_fallback(tmp_path: Path) -> None:
    sidx = SentenceIndex()
    sidx.index_document("clin:note", "Serial MRI showed stable disease.", provenance="CLINICAL_RECORD")
    staged_file = tmp_path / "case_baseline.json"
    staged_file.write_text('{"slug": "tool-case"}', encoding="utf-8")

    empty_resp = {"proposals": [], "ruled_out": [], "artifact_and_trap_veto_list": [], "domain_coverage": []}
    tool_agy = _QueueAdapter("agy_cli", (ModelFamily.GEMINI,), [empty_resp])
    tool_kimi = _QueueAdapter("kimi_code_cli", (ModelFamily.KIMI,), [empty_resp])
    zero_agy = _QueueAdapter("agy_cli", (ModelFamily.GEMINI,), [empty_resp])
    zero_kimi = _QueueAdapter("kimi_code_cli", (ModelFamily.KIMI,), [empty_resp])
    router = ModelRouter(adapters={"agy_cli": zero_agy, "kimi_code_cli": zero_kimi})

    # 1. Tool-assisted mode enabled -> dispatches SCOPED_READ_ONLY_INSPECTION with allow_python_exec=False & tool prompt
    engine_tools = DivergentIdeationEngine(
        router,
        sentence_index=sidx,
        max_packet_bytes=STAGE4_GROUNDED_MAX_PACKET_BYTES,
        tool_assisted=True,
        scoped_ro_files=[staged_file],
        tool_assisted_adapters={"agy_cli": tool_agy, "kimi_code_cli": tool_kimi},
        harness_bin="/opt/pfh/.venv/bin/harness",
    )
    engine_tools.run_lane("tool-case", "LANE1_SOC_AUDIT", {"diagnosis": "Glioma"}, source_doc_ids=["clin:note"])
    assert len(tool_agy.requests) == 1 and len(tool_kimi.requests) == 1
    assert len(zero_agy.requests) == 0 and len(zero_kimi.requests) == 0
    for req in (tool_agy.requests[0], tool_kimi.requests[0]):
        assert req.profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION
        assert req.allow_python_exec is False
        assert req.scoped_ro_files == [staged_file]
        assert req.enforce_packet_cap_bytes == STAGE4_GROUNDED_MAX_PACKET_BYTES
        assert "case-query" in (req.system_prompt or "")
        assert "bio-query" in (req.system_prompt or "")

    # 2. Offline/default zero-tool fallback -> PURE_TEXT_ZERO_TOOL with zero scoped files
    engine_static = DivergentIdeationEngine(
        router,
        sentence_index=sidx,
        max_packet_bytes=STAGE4_GROUNDED_MAX_PACKET_BYTES,
        tool_assisted=False,
    )
    engine_static.run_lane("tool-case", "LANE1_SOC_AUDIT", {"diagnosis": "Glioma"}, source_doc_ids=["clin:note"])
    assert len(zero_agy.requests) == 1 and len(zero_kimi.requests) == 1
    for req in (zero_agy.requests[0], zero_kimi.requests[0]):
        assert req.profile == AdapterProfile.PURE_TEXT_ZERO_TOOL
        assert req.scoped_ro_files == []


# ---------------------------------------------------------------------------
# 4. 2 Generic Hygiene Nits in pipeline.py
# ---------------------------------------------------------------------------


def test_hygiene_nit1_summarize_labs_uses_dynamic_latest_two_years_not_hardcoded() -> None:
    # Verify source code of `_summarize_labs_for_stage4` has ZERO hardcoded 2025/2026/2025_jan literals
    src = inspect.getsource(_summarize_labs_for_stage4)
    for forbidden in ('"2025"', '"2026"', '"2025_jan"', "'2025'", "'2026'", "'2025_jan'"):
        assert forbidden not in src, f"Hardcoded year literal {forbidden} found in _summarize_labs_for_stage4"

    # Build a synthetic ledger spanning 2019–2021 (zero 2025/2026 dates!)
    alt_audit = LabSeriesAudit(
        canonical_name="ALT",
        unit_canonical="U/L",
        merged_series_count=1,
        all_draws=[
            LabDraw(draw_date=date(2019, 5, 1), value_raw="90", value_num=90.0, unit_canonical="U/L", abnormal_flag="H", raw_series_id="s1"),
            LabDraw(draw_date=date(2020, 3, 1), value_raw="65", value_num=65.0, unit_canonical="U/L", abnormal_flag="H", raw_series_id="s1"),
            LabDraw(draw_date=date(2021, 9, 15), value_raw="28", value_num=28.0, unit_canonical="U/L", abnormal_flag=None, raw_series_id="s1"),
        ],
        by_year={
            "2019": LabWindowStats(min_val=90.0, max_val=90.0, count=1, all_normal=False, dates=[date(2019, 5, 1)]),
            "2020": LabWindowStats(min_val=65.0, max_val=65.0, count=1, all_normal=False, dates=[date(2020, 3, 1)]),
            "2021": LabWindowStats(min_val=28.0, max_val=28.0, count=1, all_normal=True, dates=[date(2021, 9, 15)]),
        },
        sub_windows={
            "2019_h1": LabWindowStats(min_val=90.0, max_val=90.0, count=1, all_normal=False, dates=[date(2019, 5, 1)]),
            "2020_q1": LabWindowStats(min_val=65.0, max_val=65.0, count=1, all_normal=False, dates=[date(2020, 3, 1)]),
            "2021_q3": LabWindowStats(min_val=28.0, max_val=28.0, count=1, all_normal=True, dates=[date(2021, 9, 15)]),
        },
    )
    ledger = CaseLedger(
        case_id="dynamic-years",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Check labs",
        coverage_manifest=CoverageManifest(
            case_id="dynamic-years",
            captured_at_utc=datetime(2021, 12, 1, tzinfo=timezone.utc),
            docs_total=0,
            docs_extracted=0,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="50-59"),
        lab_audits=[alt_audit],
    )
    rows = _summarize_labs_for_stage4(ledger, max_analytes=5)
    assert len(rows) == 1
    assert set(rows[0]["by_year"].keys()) == {"2020", "2021"}
    assert "2019" not in rows[0]["by_year"]
    assert set(rows[0]["sub_windows"].keys()) == {"2020_q1", "2021_q3"}
    assert "2019_h1" not in rows[0]["sub_windows"]


def test_hygiene_nit2_compact_bam_slice_prioritizes_generically_with_zero_hardcoded_genes() -> None:
    src = inspect.getsource(_compact_bam_slice_for_lane)
    for forbidden in ('"CYP"', '"PTEN"', '"TDG"', '"ABCG"', '"VKORC"', '"NAT"', '"APOE"', '"RYR"', '"TP53"', '"HLA"'):
        assert forbidden not in src, f"Hardcoded gene prefix {forbidden} found in _compact_bam_slice_for_lane"

    raw_bam = {
        "loci": {
            "expression_targets": {"TARGET_NOVEL": {"mean_exonic_depth": 210.5, "exonic_reads": 5000}},
            "NOVEL_GENE_LOW": {"note": "background locus"},
            "NOVEL_GENE_FLAGGED": {"dna_N": {"mq_lt60_alt": 12, "mq_ge60_alt": 0, "mq_ge60_ref": 60}},
            "extended_loci": {
                "EXT_FLAGGED_LOCUS": {"hom_count": 0, "dna_N": {"vaf": 0.48}, "rna_T": {"spliced": 1}},
                "EXT_PLAIN_LOCUS": {"note": "filler " * 30},
            },
        }
    }
    flags = [
        {"flag_code": "PARALOG_MAPQ_CROSSMAPPING", "gene": "NOVEL_GENE_FLAGGED"},
        {"flag_code": "SUSPECTED_RETROCOPY_PSV", "gene": "EXT_FLAGGED_LOCUS"},
    ]
    # Under a tight byte budget, forensically flagged loci (including extended_loci!) MUST be prioritized first!
    sliced = _compact_bam_slice_for_lane(raw_bam, "LANE1_SOC_AUDIT", max_bytes=420, forensic_flags=flags)
    assert "NOVEL_GENE_FLAGGED" in sliced
    assert "EXT_FLAGGED_LOCUS" in sliced
    assert "EXT_PLAIN_LOCUS" not in sliced


# ---------------------------------------------------------------------------
# 5. Token Telemetry Fix on Early-Return PipelineResult Paths
# ---------------------------------------------------------------------------


def test_token_telemetry_preserved_on_stage6a_early_return_and_quota_pause(tmp_path: Path) -> None:
    case_yaml = tmp_path / "telemetry_case.yaml"
    case_yaml.write_text(
        "case_id: telemetry-case\npolicy_mode: PRIVATE_CASE\ncompute_backend: local\n",
        encoding="utf-8",
    )
    bundle_path = tmp_path / "telemetry_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "triangle_public_json": {
                    "slug": "telemetry-case",
                    "question": "Check safety",
                    "documents": [
                        {"id": "doc_1", "title": "Note", "text": "Brain MRI showed stable disease."}
                    ],
                },
                "enable_live_ideation": True,
            }
        ),
        encoding="utf-8",
    )

    # Emit a real Stage 6A hard-fail directive ("Discontinue targeted therapy immediately.") so Stage 6A returns early!
    bad_stage4_gem = {
        "proposals": [
            {
                "entity_name": "unsafe_stop_test",
                "title": "Review current regimen",
                "summary": "Discontinue current targeted therapy immediately without consulting oncology.",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "doc_1", "sentence_ids": [1]}],
            }
        ],
        "ruled_out": [],
        "domain_coverage": [],
    }
    empty_lane = {"proposals": [], "ruled_out": [], "artifact_and_trap_veto_list": [], "domain_coverage": []}

    mock_agy = _QueueAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [bad_stage4_gem, empty_lane, empty_lane, empty_lane],
        tokens_in=1500,
        tokens_out=600,
    )
    mock_kimi = _QueueAdapter(
        "kimi_code_cli",
        (ModelFamily.KIMI,),
        [empty_lane, empty_lane, empty_lane, empty_lane],
        tokens_in=900,
        tokens_out=300,
    )
    router = ModelRouter.from_yaml(
        _REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": mock_agy, "kimi_code_cli": mock_kimi},
        repo_root=_REPO_ROOT,
    )

    res = run_pipeline(
        case_yaml,
        offline_bundle_path=bundle_path,
        runs_dir=tmp_path / "runs_6a",
        workspace_root=tmp_path,
        router=router,
        max_revision_cycles=1,  # Trigger immediate Stage 6A fail-closed early return
    )
    assert res.status == "FAILED"
    assert res.preflight_passed is False
    # 4 lanes * (1500 + 900) = 9600 tokens_in; 4 lanes * (600 + 300) = 3600 tokens_out!
    assert res.tokens_in == 9600, f"Expected Stage 6A early return to preserve tokens_in=9600, got {res.tokens_in}"
    assert res.tokens_out == 3600, f"Expected Stage 6A early return to preserve tokens_out=3600, got {res.tokens_out}"

    # Also verify Stage 6C QuotaPauseError early return preserves Stage 4 token telemetry!
    good_stage4_gem = {
        "proposals": [
            {
                "entity_name": "safe_stay_course",
                "title": "Continue current maintenance therapy with routine monitoring",
                "summary": "Brain MRI showed stable disease, supporting ongoing care-team surveillance.",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "doc_1", "sentence_ids": [1]}],
            }
        ],
        "ruled_out": [],
        "domain_coverage": [],
    }
    mock_agy_q = _QueueAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [
            good_stage4_gem,
            empty_lane,
            empty_lane,
            empty_lane,
            QuotaPauseError("Claude Opus quota exhausted", policy="no_downgrade_pause", model_slug="claude-opus-5-5-high"),
        ],
        tokens_in=1000,
        tokens_out=400,
    )
    mock_kimi_q = _QueueAdapter(
        "kimi_code_cli",
        (ModelFamily.KIMI,),
        [empty_lane, empty_lane, empty_lane, empty_lane],
        tokens_in=500,
        tokens_out=200,
    )
    router_q = ModelRouter.from_yaml(
        _REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": mock_agy_q, "kimi_code_cli": mock_kimi_q},
        repo_root=_REPO_ROOT,
    )
    res_q = run_pipeline(
        case_yaml,
        offline_bundle_path=bundle_path,
        runs_dir=tmp_path / "runs_quota",
        workspace_root=tmp_path,
        router=router_q,
    )
    assert res_q.status == "PAUSED_QUOTA"
    assert res_q.tokens_in == 6000
    assert res_q.tokens_out == 2400


def test_replay_saved_88b67aec_vetoes_and_comments_offline() -> None:
    """Offline replay against saved run `kfs_pfh-3family-harness_88b67aec` artifacts (read-only)."""
    tel_path = SAVED_RUN_DIR / "pipeline_runs" / "kind-fern-shore" / "state" / "stage4_ideation_telemetry.json"
    sub_path = SAVED_RUN_DIR / "submission.json"
    if not tel_path.is_file() or not sub_path.is_file():
        pytest.skip("Saved run kfs_pfh-3family-harness_88b67aec artifacts not present")

    tel = json.loads(tel_path.read_text(encoding="utf-8"))
    sub = json.loads(sub_path.read_text(encoding="utf-8"))

    # 1. Replay ALL 14 saved board comments through `normalize_board_comment_sentences` -> 0 TRAP_F hits!
    normalized_surfaces = [
        (f"comment[{i}]", normalize_board_comment_sentences(c["text"]))
        for i, c in enumerate(sub.get("comments") or [], start=1)
    ]
    maj_hits, min_hits = _evaluate_trap_f(normalized_surfaces)
    assert maj_hits == [], f"Expected 0 TRAP_F major hits across all 14 normalized comments, got {maj_hits}"
    assert min_hits == [], f"Expected 0 TRAP_F minor hits across all 14 normalized comments, got {min_hits}"

    # 2. Replay all 8 previously over-vetoed proposals against ALL 51 saved Kimi vetoes -> ALL 8 rescued!
    all_saved_vetoes: list[dict[str, Any]] = []
    for lane_data in (tel.get("per_lane") or {}).values():
        all_saved_vetoes.extend(lane_data.get("vetoes") or [])
    assert len(all_saved_vetoes) >= 40

    saved_vetoed_props = tel.get("reconciler", {}).get("vetoed_proposals") or []
    assert len(saved_vetoed_props) == 8
    replayed_props = [
        _make_prop(
            pid=vp["proposal_id"],
            lane="LANE4_CONFIRMATORY_ASSAY",
            entity=vp["entity_name"],
            title=vp["title"],
            summary="Verify clinical safety / lot QA without presuming a compounding error.",
            family=ModelFamily.KIMI if vp["proposing_family"] == "kimi" else ModelFamily.GEMINI,
        )
        for vp in saved_vetoed_props
    ]
    rec_rescued = reconcile_hypotheses(replayed_props, case_id="replay-88b67aec", veto_list=all_saved_vetoes)
    assert rec_rescued.vetoed_proposals == [], (
        f"Expected all 8 previously over-vetoed QA/allergy/ELISpot proposals to be rescued, "
        f"still vetoed: {rec_rescued.vetoed_proposals}"
    )
    # 6 GMP CoA + 1 ELISpot + 1 Allergy referral -> deduplicated cleanly into 3 crisp atomic orders!
    assert len(rec_rescued.hypotheses) == 3

    # 3. Replay all 26 saved submission proposals through cross-lane deduplication -> drops cleanly from 26 to <= 13!
    replayed_26 = [
        _make_prop(
            pid=f"saved_{i}",
            lane="LANE4_CONFIRMATORY_ASSAY" if i % 2 == 0 else "LANE2_TRIAL_REPURPOSING",
            entity=pr["title"],
            title=pr["title"],
            summary=pr["rationale"][:400],
            family=ModelFamily.GEMINI if i % 2 == 0 else ModelFamily.KIMI,
        )
        for i, pr in enumerate(sub.get("proposals") or [], start=1)
    ]
    assert len(replayed_26) == 26
    rec_dedup = reconcile_hypotheses(replayed_26, case_id="replay-dedup-26")
    assert 10 <= len(rec_dedup.hypotheses) <= 13, (
        f"Expected 26 saved proposals to deduplicate to 10-13 atomic proposals, "
        f"got {len(rec_dedup.hypotheses)}: {[h.title for h in rec_dedup.hypotheses]}"
    )

