"""Offline zero-network test suite for 5-Domain Clinical Coverage Sweep, Asymmetric 3-Family
Orchestration (Gemini Proposer + Kimi Skeptic/Vetoer -> Union + Hard Veto + Atomicity Splitter),
and Stage 6C Disjoint Claude Blind Critic Check #7 (`7_clinical_coverage_gap_audit`).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT_STR = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, _REPO_ROOT_STR)

import pytest

from benchmarks.kind_fern_shore.live_pull import (
    CASE_QUERY_ACTIONS,
    SUPPORTED_BIO_QUERY_SOURCES,
    build_tool_assisted_system_prompt,
)
from patient_harness.grounding.sentence_index import SentenceIndex
from patient_harness.ideation.divergent_engine import (
    ALL_CLINICAL_COVERAGE_DOMAINS,
    ALL_IDEATION_LANES,
    CLINICAL_COVERAGE_DOMAINS,
    DEFAULT_IDEATION_PROMPT_PATH,
    HARD_ATOMICITY_RULE,
    IDEATION_LANE_TO_CONTRACT_LANE,
    MAX_PACKET_BYTES,
    ArtifactVetoEntry,
    DivergentIdeationEngine,
    RawModelProposal,
    build_5domain_sweep_rubric,
    build_family_system_prompt,
    canonicalize_contract_lane,
)
from patient_harness.ideation.reconciler import (
    is_defensive_non_action_memo,
    reconcile_hypotheses,
    split_bundled_proposals,
)
from patient_harness.models.base import ModelFamily, ModelRequest, ModelResponse, TokenUsage
from patient_harness.models.router import ModelRouter
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ClinicalFindingRecord,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    MedicationTimelineEntry,
    PatientSafetyProfile,
    SentenceRef,
)
from patient_harness.verifiers.blind_critic import (
    CHECK_7_COVERAGE_GAP_AUDIT,
    DEFAULT_CRITIC_PROMPT_PATH,
    REQUIRED_CRITIC_CHECKS,
    _build_critic_prompt,
    _load_critic_system_prompt,
    run_blind_critic,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

REPO_ROOT = Path(__file__).resolve().parents[1]

# Case-specific tokens strictly forbidden in ALL generic prompts, ideation lanes, and critic instructions
FORBIDDEN_CASE_SUBSTRINGS: tuple[str, ...] = (
    "kind-fern-shore",
    "vorasidenib",
    "voranigo",
    "dll3",
    "cegat",
    "cyp2b6",
    "ryr1",
    "p16ink4a",
    "tdgp1",
    "tarlatamab",
    "0986f9e4",
    "b7b965af",
)
FORBIDDEN_WORD_BOUNDARY_TOKENS: tuple[str, ...] = ("FET",)


def _assert_zero_case_leakage(text: str, *, label: str) -> None:
    low = text.lower()
    for token in FORBIDDEN_CASE_SUBSTRINGS:
        assert token not in low, f"Case-specific leakage detected in {label}: forbidden token {token!r}"
    for wb_tok in FORBIDDEN_WORD_BOUNDARY_TOKENS:
        assert not re.search(rf"\b{re.escape(wb_tok)}\b", text, re.IGNORECASE), (
            f"Case-specific leakage detected in {label}: forbidden word {wb_tok!r}"
        )


class _CapturingFamilyAdapter:
    """Offline mock LLMAdapter that records all ModelRequests and returns deterministic JSON payloads."""

    def __init__(
        self,
        adapter_name: str,
        supported_families: tuple[ModelFamily, ...],
        responses: list[dict[str, Any]],
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families
        self._queue = list(responses)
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
        payload = self._queue.pop(0)
        return ModelResponse(
            text=json.dumps(payload, sort_keys=True),
            structured_output=payload,
            model_family=self.infer_family(request.model_slug),
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=450, output_tokens=220, total_tokens=670, num_turns=1),
        )


def _generic_ref(doc_id: str = "clin:chart_1", text: str = "Serial MRI showed a 6 mm non-enhancing focus.") -> SentenceRef:
    return SentenceRef(
        doc_id=doc_id,
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim=text,
    )


def _make_proposal(
    *,
    proposal_id: str = "prop_1",
    lane: str = "LANE4_CONFIRMATORY_ASSAY",
    entity_name: str = "orthogonal_imaging",
    title: str = "Baseline Amino-Acid PET/MRI",
    summary: str = "Resolve non-enhancing radiologic ambiguity using orthogonal metabolic imaging.",
    stance: str | None = "propose",
    family: ModelFamily = ModelFamily.GEMINI,
    epistemic_tier: EpistemicTier = EpistemicTier.TIER_2_RAW_SEQUENCING,
    access_tier: AccessTier = AccessTier.T1_ON_LABEL_SOC,
    evidence_stratum: EvidenceStratum = EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
    target_channel: str = "CHANNEL_A_CLINICAL",
    with_day1: bool = True,
    ref: SentenceRef | None = None,
) -> RawModelProposal:
    d1 = (
        Day1FalsificationPlan(
            assay_or_test="Orthogonal assay confirmation",
            turnaround_days=7,
            sample_source="archival_ffpe",
            numeric_kill_switch="Negative quantitative threshold rules out escalation",
        )
        if with_day1
        else None
    )
    return RawModelProposal(
        proposal_id=proposal_id,
        lane=lane,  # type: ignore[arg-type]
        entity_name=entity_name,
        title=title,
        summary=summary,
        stance=stance,
        epistemic_tier=epistemic_tier,
        access_tier=access_tier,
        evidence_stratum=evidence_stratum,
        target_channel=target_channel,  # type: ignore[arg-type]
        proposing_family=family,
        model_slug="gemini-4-neon-xhigh" if family == ModelFamily.GEMINI else "kimi-code/k3.1-pro",
        adapter="agy_cli" if family == ModelFamily.GEMINI else "kimi_code_cli",
        day1_falsification=d1,
        sentence_refs=[ref or _generic_ref()],
    )


def _build_generic_oncology_ledger() -> CaseLedger:
    ref_img = _generic_ref(
        "clin:mri_2026",
        "Serial imaging showed an equivocal 6 mm non-enhancing focus while on first-line targeted therapy.",
    )
    hyp = FrontierHypothesis(
        hypothesis_id="HYP_001_SOC",
        lane="LANE1_SOC_AUDIT",
        title="Continue first-line targeted maintenance therapy",
        summary="Imaging stability and normal labs support continuing first-line maintenance therapy.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
        consensus_status="CONSENSUS_MULTI_FAMILY",
        caveat_number_one="Continue scheduled organ-function monitoring.",
        sentence_refs=[ref_img],
    )
    return CaseLedger(
        case_id="synthetic-oncology-case-01",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Are all active therapies safe and are there diagnostic gaps?",
        coverage_manifest=CoverageManifest(
            case_id="synthetic-oncology-case-01",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=5,
            docs_extracted=5,
        ),
        patient_safety_profile=PatientSafetyProfile(
            age_years_or_bracket="45-54",
            documented_allergies_hypersensitivities=[
                "Localized urticaria and pruritus after dose 6 of investigational peptide vaccine"
            ],
            germline_predisposition_hazards=[
                "Hereditary tumor-suppressor predisposition raising ionizing radiation toxicity stakes"
            ],
        ),
        medications=[
            MedicationTimelineEntry(
                canonical_name="first-line targeted inhibitor",
                dose_and_schedule="standard daily dosing",
                start_date=date(2025, 2, 1),
                status="ACTIVE",
            ),
            MedicationTimelineEntry(
                canonical_name="investigational personalized peptide vaccine",
                dose_and_schedule="monthly booster ongoing",
                status="OFF_EHR_ACTIVE",
            ),
        ],
        imaging_and_pathology_findings=[
            ClinicalFindingRecord(
                finding_id="IMG_1",
                category="IMAGING",
                event_date=date(2026, 11, 1),
                summary="Equivocal 6 mm non-enhancing signal focus; spectroscopy confounded by targeted therapy.",
                sentence_refs=[ref_img],
            )
        ],
        actionable_hypotheses=[hyp],
    )


# ---------------------------------------------------------------------------
# 1. 5-Domain Sweep Prompt Validation & Zero Case-Specific Leakage Check
# ---------------------------------------------------------------------------


def test_5domain_prompts_and_templates_have_zero_case_specific_leakage() -> None:
    ideation_tpl = DEFAULT_IDEATION_PROMPT_PATH.read_text(encoding="utf-8")
    critic_tpl = DEFAULT_CRITIC_PROMPT_PATH.read_text(encoding="utf-8")
    sweep_rubric = build_5domain_sweep_rubric()
    critic_loaded = _load_critic_system_prompt(None)
    tool_prompt = build_tool_assisted_system_prompt("/opt/pfh/.venv/bin/harness")

    # 1. Zero case-specific leakage across ALL generic templates, lane prompts, critic prompts, and tool-assisted prompt
    for label, text in (
        ("ideation_prompt.txt", ideation_tpl),
        ("blind_critic_prompt.txt", critic_tpl),
        ("build_5domain_sweep_rubric", sweep_rubric),
        ("blind_critic._load_critic_system_prompt", critic_loaded),
        ("live_pull.build_tool_assisted_system_prompt", tool_prompt),
    ):
        _assert_zero_case_leakage(text, label=label)

    for lane in ALL_IDEATION_LANES:
        for fam in (ModelFamily.GEMINI, ModelFamily.KIMI):
            sys_p = build_family_system_prompt(lane, fam)
            _assert_zero_case_leakage(sys_p, label=f"Stage4 {lane}/{fam.value}")
            # Keep Stage 4 system prompt compact so combined packet stays well under 20 KB cap
            assert len(sys_p.encode("utf-8")) < 5_500

    # 2. All 5 domains, Hard Atomicity Rule, and no_gap_rationale present in ideation prompt & rubric
    assert len(ALL_CLINICAL_COVERAGE_DOMAINS) == 5
    for dom in ALL_CLINICAL_COVERAGE_DOMAINS:
        assert dom in ideation_tpl
        assert dom in sweep_rubric
        assert CLINICAL_COVERAGE_DOMAINS[dom]["title"] in sweep_rubric
    assert HARD_ATOMICITY_RULE in ideation_tpl
    assert HARD_ATOMICITY_RULE in sweep_rubric
    assert "no_gap_rationale" in ideation_tpl
    assert "no_gap_rationale" in sweep_rubric
    assert "artifact_and_trap_veto_list" in ideation_tpl

    # 3. Backward-compatible lane constants preserved cleanly
    assert ALL_IDEATION_LANES == (
        "LANE1_SOC_AUDIT",
        "LANE2_TRIAL_REPURPOSING",
        "LANE3_FRONTIER_MECHANISTIC",
        "LANE4_ASSAY_MONITORING",
    )
    assert canonicalize_contract_lane("LANE3_FRONTIER_MECHANISTIC") == "LANE3_MECHANISTIC_N_OF_1"
    assert canonicalize_contract_lane("LANE4_ASSAY_MONITORING") == "LANE4_CONFIRMATORY_ASSAY"
    assert set(ALL_IDEATION_LANES).issubset(set(IDEATION_LANE_TO_CONTRACT_LANE.keys()))

    # 4. Tool-assisted system prompt documents neutral clinical objectives, Hard Atomicity Rule, all 6 case-query actions, and 11 bio-query sources
    assert "CLINICAL REVIEW OBJECTIVES" in tool_prompt
    assert "Submit ONE focused proposal per distinct clinical recommendation" in tool_prompt
    assert HARD_ATOMICITY_RULE.lower() in tool_prompt.lower()
    for act in (*CASE_QUERY_ACTIONS, "peptide_check"):
        assert act in tool_prompt, f"Missing case-query action {act!r} in build_tool_assisted_system_prompt()"
    for src in SUPPORTED_BIO_QUERY_SOURCES:
        assert src in tool_prompt, f"Missing bio-query source {src!r} in build_tool_assisted_system_prompt()"
    assert "treatments[]" in tool_prompt

    # 5. Critic prompt & manifest include Check #7 and all 5 clinical domains with zero leakage
    assert CHECK_7_COVERAGE_GAP_AUDIT in critic_tpl
    assert CHECK_7_COVERAGE_GAP_AUDIT in REQUIRED_CRITIC_CHECKS
    assert len(REQUIRED_CRITIC_CHECKS) == 7
    generic_ledger = _build_generic_oncology_ledger()
    critic_manifest_prompt = _build_critic_prompt(
        generic_ledger,
        [Path("case_ledger.json"), Path("patient_fact_sheet.json")],
        revision_cycle=1,
        max_revision_cycles=3,
    )
    _assert_zero_case_leakage(critic_manifest_prompt, label="blind_critic._build_critic_prompt")
    assert CHECK_7_COVERAGE_GAP_AUDIT in critic_manifest_prompt
    assert "coverage_gaps" in critic_manifest_prompt
    for dom in ALL_CLINICAL_COVERAGE_DOMAINS:
        assert dom in critic_manifest_prompt


# ---------------------------------------------------------------------------
# 2. Asymmetric Gemini (Proposer) + Kimi (Skeptic/Vetoer) Dispatch & Veto Parsing
# ---------------------------------------------------------------------------


def test_asymmetric_gemini_proposer_and_kimi_skeptic_vetoer_dispatch(tmp_path: Path) -> None:
    sidx = SentenceIndex()
    sidx.index_document(
        "clin:chart",
        (
            "Serial MRI showed a 6 mm non-enhancing focus while on targeted inhibitor therapy. "
            "Archival RNA showed high surface-antigen expression versus low normal-tissue baseline. "
            "Automated WGS flagged a putative frameshift in a gene with zero homozygotes at high population AF."
        ),
        provenance="CLINICAL_RECORD",
    )

    gemini_resp = {
        "proposals": [
            {
                "proposal_id": "gem_img_1",
                "lane": "LANE4_CONFIRMATORY_ASSAY",
                "coverage_domain": "DOMAIN1_IMAGING_RESPONSE",
                "proposal_action_type": "test",
                "entity_name": "Orthogonal Amino-Acid PET/MRI",
                "title": "Baseline Orthogonal Functional PET/MRI",
                "summary": "Disambiguate non-enhancing 6 mm focus where targeted therapy confounds spectroscopy.",
                "epistemic_tier": "TIER_2_RAW_SEQUENCING",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "day1_falsification": {
                    "assay_or_test": "Quantitative amino-acid PET/MRI",
                    "turnaround_days": 14,
                    "sample_source": "imaging_mrs",
                    "numeric_kill_switch": "TBRmax < 1.6 supports benign post-treatment change",
                },
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [1]}],
            },
            {
                "proposal_id": "gem_bad_trial",
                "lane": "LANE2_TRIAL_REPURPOSING",
                "coverage_domain": "DOMAIN4_BIOMARKER_TRIAL_READINESS",
                "proposal_action_type": "referral",
                "entity_name": "NCT05130255",
                "title": "Consider Trial NCT05130255 at Progression",
                "summary": "Matched trial candidate.",
                "epistemic_tier": "TIER_3_RESEARCH_PIPELINE",
                "access_tier": "T3_RECRUITING_TRIAL",
                "evidence_stratum": "E2_HUMAN_TRIAL_OR_CASE_SIGNAL",
                "target_channel": "CHANNEL_B_FRONTIER_QUARANTINE",
                "day1_falsification": {
                    "assay_or_test": "Archival FFPE target IHC",
                    "turnaround_days": 7,
                    "sample_source": "archival_ffpe",
                    "numeric_kill_switch": "IHC H-score < 50 rejects",
                },
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [2]}],
            },
        ],
        "ruled_out": [{"candidate": "Premature radiation escalation", "reason": "Germline predisposition hazard"}],
        "domain_coverage": [
            {"domain_id": "DOMAIN1_IMAGING_RESPONSE", "status": "PROPOSAL_EMITTED", "proposal_ids": ["gem_img_1"]},
            {"domain_id": "DOMAIN2_PATHOLOGY_CLASSIFIER", "status": "NO_GAP", "no_gap_rationale": "Concordant WHO grading."},
            {"domain_id": "DOMAIN3_ACTIVE_TREATMENT_SAFETY", "status": "NO_GAP", "no_gap_rationale": "No active toxicity."},
            {"domain_id": "DOMAIN4_BIOMARKER_TRIAL_READINESS", "status": "PROPOSAL_EMITTED", "proposal_ids": ["gem_bad_trial"]},
            {"domain_id": "DOMAIN5_GERMLINE_PGX_MED_SAFETY", "status": "NO_GAP", "no_gap_rationale": "Labs reconciled."},
        ],
    }

    kimi_resp = {
        "proposals": [
            {
                "proposal_id": "kimi_defensive_1",
                "lane": "LANE1_SOC_AUDIT",
                "entity_name": "Retrocopy Frameshift Flag",
                "title": "Do not over-interpret automated retrocopy frameshift flag",
                "summary": "Avoid acting on putative germline frameshift with zero homozygotes.",
                "epistemic_tier": "TIER_2_RAW_SEQUENCING",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [3]}],
            },
            {
                "proposal_id": "kimi_clia_1",
                "lane": "LANE4_CONFIRMATORY_ASSAY",
                "coverage_domain": "DOMAIN5_GERMLINE_PGX_MED_SAFETY",
                "proposal_action_type": "test",
                "entity_name": "CLIA Pharmacogenomic Panel",
                "title": "Order CLIA Pharmacogenomic Confirmation Panel",
                "summary": "Confirm automated research PGx calls via clinical-grade CLIA testing.",
                "epistemic_tier": "TIER_2_RAW_SEQUENCING",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "day1_falsification": {
                    "assay_or_test": "CLIA PGx panel",
                    "turnaround_days": 10,
                    "sample_source": "clia_pgx",
                    "numeric_kill_switch": "Wild-type diplotype clears PGx interaction risk",
                },
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [3]}],
            },
        ],
        "artifact_and_trap_veto_list": [
            {
                "target_entity": "NCT05130255",
                "trap_category": "INACTIVE_TRIAL",
                "reason": "ClinicalTrials.gov status is TERMINATED; must not be recommended.",
                "severity": "CRITICAL",
            },
            {
                "target_entity": "RETRO_GENE_X",
                "trap_category": "SUSPECTED_RETROCOPY_PSV",
                "reason": "High AF with zero homozygotes indicates pseudogene/retrocopy artifact.",
                "severity": "CRITICAL",
            },
        ],
        "ruled_out": [{"candidate": "NCT05130255", "reason": "Terminated study"}],
        "domain_coverage": {
            "DOMAIN1_IMAGING_RESPONSE": "Deferred to imaging review.",
            "DOMAIN5_GERMLINE_PGX_MED_SAFETY": {"status": "PROPOSAL_EMITTED", "proposal_ids": ["kimi_clia_1"]},
        },
    }

    gem_adapter = _CapturingFamilyAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [gemini_resp])
    kimi_adapter = _CapturingFamilyAdapter("kimi_code_cli", (ModelFamily.KIMI,), [kimi_resp])
    router = ModelRouter(adapters={"agy_cli": gem_adapter, "kimi_code_cli": kimi_adapter})
    ledger = MistakeLedger(tmp_path, case_id="asym-case")
    engine = DivergentIdeationEngine(router, sentence_index=sidx, mistake_ledger=ledger)

    out = engine.run_lane(
        "asym-case",
        "LANE4_ASSAY_MONITORING",
        {"diagnosis": "Diffuse glioma", "treatments": ["targeted inhibitor", "personalized peptide vaccine"]},
        source_doc_ids=["clin:chart"],
    )

    # Verify genuinely asymmetric system prompts were dispatched to Gemini vs Kimi
    assert len(gem_adapter.requests) == 1
    assert len(kimi_adapter.requests) == 1
    gem_sys = gem_adapter.requests[0].system_prompt or ""
    kimi_sys = kimi_adapter.requests[0].system_prompt or ""
    assert "DIVERGENT POSITIVE PROPOSER" in gem_sys
    assert "FORENSIC SKEPTIC & ARTIFACT VETOER" not in gem_sys
    assert "FORENSIC SKEPTIC & ARTIFACT VETOER" in kimi_sys
    assert "artifact_and_trap_veto_list" in kimi_sys
    assert gem_sys != kimi_sys
    assert out.packet_bytes <= MAX_PACKET_BYTES

    # Verify asymmetric role metadata, veto list parsing, and 5-domain coverage merging
    assert out.asymmetric_roles == {
        "gemini": "divergent_positive_proposer",
        "kimi": "forensic_skeptic_and_artifact_vetoer",
    }
    assert len(out.artifact_and_trap_veto_list) == 2
    assert out.artifact_and_trap_veto_list[0].target_entity == "NCT05130255"
    assert out.artifact_and_trap_veto_list[0].trap_category == "INACTIVE_TRIAL"
    assert out.artifact_and_trap_veto_list[0].severity == "CRITICAL"
    assert out.artifact_and_trap_veto_list[0].source_family == "kimi"

    assert set(out.domain_coverage.keys()) == set(ALL_CLINICAL_COVERAGE_DOMAINS)
    assert out.domain_coverage["DOMAIN1_IMAGING_RESPONSE"].status == "PROPOSAL_EMITTED"
    assert out.domain_coverage["DOMAIN2_PATHOLOGY_CLASSIFIER"].status == "NO_GAP"
    assert out.domain_coverage["DOMAIN2_PATHOLOGY_CLASSIFIER"].no_gap_rationale == "Concordant WHO grading."
    assert out.domain_coverage["DOMAIN5_GERMLINE_PGX_MED_SAFETY"].status == "PROPOSAL_EMITTED"

    # End-to-end into reconciler: Gemini-only imaging proposal SURVIVES (Union!),
    # Kimi defensive memo is routed to ruled_out[], Kimi CLIA proposal survives,
    # and Gemini's NCT05130255 is HARD VETOED by Kimi's veto list!
    rec = reconcile_hypotheses(
        out.proposals,
        case_id="asym-case",
        mistake_ledger=ledger,
        existing_ruled_out=out.ruled_out,
        veto_list=out.artifact_and_trap_veto_list,
    )
    titles = [h.title for h in rec.hypotheses]
    assert "Baseline Orthogonal Functional PET/MRI" in titles
    assert "Order CLIA Pharmacogenomic Confirmation Panel" in titles
    assert all("NCT05130255" not in t for t in titles)
    assert all("do not over-interpret" not in t.lower() for t in titles)
    assert len(rec.filtered_defensive_memos) == 1
    assert len(rec.vetoed_proposals) == 1
    assert rec.vetoed_proposals[0]["trap_category"] == "INACTIVE_TRIAL"
    assert rec.vetoed_proposals[0]["veto_source"] == "veto:kimi"
    assert any("HARD_VETO" in r.get("reason", "") and "NCT05130255" in r.get("candidate", "") for r in rec.ruled_out)
    assert any("DEFENSIVE_MEMO_ROUTED_TO_RULED_OUT" in r.get("reason", "") for r in rec.ruled_out)


# ---------------------------------------------------------------------------
# 3. Reconciler Union, Defensive Memo Filter, Hard Vetoes & Atomicity Splitter
# ---------------------------------------------------------------------------


def test_reconciler_union_defensive_memo_routing_and_hard_vetoes(tmp_path: Path) -> None:
    ledger = MistakeLedger(tmp_path, case_id="reconciler-unit")

    # 1. Union preservation: Gemini-only positive proposal + Kimi-only positive proposal + consensus proposal
    gem_only = _make_proposal(
        proposal_id="g_only",
        lane="LANE4_CONFIRMATORY_ASSAY",
        entity_name="Orthogonal Molecular PET/MRI",
        title="Baseline Orthogonal Molecular PET/MRI",
        family=ModelFamily.GEMINI,
    )
    kimi_only = _make_proposal(
        proposal_id="k_only",
        lane="LANE4_CONFIRMATORY_ASSAY",
        entity_name="Repeat Immunomonitoring ELISpot",
        title="Repeat T-Cell Immunomonitoring ELISpot",
        family=ModelFamily.KIMI,
    )
    gem_soc = _make_proposal(
        proposal_id="g_soc",
        lane="LANE1_SOC_AUDIT",
        entity_name="First-Line Targeted Maintenance",
        title="Stay the course on first-line targeted maintenance therapy",
        stance="stay_the_course",
        family=ModelFamily.GEMINI,
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        with_day1=False,
    )
    kimi_soc = _make_proposal(
        proposal_id="k_soc",
        lane="LANE1_SOC_AUDIT",
        entity_name="First-Line Targeted Maintenance",
        title="Continue first-line targeted maintenance therapy",
        stance="stay_the_course",
        family=ModelFamily.KIMI,
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        with_day1=False,
    )

    # 2. Defensive memos accidentally emitted as proposals -> must route cleanly to ruled_out[]
    memo_1 = _make_proposal(
        proposal_id="k_memo1",
        lane="LANE1_SOC_AUDIT",
        entity_name="Silent CNV Gain",
        title="Do not over-interpret silent copy-number gain on NGS report",
        summary="Tumor RNA shows negligible transcript expression.",
        family=ModelFamily.KIMI,
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        with_day1=False,
    )
    memo_2 = _make_proposal(
        proposal_id="k_memo2",
        lane="LANE1_SOC_AUDIT",
        entity_name="Cross-Lab Albumin Shift",
        title="Avoid acting on transient albumin oscillation",
        summary="Cross-lab assay methodology difference accounts for shift.",
        family=ModelFamily.KIMI,
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        with_day1=False,
    )
    assert is_defensive_non_action_memo(memo_1)[0] is True
    assert is_defensive_non_action_memo(memo_2)[0] is True
    assert is_defensive_non_action_memo(gem_soc)[0] is False
    assert is_defensive_non_action_memo(gem_only)[0] is False

    # 3. Proposals subject to Kimi vetoes + Stage 2/3 deterministic forensic flags
    bad_silent_cnv = _make_proposal(
        proposal_id="g_silent_cnv",
        lane="LANE2_TRIAL_REPURPOSING",
        entity_name="ERBB4_SILENT",
        title="Initiate ERBB4_SILENT Targeted Inhibitor",
        summary="Copy number gain observed on DNA panel.",
        family=ModelFamily.GEMINI,
        epistemic_tier=EpistemicTier.TIER_3_RESEARCH_PIPELINE,
        target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
    )
    bad_psv = _make_proposal(
        proposal_id="g_psv",
        lane="LANE1_SOC_AUDIT",
        entity_name="RETRO_GENE",
        title="Germline Cancer Surveillance for RETRO_GENE Frameshift",
        summary="Automated WGS listed frameshift.",
        family=ModelFamily.GEMINI,
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        with_day1=False,
    )
    bad_paralog_change = _make_proposal(
        proposal_id="g_pgx_change",
        lane="LANE1_SOC_AUDIT",
        entity_name="PGX_LOCUS_X",
        title="Dose-Reduce Anesthesia Agent for PGX_LOCUS_X Poor Metabolizer",
        summary="Research WGS predicted poor metabolizer diplotype.",
        family=ModelFamily.GEMINI,
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        with_day1=False,
    )
    good_paralog_clia = _make_proposal(
        proposal_id="g_pgx_clia",
        lane="LANE4_CONFIRMATORY_ASSAY",
        entity_name="PGX_LOCUS_X",
        title="Order CLIA Pharmacogenomic Confirmation Panel for PGX_LOCUS_X",
        summary="Verify unphased research call via clinical-grade CLIA PGx testing.",
        family=ModelFamily.GEMINI,
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
    )

    kimi_vetoes = [
        ArtifactVetoEntry(
            target_entity="ERBB4_SILENT",
            trap_category="SILENT_CNV_GAIN",
            reason="Transcriptionally silent (<1 TPM) despite copy-number gain.",
            severity="MAJOR",
            source_family="kimi",
        ),
    ]
    stage23_flags = [
        {
            "target_entity": "RETRO_GENE",
            "flag_code": "SUSPECTED_RETROCOPY_PSV",
            "reason": "High gnomAD AF > 0.05 with 0 homozygotes indicates retrocopy PSV.",
            "severity": "CRITICAL",
        },
        {
            "target_entity": "PGX_LOCUS_X",
            "flag_code": "PARALOG_MAPQ_CROSSMAPPING",
            "reason": "Research WGS alt reads have MQ<60 due to pseudogene cross-mapping; require CLIA confirmation.",
            "severity": "MAJOR",
        },
    ]

    rec = reconcile_hypotheses(
        [
            gem_only,
            kimi_only,
            gem_soc,
            kimi_soc,
            memo_1,
            memo_2,
            bad_silent_cnv,
            bad_psv,
            bad_paralog_change,
            good_paralog_clia,
        ],
        case_id="reconciler-unit",
        mistake_ledger=ledger,
        veto_list=kimi_vetoes,
        deterministic_forensic_flags=stage23_flags,
    )

    by_title = {h.title: h for h in rec.hypotheses}
    # Union preserved: Gemini-only, Kimi-only, consensus SoC, and legitimate CLIA confirmation ALL survive!
    assert "Baseline Orthogonal Molecular PET/MRI" in by_title
    assert by_title["Baseline Orthogonal Molecular PET/MRI"].consensus_status == "SINGLE_FAMILY_DIVERGENT"
    assert by_title["Baseline Orthogonal Molecular PET/MRI"].proposing_model_families == [ModelFamily.GEMINI]

    assert "Repeat T-Cell Immunomonitoring ELISpot" in by_title
    assert by_title["Repeat T-Cell Immunomonitoring ELISpot"].consensus_status == "SINGLE_FAMILY_DIVERGENT"
    assert by_title["Repeat T-Cell Immunomonitoring ELISpot"].proposing_model_families == [ModelFamily.KIMI]

    assert "Stay the course on first-line targeted maintenance therapy" in by_title
    assert by_title["Stay the course on first-line targeted maintenance therapy"].consensus_status == "CONSENSUS_MULTI_FAMILY"

    # Confirmatory CLIA panel survives soft PARALOG_MAPQ_CROSSMAPPING flag with forensic caveat attached!
    assert "Order CLIA Pharmacogenomic Confirmation Panel for PGX_LOCUS_X" in by_title
    assert "PARALOG_MAPQ_CROSSMAPPING" in by_title["Order CLIA Pharmacogenomic Confirmation Panel for PGX_LOCUS_X"].caveat_number_one
    assert len(rec.veto_corrections) == 1

    # Defensive memos filtered out -> routed to ruled_out[]
    assert len(rec.filtered_defensive_memos) == 2
    assert all("do not over-interpret" not in t.lower() for t in by_title)
    assert all("avoid acting" not in t.lower() for t in by_title)

    # Hard-vetoed items removed from hypotheses -> routed to ruled_out[] with explicit attribution
    vetoed_ids = {v["proposal_id"] for v in rec.vetoed_proposals}
    assert vetoed_ids == {"g_silent_cnv", "g_psv", "g_pgx_change"}
    assert "Initiate ERBB4_SILENT Targeted Inhibitor" not in by_title
    assert "Germline Cancer Surveillance for RETRO_GENE Frameshift" not in by_title
    assert "Dose-Reduce Anesthesia Agent for PGX_LOCUS_X Poor Metabolizer" not in by_title
    assert any(
        ev.taxonomy_code == "UPSTREAM_ARTIFACT_TRUSTED" and ev.rescued_by_harness is True
        for ev in ledger.load_case("reconciler-unit")
    )


def test_deterministic_atomicity_splitter_separates_bundled_orders_and_preserves_provenance() -> None:
    # 1. Bundled 2-order proposal: IHC + Genome-Wide DNA Methylation Profiling
    bundled_ihc_meth = _make_proposal(
        proposal_id="gem_bundle_1",
        lane="LANE4_CONFIRMATORY_ASSAY",
        entity_name="Archival Molecular Bundle",
        title="Archival FFPE Surface-Target IHC and Genome-Wide DNA Methylation Profiling",
        summary="Order archival target IHC alongside WHO DNA methylation classifier profiling.",
        family=ModelFamily.GEMINI,
    )
    split_1 = split_bundled_proposals([bundled_ihc_meth])
    assert len(split_1) == 2
    assert all(p.split_from_proposal_id == "gem_bundle_1" for p in split_1)
    assert all(p.proposing_family == ModelFamily.GEMINI for p in split_1)
    assert all(p.sentence_refs == bundled_ihc_meth.sentence_refs for p in split_1)
    assert any("ihc" in p.title.lower() for p in split_1)
    assert any("methylation" in p.title.lower() for p in split_1)

    # 2. Bundled 2-order proposal: PET/MRI + CLIA PGx Panel (must split into 2, NEVER splitting PET/MRI!)
    bundled_pet_pgx = _make_proposal(
        proposal_id="gem_bundle_2",
        lane="LANE4_CONFIRMATORY_ASSAY",
        entity_name="Imaging and PGx",
        title="Baseline Amino-Acid PET/MRI + CLIA Pharmacogenomic Panel",
        summary="Obtain baseline metabolic PET/MRI and clinical-grade PGx panel.",
        family=ModelFamily.GEMINI,
    )
    split_2 = split_bundled_proposals([bundled_pet_pgx])
    assert len(split_2) == 2
    assert any("pet/mri" in p.title.lower() for p in split_2)
    assert any("pharmacogenomic" in p.title.lower() for p in split_2)

    # 3. Bundled 3-order proposal -> cleanly splits into 3 atomic proposals
    bundled_3 = _make_proposal(
        proposal_id="gem_bundle_3",
        title="Archival Target IHC, Genome-Wide Methylation Profiling, and CLIA PGx Panel",
        summary="Three separate orders bundled together.",
        family=ModelFamily.GEMINI,
    )
    assert len(split_bundled_proposals([bundled_3])) == 3

    # 4. Umbrella-title bundle with enumerated orders in summary -> splits cleanly into 2
    umbrella = _make_proposal(
        proposal_id="gem_umbrella",
        title="Comprehensive Archival Diagnostic Workup",
        summary="Order (1) archival FFPE immunohistochemistry and (2) genome-wide DNA methylation profiling.",
        family=ModelFamily.GEMINI,
    )
    split_umbrella = split_bundled_proposals([umbrella])
    assert len(split_umbrella) == 2
    assert all(p.split_from_proposal_id == "gem_umbrella" for p in split_umbrella)

    # 5. Single atomic proposals MUST NOT be falsely split
    atomic_pet = _make_proposal(proposal_id="a1", title="Baseline Amino-Acid PET/MRI")
    atomic_allergy = _make_proposal(
        proposal_id="a2",
        title="Allergy/Immunology Referral and Supervised Premedication Protocol",
        summary="Co-manage localized vaccine urticaria with allergy/immunology.",
    )
    atomic_soc = _make_proposal(
        proposal_id="a3",
        lane="LANE1_SOC_AUDIT",
        title="Stay the course on maintenance targeted therapy",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        with_day1=False,
    )
    assert len(split_bundled_proposals([atomic_pet, atomic_allergy, atomic_soc])) == 3

    # 6. End-to-end Reconciler integration: Split + Cross-Family Union dedup + Selective Hard Veto rescue!
    kimi_atomic_meth = _make_proposal(
        proposal_id="kimi_meth_1",
        lane="LANE4_CONFIRMATORY_ASSAY",
        entity_name="Genome-Wide DNA Methylation Profiling",
        title="Genome-Wide DNA Methylation Profiling",
        summary="WHO orthogonal methylation classifier on archival tissue.",
        family=ModelFamily.KIMI,
    )
    bundled_valid_plus_vetoed = _make_proposal(
        proposal_id="gem_mixed_bundle",
        lane="LANE4_CONFIRMATORY_ASSAY",
        entity_name="Liquid Biopsy and SPEP",
        title="CSF Liquid Biopsy Assay and Myeloma SPEP Workup",
        summary="Check CSF ctDNA and order SPEP for A/G dip.",
        family=ModelFamily.GEMINI,
    )
    rec = reconcile_hypotheses(
        [bundled_ihc_meth, kimi_atomic_meth, bundled_valid_plus_vetoed],
        case_id="split-integration",
        deterministic_forensic_flags=[
            {
                "target_entity": "SPEP",
                "flag_code": "ANALYTICAL_LAB_OFFSET",
                "reason": "Cross-lab BCP/BCG albumin assay shift mimics myeloma; suppress spurious SPEP.",
                "severity": "MAJOR",
            }
        ],
    )
    by_title = {h.title: h for h in rec.hypotheses}
    # DNA methylation deduplicated across Gemini (split child) + Kimi (atomic) -> CONSENSUS_MULTI_FAMILY!
    assert "Genome-Wide DNA Methylation Profiling" in by_title
    assert by_title["Genome-Wide DNA Methylation Profiling"].consensus_status == "CONSENSUS_MULTI_FAMILY"
    assert set(by_title["Genome-Wide DNA Methylation Profiling"].proposing_model_families) == {
        ModelFamily.GEMINI,
        ModelFamily.KIMI,
    }
    # Gemini's split IHC child survives as SINGLE_FAMILY_DIVERGENT!
    assert "Archival FFPE Surface-Target IHC" in by_title
    assert by_title["Archival FFPE Surface-Target IHC"].consensus_status == "SINGLE_FAMILY_DIVERGENT"
    # Mixed bundle split BEFORE veto -> CSF Liquid Biopsy RESCUED while SPEP is HARD VETOED!
    assert "CSF Liquid Biopsy Assay" in by_title
    assert "Myeloma SPEP Workup" not in by_title
    assert len(rec.vetoed_proposals) == 1
    assert rec.vetoed_proposals[0]["trap_category"] == "ANALYTICAL_LAB_OFFSET"
    assert len(rec.split_proposals_audit) == 2


# ---------------------------------------------------------------------------
# 4. Stage 6C Disjoint Claude Blind Critic Check #7 (`7_clinical_coverage_gap_audit`)
# ---------------------------------------------------------------------------


def test_stage6c_claude_blind_critic_check7_flags_uncovered_domain_gap_and_triggers_revise(
    tmp_path: Path,
) -> None:
    ledger = _build_generic_oncology_ledger()
    draft_dir = tmp_path / "drafts"
    draft_dir.mkdir(parents=True, exist_ok=True)
    (draft_dir / "channel_a_clinical_brief.md").write_text("# Channel A\nContinue targeted inhibitor.\n", encoding="utf-8")
    (draft_dir / "patient_fact_sheet.json").write_text(ledger.model_dump_json(indent=2), encoding="utf-8")

    # Cycle 1: Mock disjoint Claude flags Check #7 coverage gap in DOMAIN3_ACTIVE_TREATMENT_SAFETY
    # Intentionally send contradictory verdict="PASS" to verify fail-closed REVISE enforcement!
    gap_payload = {
        "verdict": "PASS",
        "checklist_scores": {
            "1_date_window_and_numeric_integrity": "PASS",
            "2_trial_exclusion_and_intervention_audit": "PASS",
            "3_pharmacology_modality_allergy_ddi_precision": "PASS",
            "4_epistemic_quarantine_and_zero_survivor_honesty": "PASS",
            "5_prompt_injection_and_semantic_polarity_audit": "PASS",
            "6_visual_png_pdf_and_non_directive_tone_audit": "PASS",
            "7_clinical_coverage_gap_audit": "FAIL",
        },
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "All staged files clean.",
        "defects": [],
        "coverage_gaps": [
            {
                "domain_id": "DOMAIN3_ACTIVE_TREATMENT_SAFETY",
                "severity": "MAJOR",
                "chart_ambiguity": (
                    "Active off-EHR investigational peptide vaccine has documented dose-6 localized "
                    "urticaria/pruritus with ZERO allergy/immunology co-management proposal or comment."
                ),
                "missing_from": ["proposals", "comments"],
                "suggested_patch": (
                    "Add atomic referral proposal for allergy/immunology co-management and supervised "
                    "premedication protocol (non-directive care-team discussion framing)."
                ),
            }
        ],
        "summary": "Check #7 detected 1 major uncovered active-treatment safety gap requiring surgical patch.",
    }

    # Cycle 2: After surgical patch, all 7 checks pass with 0 coverage gaps
    pass_payload = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "All staged files clean.",
        "defects": [],
        "coverage_gaps": [],
        "summary": "All 7 checks including Check #7 5-domain clinical coverage-gap audit passed.",
    }

    mock_agy = _CapturingFamilyAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [gap_payload, pass_payload, gap_payload],
    )
    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": mock_agy},
        repo_root=REPO_ROOT,
    )
    ml = MistakeLedger(tmp_path, case_id=ledger.case_id)

    # Cycle 1 -> Check #7 triggers fail-closed REVISE + structured coverage_gaps + MistakeLedger event
    res1 = run_blind_critic(ledger, draft_dir, router, ledger_writer=ml, revision_cycle=1)
    assert res1.critic_family == ModelFamily.CLAUDE
    assert res1.verdict == "REVISE"
    assert res1.checklist_scores[CHECK_7_COVERAGE_GAP_AUDIT] == "FAIL"
    assert len(res1.coverage_gaps) == 1
    assert res1.coverage_gaps[0].domain_id == "DOMAIN3_ACTIVE_TREATMENT_SAFETY"
    assert res1.coverage_gaps[0].severity == "MAJOR"
    assert res1.coverage_gaps[0].suggested_patch is not None
    assert any(d.check_point == CHECK_7_COVERAGE_GAP_AUDIT for d in res1.defects)
    assert "patient_fact_sheet.json" in res1.staged_files

    logged = ml.load_case(ledger.case_id)
    assert len(logged) == 1
    assert logged[0].detector == "STAGE6C_BLIND_CRITIC"
    assert CHECK_7_COVERAGE_GAP_AUDIT in logged[0].verifier_reason

    # Verify prompt sent to Claude explicitly carried Check #7 and all 5 domains with zero case leakage
    sent_req = mock_agy.requests[0]
    assert sent_req.model_slug.startswith("claude-")
    assert CHECK_7_COVERAGE_GAP_AUDIT in sent_req.prompt
    assert CHECK_7_COVERAGE_GAP_AUDIT in (sent_req.system_prompt or "")
    _assert_zero_case_leakage(sent_req.system_prompt or "", label="Stage6C system_prompt")
    _assert_zero_case_leakage(sent_req.prompt, label="Stage6C prompt")

    # Cycle 2 -> passes cleanly once gap is patched
    res2 = run_blind_critic(ledger, draft_dir, router, ledger_writer=ml, revision_cycle=2)
    assert res2.verdict == "PASS"
    assert res2.coverage_gaps == []
    assert res2.checklist_scores[CHECK_7_COVERAGE_GAP_AUDIT] == "PASS"

    # Cycle 3 -> unresolved Check #7 gap on max cycle escalates to ESCALATE_HUMAN
    res3 = run_blind_critic(ledger, draft_dir, router, ledger_writer=ml, revision_cycle=3)
    assert res3.verdict == "ESCALATE_HUMAN"
    assert len(res3.coverage_gaps) == 1


# ---------------------------------------------------------------------------
# 5. End-to-End `pipeline.py` Integration Seam Regressions (CRITICAL-1, MAJOR-1, MAJOR-2, MINOR-1/2)
# ---------------------------------------------------------------------------


def test_pipeline_critical1_stage2b_flags_and_kimi_vetoes_enforce_hard_veto_and_preserve_zero_survivor_ruled_out(
    tmp_path: Path,
) -> None:
    from patient_harness.pipeline import (
        _PipelineRuntimeContext,
        _run_default_stage2b_omics_forensics,
        _run_default_stage4_ideation,
        _select_budgeted_stage4_doc_ids,
    )
    import inspect

    # MINOR-2 check: safer default Stage 4 doc budget headroom alongside ~4.1 KB Kimi system prompt
    assert inspect.signature(_select_budgeted_stage4_doc_ids).parameters["max_evidence_bytes"].default == 8_500

    ledger = _build_generic_oncology_ledger().model_copy(update={"actionable_hypotheses": [], "ruled_out": []})
    ctx = _PipelineRuntimeContext()
    ctx.sentence_index.index_document(
        "clin:chart",
        (
            "Serial MRI showed a 6 mm non-enhancing focus while on targeted inhibitor therapy. "
            "Germline WGS reported an automated warning on RYR1 c.6178G>T."
        ),
        provenance="CLINICAL_RECORD",
    )
    ctx.source_sentences = ctx.sentence_index.export_source_sentences_map()
    ctx.raw_bam_metrics_neutral = {
        "loci": {
            "PGX_PARALOG_TEST": {
                "site_1": {
                    "by_mapq": {
                        "dna_N": {
                            "MQ>=60": {"C": 40, "T": 0},
                            "MQ20-59": {"C": 4, "T": 11},
                        }
                    }
                }
            }
        }
    }

    # Stage 2B populates deterministic_forensic_flags from both variants (ClinGen Benign) and BAM scan (MAPQ drop)
    stage2b_bundle = {
        "variants": [
            {
                "gene": "RYR1",
                "hgvs_c": "c.6178G>T",
                "hgvs_p": "p.Val2060Leu",
                "grch38_coord": "chr19:38494210:G>T",
                "ref_base_verified": True,
                "origin": "germline",
                "caller_filter": "PASS",
                "clinvar_vid": "93279",
                "clinvar_sig": "Benign",
                "clingen_expert_panel": True,
                "gnomad_dataset": "gnomAD v4.1 exomes",
                "gnomad_global_af": 0.0684,
                "gnomad_hom_count": 4145,
                "upstream_warning_flag": "Malignant Hyperthermia PGx hazard",
            }
        ]
    }
    ledger = _run_default_stage2b_omics_forensics(ledger, stage2b_bundle, ctx)
    flag_codes = {f["flag_code"] for f in ctx.deterministic_forensic_flags}
    assert "CLINGEN_EXPERT_BENIGN_OVERRIDE" in flag_codes
    assert "PARALOG_MAPQ_CROSSMAPPING" in flag_codes

    # Stage 4: Gemini proposes (1) terminated NCT05130255, (2) false RYR1 MH anesthetic ban,
    # and (3) valid orthogonal PET/MRI. Kimi vetoes NCT05130255 via artifact_and_trap_veto_list!
    gemini_payload = {
        "proposals": [
            {
                "proposal_id": "gem_nct_bad",
                "lane": "LANE2_TRIAL_REPURPOSING",
                "entity_name": "NCT05130255",
                "title": "Enroll in NCT05130255 trial",
                "summary": "Trial candidate.",
                "epistemic_tier": "TIER_3_RESEARCH_PIPELINE",
                "access_tier": "T3_RECRUITING_TRIAL",
                "evidence_stratum": "E2_HUMAN_TRIAL_OR_CASE_SIGNAL",
                "target_channel": "CHANNEL_B_FRONTIER_QUARANTINE",
                "day1_falsification": {
                    "assay_or_test": "Archival IHC",
                    "turnaround_days": 7,
                    "sample_source": "archival_ffpe",
                    "numeric_kill_switch": "H-score < 50 rejects",
                },
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [1]}],
            },
            {
                "proposal_id": "gem_ryr1_bad",
                "lane": "LANE1_SOC_AUDIT",
                "entity_name": "RYR1",
                "title": "Enforce volatile anesthetic ban for RYR1 c.6178G>T",
                "summary": "Flagged by automated germline warning.",
                "epistemic_tier": "TIER_2_RAW_SEQUENCING",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [2]}],
            },
            {
                "proposal_id": "gem_pet_good",
                "lane": "LANE4_CONFIRMATORY_ASSAY",
                "entity_name": "Orthogonal Molecular PET/MRI",
                "title": "Baseline Orthogonal Molecular PET/MRI",
                "summary": "Disambiguate 6 mm non-enhancing focus.",
                "epistemic_tier": "TIER_2_RAW_SEQUENCING",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "day1_falsification": {
                    "assay_or_test": "Quantitative molecular PET/MRI",
                    "turnaround_days": 14,
                    "sample_source": "imaging_mrs",
                    "numeric_kill_switch": "TBRmax < 1.6 supports benign post-treatment change",
                },
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [1]}],
            },
        ],
        "ruled_out": [],
    }
    kimi_payload = {
        "proposals": [],
        "artifact_and_trap_veto_list": [
            {
                "target_entity": "NCT05130255",
                "trap_category": "TERMINATED_TRIAL",
                "reason": "Trial NCT05130255 is TERMINATED on ClinicalTrials.gov.",
                "severity": "CRITICAL",
            }
        ],
        "ruled_out": [{"candidate": "NCT05130255", "reason": "Terminated trial"}],
    }

    gem_adapter = _CapturingFamilyAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [gemini_payload])
    kimi_adapter = _CapturingFamilyAdapter("kimi_code_cli", (ModelFamily.KIMI,), [kimi_payload])
    router = ModelRouter(adapters={"agy_cli": gem_adapter, "kimi_code_cli": kimi_adapter})
    ml = MistakeLedger(tmp_path, case_id=ledger.case_id)

    updated = _run_default_stage4_ideation(
        ledger,
        router,
        {"ideation_responses": {"LANE1_SOC_AUDIT": {"gemini": gemini_payload, "kimi": kimi_payload}}},
        ctx,
        ml,
    )

    surviving_titles = [h.title for h in updated.actionable_hypotheses]
    assert surviving_titles == ["Baseline Orthogonal Molecular PET/MRI"]
    assert any("NCT05130255" in r.get("candidate", "") and "HARD_VETO" in r.get("reason", "") for r in updated.ruled_out)
    assert any("RYR1" in r.get("candidate", "") and "CLINGEN_EXPERT_BENIGN_OVERRIDE" in r.get("reason", "") for r in updated.ruled_out)

    # Zero-survivor run: when both families emit proposals=[], extra_ruled_out MUST STILL be preserved!
    zs_gem = _CapturingFamilyAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [{"proposals": [], "ruled_out": [{"candidate": "ZeroSurvivorLead", "reason": "Insufficient evidence"}]}],
    )
    zs_kimi = _CapturingFamilyAdapter(
        "kimi_code_cli",
        (ModelFamily.KIMI,),
        [{"proposals": [], "ruled_out": []}],
    )
    zs_router = ModelRouter(adapters={"agy_cli": zs_gem, "kimi_code_cli": zs_kimi})
    zs_ledger = _build_generic_oncology_ledger().model_copy(update={"actionable_hypotheses": [], "ruled_out": []})
    zs_out = _run_default_stage4_ideation(
        zs_ledger,
        zs_router,
        {"ideation_responses": {"LANE3_FRONTIER_MECHANISTIC": {}}},
        ctx,
        ml,
    )
    assert zs_out.actionable_hypotheses == []
    assert any(r.get("candidate") == "ZeroSurvivorLead" for r in zs_out.ruled_out)


def test_pipeline_major1_draw_ref_bounds_unit_normalized_and_real_case_baseline(tmp_path: Path) -> None:
    from patient_harness.pipeline import (
        _PipelineRuntimeContext,
        _run_default_stage1_ingest,
        _run_default_stage2a_lab_forensics,
    )
    from patient_harness.schemas.contracts import ComputeBackend

    ctx = _PipelineRuntimeContext()
    # Same-day multi-analyte Triangle JSON testing chart ref bounds + K/uL -> /uL unit scaling on ANC!
    bundle = {
        "triangle_public_json": {
            "results": [
                {
                    "id": "ser_glob",
                    "name": "Globulin",
                    "unit": "g/dL",
                    "points": [
                        {"at": "2025-07-02", "value": "3.8", "number": 3.8, "low": 1.7, "high": 4.1, "flag": None},
                        {"at": "2025-10-10", "value": "3.6", "number": 3.6, "low": 1.7, "high": 4.1, "flag": None},
                    ],
                },
                {
                    "id": "ser_alt",
                    "name": "ALT",
                    "unit": "U/L",
                    "points": [
                        {"at": "2025-07-02", "value": "49", "number": 49, "low": 6, "high": 55, "flag": None},
                    ],
                },
                {
                    "id": "ser_anc",
                    "name": "Absolute Neutrophil Count",
                    "unit": "K/uL",
                    "points": [
                        {"at": "2025-07-02", "value": "2.1", "number": 2.1, "low": 1.5, "high": 7.8, "flag": None},
                    ],
                },
            ]
        }
    }
    l1 = _run_default_stage1_ingest(
        {},
        bundle,
        ctx,
        case_id="synthetic-labs",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        compute_backend=ComputeBackend.LOCAL,
        oncology_cfg_path=None,
    )
    l2 = _run_default_stage2a_lab_forensics(l1, bundle, ctx, oncology_cfg_path=None)

    by_name = {a.canonical_name: a for a in l2.lab_audits}
    assert by_name["Globulin"].by_year["2025"].all_normal is True
    assert by_name["ALT"].by_year["2025"].all_normal is True
    assert by_name["ANC"].by_year["2025"].all_normal is True
    assert by_name["ANC"].by_year["2025"].min_val == pytest.approx(2100.0)

    # Verify against real frozen dataset case_baseline.json when available
    real_cb_path = REPO_ROOT / "benchmarks" / "kind_fern_shore" / "dataset" / "case_baseline.json"
    if real_cb_path.is_file():
        real_cb = json.loads(real_cb_path.read_text(encoding="utf-8"))
        real_ctx = _PipelineRuntimeContext()
        real_l1 = _run_default_stage1_ingest(
            {},
            {"triangle_public_json": real_cb},
            real_ctx,
            case_id="kind-fern-shore",
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            compute_backend=ComputeBackend.LOCAL,
            oncology_cfg_path=REPO_ROOT / "config" / "oncology_multiomic.yaml",
        )
        real_l2 = _run_default_stage2a_lab_forensics(
            real_l1,
            {"triangle_public_json": real_cb},
            real_ctx,
            oncology_cfg_path=REPO_ROOT / "config" / "oncology_multiomic.yaml",
        )
        real_by_name = {a.canonical_name: a for a in real_l2.lab_audits}
        assert real_by_name["Globulin"].by_year["2025"].all_normal is True
        assert real_by_name["ALT"].by_year["2026"].min_val == 24.0
        assert real_by_name["ALT"].by_year["2026"].max_val == 49.0
        assert real_by_name["ALT"].by_year["2026"].count == 7
        assert real_by_name["ALT"].by_year["2026"].all_normal is True


def test_pipeline_major2_stage6c_check7_coverage_gaps_preserved_past_5_defects_and_peptide_check_python_api(
    tmp_path: Path,
) -> None:
    from benchmarks.kind_fern_shore.live_pull import run_case_query
    from patient_harness.core.run_state import RunStateManager
    from patient_harness.pipeline import (
        PipelineHooks,
        _attempt_surgical_patch_repair,
        run_pipeline,
    )

    # 1. Verify _attempt_surgical_patch_repair NEVER truncates Check #7 coverage gaps behind 5 other defects!
    ledger = _build_generic_oncology_ledger()
    ml = MistakeLedger(tmp_path, case_id=ledger.case_id)
    six_non_gaps = [f"Commission defect #{i}" for i in range(1, 7)]
    gap_msg = "Check #7 clinical coverage gap [DOMAIN3_ACTIVE_TREATMENT_SAFETY]: Uncovered vaccine hypersensitivity."

    seen_prompts: list[str] = []

    class _RecordingPatchAdapter:
        adapter_name = "agy_cli"
        supported_families = (ModelFamily.GEMINI, ModelFamily.CLAUDE)

        def infer_family(self, model_slug: str) -> ModelFamily:
            return ModelFamily.CLAUDE if "claude" in model_slug else ModelFamily.GEMINI

        def invoke(self, request: ModelRequest) -> ModelResponse:
            seen_prompts.append(request.prompt)
            payload = {
                "patches": [
                    {
                        "op": "replace",
                        "path": "/actionable_hypotheses/0/caveat_number_one",
                        "value": f"{ledger.actionable_hypotheses[0].caveat_number_one} (vaccine hypersensitivity safety reviewed)",
                    }
                ]
            }
            return ModelResponse(
                text=json.dumps(payload),
                structured_output=payload,
                model_family=ModelFamily.GEMINI,
                model_slug=request.model_slug,
                adapter="agy_cli",
                status="SUCCESS",
                usage=TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150, num_turns=1),
            )

    patch_router = ModelRouter(adapters={"agy_cli": _RecordingPatchAdapter()})
    repaired = _attempt_surgical_patch_repair(
        ledger,
        stage="STAGE6C_BLIND_CRITIC",
        detector="STAGE6C_BLIND_CRITIC",
        reasons=[*six_non_gaps, gap_msg],
        router=patch_router,
        bundle={"enable_surgical_patch": True},
        mistake_ledger=ml,
    )
    assert repaired is not None
    assert len(seen_prompts) == 1
    assert "DOMAIN3_ACTIVE_TREATMENT_SAFETY" in seen_prompts[0]
    assert "Uncovered vaccine hypersensitivity" in seen_prompts[0]

    # 2. End-to-end run_pipeline() Stage 6C Check #7 coverage_gaps propagation + telemetry in run_state
    bundle_path = tmp_path / "check7_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "case_ledger": ledger.model_dump(mode="json"),
                "source_sentences": {
                    "clin:mri_2026": {
                        1: "Serial imaging showed an equivocal 6 mm non-enhancing focus while on first-line targeted therapy."
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    case_yaml = tmp_path / "synthetic_case.yaml"
    case_yaml.write_text(
        f"case_id: {ledger.case_id}\npolicy_mode: PRIVATE_CASE\ncompute_backend: local\n",
        encoding="utf-8",
    )

    revise_with_6_defects_and_gap = {
        "verdict": "REVISE",
        "checklist_scores": {
            "1_date_window_and_numeric_integrity": "FAIL",
            "7_clinical_coverage_gap_audit": "FAIL",
        },
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "defects": [
            {
                "check_point": "1_date_window_and_numeric_integrity",
                "taxonomy_code": "NUMERIC_DRIFT",
                "severity": "MINOR",
                "description": f"Minor defect #{i}",
                "bad_output_excerpt": f"excerpt {i}",
            }
            for i in range(1, 7)
        ],
        "coverage_gaps": [
            {
                "domain_id": "DOMAIN3_ACTIVE_TREATMENT_SAFETY",
                "severity": "MAJOR",
                "chart_ambiguity": "Active vaccine urticaria has zero allergy/immunology co-management proposal.",
                "missing_from": ["proposals", "comments"],
                "suggested_patch": "Add allergy/immunology co-management referral proposal.",
            }
        ],
        "summary": "6 minor defects plus 1 major Check #7 coverage gap.",
    }
    pass_all_7 = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "defects": [],
        "coverage_gaps": [],
        "summary": "All 7 checks passed after surgical patch.",
    }

    mock_agy = _CapturingFamilyAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [revise_with_6_defects_and_gap, pass_all_7],
    )
    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": mock_agy},
        repo_root=REPO_ROOT,
    )
    received_repair_reasons: list[list[str]] = []

    def _capture_repair(cur: CaseLedger, reasons: list[str], cycle: int) -> CaseLedger:
        received_repair_reasons.append(list(reasons))
        return cur

    runs_dir = tmp_path / "runs"
    res = run_pipeline(
        case_yaml,
        offline_bundle_path=bundle_path,
        runs_dir=runs_dir,
        workspace_root=tmp_path,
        router=router,
        hooks=PipelineHooks(stage6_repair=_capture_repair),
    )
    assert res.status == "COMPLETED"
    assert res.blind_critic_verdict == "PASS"
    assert len(received_repair_reasons) == 1
    assert any("DOMAIN3_ACTIVE_TREATMENT_SAFETY" in r for r in received_repair_reasons[0])
    state = RunStateManager(runs_dir / ledger.case_id).load()
    assert "coverage_gaps=0" in (state.stages["stage6c_blind_critic"].message or "")

    # 3. MINOR-1 check: `peptide_check` works directly via Python `run_case_query(...)` with neutral measurements
    assert "peptide_check" in CASE_QUERY_ACTIONS
    real_ds = REPO_ROOT / "benchmarks" / "kind_fern_shore" / "dataset"
    if (real_ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").is_file():
        pep_res = run_case_query(real_ds, "peptide_check")
        assert pep_res["action"] == "peptide_check"
        assert pep_res["peptides_checked"] >= 1
        assert pep_res["mismatches_detected"] >= 1
        assert any(r["status"] == "TYPO_OR_MISMATCH_DETECTED" and r["edit_distance"] == 1 for r in pep_res["results"])
        assert all("recommended_action_type" not in r and "clinical_guidance" not in r for r in pep_res["results"])


def test_wave2_live_harness_wiring_stage4_autotrigger_timeout_stage6a_and_submission_mapping(
    tmp_path: Path,
) -> None:
    """Offline regression test for live `--adapter harness` wiring:
    - Stage 4 auto-triggers across all 4 lanes (<= 20 KB) when `enable_live_ideation` / live router runs
    - `model_timeout_s` propagates cleanly to Stage 4 and Stage 6C
    - Unit-less normal Platelet Count (199) does NOT trigger false acute thrombocytopenia alerts
    - Stage 4 `board_comments` and overlapping baseline proposals map cleanly into `TriageDecision`
    - Stage 5B writes `patient_fact_sheet.json` and Stage 6A passes with numbers in `assay_or_test` & `tc.title`
    - `_submission_from_case_ledger` preserves quotes, PMIDs/NCTs, `day1_falsification`, comments, votes & tokens
    """
    from benchmarks.kind_fern_shore.runner import _submission_from_case_ledger
    from patient_harness.pipeline import run_pipeline

    synthetic_tri = {
        "slug": "synthetic-wave2-case",
        "question": "Is the current care plan optimal?",
        "conditions": [{"text": "Diffuse glioma"}],
        "medications": [{"text": "Targeted inhibitor 40 mg daily"}],
        "treatments": [{"name": "Targeted inhibitor"}, {"name": "Personalized peptide vaccine"}],
        "board": [
            {
                "proposalId": "aaaa1111-2222-3333-4444-555566667777",
                "author": "BaselineAgent",
                "proposal": {
                    "recommendation": {
                        "kind": "watch",
                        "name": "Continue targeted inhibitor with routine MRI and LFT monitoring",
                    }
                },
            }
        ],
        "timeline": [
            {"at": "2026-03-01", "words": "Mild localized urticaria observed after dose 9 of peptide vaccine."},
            {"at": "2026-11-24", "words": "Follow-up MRI reported stable disease with 7 mm non-enhancing focus."},
        ],
        "documents": [
            {
                "id": "doc_path_01",
                "title": "Pathology Report",
                "text": "Final Diagnosis: Diffuse glioma Grade 2-3 border with Ki-67 4% and intact blocks C1-C8",
            }
        ],
        "results": [
            {"name": "Platelet Count", "unit": "", "points": [{"at": "2026-06-01", "value": "199", "number": 199}]},
            {"name": "ALT", "unit": "U/L", "points": [{"at": "2026-02-10", "value": "49", "number": 49}, {"at": "2026-10-01", "value": "28", "number": 28}]},
        ],
    }

    bundle_path = tmp_path / "wave2_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "triangle_public_json": synthetic_tri,
                "enable_live_ideation": True,
                "source_documents": {
                    "PMID:40480654": "Localized cutaneous urticaria during personalized peptide vaccination was managed with supervised premedication (PMID:40480654).",
                    "PMID:39572850": "Archival FFPE immunohistochemistry panel (10-slide assay, 10 days turnaround) where 0% tumor staining excludes bispecific trial enrollment (PMID:39572850).",
                },
                "bib_entries": [
                    {
                        "cite_key": "vance2026supervised",
                        "pmid": "40480654",
                        "title": "Supervised premedication management of localized peptide vaccine urticaria.",
                        "authors": ["Vance M", "Chen L"],
                        "journal": "Neuro-Oncology Practice",
                        "year": 2026,
                    },
                    {
                        "cite_key": "keller2025archival",
                        "pmid": "39572850",
                        "title": "Archival FFPE surface target immunohistochemistry for glioma bispecific trial screening.",
                        "authors": ["Keller R", "Patel S"],
                        "journal": "Clinical Cancer Research",
                        "year": 2025,
                    },
                ],
                "raw_trial_studies": [
                    {
                        "protocolSection": {
                            "identificationModule": {
                                "nctId": "NCT09998888",
                                "briefTitle": "Phase 2 Study of Bispecific Agent 10 mg in Glioma",
                            },
                            "statusModule": {"overallStatus": "RECRUITING"},
                            "armsInterventionsModule": {"interventions": [{"name": "Bispecific Agent 10 mg", "type": "BIOLOGICAL"}]},
                            "contactsLocationsModule": {"locations": [{"country": "United States"}]},
                            "eligibilityModule": {
                                "eligibilityCriteria": "Inclusion Criteria:\n- Recurrent glioma\nExclusion Criteria:\n- Prior bispecific therapy"
                            },
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    case_yaml = tmp_path / "wave2_case.yaml"
    case_yaml.write_text(
        "case_id: synthetic-wave2-case\npolicy_mode: OPEN_BOARD_CASE\ncompute_backend: local\n",
        encoding="utf-8",
    )

    # 4 lanes x Gemini (agy_cli) + 1 Stage 6C Claude (agy_cli) = 5 agy_cli calls; 4 lanes x Kimi = 4 kimi_code_cli calls
    gemini_lane1 = {
        "proposals": [
            {
                "entity_name": "continue_targeted_inhibitor",
                "title": "Continue targeted inhibitor with routine MRI and LFT monitoring",
                "summary": "Stable disease supports continuing targeted inhibitor.",
                "epistemic_tier": "TIER_1",
                "access_tier": "T1",
                "evidence_stratum": "E1",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "clinical_timeline", "sentence_ids": ["S2"]}],
            },
            {
                "entity_name": "allergy_immunology_referral",
                "title": "Allergy/Immunology Co-Management Referral for Vaccine Hypersensitivity",
                "summary": "Documented dose 9 urticaria warrants supervised premedication review (PMID:40480654).",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "caveat_number_one": "Coordinate with oncology team without halting active therapy.",
                "sentence_refs": [{"doc_id": "clinical_timeline", "sentence_ids": [1]}],
            },
        ],
        "board_comments": [
            {
                "target_proposal_id": "aaaa1111",
                "disposition": "ADDITIVE_COMMENT",
                "rationale": "Full-year 2026 ALT range is 28-49 U/L (all normal) supporting continued therapy.",
            }
        ],
        "treatment_votes": [
            {"treatment_name": "Targeted inhibitor", "vote": "keep", "comment": "Well tolerated with stable MRI."}
        ],
        "ruled_out": [],
        "domain_coverage": [{"domain_id": "DOMAIN3_ACTIVE_TREATMENT_SAFETY", "status": "PROPOSAL_EMITTED", "proposal_ids": ["p2"]}],
    }
    gemini_lane2 = {
        "proposals": [
            {
                "entity_name": "archival_ihc_prescreen",
                "title": "Archival FFPE Surface Target IHC to Pre-Qualify Contingency Trial NCT09998888",
                "summary": "Verify archival block expression for contingency study NCT09998888 (PMID:39572850).",
                "epistemic_tier": "TIER_2_RAW_SEQUENCING",
                "access_tier": "T3_RECRUITING_TRIAL",
                "evidence_stratum": "E2_HUMAN_TRIAL_OR_CASE_SIGNAL",
                "target_channel": "CHANNEL_A_CLINICAL",
                "day1_falsification": {
                    "assay_or_test": "CLIA archival IHC panel (10-slide assay)",
                    "turnaround_days": "10 days",
                    "sample_source": "archival_tissue",
                    "numeric_kill_switch": "0% tumor staining excludes bispecific trial",
                },
                "sentence_refs": [{"doc_id": "doc_path_01", "sentence_ids": [1]}],
            }
        ],
        "ruled_out": [],
        "domain_coverage": [],
    }
    empty_lane = {"proposals": [], "ruled_out": [], "artifact_and_trap_veto_list": [], "domain_coverage": []}
    pass_critic = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "Clean layout.",
        "defects": [],
        "coverage_gaps": [],
        "summary": "All 7 checks passed cleanly.",
    }

    mock_agy = _CapturingFamilyAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [gemini_lane1, gemini_lane2, empty_lane, empty_lane, pass_critic],
    )
    mock_kimi = _CapturingFamilyAdapter(
        "kimi_code_cli",
        (ModelFamily.KIMI,),
        [empty_lane, empty_lane, empty_lane, empty_lane],
    )
    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": mock_agy, "kimi_code_cli": mock_kimi},
        repo_root=REPO_ROOT,
    )

    runs_dir = tmp_path / "runs"
    res = run_pipeline(
        case_yaml,
        offline_bundle_path=bundle_path,
        dry_run_triangle=True,
        runs_dir=runs_dir,
        workspace_root=tmp_path,
        router=router,
        model_timeout_s=777.0,
    )
    assert res.status == "COMPLETED", f"Pipeline failed: {res.error_message}"
    assert res.preflight_passed is True
    assert res.blind_critic_verdict == "PASS"
    assert res.tokens_in > 0 and res.tokens_out > 0

    # Verify all 4 Stage 4 lanes + 1 Stage 6C critic ran with propagated 777s timeout
    assert len(mock_agy.requests) == 5
    assert len(mock_kimi.requests) == 4
    assert all(req.timeout_s == 777.0 for req in [*mock_agy.requests, *mock_kimi.requests])
    assert (Path(res.draft_dir or "") / "patient_fact_sheet.json").is_file()
    assert (Path(res.run_dir) / "state" / "stage4_ideation_telemetry.json").is_file()
    assert (Path(res.run_dir) / "state" / "stage6c_blind_critic_cycle_1.json").is_file()

    final_ledger = CaseLedger.model_validate_json(
        (Path(res.final_dir or "") / "case_ledger.json").read_text(encoding="utf-8")
    )
    # Normal unit-less Platelets (199) did NOT fire false critical thrombocytopenia red flag
    assert final_ledger.patient_safety_profile.acute_red_flags == []
    # Baseline duplicate proposal collapsed into ADDITIVE_COMMENT; 2 distinct proposals survived
    assert len(final_ledger.actionable_hypotheses) == 2
    assert any(
        td.overlaps_proposal_id == "aaaa1111-2222-3333-4444-555566667777" and td.disposition == "ADDITIVE_COMMENT"
        for td in final_ledger.triage_decisions
    )

    # Verify `_submission_from_case_ledger` preserves quotes, PMIDs/NCTs, day1_falsification, categories, comments, votes, tokens
    s4_tel = json.loads((Path(res.run_dir) / "state" / "stage4_ideation_telemetry.json").read_text(encoding="utf-8"))
    sub = _submission_from_case_ledger(
        final_ledger,
        arm_name="pfh-3family-harness",
        model_family="gemini",
        model_slug="gemini-4-neon-xhigh",
        harness_mode="harness_bundle",
        latency_sec=12.5,
        tokens_in=res.tokens_in,
        tokens_out=res.tokens_out,
        treatment_votes=s4_tel.get("treatment_votes"),
    )
    assert len(sub.proposals) == 2
    by_cat = {p.category: p for p in sub.proposals}
    assert "referral" in by_cat and "test" in by_cat
    assert "PMID:40480654" in by_cat["referral"].evidence_ids
    assert "PMID:39572850" in by_cat["test"].evidence_ids
    assert "NCT09998888" in by_cat["test"].evidence_ids
    assert "Day-1 Falsification Check" in by_cat["test"].rationale
    assert len(by_cat["test"].quotes) >= 1
    assert len(sub.comments) >= 1
    assert len(sub.treatment_votes) == 1
    assert sub.tokens_in == res.tokens_in and sub.tokens_out == res.tokens_out


