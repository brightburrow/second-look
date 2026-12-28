"""Offline unit, contract, CLI, and end-to-end tests for single-model default execution.

Covers:
  - config/models.yaml default_mode + single_model_default while preserving roles:
  - PreflightReport.critic_mode ('single_model_fresh_context' vs strict 'disjoint_family')
  - ModelRouter.resolve_single_model_binding, run_stage4_single_model, allow_same_family critic
  - DivergentIdeationEngine single_model=True + build_single_model_system_prompt (zero 2nd model calls)
  - run_blind_critic allow_same_family=True fresh-context read-only review
  - CLI `harness run <folder>` default single-model across Gemini, Claude (--model), and Kimi (--model)
  - Full Stages 0 -> 7 single-model local patient folder run sealing Channels A/B/C + SHA256SUMS.txt
  - Experimental --multi-model opt-in + zero-leak scan

100% offline (NO_NETWORK=1), zero live API/LLM calls, zero secret/case leaks.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
from unittest.mock import patch

from pydantic import ValidationError
import pytest
import yaml

from patient_harness.builders.render_deliverables import (
    render_draft_deliverables,
    verify_sha256sums,
)
from patient_harness.cli import build_parser, main as cli_main
from patient_harness.core.log_redactor import scan_workspace_for_leaks
from patient_harness.core.run_state import RunStateManager
from patient_harness.grounding.sentence_index import SentenceIndex
from patient_harness.ideation.divergent_engine import (
    ALL_CLINICAL_COVERAGE_DOMAINS,
    HARD_ATOMICITY_RULE,
    DivergentIdeationEngine,
    build_single_model_system_prompt,
)
from patient_harness.models.base import (
    AdapterProfile,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
    TokenUsage,
)
from patient_harness.models.router import ModelRouter, RoleBinding
from patient_harness.pipeline import run_pipeline
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    CoverageManifest,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    PatientSafetyProfile,
    PreflightReport,
    SentenceRef,
)
from patient_harness.verifiers.blind_critic import (
    REQUIRED_CRITIC_CHECKS,
    run_blind_critic,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

REPO_ROOT = Path(__file__).resolve().parent.parent


class _RecordingAdapter:
    """Offline mock adapter recording every ModelRequest (model_slug, stage, conversation_id, files)."""

    def __init__(
        self,
        adapter_name: str,
        supported_families: tuple[ModelFamily, ...],
        responses: list[dict[str, Any] | Exception] | None = None,
        *,
        default_response: dict[str, Any] | None = None,
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families
        self._queue: list[dict[str, Any] | Exception] = list(responses or [])
        self._default_response = default_response
        self.requests: list[ModelRequest] = []
        self.seen_staged_names: list[list[str]] = []

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = (model_slug or "").strip().lower()
        if low.startswith("claude-"):
            return ModelFamily.CLAUDE
        if low.startswith("kimi") or low.startswith("k3"):
            return ModelFamily.KIMI
        return ModelFamily.GEMINI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        self.seen_staged_names.append([Path(p).name for p in request.scoped_ro_files])
        if self._queue:
            item = self._queue.pop(0)
        elif self._default_response is not None:
            item = self._default_response
        else:
            raise AssertionError(
                f"Unexpected call to adapter '{self.adapter_name}' with model '{request.model_slug}' (stage={request.stage})"
            )
        if isinstance(item, Exception):
            raise item
        fam = self.infer_family(request.model_slug)
        return ModelResponse(
            text=json.dumps(item),
            structured_output=item,
            model_family=fam,
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=250, output_tokens=110, total_tokens=360, num_turns=1),
        )


def _write_pdf(path: Path, page_texts: list[str]) -> Path:
    try:
        import pymupdf as _pdf_mod  # type: ignore[import-untyped]
    except ImportError:
        import fitz as _pdf_mod  # type: ignore[import-untyped]

    doc = _pdf_mod.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def _build_local_patient_folder(base_dir: Path, name: str = "maple-brook-patient") -> Path:
    folder = base_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    _write_pdf(
        folder / "pathology_report.pdf",
        [
            "PATHOLOGY REPORT: Moderately differentiated pancreatic ductal adenocarcinoma. "
            "KRAS c.35G>A (p.Gly12Asp) detected with intact mismatch repair proteins."
        ],
    )
    (folder / "clinic_note.md").write_text(
        "# Oncology Consultation\n"
        "Patient is clinically stable on maintenance therapy with ECOG performance status 1.\n",
        encoding="utf-8",
    )
    (folder / "question.txt").write_text(
        "What diagnostic tests or clinical trials should I discuss with my oncology team?",
        encoding="utf-8",
    )
    (folder / "labs.csv").write_text(
        "date,test_name,value,unit,abnormal_flag,ref_low,ref_high,facility\n"
        "2026-02-10,ALT (SGPT),34,U/L,,7,40,River Lab\n"
        "2026-07-15,ALT,27,U/L,,7,40,River Lab\n"
        "2026-07-15,Hemoglobin,13.1,g/dL,,11.5,15.5,River Lab\n"
        "2026-07-15,Creatinine,0.82,mg/dL,,0.6,1.2,River Lab\n",
        encoding="utf-8",
    )
    (folder / "medications.csv").write_text(
        "medication,dose,status,start_date,notes\n"
        "Olaparib,300 mg PO BID,ACTIVE,2026-01-10,Maintenance therapy\n",
        encoding="utf-8",
    )
    (folder / "tumor.vcf").write_text(
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38.fa\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
        "chr12\t25245350\t.\tC\tT\t99\tPASS\tGENE=KRAS;HGVS_C=c.35G>A;HGVS_P=p.Gly12Asp\tGT:AD:DP:AF\t0/1:120,80:200:0.40\n",
        encoding="utf-8",
    )
    return folder


def _stage4_soc_payload(doc_id: str = "clinic_note_md") -> dict[str, Any]:
    return {
        "proposals": [
            {
                "entity_name": "maintenance_monitoring",
                "title": "Continue current maintenance therapy with routine lab and imaging monitoring",
                "summary": (
                    "Patient is clinically stable on maintenance therapy with ECOG performance status 1 "
                    "and normal ALT range 27-34 U/L; discuss biomarker-matched contingency options at routine review."
                ),
                "stance": "stay_the_course",
                "coverage_domain": "DOMAIN3_ACTIVE_TREATMENT_SAFETY",
                "proposal_action_type": "stay_the_course",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "caveat_number_one": "Review any testing or trial options with the treating oncology team.",
                "sentence_refs": [{"doc_id": doc_id, "sentence_ids": [1]}],
            }
        ],
        "artifact_and_trap_veto_list": [
            {
                "target_entity": "NCT05130255",
                "trap_category": "INACTIVE_TRIAL",
                "reason": "Terminated trial excluded from active recommendations.",
                "severity": "CRITICAL",
            }
        ],
        "ruled_out": [
            {
                "candidate": "NCT05130255",
                "reason": "Terminated study ruled out by forensic check.",
            }
        ],
        "domain_coverage": {
            "DOMAIN1_IMAGING_RESPONSE": "No acute imaging discordance documented.",
            "DOMAIN2_PATHOLOGY_CLASSIFIER": "Pathology diagnosis is concordant.",
            "DOMAIN3_ACTIVE_TREATMENT_SAFETY": {
                "status": "PROPOSAL_EMITTED",
                "proposal_ids": ["p1"],
            },
            "DOMAIN4_BIOMARKER_TRIAL_READINESS": "Contingency trial pre-screening noted for care-team discussion.",
            "DOMAIN5_GERMLINE_PGX_MED_SAFETY": "Labs and active medication safety verified.",
        },
        "stay_the_course_rationale": "Stable clinical status and normal serial labs support routine care-team surveillance.",
    }


def _empty_stage4_payload() -> dict[str, Any]:
    return {
        "proposals": [],
        "artifact_and_trap_veto_list": [],
        "ruled_out": [],
        "domain_coverage": {},
    }


def _pass_critic_payload() -> dict[str, Any]:
    return {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "All draft deliverables rendered cleanly.",
        "defects": [],
        "coverage_gaps": [],
        "summary": "All 7 fresh-context audit checks passed.",
    }


# ---------------------------------------------------------------------------
# 1. config/models.yaml + ModelRouter single-model defaults
# ---------------------------------------------------------------------------


def test_models_yaml_single_model_default_and_roles_intact() -> None:
    models_yaml = REPO_ROOT / "config" / "models.yaml"
    raw = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    assert raw["default_mode"] == "single_model"
    sm = raw["single_model_default"]
    assert sm["adapter"] == "agy_cli"
    assert sm["model"] == "gemini-4-neon-xhigh"
    assert sm["model_family"] == "gemini"
    assert sm["profile"] == "PURE_TEXT_ZERO_TOOL"
    assert sm["on_quota_exhausted"] == "no_downgrade_pause"
    # Existing multi-model roles preserved untouched
    assert raw["roles"]["stage_4_ideator_a"]["model"] == "gemini-4-neon-xhigh"
    assert raw["roles"]["stage_4_ideator_b"]["model"] == "kimi-code/k3.1-pro"
    assert raw["roles"]["stage_6c_blind_critic"]["model"] == "claude-opus-5-5-high"

    router = ModelRouter.from_yaml(models_yaml)
    assert router.default_mode == "single_model"
    assert router.single_model_default.adapter == "agy_cli"
    assert router.single_model_default.model_slug == "gemini-4-neon-xhigh"
    assert router.single_model_default.family == ModelFamily.GEMINI

    # Forbidden quota policy on single_model_default fails closed
    with pytest.raises(ValueError, match="no_downgrade_pause"):
        ModelRouter(
            config={
                "on_quota_exhausted": "no_downgrade_pause",
                "single_model_default": {
                    "adapter": "agy_cli",
                    "model": "gemini-4-neon-xhigh",
                    "on_quota_exhausted": "downgrade_to_flash",
                },
            }
        )


def test_router_resolve_single_model_binding_and_stage4_single_model() -> None:
    fake_agy = _RecordingAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), default_response={"ok": True})
    fake_kimi = _RecordingAdapter("kimi_code_cli", (ModelFamily.KIMI,), default_response={"ok": True})
    fake_plat = _RecordingAdapter("kimi_platform_api", (ModelFamily.KIMI,), default_response={"ok": True})

    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": fake_agy, "kimi_code_cli": fake_kimi, "kimi_platform_api": fake_plat},
    )

    b_default = router.resolve_single_model_binding()
    assert b_default.adapter == "agy_cli"
    assert b_default.model_slug == "gemini-4-neon-xhigh"
    assert b_default.family == ModelFamily.GEMINI

    b_claude = router.resolve_single_model_binding("claude-opus-5-5-high")
    assert b_claude.adapter == "agy_cli"
    assert b_claude.model_slug == "claude-opus-5-5-high"
    assert b_claude.family == ModelFamily.CLAUDE

    b_kimi_cli = router.resolve_single_model_binding("kimi-code/k3.1-pro")
    assert b_kimi_cli.adapter == "kimi_code_cli"
    assert b_kimi_cli.model_slug == "kimi-code/k3.1-pro"
    assert b_kimi_cli.family == ModelFamily.KIMI

    b_kimi_plat = router.resolve_single_model_binding("kimi-k3.1-pro")
    assert b_kimi_plat.adapter == "kimi_platform_api"
    assert b_kimi_plat.model_slug == "kimi-k3.1-pro"
    assert b_kimi_plat.family == ModelFamily.KIMI

    b_kimi_plat_flag = router.resolve_single_model_binding("kimi-code/k3.1-pro", use_kimi_platform=True)
    assert b_kimi_plat_flag.adapter == "kimi_platform_api"
    assert b_kimi_plat_flag.model_slug == "kimi-k3.1-pro"
    assert b_kimi_plat_flag.family == ModelFamily.KIMI

    # run_stage4_single_model invokes ONLY Gemini (zero calls to Kimi)
    res_g = router.run_stage4_single_model("Test packet")
    assert res_g.proposing_families == (ModelFamily.GEMINI,)
    assert set(res_g.responses.keys()) == {ModelFamily.GEMINI}
    assert len(fake_agy.requests) == 1
    assert fake_agy.requests[0].model_slug == "gemini-4-neon-xhigh"
    assert len(fake_kimi.requests) == 0
    assert len(fake_plat.requests) == 0

    # QuotaPauseError propagates with zero downgrade
    quota_agy = _RecordingAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        responses=[QuotaPauseError("Quota exhausted", policy="no_downgrade_pause", model_slug="gemini-4-neon-xhigh")],
    )
    router_q = ModelRouter(adapters={"agy_cli": quota_agy, "kimi_code_cli": fake_kimi})
    with pytest.raises(QuotaPauseError):
        router_q.run_stage4_single_model("Test packet")
    assert len(quota_agy.requests) == 1
    assert len(fake_kimi.requests) == 0


def test_router_select_and_run_blind_critic_allow_same_family_vs_strict_default() -> None:
    fake_agy = _RecordingAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), default_response=_pass_critic_payload())
    fake_kimi = _RecordingAdapter("kimi_code_cli", (ModelFamily.KIMI,), default_response=_pass_critic_payload())
    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": fake_agy, "kimi_code_cli": fake_kimi},
    )

    # Default allow_same_family=False MUST still raise Self-grading violation
    with pytest.raises(ValueError, match="Self-grading violation"):
        router.select_blind_critic([ModelFamily.GEMINI], requested_critic_family=ModelFamily.GEMINI)
    with pytest.raises(ValueError, match="Self-grading violation"):
        router.run_stage6c_blind_critic("Audit", proposing_families=[ModelFamily.CLAUDE])

    # allow_same_family=True returns fresh-context RoleBinding for single model without error
    gem_binding = router.resolve_single_model_binding("gemini-4-neon-xhigh")
    critic_b = router.select_blind_critic(
        [ModelFamily.GEMINI],
        allow_same_family=True,
        single_model_binding=gem_binding,
    )
    assert critic_b.family == ModelFamily.GEMINI
    assert critic_b.model_slug == "gemini-4-neon-xhigh"
    assert critic_b.allow_python_exec is False
    assert critic_b.stage == "stage6c"

    resp = router.run_stage6c_blind_critic(
        "Fresh context audit",
        proposing_families=[ModelFamily.GEMINI],
        allow_same_family=True,
        single_model_binding=gem_binding,
    )
    assert resp.model_family == ModelFamily.GEMINI
    assert resp.model_slug == "gemini-4-neon-xhigh"
    assert fake_agy.requests[-1].conversation_id is None
    assert fake_agy.requests[-1].allow_python_exec is False
    assert fake_agy.requests[-1].stage == "stage6c"
    assert len(fake_kimi.requests) == 0


# ---------------------------------------------------------------------------
# 2. Contracts: PreflightReport(critic_mode=...) vs CaseLedger validator
# ---------------------------------------------------------------------------


def test_contracts_preflight_critic_mode_fresh_context_vs_strict_disjoint() -> None:
    ref = SentenceRef(
        doc_id="clinic_note",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Patient is stable on maintenance therapy.",
    )
    hyp = FrontierHypothesis(
        hypothesis_id="H1_SINGLE",
        lane="LANE1_SOC_AUDIT",
        title="Continue current maintenance therapy with routine monitoring",
        summary="Stable disease supports continued care-team surveillance.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        caveat_number_one="Discuss at next clinic visit.",
        sentence_refs=[ref],
    )
    base_kwargs: dict[str, Any] = {
        "case_id": "single-mode-contract",
        "policy_mode": CasePolicyMode.PRIVATE_CASE,
        "patient_question": "What should I ask my doctor?",
        "coverage_manifest": CoverageManifest(
            case_id="single-mode-contract",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        "patient_safety_profile": PatientSafetyProfile(age_years_or_bracket="50 to 59"),
        "actionable_hypotheses": [hyp],
    }

    # Default critic_mode="disjoint_family" MUST still raise Self-grading violation!
    disjoint_report = PreflightReport(
        run_id="r_disjoint",
        prose_number_audit_passed=True,
        quote_checks_passed=True,
        citation_doi_title_checks_passed=True,
        live_nct_checks_passed=True,
        zero_leak_secret_passed=True,
        blind_critic_family=ModelFamily.GEMINI,
        critic_assignment={"H1_SINGLE": ModelFamily.GEMINI},
        blind_critic_verdict="PASS",
        passed=True,
    )
    assert disjoint_report.critic_mode == "disjoint_family"
    with pytest.raises(ValidationError, match="Self-grading violation"):
        CaseLedger(**base_kwargs, preflight_report=disjoint_report)

    # critic_mode="single_model_fresh_context" MUST pass CaseLedger validation cleanly!
    single_report = PreflightReport(
        run_id="r_single",
        prose_number_audit_passed=True,
        quote_checks_passed=True,
        citation_doi_title_checks_passed=True,
        live_nct_checks_passed=True,
        zero_leak_secret_passed=True,
        critic_mode="single_model_fresh_context",
        blind_critic_family=ModelFamily.GEMINI,
        critic_assignment={"H1_SINGLE": ModelFamily.GEMINI},
        blind_critic_verdict="PASS",
        passed=True,
    )
    ledger_ok = CaseLedger(**base_kwargs, preflight_report=single_report)
    assert ledger_ok.preflight_report is not None
    assert ledger_ok.preflight_report.critic_mode == "single_model_fresh_context"
    assert ledger_ok.preflight_report.passed is True


# ---------------------------------------------------------------------------
# 3. DivergentIdeationEngine(single_model=True) & run_blind_critic(allow_same_family=True)
# ---------------------------------------------------------------------------


def test_divergent_engine_single_model_prompt_and_zero_second_model(tmp_path: Path) -> None:
    prompt_txt = build_single_model_system_prompt("LANE1_SOC_AUDIT", tool_assisted=True, harness_bin="harness")
    for dom in ALL_CLINICAL_COVERAGE_DOMAINS:
        assert dom in prompt_txt
    assert HARD_ATOMICITY_RULE in prompt_txt
    assert "artifact_and_trap_veto_list" in prompt_txt
    assert "ruled_out" in prompt_txt
    assert "harness case-query" in prompt_txt
    assert "harness bio-query" in prompt_txt

    sidx = SentenceIndex()
    sidx.index_document(
        "clinic_note_md",
        "Patient is clinically stable on maintenance therapy with ECOG performance status 1.",
        provenance="CLINICAL_RECORD",
    )

    # A. Gemini single-model -> ZERO calls to Kimi
    agy_gem = _RecordingAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [_stage4_soc_payload()])
    kimi_unused = _RecordingAdapter("kimi_code_cli", (ModelFamily.KIMI,))
    router_g = ModelRouter(adapters={"agy_cli": agy_gem, "kimi_code_cli": kimi_unused})
    engine_g = DivergentIdeationEngine(
        router_g,
        sentence_index=sidx,
        mistake_ledger=MistakeLedger(tmp_path, case_id="sm-gem"),
        single_model=True,
        single_model_binding=router_g.resolve_single_model_binding("gemini-4-neon-xhigh"),
    )
    out_g = engine_g.run_lane("sm-gem", "LANE1_SOC_AUDIT", {"diagnosis": "PDAC"}, source_doc_ids=["clinic_note_md"])
    assert out_g.proposing_families == [ModelFamily.GEMINI]
    assert len(agy_gem.requests) == 1
    assert agy_gem.requests[0].model_slug == "gemini-4-neon-xhigh"
    assert len(kimi_unused.requests) == 0
    assert len(out_g.proposals) == 1
    assert len(out_g.artifact_and_trap_veto_list) == 1
    assert len(out_g.ruled_out) == 1

    # B. Kimi single-model -> ZERO calls to agy_cli
    agy_unused = _RecordingAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE))
    kimi_only = _RecordingAdapter("kimi_code_cli", (ModelFamily.KIMI,), [_stage4_soc_payload()])
    router_k = ModelRouter(adapters={"agy_cli": agy_unused, "kimi_code_cli": kimi_only})
    engine_k = DivergentIdeationEngine(
        router_k,
        sentence_index=sidx,
        mistake_ledger=MistakeLedger(tmp_path, case_id="sm-kimi"),
        single_model=True,
        single_model_binding=router_k.resolve_single_model_binding("kimi-code/k3.1-pro"),
    )
    out_k = engine_k.run_lane("sm-kimi", "LANE1_SOC_AUDIT", {"diagnosis": "PDAC"}, source_doc_ids=["clinic_note_md"])
    assert out_k.proposing_families == [ModelFamily.KIMI]
    assert len(kimi_only.requests) == 1
    assert kimi_only.requests[0].model_slug == "kimi-code/k3.1-pro"
    assert len(agy_unused.requests) == 0


def test_blind_critic_allow_same_family_fresh_context_readonly_staging(tmp_path: Path) -> None:
    ref = SentenceRef(
        doc_id="clinic_note_md",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Patient is clinically stable on maintenance therapy with ECOG performance status 1.",
    )
    hyp = FrontierHypothesis(
        hypothesis_id="H1_SOC",
        lane="LANE1_SOC_AUDIT",
        title="Continue maintenance therapy",
        summary="Patient is clinically stable on maintenance therapy.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        caveat_number_one="Discuss with oncologist.",
        sentence_refs=[ref],
    )
    ledger = CaseLedger(
        case_id="critic-fresh-test",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="What should I discuss?",
        coverage_manifest=CoverageManifest(
            case_id="critic-fresh-test",
            captured_at_utc=datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="50 to 59"),
        actionable_hypotheses=[hyp],
    )
    draft = render_draft_deliverables(ledger, tmp_path / "run_critic")
    # Drop forbidden writer CoT / secret files into draft_dir to prove staging strips them
    (draft.draft_dir / "writer_chain_of_thought.txt").write_text("SECRET COT", encoding="utf-8")
    (draft.draft_dir / "secret_tokens.env").write_text("TOKEN=123", encoding="utf-8")

    agy_gem = _RecordingAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [_pass_critic_payload()])
    router = ModelRouter(adapters={"agy_cli": agy_gem})
    gem_binding = router.resolve_single_model_binding("gemini-4-neon-xhigh")

    # Default allow_same_family=False MUST still reject Gemini grading Gemini!
    with pytest.raises(ValueError, match="Self-grading violation"):
        run_blind_critic(ledger, draft.draft_dir, router, requested_critic_family=ModelFamily.GEMINI)

    # allow_same_family=True succeeds in fresh context with staged read-only deliverables only
    res = run_blind_critic(
        ledger,
        draft.draft_dir,
        router,
        allow_same_family=True,
        single_model_binding=gem_binding,
    )
    assert res.verdict == "PASS"
    assert res.critic_family == ModelFamily.GEMINI
    assert res.critic_model_slug == "gemini-4-neon-xhigh"
    assert len(agy_gem.requests) == 1
    assert agy_gem.requests[0].conversation_id is None
    assert agy_gem.requests[0].allow_python_exec is False
    assert agy_gem.requests[0].stage == "stage6c"
    assert "writer_chain_of_thought.txt" not in agy_gem.seen_staged_names[0]
    assert "secret_tokens.env" not in agy_gem.seen_staged_names[0]
    assert "channel_a_clinical_brief.md" in agy_gem.seen_staged_names[0]


# ---------------------------------------------------------------------------
# 4. CLI `harness run <folder>` Default Single-Model Across Gemini / Claude / Kimi
# ---------------------------------------------------------------------------


def test_cli_harness_run_defaults_single_model_for_gemini_claude_and_kimi(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    folder = _build_local_patient_folder(tmp_path)

    # Check --help text explicitly mentions single-model default, --model, and --multi-model
    env = dict(os.environ)
    src_dir = REPO_ROOT / "src"
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    proc = subprocess.run(
        [sys.executable, "-m", "patient_harness.cli", "run", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "single-model" in proc.stdout.lower() or "single ai model" in proc.stdout.lower()
    assert "--model" in proc.stdout
    assert "--multi-model" in proc.stdout

    # Offline bundle enabling Stage 4 single-lane ideation without overriding router
    bundle_path = tmp_path / "ideation_trigger_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "ideation_lane_facts": {
                    "LANE1_SOC_AUDIT": {
                        "diagnosis": "Pancreatic ductal adenocarcinoma",
                        "medications": ["Olaparib"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    def _run_cli_with_model(
        case_id: str,
        model_flag: list[str],
        agy_adapter: _RecordingAdapter,
        kimi_adapter: _RecordingAdapter,
        plat_adapter: _RecordingAdapter,
    ) -> tuple[dict[str, Any], Path]:
        runs_dir = tmp_path / f"runs_{case_id}"
        fake_router = ModelRouter.from_yaml(
            REPO_ROOT / "config" / "models.yaml",
            adapters={
                "agy_cli": agy_adapter,
                "kimi_code_cli": kimi_adapter,
                "kimi_platform_api": plat_adapter,
            },
            repo_root=REPO_ROOT,
        )
        with patch("patient_harness.pipeline._resolve_router", return_value=fake_router):
            rc = cli_main(
                [
                    "run",
                    str(folder),
                    "--case-id",
                    case_id,
                    "--offline-bundle",
                    str(bundle_path),
                    "--runs-dir",
                    str(runs_dir),
                    "--json",
                    *model_flag,
                ]
            )
        assert rc == 0, f"CLI failed for {case_id} ({model_flag})"
        out = json.loads(capsys.readouterr().out)
        return out, runs_dir / case_id

    # Case A: Default (no --model) -> ONLY gemini-4-neon-xhigh via agy_cli (ZERO Kimi, ZERO Claude!)
    agy_a = _RecordingAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [_stage4_soc_payload(), _pass_critic_payload()])
    kimi_a = _RecordingAdapter("kimi_code_cli", (ModelFamily.KIMI,))
    plat_a = _RecordingAdapter("kimi_platform_api", (ModelFamily.KIMI,))
    out_a, run_a = _run_cli_with_model("case-default-gemini", [], agy_a, kimi_a, plat_a)
    assert out_a["status"] == "COMPLETED"
    assert out_a["preflight_passed"] is True
    assert len(agy_a.requests) == 2  # 1 Stage 4 + 1 Stage 6C fresh-context review
    assert {r.model_slug for r in agy_a.requests} == {"gemini-4-neon-xhigh"}
    assert len(kimi_a.requests) == 0
    assert len(plat_a.requests) == 0
    state_a = RunStateManager(run_a).load()
    assert state_a.metadata["execution_mode"] == "single_model"
    assert state_a.metadata["primary_model"] == "gemini-4-neon-xhigh"

    # Case B: --model claude-opus-5-5-high -> ONLY claude-opus-5-5-high via agy_cli (ZERO Gemini, ZERO Kimi!)
    agy_b = _RecordingAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [_stage4_soc_payload(), _pass_critic_payload()])
    kimi_b = _RecordingAdapter("kimi_code_cli", (ModelFamily.KIMI,))
    plat_b = _RecordingAdapter("kimi_platform_api", (ModelFamily.KIMI,))
    out_b, run_b = _run_cli_with_model(
        "case-single-claude", ["--model", "claude-opus-5-5-high"], agy_b, kimi_b, plat_b
    )
    assert out_b["status"] == "COMPLETED"
    assert out_b["preflight_passed"] is True
    assert len(agy_b.requests) == 2
    assert {r.model_slug for r in agy_b.requests} == {"claude-opus-5-5-high"}
    assert all(r.model_slug.startswith("claude-") for r in agy_b.requests)
    assert len(kimi_b.requests) == 0
    assert len(plat_b.requests) == 0
    state_b = RunStateManager(run_b).load()
    assert state_b.metadata["execution_mode"] == "single_model"
    assert state_b.metadata["primary_model"] == "claude-opus-5-5-high"

    # Case C: --model kimi-code/k3.1-pro -> ONLY kimi-code/k3.1-pro via kimi_code_cli (ZERO calls to agy_cli!)
    agy_c = _RecordingAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE))
    kimi_c = _RecordingAdapter("kimi_code_cli", (ModelFamily.KIMI,), [_stage4_soc_payload(), _pass_critic_payload()])
    plat_c = _RecordingAdapter("kimi_platform_api", (ModelFamily.KIMI,))
    out_c, run_c = _run_cli_with_model(
        "case-single-kimi", ["--model", "kimi-code/k3.1-pro"], agy_c, kimi_c, plat_c
    )
    assert out_c["status"] == "COMPLETED"
    assert out_c["preflight_passed"] is True
    assert len(kimi_c.requests) == 2
    assert {r.model_slug for r in kimi_c.requests} == {"kimi-code/k3.1-pro"}
    assert len(agy_c.requests) == 0
    assert len(plat_c.requests) == 0
    state_c = RunStateManager(run_c).load()
    assert state_c.metadata["execution_mode"] == "single_model"
    assert state_c.metadata["primary_model"] == "kimi-code/k3.1-pro"


# ---------------------------------------------------------------------------
# 5. End-to-End Stages 0 -> 7 Single-Model Pipeline on Local Patient Folder
# ---------------------------------------------------------------------------


def test_end_to_end_single_model_local_folder_stages_0_to_7_sealed_deliverables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    folder = _build_local_patient_folder(tmp_path, name="cedar-hollow-single")

    # All 4 Stage 4 lanes + 1 Stage 6C fresh-context review = 5 calls, ALL on gemini-4-neon-xhigh!
    agy_single = _RecordingAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [
            _stage4_soc_payload("doc_001_clinic_note"),
            _empty_stage4_payload(),
            _empty_stage4_payload(),
            _empty_stage4_payload(),
            _pass_critic_payload(),
        ],
    )
    kimi_unused = _RecordingAdapter("kimi_code_cli", (ModelFamily.KIMI,))
    plat_unused = _RecordingAdapter("kimi_platform_api", (ModelFamily.KIMI,))

    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={
            "agy_cli": agy_single,
            "kimi_code_cli": kimi_unused,
            "kimi_platform_api": plat_unused,
        },
        repo_root=REPO_ROOT,
    )

    trigger_bundle = tmp_path / "enable_stage4.json"
    trigger_bundle.write_text(json.dumps({"enable_live_ideation": True}), encoding="utf-8")

    runs_dir = tmp_path / "runs_e2e"
    result = run_pipeline(
        folder_path=folder,
        offline_bundle_path=trigger_bundle,
        runs_dir=runs_dir,
        workspace_root=tmp_path,
        router=router,
    )

    assert result.status == "COMPLETED", f"Single-model E2E failed: {result.error_message}"
    assert result.case_id == "cedar-hollow-single"
    assert result.policy_mode == CasePolicyMode.PRIVATE_CASE
    assert result.preflight_passed is True
    assert result.blind_critic_verdict == "PASS"

    # Strictly ONE model invoked across the entire run (4 Stage 4 lanes + 1 Stage 6C review)
    assert len(agy_single.requests) == 5
    assert {req.model_slug for req in agy_single.requests} == {"gemini-4-neon-xhigh"}
    assert all(req.conversation_id is None for req in agy_single.requests)
    assert agy_single.requests[-1].stage == "stage6c"
    assert len(kimi_unused.requests) == 0
    assert len(plat_unused.requests) == 0

    # Verify RunState metadata records single_model + primary_model
    state = RunStateManager(runs_dir / result.case_id).load()
    assert state.metadata["execution_mode"] == "single_model"
    assert state.metadata["primary_model"] == "gemini-4-neon-xhigh"

    # Verify sealed Channel A/B/C deliverables + SHA256SUMS.txt
    final_dir = Path(result.final_dir or "")
    assert final_dir.is_dir()
    for fname in (
        "channel_a_clinical_brief.md",
        "channel_a_clinical_brief.pdf",
        "channel_b_frontier_dossier.md",
        "channel_b_frontier_dossier.pdf",
        "channel_c_patient_guide.md",
        "channel_c_patient_guide.pdf",
        "case_ledger.json",
        "SHA256SUMS.txt",
    ):
        assert (final_dir / fname).is_file(), f"Missing sealed deliverable: {fname}"

    sha_ok, sha_errs = verify_sha256sums(final_dir)
    assert sha_ok, f"SHA256SUMS failed: {sha_errs}"

    sealed_ledger = CaseLedger.model_validate_json((final_dir / "case_ledger.json").read_text(encoding="utf-8"))
    assert sealed_ledger.preflight_report is not None
    assert sealed_ledger.preflight_report.passed is True
    assert sealed_ledger.preflight_report.critic_mode == "single_model_fresh_context"
    assert sealed_ledger.preflight_report.blind_critic_family == ModelFamily.GEMINI
    assert len(sealed_ledger.actionable_hypotheses) == 1
    assert sealed_ledger.actionable_hypotheses[0].proposing_model_families == [ModelFamily.GEMINI]
    assert any("NCT05130255" in json.dumps(ro) for ro in sealed_ledger.ruled_out)


# ---------------------------------------------------------------------------
# 6. Experimental --multi-model opt-in & zero-leak hygiene
# ---------------------------------------------------------------------------


def test_cli_multi_model_flag_and_zero_leak_hygiene(tmp_path: Path) -> None:
    parser = build_parser()
    ns_default = parser.parse_args(["run", str(tmp_path)])
    assert ns_default.multi_model is False
    assert ns_default.model is None

    ns_multi = parser.parse_args(["run", str(tmp_path), "--multi-model", "--model", "claude-opus-5-5-high"])
    assert ns_multi.multi_model is True
    assert ns_multi.model == "claude-opus-5-5-high"

    leaks = scan_workspace_for_leaks(
        REPO_ROOT,
        include_paths=[
            "config/models.yaml",
            "src/patient_harness/schemas/contracts.py",
            "src/patient_harness/models/router.py",
            "src/patient_harness/ideation/divergent_engine.py",
            "src/patient_harness/ideation/surgical_patch.py",
            "src/patient_harness/verifiers/blind_critic.py",
            "src/patient_harness/verifiers/preflight_gate.py",
            "src/patient_harness/pipeline.py",
            "src/patient_harness/cli.py",
            "README.md",
            "tests/test_single_model_default.py",
        ],
        check_paths=True,
    )
    assert leaks == []
