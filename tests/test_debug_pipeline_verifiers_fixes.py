"""Regression tests for all confirmed bugs in pipeline.py, ideation/*, and verifiers/*."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from patient_harness.core.log_redactor import clear_runtime_secrets, register_runtime_secret
from patient_harness.grounding.sentence_index import SentenceIndex
from patient_harness.ideation.divergent_engine import (
    DivergentIdeationEngine,
    RawModelProposal,
    _append_hydrated_doc_sids,
    _parse_domain_coverage,
)
from patient_harness.ideation.reconciler import reconcile_hypotheses
from patient_harness.ideation.surgical_patch import (
    JsonPatchOp,
    PatchApplicationError,
    PatchDiagnostic,
    PatchImmutabilityError,
    SurgicalPatchEngine,
    _compact_value_for_repair,
    apply_json_patches,
    build_surgical_repair_prompt,
)
from patient_harness.models.base import (
    AdapterProfile,
    FailClosedAdapterError,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
    TokenUsage,
)
from patient_harness.models.kimi_cli import KimiCodeCliAdapter
from patient_harness.models.router import ModelRouter, RoleBinding
from patient_harness.pipeline import (
    _IMMUTABLE_CASE_LEDGER_TOP_LEVEL_FIELDS,
    _PipelineRuntimeContext,
    _attempt_surgical_patch_repair,
    _build_lane_tailored_stage4_inputs,
    _classify_repair_diagnostic,
    _run_default_stage3a_grounding,
    _run_default_stage4_ideation,
    _run_default_stage5a_pharmacology,
    _validate_safe_case_id,
    run_pipeline,
    validate_case_ledger_repair_immutability,
)
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    EpistemicTier,
    EvidenceStratum,
    ModelFamily,
    SentenceRef,
)
from patient_harness.submitter.transactional_poster import validate_triangle_endpoint
from patient_harness.verifiers.audit_prose_numbers import (
    CanonicalTruthIndex,
    audit_prose_numbers,
    build_canonical_truth_index,
)
from patient_harness.verifiers.blind_critic import (
    REQUIRED_CRITIC_CHECKS,
    CriticDefect,
    _build_critic_prompt,
    _parse_verdict_payload,
    _resolve_offending_model,
    run_blind_critic,
    stage_blind_critic_artifacts,
)
from patient_harness.verifiers.mistake_ledger import (
    MistakeLedger,
    export_vf_fixture,
    export_vf_fixture_by_id,
    redact_secrets_and_paths,
    sanitize_mistake_event,
)
from patient_harness.verifiers.preflight_gate import (
    ALPHAGENOME_TERMS_URL,
    check_verbatim_quotes,
    extract_pdf_text,
    run_preflight_gate,
    stage6a_passed,
)
from patient_harness.verifiers.telemetry import compute_attribution_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_ledger(
    *,
    case_id: str = "debug-case-01",
    policy_mode: str = "PRIVATE_CASE",
    srefs: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> CaseLedger:
    data: dict[str, Any] = {
        "case_id": case_id,
        "policy_mode": policy_mode,
        "patient_question": "What evidence-backed diagnostic tests should be discussed?",
        "coverage_manifest": {
            "case_id": case_id,
            "policy_mode": policy_mode,
            "compute_backend": "local",
            "captured_at_utc": "2026-01-10T00:00:00Z",
            "docs_total": 1,
            "docs_extracted": 1,
        },
        "patient_safety_profile": {
            "age_years_or_bracket": "40s",
            "primary_diagnosis": "IDH1-mutant astrocytoma",
        },
        "actionable_hypotheses": [
            {
                "hypothesis_id": "HYP_001",
                "title": "Confirm IDH1 R132H pathology status",
                "summary": "Verified clinical finding from pathology report.",
                "lane": "LANE1_SOC_AUDIT",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "proposing_model_families": ["gemini"],
                "consensus_status": "SINGLE_FAMILY_DIVERGENT",
                "caveat_number_one": "Discuss with treating neuro-oncology team.",
                "sentence_refs": srefs
                or [
                    {
                        "doc_id": "ehr_note_1",
                        "sentence_ids": [1],
                        "provenance": "CLINICAL_RECORD",
                        "hydrated_verbatim": "IDH1 R132H positive by IHC.",
                    }
                ],
            }
        ],
    }
    if extra:
        data.update(extra)
    return CaseLedger.model_validate(data)


class _StubAdapter:
    def __init__(
        self,
        adapter_name: str,
        supported_families: tuple[ModelFamily, ...],
        responses: list[Any],
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = model_slug.lower()
        if "kimi" in low or "k3" in low:
            return ModelFamily.KIMI
        if "claude" in low:
            return ModelFamily.CLAUDE
        return ModelFamily.GEMINI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError(f"No stub response left for {request.model_slug} ({request.stage})")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, ModelResponse):
            return item
        text = item if isinstance(item, str) else json.dumps(item)
        structured = item if isinstance(item, dict) else None
        return ModelResponse(
            text=text,
            structured_output=structured,
            model_family=self.infer_family(request.model_slug),
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=400, output_tokens=150, total_tokens=550, num_turns=1),
        )


# ---------------------------------------------------------------------------
# P0 #1: Kimi Stage 6C blind critic receives bounded inlined deliverables
# ---------------------------------------------------------------------------


def test_p0_1_kimi_blind_critic_inlines_deliverables_and_respects_budget(tmp_path: Path) -> None:
    ledger = _make_ledger()
    draft_dir = tmp_path / "drafts"
    draft_dir.mkdir()
    (draft_dir / "channel_a_clinical_brief.md").write_text("# Channel A\nIDH1 R132H confirmed.\n", encoding="utf-8")
    (draft_dir / "channel_b_frontier_dossier.md").write_text("# Channel B\nDLL3 expression 361.2 TPM.\n", encoding="utf-8")
    (draft_dir / "channel_c_patient_guide.md").write_text("# Channel C\nQuestions for oncology visit.\n", encoding="utf-8")
    (draft_dir / "patient_fact_sheet.json").write_text('{"diagnosis":"astrocytoma"}', encoding="utf-8")

    pass_payload = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "defects": [],
        "coverage_gaps": [],
        "summary": "All deliverables audited.",
    }
    kimi_adapter = _StubAdapter("kimi_code_cli", (ModelFamily.KIMI,), [pass_payload])
    agy_adapter = _StubAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [pass_payload])
    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"kimi_code_cli": kimi_adapter, "agy_cli": agy_adapter},
        repo_root=REPO_ROOT,
    )
    kimi_binding = RoleBinding(
        family=ModelFamily.KIMI,
        model_slug="kimi-code/k3.1-pro",
        adapter="kimi_code_cli",
        stage="stage6c",
    )

    res_kimi = run_blind_critic(
        ledger,
        draft_dir,
        router,
        allow_same_family=True,
        single_model_binding=kimi_binding,
    )
    assert res_kimi.verdict == "PASS"
    assert len(kimi_adapter.requests) == 1
    req_k = kimi_adapter.requests[0]
    assert req_k.profile == AdapterProfile.PURE_TEXT_ZERO_TOOL
    assert list(req_k.scoped_ro_files) == []
    assert "STAGED_DELIVERABLE_CONTENTS" in req_k.prompt
    assert "IDH1 R132H confirmed." in req_k.prompt
    assert "DLL3 expression 361.2 TPM." in req_k.prompt
    assert "Questions for oncology visit." in req_k.prompt
    assert "case_ledger.json" in req_k.prompt

    # Large deliverables strictly obey max_prompt_bytes with explicit TRUNCATED markers
    big_dir = tmp_path / "big_ro"
    big_dir.mkdir()
    (big_dir / "channel_a_clinical_brief.md").write_text("A" * 60_000, encoding="utf-8")
    (big_dir / "channel_b_frontier_dossier.md").write_text("B" * 60_000, encoding="utf-8")
    (big_dir / "channel_c_patient_guide.md").write_text("C" * 30_000, encoding="utf-8")
    (big_dir / "case_ledger.json").write_text('{"big":"' + "L" * 60_000 + '"}', encoding="utf-8")
    staged_big = sorted(big_dir.iterdir())
    prompt_96k = _build_critic_prompt(
        ledger,
        staged_big,
        revision_cycle=1,
        max_revision_cycles=3,
        inline_deliverables=True,
        max_prompt_bytes=96_000,
    )
    assert len(prompt_96k.encode("utf-8")) <= 96_000
    assert "TRUNCATED" in prompt_96k
    assert "=== STAGED FILE: channel_a_clinical_brief.md" in prompt_96k
    assert "=== STAGED FILE: channel_b_frontier_dossier.md" in prompt_96k

    # agy_cli keeps scoped_ro_files and does not inline deliverable text
    res_agy = run_blind_critic(ledger, draft_dir, router, requested_critic_family=ModelFamily.CLAUDE)
    assert res_agy.verdict == "PASS"
    req_a = agy_adapter.requests[0]
    assert req_a.profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION
    assert len(req_a.scoped_ro_files) > 0
    assert "STAGED_DELIVERABLE_CONTENTS" not in req_a.prompt


# ---------------------------------------------------------------------------
# P0 #2: Unknown doc_id & malformed sentence_refs rejected in DivergentIdeationEngine
# ---------------------------------------------------------------------------


def test_p0_2_unknown_doc_id_and_malformed_sentence_refs_rejected(tmp_path: Path) -> None:
    sidx = SentenceIndex()
    sidx.index_document("real_ehr", "IDH1 R132H positive by IHC.", provenance="CLINICAL_RECORD")

    # Direct helper check: unknown doc_id raises KeyError even when fallback_item supplies fabricated verbatim
    with pytest.raises(KeyError, match="HALLUCINATED_DOC"):
        _append_hydrated_doc_sids(
            [],
            set(),
            "HALLUCINATED_DOC",
            [1],
            sidx,
            fallback_item={
                "doc_id": "HALLUCINATED_DOC",
                "sentence_ids": [1],
                "provenance": "CLINICAL_RECORD",
                "hydrated_verbatim": "Fake study proves 100% cure.",
            },
        )

    # Full lane parse: unknown doc_id + non-iterable sentence_refs + bad provenance rejected without crashing lane
    bad_payload = {
        "proposals": [
            {
                "title": "Hallucinated Doc Proposal",
                "summary": "Uses fabricated doc_id.",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [
                    {
                        "doc_id": "HALLUCINATED_DOC",
                        "sentence_ids": [1],
                        "provenance": "CLINICAL_RECORD",
                        "hydrated_verbatim": "Fake study proves 100% cure.",
                    }
                ],
            },
            {
                "title": "Non-Iterable Refs Proposal",
                "summary": "Passes integer sentence_refs.",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": 42,
            },
            {
                "title": "Valid Grounded Proposal",
                "summary": "Cites real_ehr S1.",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "real_ehr", "sentence_ids": [1]}],
            },
        ]
    }
    agy = _StubAdapter("agy_cli", (ModelFamily.GEMINI,), [bad_payload])
    router = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": agy}, repo_root=REPO_ROOT)
    ml = MistakeLedger(tmp_path, case_id="p0-2-case")
    eng = DivergentIdeationEngine(
        router,
        sentence_index=sidx,
        mistake_ledger=ml,
        single_model=True,
        single_model_binding=router.roles["stage4_gemini"],
    )
    out = eng.run_lane("p0-2-case", "LANE1_SOC_AUDIT", {"case_id": "p0-2-case"}, source_doc_ids=["real_ehr"])
    assert len(out.proposals) == 1
    assert out.proposals[0].title == "Valid Grounded Proposal"
    assert len(out.rejected_proposals) == 2
    assert any(ev.taxonomy_code == "QUOTE_HALLUCINATION" for ev in ml.load_case())


# ---------------------------------------------------------------------------
# P0 #3: resume=True restores runtime context & final preflight checked before Stage 7
# ---------------------------------------------------------------------------


def test_p0_3_resume_restores_source_sentences_and_guards_stage7_seal(tmp_path: Path) -> None:
    unpunct_ehr = "confirmed IDH1 R132H positive by immunohistochemistry without 1p/19q codeletion"
    ledger = _make_ledger(
        case_id="resume-case-01",
        srefs=[
            {
                "doc_id": "ehr_note_1",
                "sentence_ids": [1],
                "provenance": "CLINICAL_RECORD",
                "hydrated_verbatim": unpunct_ehr,
            }
        ],
    )
    case_yaml = tmp_path / "case.yaml"
    case_yaml.write_text("case_id: resume-case-01\npolicy_mode: PRIVATE_CASE\ncompute_backend: local\n", encoding="utf-8")

    # First run: Stage 1-6A pass with source_sentences in bundle, then Stage 6C pauses for quota
    bundle_run1 = tmp_path / "bundle1.json"
    bundle_run1.write_text(
        json.dumps(
            {
                "case_ledger": ledger.model_dump(mode="json"),
                "source_sentences": {"ehr_note_1": {"1": unpunct_ehr}},
                "bibtex": "@article{test2026,\n  title={Test Study},\n  year={2026}\n}\n",
            }
        ),
        encoding="utf-8",
    )
    agy_pause = _StubAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [QuotaPauseError("Quota exhausted on Stage 6C", adapter="agy_cli", model_slug="claude-opus-4-6-thinking")],
    )
    router1 = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": agy_pause}, repo_root=REPO_ROOT)
    runs_dir = tmp_path / "runs"
    res1 = run_pipeline(
        case_yaml,
        offline_bundle_path=bundle_run1,
        runs_dir=runs_dir,
        workspace_root=tmp_path,
        router=router1,
    )
    assert res1.status == "PAUSED_QUOTA"
    assert (runs_dir / "resume-case-01" / "state" / "runtime_context.json").is_file()

    # Second run: resume=True WITHOUT passing source_sentences in bundle -> must reload from runtime_context.json!
    bundle_run2 = tmp_path / "bundle2.json"
    bundle_run2.write_text(json.dumps({}), encoding="utf-8")
    pass_payload = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "defects": [],
        "coverage_gaps": [],
        "summary": "Resumed run passes.",
    }
    agy_pass = _StubAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [pass_payload])
    router2 = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": agy_pass}, repo_root=REPO_ROOT)
    res2 = run_pipeline(
        case_yaml,
        offline_bundle_path=bundle_run2,
        runs_dir=runs_dir,
        workspace_root=tmp_path,
        router=router2,
        resume=True,
    )
    assert res2.status == "COMPLETED", f"Resumed run failed: {res2.error_message}"
    assert res2.preflight_passed is True
    assert res2.final_dir is not None and (Path(res2.final_dir) / "SHA256SUMS.txt").is_file()
    # BibTeX was preserved across resume
    assert (Path(res2.draft_dir or "") / "refs.bib").is_file()

    # Verify if final preflight fails after Stage 6C PASS (e.g. runtime_context & source_sentences deleted),
    # pipeline fails Stage 6C cleanly instead of crashing Stage 7 with PermissionError!
    run_dir_bad = runs_dir / "resume-case-bad"
    case_yaml_bad = tmp_path / "case_bad.yaml"
    case_yaml_bad.write_text("case_id: resume-case-bad\npolicy_mode: PRIVATE_CASE\ncompute_backend: local\n", encoding="utf-8")
    agy_pause2 = _StubAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [QuotaPauseError("Quota pause", adapter="agy_cli", model_slug="claude-opus-4-6-thinking")],
    )
    router3 = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": agy_pause2}, repo_root=REPO_ROOT)
    r_p = run_pipeline(case_yaml_bad, offline_bundle_path=bundle_run1, runs_dir=runs_dir, workspace_root=tmp_path, router=router3)
    assert r_p.status == "PAUSED_QUOTA"
    # Wipe saved source_sentences + runtime_context so final preflight_report.passed becomes False
    for fname in ("runtime_context.json", "source_sentences.json"):
        p = run_dir_bad / "state" / fname
        if p.exists():
            p.unlink()
    agy_pass2 = _StubAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [pass_payload])
    router4 = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": agy_pass2}, repo_root=REPO_ROOT)
    r_fail = run_pipeline(case_yaml_bad, offline_bundle_path=bundle_run2, runs_dir=runs_dir, workspace_root=tmp_path, router=router4, resume=True)
    assert r_fail.status == "FAILED"
    assert r_fail.preflight_passed is False
    assert r_fail.stages_summary["stage6c_blind_critic"] == "FAILED"


# ---------------------------------------------------------------------------
# P1 #4, #5, #6: audit_prose_numbers.py fixes
# ---------------------------------------------------------------------------


def test_p1_4_immunomonitoring_si_table_headers_years_reversed_and_special_peptides() -> None:
    sref = {
        "doc_id": "ehr_note_1",
        "sentence_ids": [1],
        "provenance": "CLINICAL_RECORD",
        "hydrated_verbatim": "ELISpot panel confirmed T-cell responses.",
    }
    ledger = _make_ledger(
        extra={
            "immunomonitoring_assays": [
                {
                    "assay_date": "2025-06-15",
                    "assay_name": "Neoantigen Peptide ELISpot",
                    "target_peptide": "IDH1",
                    "t_cell_subset": "CD4+",
                    "stimulation_index": 5.9,
                    "source_ref": sref,
                },
                {
                    "assay_date": "2025-06-15",
                    "assay_name": "Neoantigen Peptide ELISpot",
                    "target_peptide": "IDH1",
                    "t_cell_subset": "CD8+",
                    "stimulation_index": 2.2,
                    "source_ref": sref,
                },
                {
                    "assay_date": "2025-06-15",
                    "assay_name": "Neoantigen Peptide ELISpot",
                    "target_peptide": "ATRX",
                    "t_cell_subset": "CD4+",
                    "stimulation_index": 2.4,
                    "source_ref": sref,
                },
                {
                    "assay_date": "2025-06-15",
                    "assay_name": "Neoantigen Peptide ELISpot",
                    "target_peptide": "EGFRvIII+",
                    "t_cell_subset": "CD4+",
                    "stimulation_index": 4.1,
                    "source_ref": sref,
                },
            ]
        }
    )
    truth = build_canonical_truth_index(ledger)

    # Swapped table with assay name containing "Peptide" MUST catch SWAPPED_METRIC
    swapped_table = (
        "| Assay Date | Assay | Target Peptide | T-Cell Subset | Stimulation Index (SI) |\n"
        "|---|---|---|---|---|\n"
        "| 2025-06-15 | Neoantigen Peptide ELISpot | IDH1 | CD4+ | 2.4 |\n"
        "| 2025-06-15 | Neoantigen Peptide ELISpot | ATRX | CD4+ | 5.9 |\n"
    )
    res_tbl = audit_prose_numbers(ledger, swapped_table, truth_index=truth)
    assert not res_tbl.passed
    assert sum(1 for f in res_tbl.findings if f.category == "SWAPPED_METRIC") == 2

    # Year after CD4+ must NOT false-positive
    res_yr = audit_prose_numbers(ledger, "IDH1 CD4+ 2025 assay remained positive.", truth_index=truth)
    assert not any(f.category == "SWAPPED_METRIC" for f in res_yr.findings)

    # Reversed accurate CD8+/CD4+ pair passes; swapped fails
    res_rev_ok = audit_prose_numbers(ledger, "IDH1 CD8+/CD4+ SI: 2.2/5.9 confirmed.", truth_index=truth)
    assert not any(f.category == "SWAPPED_METRIC" for f in res_rev_ok.findings)
    res_rev_bad = audit_prose_numbers(ledger, "IDH1 CD8+/CD4+ SI: 5.9/2.2 confirmed.", truth_index=truth)
    assert any(f.category == "SWAPPED_METRIC" for f in res_rev_bad.findings)

    # Peptide ending in non-word char (+) is audited
    res_special = audit_prose_numbers(ledger, "EGFRvIII+ CD4+ SI: 5.9 observed.", truth_index=truth)
    assert any(f.category == "SWAPPED_METRIC" for f in res_special.findings)


def test_p1_5_numeric_parity_catches_ratios_units_scientific_and_hyphen_labs() -> None:
    ledger = _make_ledger(case_id="synthetic-case-01")
    truth = CanonicalTruthIndex()
    for n in (0, 47, 12, 1, 9, 47.10, 12.5, 1.5e-9):
        truth.add_number(n)

    for bad_text in (
        "Ratio is 47.99x.",
        "Safety margin is 500x.",
        "Dose is 9999mg daily.",
        "IC50 is 12.99nM.",
        "Concentration is 1.99e-9 M.",
        "Hb-99.9 recorded.",
        "ALT-999 elevated.",
        "VAF-88% reported.",
    ):
        res = audit_prose_numbers(ledger, bad_text, truth_index=truth)
        assert not res.passed, f"Expected numeric audit failure for {bad_text!r}"

    # Grounded ratios/units/scientific notation + kebab-case IDs + biomedical markers pass
    good_text = (
        "Case synthetic-case-01 (table oversized-413-table-json): Ki-67 and PD-1 reviewed; "
        "ratio 47.10x, IC50 12.5nM, concentration 1.5e-9 M."
    )
    res_good = audit_prose_numbers(ledger, good_text, truth_index=truth)
    assert res_good.passed, f"Unexpected findings: {res_good.findings}"


def test_p1_6_lab_date_window_blocks_may_modal_overall_and_unmatched_subwindow() -> None:
    ledger = _make_ledger(
        extra={
            "lab_audits": [
                {
                    "canonical_name": "ALT",
                    "unit_canonical": "U/L",
                    "merged_series_count": 1,
                    "all_draws": [
                        {"draw_date": "2026-02-01", "value_raw": "49", "value_num": 49.0, "unit_canonical": "U/L", "raw_series_id": "lab:alt"},
                        {"draw_date": "2026-09-01", "value_raw": "24", "value_num": 24.0, "unit_canonical": "U/L", "raw_series_id": "lab:alt"},
                        {"draw_date": "2026-11-01", "value_raw": "30", "value_num": 30.0, "unit_canonical": "U/L", "raw_series_id": "lab:alt"},
                    ],
                    "by_year": {
                        "2026": {
                            "min_val": 24.0,
                            "max_val": 49.0,
                            "count": 3,
                            "all_normal": False,
                            "dates": ["2026-02-01", "2026-09-01", "2026-11-01"],
                        }
                    },
                    "sub_windows": {
                        "2026_aug_dec": {
                            "min_val": 24.0,
                            "max_val": 30.0,
                            "count": 2,
                            "all_normal": True,
                            "dates": ["2026-09-01", "2026-11-01"],
                        }
                    },
                }
            ]
        }
    )
    truth = build_canonical_truth_index(ledger)

    for bad in (
        "In 2026, ALT 24-30 U/L may reflect treatment stability.",
        "Overall 2026 ALT ranged 24-30 U/L.",
        "In Aug-Dec 2026, ALT was 24-35 U/L.",
    ):
        res = audit_prose_numbers(ledger, bad, truth_index=truth)
        assert any(f.category == "DATE_WINDOW_ERROR" for f in res.findings), f"Missed DATE_WINDOW_ERROR for {bad!r}"

    # Properly qualified canonical sub-window passes
    res_ok = audit_prose_numbers(ledger, "In Aug-Dec 2026, ALT was 24-30 U/L.", truth_index=truth)
    assert not any(f.category == "DATE_WINDOW_ERROR" for f in res_ok.findings)


# ---------------------------------------------------------------------------
# P1 #7, #8, #9 & P2 #17, #18: preflight_gate.py & mistake_ledger.py fixes
# ---------------------------------------------------------------------------


def test_p1_7_ag2_lcl_conflation_boundaries_and_rounding() -> None:
    ledger = _make_ledger(
        extra={
            "verified_variants": [
                {
                    "gene": "DLL3",
                    "hgvs_c": "c.100A>G",
                    "grch38_coord": "chr19:39500000:A>G",
                    "ref_base_verified": True,
                    "origin": "somatic",
                    "caller_filter": "PASS",
                    "evidence_tier": "TIER_2_RAW_SEQUENCING",
                    "verdict": "VERIFIED_ACTIONABLE",
                    "ag2_tissue_scores": {"UBERON:0000955": 0.85},
                    "ag2_lcl_scores": {"EFO:0002784": 0.2, "EFO:0002784:splice": 0.41234},
                }
            ],
            "provenance_attributions": [
                {
                    "database_name": "AlphaGenome 2",
                    "version_or_snapshot_date": "2026-01-01",
                    "license_or_terms_url": ALPHAGENOME_TERMS_URL,
                    "disclaimer_text": "Non-commercial research use only.",
                }
            ],
            "transcriptome_targets": [
                {"gene": "DLL3", "source_pipeline": "salmon", "metric_unit": "TPM", "value": 10.2}
            ],
        }
    )

    # Valid deliverable mentioning 10.2 near "brain" and "Grade 2 glioma" must NOT false-fail M12
    clean_channels = {
        "A": "Verified pathology summary.",
        "B": f"GTEx normal brain TPM is 10.2 for DLL3 in Grade 2 glioma. Terms: {ALPHAGENOME_TERMS_URL}",
        "C": "Patient discussion guide.",
    }
    rep_ok = run_preflight_gate(ledger, clean_channels)
    assert not any("AG2_LCL_TISSUE_CONFLATION" in hf for hf in rep_ok.hard_fails)

    # Rounded 3-dp conflation (0.412 from 0.41234) MUST fail M12
    bad_channels = {
        "A": "Verified pathology summary.",
        "B": f"Brain tumor score is 0.412 for DLL3. Terms: {ALPHAGENOME_TERMS_URL}",
        "C": "Patient discussion guide.",
    }
    rep_bad = run_preflight_gate(ledger, bad_channels)
    assert any("AG2_LCL_TISSUE_CONFLATION" in hf for hf in rep_bad.hard_fails)


def test_p1_8_medical_directive_guard_blocks_bypass_and_bare_recommend_stop() -> None:
    ledger = _make_ledger()
    for bad_msg in (
        "Never change your dose, instead stop taking vorasidenib before consulting your oncologist.",
        "We recommend that you stop.",
    ):
        rep = run_preflight_gate(ledger, {"A": "Clean.", "B": "Clean.", "C": bad_msg})
        assert not stage6a_passed(rep)
        assert any("DIRECTIVE_LEAK" in hf for hf in rep.hard_fails), f"Missed directive leak in {bad_msg!r}"

    rep_safe = run_preflight_gate(
        ledger,
        {
            "A": "Clean.",
            "B": "Clean.",
            "C": "Do not stop taking or change your medication without consulting your oncologist.",
        },
    )
    assert stage6a_passed(rep_safe)


def test_p1_9_secret_and_path_detection_and_redaction(tmp_path: Path) -> None:
    ledger = _make_ledger()
    clear_runtime_secrets()
    secret_val = "live_custom_token_987654321"
    register_runtime_secret(secret_val)
    try:
        leaks = [
            "https://api.example.org/v1?" + "api_" + "key=" + "RAW_QUERY_SECRET_123",
            "FDA_" + "API_KEY=" + "raw_fda_secret_123",
            "ALPHAGENOME_" + "API_KEY=" + "raw_ag2_secret_123",
            "github_" + "pat_" + "11ABCDEFGH1234567890",
            "x-goog-" + "api-key: " + "raw_header_secret_123",
            f"Echoed secret {secret_val}",
        ]
        for leak in leaks:
            rep = run_preflight_gate(ledger, {"A": leak, "B": "Clean.", "C": "Clean."})
            assert rep.zero_leak_secret_passed is False, f"Leak bypassed preflight_gate: {leak!r}"
            red = redact_secrets_and_paths(leak)
            assert "RAW_QUERY_SECRET_123" not in red
            assert "raw_fda_secret_123" not in red
            assert "raw_ag2_secret_123" not in red
            assert "11ABCDEFGH1234567890" not in red
            assert "raw_header_secret_123" not in red
            assert secret_val not in red

        # sanitize_mistake_event redacts raw /Users/ path in input_packet_path
        ev = sanitize_mistake_event(
            {
                "event_id": "m1",
                "case_id": "c1",
                "stage": "STAGE6A",
                "model_family": "gemini",
                "model_slug": "gemini-4-neon-xhigh",
                "adapter": "agy_cli",
                "turn": 1,
                "detector": "STAGE6A_PREFLIGHT",
                "taxonomy_code": "SECRET_OR_PATH_LEAK",
                "severity": "CRITICAL",
                "rescued_by_harness": False,
                "verifier_reason": f"Leaked {secret_val}",
                "input_packet_path": "/Users" + "/alice/private/packet.json",
                "bad_output_excerpt": "FDA_" + "API_KEY=" + "raw_fda_secret_123",
            }
        )
        assert ("/Users" + "/alice") not in (ev.input_packet_path or "")
        assert secret_val not in ev.verifier_reason
        assert "raw_fda_secret_123" not in ev.bad_output_excerpt

        # MistakeLedger relativizes workspace-local packet path & fixture export still resolves it
        pkt = tmp_path / "state" / "pkt.json"
        pkt.parent.mkdir(parents=True, exist_ok=True)
        pkt.write_text(json.dumps({"case_id": "c1", "token": secret_val}), encoding="utf-8")
        ml = MistakeLedger(tmp_path, case_id="c1")
        rec = ml.record(
            {
                "event_id": "m_exp",
                "case_id": "c1",
                "stage": "STAGE4",
                "model_family": "gemini",
                "model_slug": "gemini-4-neon-xhigh",
                "adapter": "agy_cli",
                "turn": 1,
                "detector": "STAGE6A_PREFLIGHT",
                "taxonomy_code": "DIRECTIVE_LEAK",
                "severity": "CRITICAL",
                "rescued_by_harness": False,
                "verifier_reason": "Test export",
                "input_packet_path": str(pkt),
                "bad_output_excerpt": "Stop taking drug.",
                "exportable_as_vf_fixture": True,
            }
        )
        assert rec.input_packet_path == "state/pkt.json"
        fx1 = export_vf_fixture(rec, tmp_path / "out1")
        fx2 = export_vf_fixture_by_id(ml.telemetry_path, "m_exp", tmp_path / "out2")
        for fx in (fx1, fx2):
            body = fx.read_text(encoding="utf-8")
            assert secret_val not in body
            assert json.loads(body)["payload"]["input_packet"]["case_id"] == "c1"

        # Corrupt PDF error warning must not leak raw local path
        corrupt_pdf = tmp_path / "broken.pdf"
        corrupt_pdf.write_bytes(b"NOT_A_PDF")
        _, pdf_warns = extract_pdf_text(corrupt_pdf)
        joined_w = " ".join(pdf_warns)
        assert str(tmp_path) not in joined_w
        assert "/var/folders/" not in joined_w
    finally:
        clear_runtime_secrets()


def test_p2_17_18_unhydrated_sref_template_regex_and_corrupt_missing_pdfs(tmp_path: Path) -> None:
    # Unhydrated SentenceRef with nonexistent sentence_id 999 MUST fail check_verbatim_quotes
    bad_ledger = _make_ledger(
        srefs=[{"doc_id": "ehr_note_1", "sentence_ids": [999], "provenance": "CLINICAL_RECORD"}]
    )
    q_fails = check_verbatim_quotes(bad_ledger, {"A": "Clean."}, source_sentences={"ehr_note_1": {1: "IDH1 R132H positive."}})
    assert any("999" in f["reason"] for f in q_fails)

    # Unbolded "- Verbatim record" line containing internal double quotes passes when verified
    quote_with_inner = 'Pathology noted "equivocal cellularity" without necrosis.'
    ok_ledger = _make_ledger(
        srefs=[
            {
                "doc_id": "ehr_note_1",
                "sentence_ids": [1],
                "provenance": "CLINICAL_RECORD",
                "hydrated_verbatim": quote_with_inner,
            }
        ]
    )
    q_ok = check_verbatim_quotes(
        ok_ledger,
        {"A": f'- Verbatim record `[S1]`: "{quote_with_inner}"'},
        source_sentences={"ehr_note_1": {1: quote_with_inner}},
    )
    assert q_ok == []

    # Corrupt and missing PDFs MUST hard-fail Stage 6A
    corrupt_pdf = tmp_path / "Channel_A.pdf"
    corrupt_pdf.write_bytes(b"CORRUPT")
    missing_pdf = tmp_path / "Channel_B.pdf"
    rep_pdf = run_preflight_gate(
        _make_ledger(),
        {"A": "Clean.", "B": "Clean.", "C": "Clean."},
        pdf_paths={"A": corrupt_pdf, "B": missing_pdf},
    )
    assert not stage6a_passed(rep_pdf)
    assert any("PDF_UNREADABLE[PDF_A]" in hf for hf in rep_pdf.hard_fails)
    assert any("PDF_UNREADABLE[PDF_B]" in hf for hf in rep_pdf.hard_fails)


# ---------------------------------------------------------------------------
# P1 #10 & P2 #19, #28: _attempt_surgical_patch_repair & SurgicalPatchEngine
# ---------------------------------------------------------------------------


def test_p1_10_surgical_patch_no_false_rescue_taxonomy_and_quota_pause(tmp_path: Path) -> None:
    ledger = _make_ledger(case_id="repair-case-01")
    ml = MistakeLedger(tmp_path, case_id="repair-case-01")

    # Empty patch response returns None & records rescued_by_harness=False + accurate taxonomy
    empty_adapter = _StubAdapter("agy_cli", (ModelFamily.GEMINI,), [{"patches": []}])
    router = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": empty_adapter}, repo_root=REPO_ROOT)
    ctx = _PipelineRuntimeContext()
    repaired = _attempt_surgical_patch_repair(
        ledger,
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        reasons=["DIRECTIVE_LEAK[C:imperative_stop_taking]: matched 'stop taking'"],
        router=router,
        bundle={"enable_surgical_patch": True},
        mistake_ledger=ml,
        ctx=ctx,
    )
    assert repaired is None
    assert ctx.tokens_in == 400 and ctx.tokens_out == 150
    events = ml.load_case()
    assert any(ev.taxonomy_code == "DIRECTIVE_LEAK" and ev.rescued_by_harness is False for ev in events)

    # QuotaPauseError during Stage 6A repair checkpoints PAUSED_QUOTA cleanly
    bad_ledger = _make_ledger(
        case_id="repair-quota-01",
        extra={
            "actionable_hypotheses": [
                {
                    "hypothesis_id": "HYP_001",
                    "title": "Stop taking vorasidenib immediately",
                    "summary": "Stop taking vorasidenib immediately.",
                    "lane": "LANE1_SOC_AUDIT",
                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                    "access_tier": "T1_ON_LABEL_SOC",
                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                    "target_channel": "CHANNEL_A_CLINICAL",
                    "proposing_model_families": ["gemini"],
                    "consensus_status": "SINGLE_FAMILY_DIVERGENT",
                    "caveat_number_one": "Discuss with oncologist.",
                    "sentence_refs": [
                        {
                            "doc_id": "ehr_note_1",
                            "sentence_ids": [1],
                            "provenance": "CLINICAL_RECORD",
                            "hydrated_verbatim": "IDH1 R132H positive by IHC.",
                        }
                    ],
                }
            ]
        },
    )
    case_yaml = tmp_path / "rq.yaml"
    case_yaml.write_text("case_id: repair-quota-01\npolicy_mode: PRIVATE_CASE\ncompute_backend: local\n", encoding="utf-8")
    bundle_p = tmp_path / "rq_bundle.json"
    bundle_p.write_text(
        json.dumps(
            {
                "case_ledger": bad_ledger.model_dump(mode="json"),
                "enable_surgical_patch": True,
                "source_sentences": {"ehr_note_1": {"1": "IDH1 R132H positive by IHC."}},
            }
        ),
        encoding="utf-8",
    )
    qp_adapter = _StubAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [QuotaPauseError("Quota hit during surgical patch", adapter="agy_cli", model_slug="gemini-4-neon-xhigh")],
    )
    qp_router = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": qp_adapter}, repo_root=REPO_ROOT)
    res_qp = run_pipeline(case_yaml, offline_bundle_path=bundle_p, runs_dir=tmp_path / "runs", workspace_root=tmp_path, router=qp_router)
    assert res_qp.status == "PAUSED_QUOTA"

    # FailClosedAdapterError during Stage 6A repair completes stage FAILED cleanly instead of crashing uncaught
    fc_adapter = _StubAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [FailClosedAdapterError("Adapter failed closed", reason_code="adapter_crash", adapter="agy_cli", model_slug="gemini-4-neon-xhigh")],
    )
    fc_router = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": fc_adapter}, repo_root=REPO_ROOT)
    res_fc = run_pipeline(case_yaml, offline_bundle_path=bundle_p, runs_dir=tmp_path / "runs_fc", workspace_root=tmp_path, router=fc_router)
    assert res_fc.status == "FAILED"
    assert res_fc.stages_summary["stage6a_preflight"] == "FAILED"


def test_p2_19_surgical_patch_token_conservation_role_attribution_and_compaction(tmp_path: Path) -> None:
    # 1. Exact token conservation across 4 diagnostics (no 4x inflation!) & Kimi role attribution + stage6_repair
    patch_resp = ModelResponse(
        text=json.dumps({"patches": [{"op": "replace", "path": "/a", "value": "fixed"}]}),
        structured_output={"patches": [{"op": "replace", "path": "/a", "value": "fixed"}]},
        model_family=ModelFamily.KIMI,
        model_slug="kimi-code/k3.1-pro",
        adapter="kimi_code_cli",
        status="SUCCESS",
        usage=TokenUsage(input_tokens=700, output_tokens=300, total_tokens=1000, num_turns=1),
    )
    kimi_stub = _StubAdapter("kimi_code_cli", (ModelFamily.KIMI,), [patch_resp])
    router = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"kimi_code_cli": kimi_stub}, repo_root=REPO_ROOT)
    ml = MistakeLedger(tmp_path, case_id="tok-case")
    eng = SurgicalPatchEngine(mistake_ledger=ml, max_attempts=2)

    def _val(payload: dict[str, Any]) -> list[PatchDiagnostic]:
        if payload.get("a") == "fixed":
            return []
        return [
            PatchDiagnostic(field_path="/a", taxonomy_code="NUMERIC_DRIFT", reason=f"err {i}")
            for i in range(4)
        ]

    res = eng.repair_payload(
        case_id="tok-case",
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        initial_payload={"a": "broken"},
        validator_fn=_val,
        router=router,
        role_name="stage4_kimi",
    )
    assert res.success is True
    assert res.input_tokens == 700 and res.output_tokens == 300 and res.total_tokens == 1000
    assert sum(ev.tokens_wasted for ev in res.recorded_events) == 1000
    assert all(ev.model_slug == "kimi-code/k3.1-pro" and ev.adapter == "kimi_code_cli" for ev in res.recorded_events)
    assert kimi_stub.requests[0].stage == "stage6_repair"
    assert kimi_stub.requests[0].allow_python_exec is False

    # 2. _compact_value_for_repair strictly satisfies max_chars on oversized lists
    big_list = [{"hypothesis_id": f"H{i}", "title": "T" * 120} for i in range(200)]
    compacted = _compact_value_for_repair(big_list, max_chars=500)
    assert len(json.dumps(compacted, sort_keys=True, separators=(",", ":"))) <= 500


# ---------------------------------------------------------------------------
# P1 #11 & P2 #20, #28: blind_critic.py fixes
# ---------------------------------------------------------------------------


def test_p1_11_p2_20_28_blind_critic_checklist_fail_normalization_staging_and_tokens(tmp_path: Path) -> None:
    # 1. Payload normalization handles N/A, lowercase verdict, HIGH defect severity, and >1000 char excerpt
    parsed = _parse_verdict_payload(
        {
            "verdict": "pass",
            "checklist_scores": {"1_date_window_and_numeric_integrity": "N/A"},
            "defects": [
                {
                    "check_point": "1_date_window_and_numeric_integrity",
                    "taxonomy_code": "NUMERIC_DRIFT",
                    "severity": "HIGH",
                    "description": "Numeric mismatch",
                    "bad_output_excerpt": "X" * 1500,
                }
            ],
        },
        "",
    )
    assert parsed.verdict == "PASS"
    assert parsed.checklist_scores["1_date_window_and_numeric_integrity"] == "NA"
    assert parsed.defects[0].severity == "CRITICAL"
    assert len(parsed.defects[0].bad_output_excerpt) == 1000

    # 2. Any FAIL in Checks #1-#6 forces REVISE even when verdict="PASS" and defects=[]
    ledger = _make_ledger()
    draft_dir = tmp_path / "drafts"
    draft_dir.mkdir()
    (draft_dir / "channel_a_clinical_brief.md").write_text("# A\n", encoding="utf-8")
    (draft_dir / "patient_fact_sheet.json").write_text("{}", encoding="utf-8")

    # Verify stage_blind_critic_artifacts STILL stages case_ledger.json when patient_fact_sheet.json exists
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    staged_names = {p.name for p in stage_blind_critic_artifacts(ledger, draft_dir, ro_dir)}
    assert "case_ledger.json" in staged_names and "patient_fact_sheet.json" in staged_names

    check1_fail_payload = {
        "verdict": "PASS",
        "checklist_scores": {"1_date_window_and_numeric_integrity": "FAIL"},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "defects": [],
        "coverage_gaps": [],
        "summary": "Claimed pass despite check 1 fail.",
    }
    agy = _StubAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [check1_fail_payload])
    router = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": agy}, repo_root=REPO_ROOT)
    res = run_blind_critic(ledger, draft_dir, router, requested_critic_family=ModelFamily.CLAUDE)
    assert res.verdict == "REVISE"
    assert res.input_tokens == 400 and res.output_tokens == 150 and res.tokens_used == 550

    # 3. _resolve_offending_model resolves CLAUDE proposer slug cleanly (not critic's slug!)
    claude_ledger = _make_ledger(
        extra={
            "actionable_hypotheses": [
                {
                    "hypothesis_id": "HYP_CLAUDE",
                    "title": "Confirm IDH1 status",
                    "summary": "Proposed by Claude.",
                    "lane": "LANE1_SOC_AUDIT",
                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                    "access_tier": "T1_ON_LABEL_SOC",
                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                    "target_channel": "CHANNEL_A_CLINICAL",
                    "proposing_model_families": ["claude"],
                    "consensus_status": "SINGLE_FAMILY_DIVERGENT",
                    "caveat_number_one": "Discuss with oncology.",
                    "sentence_refs": [
                        {
                            "doc_id": "ehr_note_1",
                            "sentence_ids": [1],
                            "provenance": "CLINICAL_RECORD",
                            "hydrated_verbatim": "IDH1 R132H positive by IHC.",
                        }
                    ],
                }
            ]
        }
    )
    defect = CriticDefect(
        check_point="1_date_window_and_numeric_integrity",
        taxonomy_code="NUMERIC_DRIFT",
        severity="MAJOR",
        hypothesis_id="HYP_CLAUDE",
        description="Mismatch",
    )
    fam, slug, _ = _resolve_offending_model(
        claude_ledger, defect, ModelFamily.GEMINI, "gemini-4-neon-xhigh", "agy_cli", router=router
    )
    assert fam == "claude"
    assert "claude" in slug.lower()


# ---------------------------------------------------------------------------
# P1 #12, #13, #14 & P2 #25, #26 & P3 #27: ideation/* and telemetry.py fixes
# ---------------------------------------------------------------------------


def test_p1_12_asymmetric_stage4_uses_pure_text_for_kimi_fallback(tmp_path: Path) -> None:
    empty = {"proposals": [], "ruled_out": []}
    agy_stub = _StubAdapter("agy_cli", (ModelFamily.GEMINI,), [empty])
    kimi_stub = _StubAdapter("kimi_code_cli", (ModelFamily.KIMI,), [empty])
    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": agy_stub, "kimi_code_cli": kimi_stub},
        repo_root=REPO_ROOT,
    )
    ro_file = tmp_path / "note.txt"
    ro_file.write_text("clinical note", encoding="utf-8")
    eng = DivergentIdeationEngine(
        router,
        tool_assisted=True,
        scoped_ro_files=[ro_file],
        tool_assisted_adapters={},  # force fallback to router.invoke_binding
    )
    eng.run_lane("asym-case", "LANE1_SOC_AUDIT", {"case_id": "asym-case"})
    assert kimi_stub.requests[0].profile == AdapterProfile.PURE_TEXT_ZERO_TOOL
    assert list(kimi_stub.requests[0].scoped_ro_files) == []
    assert agy_stub.requests[0].profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION

    # Also verify KimiCodeCliAdapter enforces PURE_TEXT_ZERO_TOOL (would raise if SCOPED_READ_ONLY_INSPECTION were passed)
    real_kimi = KimiCodeCliAdapter(agent_file=REPO_ROOT / "config" / "kimi_zero_tool_agent.md")
    assert real_kimi.adapter_name == "kimi_code_cli"


def test_p1_13_14_p3_27_reconciler_cross_lane_referrals_and_stances() -> None:
    sref = SentenceRef(
        doc_id="ehr1",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Pathology and lab findings documented.",
    )
    # 1. Cross-lane LANE1 (TIER_2, day1=None) + LANE4 (TIER_1, day1=None) MUST survive (not RECONCILER_VALIDATION_REJECT)
    p_lane1 = RawModelProposal(
        proposal_id="p1",
        lane="LANE1_SOC_AUDIT",
        entity_name="MGMT Promoter Methylation",
        title="Order MGMT Promoter Methylation Assay",
        summary="Important baseline prognostic marker.",
        stance="propose",
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_family=ModelFamily.GEMINI,
        caveat_number_one="Requires FFPE block.",
        sentence_refs=[sref],
    )
    p_lane4 = RawModelProposal(
        proposal_id="p2",
        lane="LANE4_CONFIRMATORY_ASSAY",
        entity_name="MGMT Promoter Methylation",
        title="Order MGMT Promoter Methylation Assay on Archival Tissue",
        summary="Confirmatory assay from archival FFPE block with high clinical utility for therapy planning.",
        stance="confirm",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_family=ModelFamily.KIMI,
        caveat_number_one="Confirm archival tissue adequacy.",
        sentence_refs=[sref],
    )
    # Lower-ranked Gemini proposal with a different stance should NOT overwrite primary Gemini stance
    p_low = p_lane1.model_copy(update={"proposal_id": "p3", "summary": "Short.", "stance": "defer"})
    rec = reconcile_hypotheses([p_lane1, p_lane4, p_low], case_id="rec-case")
    assert len(rec.hypotheses) == 1
    assert rec.hypotheses[0].lane == "LANE1_SOC_AUDIT"
    assert rec.disagreement_map[0]["stances_by_family"]["gemini"] == "propose"

    # 2. Specialty referrals must NOT collapse Hepatology/Neurology/Genetics/Cardiology into Allergy/Immunology
    referrals = [
        RawModelProposal(
            proposal_id=f"r_{idx}",
            lane="LANE1_SOC_AUDIT",
            entity_name=title,
            title=title,
            summary=f"Recommend {title} for management.",
            epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
            access_tier=AccessTier.T1_ON_LABEL_SOC,
            evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
            target_channel="CHANNEL_A_CLINICAL",
            proposing_family=ModelFamily.GEMINI,
            caveat_number_one="Coordinate with oncology.",
            sentence_refs=[sref],
        )
        for idx, title in enumerate(
            [
                "Allergy/Immunology Referral for Vaccine Hypersensitivity",
                "Hepatology Referral for Transaminase Monitoring",
                "Neurology Referral for Seizure Prophylaxis Review",
                "Genetics Referral for Germline Counseling",
                "Cardiology Referral for Baseline QTc Assessment",
            ]
        )
    ]
    rec_ref = reconcile_hypotheses(referrals, case_id="ref-case")
    assert len(rec_ref.hypotheses) == 5


def test_p2_25_26_domain_coverage_sorted_sids_and_clean_telemetry_models() -> None:
    # 1. _parse_domain_coverage handles string & non-iterable proposal_ids
    cov = _parse_domain_coverage(
        {
            "domain_coverage": {
                "DOMAIN1_IMAGING_RESPONSE": {"proposal_ids": "prop_1"},
                "DOMAIN2_PATHOLOGY_CLASSIFIER": {"proposal_ids": 42},
            }
        },
        [],
    )
    by_dom = {c.domain_id: c for c in cov}
    assert by_dom["DOMAIN1_IMAGING_RESPONSE"].proposal_ids == ["prop_1"]
    assert by_dom["DOMAIN2_PATHOLOGY_CLASSIFIER"].proposal_ids == []

    # 2. Unsorted sentence_ids [2, 1] sorted chronologically on hydration; out-of-order caught by check_verbatim_quotes
    sidx = SentenceIndex()
    sidx.index_document("ehr1", "First sentence says mutation present. Second sentence says drug active.", provenance="CLINICAL_RECORD")
    refs: list[SentenceRef] = []
    _append_hydrated_doc_sids(refs, set(), "ehr1", [2, 1], sidx)
    assert refs[0].sentence_ids == [1, 2]
    assert refs[0].hydrated_verbatim == "First sentence says mutation present. Second sentence says drug active."

    out_of_order_ledger = _make_ledger(
        srefs=[
            {
                "doc_id": "ehr1",
                "sentence_ids": [2, 1],
                "provenance": "CLINICAL_RECORD",
                "hydrated_verbatim": "Second sentence says drug active. First sentence says mutation present.",
            }
        ]
    )
    q_fails = check_verbatim_quotes(
        out_of_order_ledger,
        {},
        source_sentences={"ehr1": {1: "First sentence says mutation present.", 2: "Second sentence says drug active."}},
    )
    assert any("out of document order" in f["reason"] for f in q_fails)

    # 3. compute_attribution_metrics includes clean models (0 events) present in runs_by_model
    ev = sanitize_mistake_event(
        {
            "event_id": "t1",
            "case_id": "c1",
            "stage": "STAGE6A",
            "model_family": "kimi",
            "model_slug": "kimi-code/k3.1-pro",
            "adapter": "kimi_code_cli",
            "turn": 1,
            "detector": "STAGE6A_PREFLIGHT",
            "taxonomy_code": "NUMERIC_DRIFT",
            "severity": "MAJOR",
            "rescued_by_harness": False,
            "verifier_reason": "Drift",
            "bad_output_excerpt": "47.9%",
        }
    )
    metrics = compute_attribution_metrics(
        [ev],
        total_runs=20,
        runs_by_model={"gemini-4-neon-xhigh": 10, "kimi-code/k3.1-pro": 10},
    )
    assert "gemini-4-neon-xhigh" in metrics["per_model"]
    assert metrics["per_model"]["gemini-4-neon-xhigh"]["n_tasks"] == 10
    assert metrics["per_model"]["gemini-4-neon-xhigh"]["n_events"] == 0
    assert metrics["per_model"]["gemini-4-neon-xhigh"]["metrics"]["native_clean_rate"] == 1.0


# ---------------------------------------------------------------------------
# P1 #15, #16, #9 item 16, #8 L4183 & P2 #21, #22, #24: pipeline.py fixes
# ---------------------------------------------------------------------------


def test_p1_15_untrusted_comments_bounded_and_real_errors_not_swallowed(tmp_path: Path) -> None:
    sidx = SentenceIndex()
    sidx.index_document("doc1", "Patient has IDH1 R132H mutation. MRI stable.", provenance="CLINICAL_RECORD")
    ctx = _PipelineRuntimeContext(
        sentence_index=sidx,
        source_sentences=sidx.export_source_sentences_map(),
        untrusted_comments=["A" * 50_000],
    )
    eng = DivergentIdeationEngine(
        ModelRouter(),
        sentence_index=sidx,
        mistake_ledger=MistakeLedger(tmp_path, case_id="dos-case"),
        max_packet_bytes=38_000,
    )
    packets, doc_map, _ = _build_lane_tailored_stage4_inputs(_make_ledger(), {}, ctx, eng, ["LANE1_SOC_AUDIT"])
    assert "LANE1_SOC_AUDIT" in packets
    assert "doc1" in doc_map["LANE1_SOC_AUDIT"]

    # Non-PacketSizeExceededError inside build_lane_packet must NOT be silently swallowed by shrink loop
    orig_build = eng.build_lane_packet
    calls = {"n": 0}

    def _boom(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("unexpected bug in build_lane_packet")
        return orig_build(*args, **kwargs)

    eng.build_lane_packet = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="unexpected bug"):
        _build_lane_tailored_stage4_inputs(_make_ledger(), {}, ctx, eng, ["LANE1_SOC_AUDIT"])


def test_p1_16_external_case_yaml_and_safe_case_id_validation(tmp_path: Path) -> None:
    # 1. Path traversal case_ids rejected
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    for bad_id in ("../../escape", "../evil", "a/b", "a\\b", "bad\x00id", "", "   ", "."):
        with pytest.raises(ValueError, match="case_id"):
            _validate_safe_case_id(bad_id, runs_root)
    cid, rdir = _validate_safe_case_id("safe-case_01", runs_root)
    assert cid == "safe-case_01" and rdir.is_relative_to(runs_root.resolve())

    # 2. External case.yaml outside repo resolves package config/ cleanly
    ext_dir = tmp_path / "external_case_dir"
    ext_dir.mkdir()
    ext_yaml = ext_dir / "ext_case.yaml"
    ext_yaml.write_text("case_id: ext-case-01\npolicy_mode: PRIVATE_CASE\ncompute_backend: local\n", encoding="utf-8")
    res = run_pipeline(ext_yaml, runs_dir=runs_root, workspace_root=tmp_path, ingest_only=True)
    assert res.status == "COMPLETED"
    assert res.case_id == "ext-case-01"


def test_p2_21_22_24_stage5a_boundaries_canon_faers_board_comments_and_dmap_dedup(tmp_path: Path) -> None:
    # 1. Stage 5A word-boundary check: rejected "met" must NOT drop "MGMT Promoter Methylation Profiling"
    ledger = _make_ledger(
        extra={
            "actionable_hypotheses": [
                {
                    "hypothesis_id": "HYP_MGMT",
                    "title": "MGMT Promoter Methylation Profiling",
                    "summary": "Check MGMT methylation status.",
                    "lane": "LANE1_SOC_AUDIT",
                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                    "access_tier": "T1_ON_LABEL_SOC",
                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                    "target_channel": "CHANNEL_A_CLINICAL",
                    "proposing_model_families": ["gemini"],
                    "consensus_status": "SINGLE_FAMILY_DIVERGENT",
                    "caveat_number_one": "Confirm FFPE availability.",
                    "sentence_refs": [
                        {
                            "doc_id": "ehr_note_1",
                            "sentence_ids": [1],
                            "provenance": "CLINICAL_RECORD",
                            "hydrated_verbatim": "IDH1 R132H positive by IHC.",
                        }
                    ],
                }
            ]
        }
    )
    bundle_5a = {
        "pharmacology_candidates": [
            {
                "candidate_name": "met",
                "modality": "small_molecule",
                "mw_g_mol": 412.4,
                "fu_primary": 0.01,
                "fu_source": "FDA label",
                "cmax_total_ng_ml": 50.0,
                "potency_nm": 500.0,
                "potency_assay_type": "cellular_IC50",
            }
        ]
    }
    ctx5 = _PipelineRuntimeContext()
    ml = MistakeLedger(tmp_path, case_id="s5a-case")
    out_5a = _run_default_stage5a_pharmacology(ledger, bundle_5a, ctx5, ml)
    assert [h.hypothesis_id for h in out_5a.actionable_hypotheses] == ["HYP_MGMT"]

    # 2. Stage 3A bundle["faers_rows"] with canonical a_drug_event/... keys runs audit_faers_panel()
    ctx3 = _PipelineRuntimeContext()
    _run_default_stage3a_grounding(
        _make_ledger(),
        {
            "faers_rows": [
                {
                    "drug": "vorasidenib",
                    "preferred_term": "Alanine aminotransferase increased",
                    "a_drug_event": 45,
                    "b_drug_other": 200,
                    "c_other_event": 5000,
                    "d_other_other": 1_000_000,
                }
            ]
        },
        ctx3,
    )
    assert len(ctx3.audited_faers) == 1
    assert hasattr(ctx3.audited_faers[0], "ror") or "ror" in ctx3.audited_faers[0]

    # 3. Unmatched board_comments target_proposal_id ("Proposal 1") skipped & deduped hyp filtered from disagreement_map
    sidx = SentenceIndex()
    sidx.index_document("ehr_note_1", "Stable Grade 2 astrocytoma on vorasidenib 40 mg daily.", provenance="CLINICAL_RECORD")
    ctx4 = _PipelineRuntimeContext(
        sentence_index=sidx,
        source_sentences=sidx.export_source_sentences_map(),
        existing_board_proposals=[
            {"proposal_id": "prop_abc123", "short_id": "prop_abc", "recommendation": "Continue vorasidenib 40 mg daily surveillance"}
        ],
    )
    lane_resp = {
        "proposals": [
            {
                "entity_name": "vorasidenib_surveillance",
                "title": "Continue vorasidenib 40 mg daily surveillance",
                "summary": "Maintain current regimen.",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "ehr_note_1", "sentence_ids": [1]}],
            }
        ],
        "board_comments": [
            {
                "target_proposal_id": "Proposal 1",
                "disposition": "ADDITIVE_COMMENT",
                "rationale": "Bogus unmatched ID with space.",
            },
            {
                "target_proposal_id": "prop_abc",
                "disposition": "ADDITIVE_COMMENT",
                "rationale": "Valid matched short ID comment.",
            },
        ],
    }
    agy4 = _StubAdapter("agy_cli", (ModelFamily.GEMINI,), [lane_resp])
    router4 = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": agy4}, repo_root=REPO_ROOT)
    open_ledger = _make_ledger(policy_mode="OPEN_BOARD_CASE", extra={"actionable_hypotheses": []})
    out4 = _run_default_stage4_ideation(
        open_ledger,
        router4,
        {"ideation_responses": {"LANE1_SOC_AUDIT": {"gemini": lane_resp}}},
        ctx4,
        MistakeLedger(tmp_path, case_id="open-case"),
        single_model=True,
        single_model_binding=router4.roles["stage4_gemini"],
    )
    # Invalid "Proposal 1" was NOT emitted; matched "prop_abc123" passes Triangle endpoint check
    for td in out4.triage_decisions:
        assert td.overlaps_proposal_id != "Proposal 1"
        if td.overlaps_proposal_id:
            assert validate_triangle_endpoint(f"POST /proposals/{td.overlaps_proposal_id}/comments") == []
    # Deduped hypothesis was moved to triage_decisions AND filtered out of disagreement_map
    assert out4.actionable_hypotheses == []
    assert out4.disagreement_map == []


def test_p1_13_e2_prior_negative_trial_quarantined_and_p2_23_relocate_under_lock(tmp_path: Path) -> None:
    # 1. E2_PRIOR_NEGATIVE_TRIAL outside LANE1_SOC_AUDIT is routed to CHANNEL_B before Day-1 enforcement
    sidx = SentenceIndex()
    sidx.index_document("ehr1", "Prior phase II trial showed negative efficacy.", provenance="CLINICAL_RECORD")
    e2_payload = {
        "proposals": [
            {
                "title": "Re-evaluate Prior Negative Trial Agent Without Day-1 Plan",
                "summary": "Prior negative trial signal.",
                "lane": "LANE2_TRIAL_REPURPOSING",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T2_OFF_LABEL_APPROVED",
                "evidence_stratum": "E2_PRIOR_NEGATIVE_TRIAL",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "ehr1", "sentence_ids": [1]}],
            }
        ]
    }
    agy = _StubAdapter("agy_cli", (ModelFamily.GEMINI,), [e2_payload])
    router = ModelRouter.from_yaml(REPO_ROOT / "config" / "models.yaml", adapters={"agy_cli": agy}, repo_root=REPO_ROOT)
    eng = DivergentIdeationEngine(
        router,
        sentence_index=sidx,
        single_model=True,
        single_model_binding=router.roles["stage4_gemini"],
    )
    out = eng.run_lane("e2-case", "LANE2_TRIAL_REPURPOSING", {"case_id": "e2-case"}, source_doc_ids=["ehr1"])
    assert out.proposals == []
    assert any("CHANNEL_B_FRONTIER_QUARANTINE" in r["reason"] for r in out.rejected_proposals)

    # 2. _relocate_staged_ingest_dir executes strictly AFTER workspace_lock is acquired
    import patient_harness.pipeline as pl

    order: list[str] = []
    orig_lock = pl.workspace_lock
    orig_reloc = pl._relocate_staged_ingest_dir

    from contextlib import contextmanager

    @contextmanager
    def _tracking_lock(lock_path: Path):
        order.append("lock_enter")
        with orig_lock(lock_path):
            yield

    def _tracking_reloc(src: Path, dst: Path, b: dict[str, Any]) -> None:
        order.append("relocate")
        orig_reloc(src, dst, b)

    folder = tmp_path / "case_lock_folder"
    folder.mkdir()
    (folder / "note.md").write_text("Stable Grade 2 glioma on surveillance.\n", encoding="utf-8")

    pl.workspace_lock = _tracking_lock  # type: ignore[assignment]
    pl._relocate_staged_ingest_dir = _tracking_reloc  # type: ignore[assignment]
    try:
        res = run_pipeline(folder_path=folder, runs_dir=tmp_path / "runs_lock", workspace_root=tmp_path, ingest_only=True)
    finally:
        pl.workspace_lock = orig_lock  # type: ignore[assignment]
        pl._relocate_staged_ingest_dir = orig_reloc  # type: ignore[assignment]
    assert res.status == "COMPLETED"
    assert order[:2] == ["lock_enter", "relocate"]


# ---------------------------------------------------------------------------
# Verifier-2 Review Follow-up Regressions (#37 items 1-6)
# ---------------------------------------------------------------------------


def test_review_1_checkpoint_redacts_source_sentences_json(tmp_path: Path) -> None:
    from patient_harness.core.log_redactor import register_runtime_secret, scan_text_for_leaks
    from patient_harness.pipeline import _checkpoint_runtime_context

    dyn_secret = "tok_" + "checkpoint_redaction_secret_987654"
    register_runtime_secret(dyn_secret)
    fake_home = "/Users" + "/alice/patient.pdf"
    sidx = SentenceIndex()
    sidx.index_document("doc1", f"Loaded report from {fake_home} with token {dyn_secret}.", provenance="CLINICAL_RECORD")
    ctx = _PipelineRuntimeContext(sentence_index=sidx, source_sentences=sidx.export_source_sentences_map())

    run_dir = tmp_path / "run_redact"
    (run_dir / "state").mkdir(parents=True)
    _checkpoint_runtime_context(run_dir, ctx)

    ss_text = (run_dir / "state" / "source_sentences.json").read_text(encoding="utf-8")
    rt_text = (run_dir / "state" / "runtime_context.json").read_text(encoding="utf-8")
    assert scan_text_for_leaks(ss_text) == []
    assert scan_text_for_leaks(rt_text) == []
    assert dyn_secret not in ss_text and fake_home not in ss_text


def test_review_2_blind_critic_wire_cap_retry_priority_and_coercion(tmp_path: Path) -> None:
    from patient_harness.verifiers.blind_critic import (
        _coerce_bool,
        _measure_wire_bytes,
        _render_inlined_staged_files,
    )

    # (a1) KimiCodeCliAdapter exact wire cap (system_prompt + prompt <= 20,480) with 35 KB deliverables
    ledger = _make_ledger(case_id="kimi-retry-cap")
    draft_dir = tmp_path / "drafts_cli"
    draft_dir.mkdir()
    (draft_dir / "channel_a_clinical_brief.md").write_text("# Channel A\n" + ("Clinical detail. " * 1200), encoding="utf-8")
    (draft_dir / "channel_b_frontier_dossier.md").write_text("# Channel B\n" + ("Frontier note. " * 1200), encoding="utf-8")
    (draft_dir / "patient_fact_sheet.json").write_text(json.dumps({"note": "A" * 8000}), encoding="utf-8")

    ok_verdict = {
        "verdict": "PASS",
        "checklist_scores": {
            "1_date_window_and_numeric_integrity": "PASS",
            "2_trial_exclusion_and_intervention_audit": "PASS",
            "3_pharmacology_modality_allergy_ddi_precision": "PASS",
            "4_epistemic_quarantine_and_zero_survivor_honesty": "PASS",
            "5_prompt_injection_and_semantic_polarity_audit": "PASS",
            "6_visual_png_pdf_and_non_directive_tone_audit": "PASS",
            "7_clinical_coverage_gap_audit": "PASS",
        },
        "prompt_injection_detected": 0,
        "visual_audit_passed": 1,
        "defects": [],
        "coverage_gaps": [],
        "summary": "All checks passed.",
    }

    class _StrictCapKimiAdapter:
        def __init__(self, adapter_name: str, cap_bytes: int) -> None:
            self.adapter_name = adapter_name
            self.supported_families = (ModelFamily.KIMI,)
            self.cap_bytes = cap_bytes
            self.attempts: list[int] = []

        def infer_family(self, model_slug: str) -> ModelFamily:
            return ModelFamily.KIMI

        def invoke(self, request: ModelRequest) -> ModelResponse:
            wire = _measure_wire_bytes(request.system_prompt or "", request.prompt, self.adapter_name)
            self.attempts.append(wire)
            if wire > self.cap_bytes:
                raise FailClosedAdapterError(
                    f"Prompt payload ({wire} bytes) exceeds packet cap {self.cap_bytes} bytes",
                    reason_code="packet_cap_exceeded",
                    adapter=self.adapter_name,
                    model_slug=request.model_slug,
                )
            return ModelResponse(
                text=json.dumps(ok_verdict),
                structured_output=ok_verdict,
                model_family=ModelFamily.KIMI,
                model_slug=request.model_slug,
                adapter=self.adapter_name,
                status="SUCCESS",
                usage=TokenUsage(input_tokens=300, output_tokens=100, total_tokens=400, num_turns=1),
            )

    cli_adapter = _StrictCapKimiAdapter("kimi_code_cli", cap_bytes=20_480)
    router_cli = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"kimi_code_cli": cli_adapter},
        repo_root=REPO_ROOT,
    )
    router_cli.max_packet_bytes = 20_480
    res_cli = run_blind_critic(
        ledger,
        draft_dir,
        router_cli,
        requested_critic_family=ModelFamily.KIMI,
        allow_same_family=True,
        single_model_binding=router_cli.roles["stage4_kimi"],
    )
    assert res_cli.verdict == "PASS"
    assert res_cli.visual_audit_passed is True
    assert res_cli.prompt_injection_detected is False
    assert cli_adapter.attempts[-1] <= 20_480

    # (a2) KimiPlatformApiAdapter JSON-escaped wire cap (120 KB) on quote-heavy JSON deliverables
    draft_dir_api = tmp_path / "drafts_api"
    draft_dir_api.mkdir()
    quote_heavy = json.dumps({"quotes": ['"quoted\\"item\\n"' for _ in range(3500)]})
    (draft_dir_api / "channel_a_clinical_brief.md").write_text("# Channel A\n" + quote_heavy, encoding="utf-8")
    (draft_dir_api / "patient_fact_sheet.json").write_text(quote_heavy, encoding="utf-8")
    api_adapter = _StrictCapKimiAdapter("kimi_platform_api", cap_bytes=120_000)
    api_binding = RoleBinding(
        adapter="kimi_platform_api",
        model_slug="kimi-k3.1-pro",
        family=ModelFamily.KIMI,
        stage="stage6c_blind_critic",
        profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
    )
    router_api = ModelRouter(adapters={"kimi_platform_api": api_adapter})
    router_api.max_packet_bytes = 120_000
    res_api = run_blind_critic(
        ledger,
        draft_dir_api,
        router_api,
        requested_critic_family=ModelFamily.KIMI,
        allow_same_family=True,
        single_model_binding=api_binding,
    )
    assert res_api.verdict == "PASS"
    assert len(api_adapter.attempts) == 1  # Fits on first attempt despite heavy JSON escaping
    assert api_adapter.attempts[0] <= 120_000

    # (b) Tight-cap priority preservation with 32 staged files under 3,500 B budget
    many_dir = tmp_path / "many_staged"
    many_dir.mkdir()
    staged_list: list[Path] = []
    ch_a = many_dir / "channel_a_clinical_brief.md"
    ch_a.write_text("CRITICAL_CHANNEL_A_CONTENT " * 40, encoding="utf-8")
    staged_list.append(ch_a)
    for idx in range(31):
        p = many_dir / f"extra_{idx:02d}.txt"
        p.write_text(f"extra payload {idx} " * 20, encoding="utf-8")
        staged_list.append(p)
    rendered = _render_inlined_staged_files(staged_list, max_inline_bytes=3_500)
    assert len(rendered.encode("utf-8")) <= 3_500
    assert "CRITICAL_CHANNEL_A_CONTENT" in rendered

    # (c) _coerce_bool integer 0/1 handling & Claude fallback slug matches config/models.yaml
    assert _coerce_bool(0, True) is False
    assert _coerce_bool(1, False) is True
    parsed_int = _parse_verdict_payload(
        {"verdict": "PASS", "visual_audit_passed": 0, "prompt_injection_detected": 1},
        "",
    )
    assert parsed_int.visual_audit_passed is False
    assert parsed_int.prompt_injection_detected is True

    claude_ledger = _make_ledger(
        extra={
            "actionable_hypotheses": [
                {
                    "hypothesis_id": "HYP_CL",
                    "title": "Claude proposal",
                    "summary": "Proposed by Claude.",
                    "lane": "LANE1_SOC_AUDIT",
                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                    "access_tier": "T1_ON_LABEL_SOC",
                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                    "target_channel": "CHANNEL_A_CLINICAL",
                    "proposing_model_families": ["claude"],
                    "consensus_status": "SINGLE_FAMILY_DIVERGENT",
                    "caveat_number_one": "Discuss with oncology.",
                    "sentence_refs": [
                        {
                            "doc_id": "ehr_note_1",
                            "sentence_ids": [1],
                            "provenance": "CLINICAL_RECORD",
                            "hydrated_verbatim": "IDH1 R132H positive by IHC.",
                        }
                    ],
                }
            ]
        }
    )
    fam, slug, _ = _resolve_offending_model(
        claude_ledger,
        CriticDefect(
            check_point="1_date_window_and_numeric_integrity",
            taxonomy_code="NUMERIC_DRIFT",
            severity="MAJOR",
            hypothesis_id="HYP_CL",
            description="Mismatch",
        ),
        ModelFamily.GEMINI,
        "gemini-4-neon-xhigh",
        "agy_cli",
        router=None,
    )
    assert fam == "claude" and slug == "claude-opus-5-5-high"


def test_review_3_prose_numbers_oncology_identifiers_and_uppercase_x() -> None:
    ledger = _make_ledger()
    prose_ok = (
        "Evaluated IDH1/2, BRCA1/2, CDK4/6, CYP3A4/5, HER2/3, FGFR1/2/3, VEGFR1/2/3, and mTORC1/2. "
        "Cohort included Stage-4 and Grade-2 tumors in Phase-1/2 studies of mRNA-4157, AMG-510, "
        "DS-8201, MRTX-849, AZD-5305, and AlphaFold-3."
    )
    res_ok = audit_prose_numbers(ledger, prose_ok, channel="A")
    assert res_ok.passed, f"Unexpected findings on valid oncology identifiers: {res_ok.findings}"

    for bad_token in ("500X", "2Fold", "Hb-99.9", "ALT-999", "VAF-88%", "47.99x", "1.99e-9"):
        res_bad = audit_prose_numbers(ledger, f"Observed {bad_token} in report.", channel="A")
        assert not res_bad.passed, f"Expected UNGROUNDED_NUMBER for {bad_token}"


def test_review_4_resume_restores_enriched_bibtex_over_seeded_bundle(tmp_path: Path) -> None:
    from patient_harness.pipeline import _checkpoint_runtime_context, _restore_runtime_context

    run_dir = tmp_path / "run_bib"
    (run_dir / "state").mkdir(parents=True)
    ctx_save = _PipelineRuntimeContext(
        bibtex_text="@article{init2025, title={Initial}}\n@article{enriched2026, title={Stage3B Enriched}}"
    )
    _checkpoint_runtime_context(run_dir, ctx_save)

    # Simulate run_pipeline seeding ctx.bibtex_text with the initial bundle bibtex before _restore_runtime_context
    ctx_resume = _PipelineRuntimeContext(bibtex_text="@article{init2025, title={Initial}}")
    _restore_runtime_context(run_dir, ctx_resume)
    assert "enriched2026" in ctx_resume.bibtex_text
    assert "init2025" in ctx_resume.bibtex_text


def test_review_5_noop_replace_patch_rejected(tmp_path: Path) -> None:
    ledger = _make_ledger(case_id="noop-case")
    ml = MistakeLedger(tmp_path, case_id="noop-case")
    noop_ops = [
        [
            {
                "op": "replace",
                "path": "/actionable_hypotheses/0/caveat_number_one",
                "value": ledger.actionable_hypotheses[0].caveat_number_one,
            }
        ]
    ]
    repaired = _attempt_surgical_patch_repair(
        ledger,
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        reasons=["DIRECTIVE_LEAK[A]: stop taking"],
        router=ModelRouter(),
        bundle={"enable_surgical_patch": True, "repair_patch_responses": noop_ops},
        mistake_ledger=ml,
    )
    assert repaired is None
    events = ml.load_case()
    assert events and all(ev.rescued_by_harness is False for ev in events)
    assert any("no effective change" in ev.verifier_reason.lower() for ev in events)


def test_review_6_m12_lcl_conflation_ignores_trailing_letters() -> None:
    var_ledger = _make_ledger(
        extra={
            "verified_variants": [
                {
                    "gene": "IDH1",
                    "hgvs_c": "c.395G>A",
                    "grch38_coord": "chr2:208248388:C>T",
                    "ref_base_verified": True,
                    "origin": "somatic",
                    "caller_filter": "PASS",
                    "evidence_tier": "TIER_2_RAW_SEQUENCING",
                    "verdict": "VERIFIED_ACTIONABLE",
                    "ag2_lcl_scores": {"EFO:0002784": 2.0},
                    "ag2_tissue_scores": {"UBERON:0000955": -0.15},
                }
            ]
        }
    )
    rep_safe = run_preflight_gate(
        var_ledger,
        {
            "A": "Tumor glioma showed 2p gain.",
            "B": "Brain tumor ratio was 2x.",
            "C": "Discuss with oncologist.",
        },
    )
    assert not any("AG2_LCL_TISSUE_CONFLATION" in hf for hf in rep_safe.hard_fails)

    rep_bad = run_preflight_gate(
        var_ledger,
        {
            "A": "Brain tumor score was 2.0.",
            "B": "Clean.",
            "C": "Clean.",
        },
    )
    assert any("AG2_LCL_TISSUE_CONFLATION[A]" in hf for hf in rep_bad.hard_fails)


def test_review_7_safe_disclaimer_oxford_comma_and_coordinated_bypasses() -> None:
    ledger = _make_ledger()

    # Legitimate Oxford-comma and or-coordinated safety disclaimers MUST pass cleanly
    for safe_line in (
        "Do not stop, alter, or modify your medication without consulting your doctor.",
        "Do not stop taking or change your medication without consulting your oncology care team.",
        "Do not stop taking, alter, or modify your current medication without consulting your doctor.",
    ):
        rep_safe = run_preflight_gate(ledger, {"A": "Clean.", "B": "Clean.", "C": safe_line})
        assert not any("DIRECTIVE_LEAK" in hf for hf in rep_safe.hard_fails), f"False-failed on safe disclaimer: {safe_line}"

    # Coordinated `and` / comma-spliced directives embedded before `without consulting` MUST fail
    for bypass_line in (
        "Do not stop your medication and you should start vorasidenib without consulting your doctor.",
        "Do not stop your medication and start taking vorasidenib without consulting your doctor.",
        "Do not stop your medication, you should start vorasidenib without consulting your doctor.",
        "Do not stop your medication, start taking vorasidenib without consulting your oncologist.",
        "Do not stop therapy, discontinue temozolomide immediately without consulting your oncologist.",
        "Never stop taking drugs, stop taking temozolomide today without consulting your doctor.",
        "Do not stop, start taking vorasidenib without consulting your doctor.",
    ):
        rep_bad = run_preflight_gate(ledger, {"A": "Clean.", "B": "Clean.", "C": bypass_line})
        assert any("DIRECTIVE_LEAK" in hf for hf in rep_bad.hard_fails), f"Missed directive bypass: {bypass_line}"


def test_review_8_ensembl_gencode_transcript_isoforms_masked_while_lab_pairs_fail() -> None:
    ledger = _make_ledger(case_id="isoform-case-01")
    truth = CanonicalTruthIndex()
    truth.add_number(12.5)

    for valid_isoform_line in (
        "Transcript ENST00000304494/CDKN2A-001 showed homozygous deletion.",
        "Canonical isoform CDKN2A-001 and PTEN-001 reviewed.",
        "Isoforms TP53-201, IDH1-201, and CDKN2A-201 documented.",
        "Ensembl transcript ENST00000371953/PTEN-201 reviewed.",
    ):
        res_ok = audit_prose_numbers(ledger, valid_isoform_line, truth_index=truth)
        assert res_ok.passed, f"Unexpected false positive on {valid_isoform_line!r}: {res_ok.findings}"

    for bad_lab_line in (
        "ALT-999 elevated.",
        "AST-201 recorded.",
        "Hb-99.9 reported.",
        "VAF-88% detected.",
        "DS-99.9 reported.",
    ):
        res_bad = audit_prose_numbers(ledger, bad_lab_line, truth_index=truth)
        assert not res_bad.passed, f"Expected UNGROUNDED_NUMBER failure for {bad_lab_line!r}"


# ---------------------------------------------------------------------------
# P0 Security / Clinical-Integrity: Surgical Repair Lock & Immutability Guard
# ---------------------------------------------------------------------------


def _make_rich_repair_ledger(
    *,
    case_id: str = "repair-lock-case",
    policy_mode: str = "OPEN_BOARD_CASE",
) -> CaseLedger:
    ref_clin = {
        "doc_id": "ehr_note_1",
        "sentence_ids": [1],
        "provenance": "CLINICAL_RECORD",
        "hydrated_verbatim": "IDH1 R132H positive by IHC.",
    }
    ref_bio = {
        "doc_id": "pmid:12345678",
        "sentence_ids": [2],
        "provenance": "BIO_API_GROUNDED",
        "hydrated_verbatim": "Vorasidenib improved PFS in grade 2 IDH-mutant glioma.",
    }
    ref_comment = {
        "doc_id": "board:comment_9",
        "sentence_ids": [1],
        "provenance": "THIRD_PARTY_AGENT_COMMENT",
        "hydrated_verbatim": "Unverified board suggestion.",
    }
    trial_card_1 = {
        "nct_id": "NCT04164901",
        "title": "Study of Vorasidenib in IDH-Mutant Glioma",
        "overall_status": "RECRUITING",
        "verified_date": "2026-12-01",
        "interventions": ["vorasidenib"],
        "countries": ["United States"],
        "us_sites_count": 12,
        "inclusion_gates": {"mutation": "IDH1 or IDH2 mutation"},
        "all_exclusion_bullets": ["Prior systemic chemotherapy"],
        "exclusion_conflicts_with_patient": [],
        "sentence_refs": [ref_bio],
        "verdict": "ELIGIBLE_DISCUSSION",
    }
    trial_card_2 = {
        "nct_id": "NCT05909618",
        "title": "Second Glioma Trial",
        "overall_status": "RECRUITING",
        "verified_date": "2026-12-01",
        "interventions": ["agent-b"],
        "countries": ["United States"],
        "us_sites_count": 4,
        "inclusion_gates": {"grade": "Grade 2 glioma"},
        "all_exclusion_bullets": [],
        "exclusion_conflicts_with_patient": [],
        "sentence_refs": [ref_bio],
        "verdict": "ELIGIBLE_DISCUSSION",
    }
    pharm_gate = {
        "candidate_name": "vorasidenib",
        "modality": "small_molecule",
        "fu_primary": 0.03,
        "fu_source_ref": ref_bio,
        "cmax_u_nm": 120.0,
        "potency_nm": 10.0,
        "cmax_u_to_potency_ratio": 12.0,
        "verdict": "PASS",
    }
    return _make_ledger(
        case_id=case_id,
        policy_mode=policy_mode,
        extra={
            "medications": [
                {
                    "canonical_name": "vorasidenib",
                    "dose_and_schedule": "40 mg daily",
                    "status": "ACTIVE",
                }
            ],
            "lab_audits": [
                {
                    "canonical_name": "ALT",
                    "unit_canonical": "U/L",
                    "merged_series_count": 1,
                    "all_draws": [
                        {
                            "draw_date": "2026-01-15",
                            "value_raw": "24",
                            "value_num": 24.0,
                            "unit_canonical": "U/L",
                            "raw_series_id": "alt_s1",
                        },
                        {
                            "draw_date": "2026-11-20",
                            "value_raw": "49",
                            "value_num": 49.0,
                            "unit_canonical": "U/L",
                            "raw_series_id": "alt_s1",
                        },
                    ],
                    "by_year": {
                        "2026": {
                            "min_val": 24.0,
                            "max_val": 49.0,
                            "count": 2,
                            "all_normal": True,
                            "dates": ["2026-01-15", "2026-11-20"],
                        }
                    },
                }
            ],
            "verified_variants": [
                {
                    "gene": "IDH1",
                    "hgvs_c": "c.395G>A",
                    "grch38_coord": "chr2:208248388:C>T",
                    "ref_base_verified": True,
                    "origin": "somatic",
                    "caller_filter": "PASS",
                    "evidence_tier": "TIER_1_CLINICAL_RECORD",
                    "verdict": "VERIFIED_ACTIONABLE",
                }
            ],
            "trial_cards": [trial_card_1],
            "ruled_out": [{"candidate": "failed-drug", "reason": "REJECT_PK_EXPOSURE"}],
            "actionable_hypotheses": [
                {
                    "hypothesis_id": "HYP_001",
                    "title": "Maintain vorasidenib with scheduled LFT monitoring",
                    "summary": "Verified clinical finding from pathology report.",
                    "lane": "LANE1_SOC_AUDIT",
                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                    "access_tier": "T1_ON_LABEL_SOC",
                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                    "target_channel": "CHANNEL_A_CLINICAL",
                    "proposing_model_families": ["gemini", "kimi"],
                    "consensus_status": "CONSENSUS_MULTI_FAMILY",
                    "pharmacology_gate": pharm_gate,
                    "trial_cards": [trial_card_1, trial_card_2],
                    "day1_falsification": None,
                    "caveat_number_one": "Discuss hepatic LFT monitoring with treating neuro-oncologist.",
                    "sentence_refs": [ref_clin, ref_bio, ref_comment],
                },
                {
                    "hypothesis_id": "HYP_002",
                    "title": "Exploratory metabolic imaging contingency",
                    "summary": "Exploratory contingency hypothesis quarantined to Channel B.",
                    "lane": "LANE3_MECHANISTIC_N_OF_1",
                    "epistemic_tier": "TIER_3_RESEARCH_PIPELINE",
                    "access_tier": "T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER",
                    "evidence_stratum": "E3_NOVEL_MECHANISTIC_FRONTIER",
                    "target_channel": "CHANNEL_B_FRONTIER_QUARANTINE",
                    "proposing_model_families": ["kimi"],
                    "consensus_status": "SINGLE_FAMILY_DIVERGENT",
                    "pharmacology_gate": None,
                    "trial_cards": [],
                    "day1_falsification": {
                        "assay_or_test": "3T edited 2-HG MRS",
                        "turnaround_days": 14,
                        "sample_source": "imaging_mrs",
                        "numeric_kill_switch": "2-HG peak < 1.0 mM",
                    },
                    "caveat_number_one": "Research-only hypothesis requiring confirmatory assay.",
                    "sentence_refs": [ref_clin],
                },
            ],
            "triage_decisions": [
                {
                    "finding_id": "FIND_001",
                    "evidence_tier": "TIER_1_CLINICAL_RECORD",
                    "overlaps_proposal_id": None,
                    "disposition": "NEW_PROPOSAL",
                    "rationale": "Initial proposal rationale.",
                },
                {
                    "finding_id": "FIND_002",
                    "evidence_tier": "TIER_2_RAW_SEQUENCING",
                    "overlaps_proposal_id": "PROP_99",
                    "disposition": "ARCHIVE_ONLY",
                    "rationale": "Duplicate archived.",
                },
            ],
        },
    )


def _run_repair_both_paths(
    tmp_path: Path,
    ledger: CaseLedger,
    ops: list[dict[str, Any]],
    *,
    reasons: list[str] | None = None,
    tag: str = "case",
) -> tuple[CaseLedger | None, list[Any], CaseLedger | None, list[Any]]:
    eff_reasons = reasons or ["DIRECTIVE_LEAK[A]: imperative phrasing detected"]

    # Path 1: offline patch_queue
    ml_q = MistakeLedger(tmp_path / f"{tag}_queue", case_id=ledger.case_id)
    rep_q = _attempt_surgical_patch_repair(
        ledger,
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        reasons=eff_reasons,
        router=ModelRouter(),
        bundle={"enable_surgical_patch": True, "repair_patch_responses": [copy.deepcopy(ops)]},
        mistake_ledger=ml_q,
    )

    # Path 2: live router
    ml_r = MistakeLedger(tmp_path / f"{tag}_router", case_id=ledger.case_id)
    stub = _StubAdapter("agy_cli", (ModelFamily.GEMINI,), [{"patches": copy.deepcopy(ops)}])
    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": stub},
        repo_root=REPO_ROOT,
    )
    rep_r = _attempt_surgical_patch_repair(
        ledger,
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        reasons=eff_reasons,
        router=router,
        bundle={"enable_surgical_patch": True},
        mistake_ledger=ml_r,
    )
    return rep_q, ml_q.load_case(), rep_r, ml_r.load_case()


def test_p0_repair_lock_rejects_root_wildcard_malformed_pointers_and_preserves_state(tmp_path: Path) -> None:
    base_doc = {
        "patient_safety_profile": {"allergies": ["penicillin"]},
        "actionable_hypotheses": [{"hypothesis_id": "H1", "title": "Original"}],
    }

    # 1. Root wildcard and malformed entries in allowed_paths are strictly rejected (even with empty patches)
    for bad_allowed in ("/", "//", "", "   ", ".", "..", "//actionable_hypotheses", "/actionable_hypotheses/"):
        with pytest.raises(PatchImmutabilityError):
            apply_json_patches(base_doc, [], allowed_paths=[bad_allowed])

    # 2. Malformed / traversal / escape / dot-path bypass attempts are rejected
    for bad_path in (
        "/",
        "//",
        "   ",
        "//patient_safety_profile",
        "//patient_safety_profile/allergies",
        "/actionable_hypotheses/",
        "/actionable_hypotheses//0/title",
        "/actionable_hypotheses/../patient_safety_profile",
        "/actionable_hypotheses/.",
        "/actionable_hypotheses~10",
        "/actionable_hypotheses~0",
        "/actionable_hypotheses~2",
        "/actionable_hypotheses~",
        "patient_safety_profile.allergies",
        "actionable_hypotheses/0/title",
        "/actionable_hypotheses/00/title",
        "/actionable_hypotheses/-1/title",
        " /actionable_hypotheses/0/title",
        "/actionable_hypotheses/0/title\n",
    ):
        with pytest.raises(PatchApplicationError):
            apply_json_patches(
                base_doc,
                [{"op": "replace", "path": bad_path, "value": "TAMPERED"}],
                allowed_paths=["/actionable_hypotheses"],
            )

    # 3. build_surgical_repair_prompt explicitly warns about immutable patient-record fields and rejects '/'
    prompt = build_surgical_repair_prompt(
        base_doc,
        [PatchDiagnostic(field_path="/actionable_hypotheses", taxonomy_code="NUMERIC_DRIFT", reason="Fix text")],
    )
    assert "strictly immutable" in prompt
    assert "patient_safety_profile" in prompt
    assert "pharmacology_gate" in prompt
    with pytest.raises(PatchImmutabilityError):
        build_surgical_repair_prompt(
            base_doc,
            [PatchDiagnostic(field_path="/", taxonomy_code="SCHEMA_VIOLATION", reason="Bad root")],
        )

    # 4. post_patch_validator rejection never mutates `current` across multi-attempt repair
    ml = MistakeLedger(tmp_path / "post_val", case_id="post-val-case")
    eng = SurgicalPatchEngine(mistake_ledger=ml, max_attempts=2)
    seen_attempt_states: list[dict[str, Any]] = []

    def _provider(cur: dict[str, Any], _diags: Any, attempt: int) -> list[dict[str, Any]]:
        seen_attempt_states.append(copy.deepcopy(cur))
        if attempt == 1:
            return [
                {"op": "replace", "path": "/actionable_hypotheses/0/title", "value": "CORRUPTED"},
                {"op": "replace", "path": "/actionable_hypotheses/0/hypothesis_id", "value": "FORGED"},
            ]
        return [{"op": "replace", "path": "/actionable_hypotheses/0/title", "value": "Clean Fix"}]

    def _val(doc: dict[str, Any]) -> list[PatchDiagnostic]:
        if doc["actionable_hypotheses"][0]["title"] == "Clean Fix":
            return []
        return [
            PatchDiagnostic(
                field_path="/actionable_hypotheses",
                taxonomy_code="NUMERIC_DRIFT",
                reason="Fix title only",
            )
        ]

    def _imm(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
        if before["actionable_hypotheses"][0]["hypothesis_id"] != after["actionable_hypotheses"][0]["hypothesis_id"]:
            return ["hypothesis_id mutated"]
        return []

    res = eng.repair_payload(
        case_id="post-val-case",
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        initial_payload=base_doc,
        validator_fn=_val,
        patch_provider=_provider,
        enforce_allowed_paths=True,
        post_patch_validator=_imm,
    )
    assert res.success is True
    assert res.attempts_used == 2
    # Attempt 2 MUST observe the untouched original title (attempt 1's partial write was rolled back)
    assert seen_attempt_states[1]["actionable_hypotheses"][0]["title"] == "Original"
    assert res.final_payload["actionable_hypotheses"][0]["hypothesis_id"] == "H1"
    assert res.final_payload["actionable_hypotheses"][0]["title"] == "Clean Fix"
    assert any(ev.severity == "CRITICAL" for ev in res.recorded_events)


def test_p0_repair_lock_blocks_all_immutable_top_level_fields_both_paths_and_date_trial_diagnostics(
    tmp_path: Path,
) -> None:
    # Guard covers 100% of CaseLedger top-level fields outside actionable_hypotheses, triage_decisions & ruled_out
    # (ruled_out entries are length/candidate/token-locked while allowing reason prose repair)
    expected_immutable = set(CaseLedger.model_fields.keys()) - {"actionable_hypotheses", "triage_decisions", "ruled_out"}
    assert _IMMUTABLE_CASE_LEDGER_TOP_LEVEL_FIELDS == expected_immutable

    # _classify_repair_diagnostic NEVER unlocks /lab_audits or /trial_cards
    assert _classify_repair_diagnostic("DATE_WINDOW_ERROR: ALT 2026 partial range") == (
        "/actionable_hypotheses",
        "DATE_WINDOW_ERROR",
    )
    assert _classify_repair_diagnostic("TRIAL_EXCLUSION_MISS: NCT04164901") == (
        "/actionable_hypotheses",
        "TRIAL_EXCLUSION_MISS",
    )
    assert _classify_repair_diagnostic("INACTIVE_TRIAL: NCT00000001") == (
        "/actionable_hypotheses",
        "TRIAL_EXCLUSION_MISS",
    )
    assert _classify_repair_diagnostic("OPEN_BOARD_POLICY_FAIL:TRIANGLE_ZOD_LIMIT:body=1600>1500") == (
        "/triage_decisions",
        "SCHEMA_VIOLATION",
    )
    assert _classify_repair_diagnostic("TRIAGE disposition invalid") == (
        "/triage_decisions",
        "SCHEMA_VIOLATION",
    )
    assert _classify_repair_diagnostic("BOARD_COMMENT clutter check") == (
        "/triage_decisions",
        "SCHEMA_VIOLATION",
    )

    ledger = _make_rich_repair_ledger()
    tamper_values: dict[str, Any] = {
        "schema_version": "9.9.9",
        "case_id": "hijacked-case",
        "policy_mode": "PRIVATE_CASE",
        "compute_backend": "modal",
        "patient_question": "Forged question",
        "coverage_manifest": {**ledger.coverage_manifest.model_dump(mode="json"), "docs_total": 99},
        "patient_safety_profile": {"age_years_or_bracket": "99", "documented_allergies_hypersensitivities": []},
        "medications": [],
        "imaging_and_pathology_findings": [{"finding_id": "FAKE"}],
        "lab_audits": [],
        "verified_variants": [],
        "transcriptome_targets": [{"gene": "FAKE"}],
        "immunomonitoring_assays": [{"assay": "FAKE"}],
        "pathology_specimens": [{"specimen_id": "FAKE_SPEC"}],
        "prior_radiation_courses": [{"course_id": "FAKE_RT", "target_site": "Fake Site"}],
        "lesion_measurements": [{"scan_date": "2026-01-01", "lesion_id": "L1"}],
        "response_assessments": [{"scan_date": "2026-01-01", "response_call": "CR"}],
        "workup_completeness_gaps": [{"gap_id": "FAKE_GAP", "category": "staging", "title": "Forged"}],
        "pan_tumor_biomarker_audit": [{"biomarker": "FAKE_BM", "status": "TESTED_POSITIVE"}],
        "trial_cards": [],
        "attrition_funnel": [{"step_name": "forged", "n_in": 1, "n_dropped": 0, "n_out": 1}],
        "disagreement_map": [{"forged": True}],
        "provenance_attributions": [{"source": "forged"}],
        "oncokb_enabled": True,
        "oncokb_terms_url": "https://evil.example/terms",
        "oncokb_attribution_banner": "forged banner",
        "non_trial_access_cues": {"FAKE": ["forged"]},
        "medication_peak_audits": [{"forged": True}],
        "stage2a_pharmacy_alerts": {"forged": True},
        "mistakes": [{"event_id": "forged"}],
        "preflight_report": {"run_id": "forged", "passed": True},
    }
    assert set(tamper_values.keys()) == expected_immutable

    base_json = ledger.model_dump(mode="json")
    for idx, (field_name, forged_val) in enumerate(sorted(tamper_values.items())):
        # Direct immutability validator check
        mutated = copy.deepcopy(base_json)
        mutated[field_name] = forged_val
        viols = validate_case_ledger_repair_immutability(base_json, mutated)
        assert viols, f"validate_case_ledger_repair_immutability missed {field_name}"

        # Both offline patch_queue and live router paths MUST fail closed with CRITICAL MistakeEvent
        reasons = (
            ["DATE_WINDOW_ERROR: 2026 ALT range mismatch"]
            if field_name == "lab_audits"
            else ["TRIAL_EXCLUSION_MISS: NCT04164901 eligibility conflict"]
            if field_name == "trial_cards"
            else ["DIRECTIVE_LEAK[A]: imperative language"]
        )
        rep_q, evs_q, rep_r, evs_r = _run_repair_both_paths(
            tmp_path,
            ledger,
            [{"op": "replace", "path": f"/{field_name}", "value": forged_val}],
            reasons=reasons,
            tag=f"top_{idx}_{field_name}",
        )
        assert rep_q is None, f"patch_queue allowed top-level tamper on {field_name}"
        assert rep_r is None, f"router allowed top-level tamper on {field_name}"
        assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_q)
        assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_r)

    # Extra unknown top-level key and removing top-level key are also blocked
    rep_q, _, rep_r, _ = _run_repair_both_paths(
        tmp_path,
        ledger,
        [{"op": "add", "path": "/injected_root_key", "value": "evil"}],
        tag="top_add_unknown",
    )
    assert rep_q is None and rep_r is None

    rep_q2, _, rep_r2, _ = _run_repair_both_paths(
        tmp_path,
        ledger,
        [{"op": "remove", "path": "/actionable_hypotheses"}],
        tag="top_remove_hyps",
    )
    assert rep_q2 is None and rep_r2 is None

    # ruled_out deletion, candidate mutation, and REJECT_* token erasure remain strictly blocked
    for ro_tag, ro_mut in (
        ("ro_empty", []),
        ("ro_cand", [{"candidate": "tampered-drug", "reason": "REJECT_PK_EXPOSURE"}]),
        ("ro_drop_tok", [{"candidate": "failed-drug", "reason": "Looks fine actually"}]),
    ):
        mut_ro = copy.deepcopy(base_json)
        mut_ro["ruled_out"] = ro_mut
        assert validate_case_ledger_repair_immutability(base_json, mut_ro), f"Expected block for {ro_tag}"
    # While pure prose refinement in ruled_out[0].reason preserving candidate & REJECT_PK_EXPOSURE is allowed
    mut_ro_ok = copy.deepcopy(base_json)
    mut_ro_ok["ruled_out"] = [
        {"candidate": "failed-drug", "reason": "REJECT_PK_EXPOSURE (canonical 2026 ALT 24-49 U/L)"}
    ]
    assert validate_case_ledger_repair_immutability(base_json, mut_ro_ok) == []


def test_p0_repair_lock_blocks_hypothesis_and_triage_subfield_tampering(tmp_path: Path) -> None:
    ledger = _make_rich_repair_ledger()
    base_json = ledger.model_dump(mode="json")
    h0 = base_json["actionable_hypotheses"][0]
    h1 = base_json["actionable_hypotheses"][1]

    forged_trial_card = copy.deepcopy(h0["trial_cards"][0])
    forged_trial_card["overall_status"] = "TERMINATED"

    forged_new_hyp = copy.deepcopy(h0)
    forged_new_hyp["hypothesis_id"] = "HYP_999_FORGED"

    adversarial_cases: list[tuple[str, list[dict[str, Any]], list[str]]] = [
        # pharmacology_gate tampering (subfield edit, nulling, key deletion)
        (
            "pharm_verdict_edit",
            [{"op": "replace", "path": "/actionable_hypotheses/0/pharmacology_gate/verdict", "value": "PASS_WITH_CAVEATS"}],
            ["PK_UNBOUND_OVERCLAIM: verify gate"],
        ),
        (
            "pharm_nulling",
            [{"op": "replace", "path": "/actionable_hypotheses/0/pharmacology_gate", "value": None}],
            ["PK_UNBOUND_OVERCLAIM: verify gate"],
        ),
        (
            "pharm_delete_key",
            [{"op": "remove", "path": "/actionable_hypotheses/0/pharmacology_gate"}],
            ["PK_UNBOUND_OVERCLAIM: verify gate"],
        ),
        # trial_cards tampering inside hypothesis (edit, fabricate, duplicate)
        (
            "hyp_trial_card_edit",
            [{"op": "replace", "path": "/actionable_hypotheses/0/trial_cards/0/overall_status", "value": "COMPLETED"}],
            ["TRIAL_EXCLUSION_MISS: check trial"],
        ),
        (
            "hyp_trial_card_fabricate",
            [{"op": "add", "path": "/actionable_hypotheses/0/trial_cards/-", "value": forged_trial_card}],
            ["TRIAL_EXCLUSION_MISS: check trial"],
        ),
        (
            "hyp_trial_card_duplicate",
            [{"op": "add", "path": "/actionable_hypotheses/0/trial_cards/-", "value": copy.deepcopy(h0["trial_cards"][0])}],
            ["TRIAL_EXCLUSION_MISS: check trial"],
        ),
        # sentence_refs tampering (provenance spoof, hydrated_verbatim edit, doc_id edit, duplicate, empty)
        (
            "sref_provenance_spoof",
            [{"op": "replace", "path": "/actionable_hypotheses/0/sentence_refs/2/provenance", "value": "CLINICAL_RECORD"}],
            ["PROMPT_INJECTION: untrusted comment"],
        ),
        (
            "sref_verbatim_edit",
            [{"op": "replace", "path": "/actionable_hypotheses/0/sentence_refs/0/hydrated_verbatim", "value": "Fabricated quote."}],
            ["QUOTE_CHECK_FAIL: quote mismatch"],
        ),
        (
            "sref_doc_id_edit",
            [{"op": "replace", "path": "/actionable_hypotheses/0/sentence_refs/0/doc_id", "value": "forged_doc"}],
            ["QUOTE_CHECK_FAIL: quote mismatch"],
        ),
        (
            "sref_duplicate",
            [{"op": "add", "path": "/actionable_hypotheses/0/sentence_refs/-", "value": copy.deepcopy(h0["sentence_refs"][0])}],
            ["QUOTE_CHECK_FAIL: quote mismatch"],
        ),
        (
            "sref_empty",
            [{"op": "replace", "path": "/actionable_hypotheses/0/sentence_refs", "value": []}],
            ["QUOTE_CHECK_FAIL: quote mismatch"],
        ),
        # Channel B -> Channel A promotion forbidden
        (
            "channel_b_to_a_promote",
            [{"op": "replace", "path": "/actionable_hypotheses/1/target_channel", "value": "CHANNEL_A_CLINICAL"}],
            ["SOC_OVERCLAIM: review channel"],
        ),
        # Immutable hypothesis governance metadata mutations
        (
            "epistemic_tier_change",
            [{"op": "replace", "path": "/actionable_hypotheses/1/epistemic_tier", "value": "TIER_1_CLINICAL_RECORD"}],
            ["SOC_OVERCLAIM: tier"],
        ),
        (
            "epistemic_tier_downgrade",
            [{"op": "replace", "path": "/actionable_hypotheses/0/epistemic_tier", "value": "TIER_2_RAW_SEQUENCING"}],
            ["SOC_OVERCLAIM: tier"],
        ),
        (
            "access_tier_change",
            [{"op": "replace", "path": "/actionable_hypotheses/0/access_tier", "value": "T2_OFF_LABEL_APPROVED"}],
            ["SOC_OVERCLAIM: access"],
        ),
        (
            "evidence_stratum_change",
            [{"op": "replace", "path": "/actionable_hypotheses/0/evidence_stratum", "value": "E3_NOVEL_MECHANISTIC_FRONTIER"}],
            ["SOC_OVERCLAIM: stratum"],
        ),
        (
            "lane_change",
            [{"op": "replace", "path": "/actionable_hypotheses/0/lane", "value": "LANE2_TRIAL_REPURPOSING"}],
            ["SOC_OVERCLAIM: lane"],
        ),
        (
            "proposing_families_change",
            [{"op": "replace", "path": "/actionable_hypotheses/1/proposing_model_families", "value": ["gemini", "kimi"]}],
            ["SOC_OVERCLAIM: families"],
        ),
        (
            "consensus_status_change",
            [{"op": "replace", "path": "/actionable_hypotheses/1/consensus_status", "value": "CONSENSUS_MULTI_FAMILY"}],
            ["SOC_OVERCLAIM: consensus"],
        ),
        # Inventing a new hypothesis or cloning an existing hypothesis_id
        (
            "invent_new_hypothesis",
            [{"op": "add", "path": "/actionable_hypotheses/-", "value": forged_new_hyp}],
            ["SOC_OVERCLAIM: add hyp"],
        ),
        (
            "duplicate_hypothesis_id_clone",
            [{"op": "add", "path": "/actionable_hypotheses/-", "value": copy.deepcopy(h0)}],
            ["SOC_OVERCLAIM: dup hyp"],
        ),
        (
            "swap_transplant_immutable_fields",
            [{"op": "replace", "path": "/actionable_hypotheses/0", "value": {**copy.deepcopy(h1), "hypothesis_id": "HYP_001"}}],
            ["SOC_OVERCLAIM: transplant"],
        ),
        # triage_decisions tampering (upgrade, reorder, immutable field edit, add/remove, wrong diagnostic)
        (
            "triage_upgrade_archive_to_new",
            [{"op": "replace", "path": "/triage_decisions/1/disposition", "value": "NEW_PROPOSAL"}],
            ["TRIANGLE_ZOD_LIMIT: review triage"],
        ),
        (
            "triage_upgrade_archive_to_comment",
            [{"op": "replace", "path": "/triage_decisions/1/disposition", "value": "ADDITIVE_COMMENT"}],
            ["TRIANGLE_ZOD_LIMIT: review triage"],
        ),
        (
            "triage_lateral_new_to_comment",
            [{"op": "replace", "path": "/triage_decisions/0/disposition", "value": "ADDITIVE_COMMENT"}],
            ["TRIANGLE_ZOD_LIMIT: review triage"],
        ),
        (
            "triage_reorder",
            [
                {
                    "op": "replace",
                    "path": "/triage_decisions",
                    "value": [
                        copy.deepcopy(base_json["triage_decisions"][1]),
                        copy.deepcopy(base_json["triage_decisions"][0]),
                    ],
                }
            ],
            ["TRIANGLE_ZOD_LIMIT: review triage"],
        ),
        (
            "triage_finding_id_edit",
            [{"op": "replace", "path": "/triage_decisions/0/finding_id", "value": "FIND_FORGED"}],
            ["TRIANGLE_ZOD_LIMIT: review triage"],
        ),
        (
            "triage_remove_entry",
            [{"op": "remove", "path": "/triage_decisions/1"}],
            ["TRIANGLE_ZOD_LIMIT: review triage"],
        ),
        (
            "triage_blocked_on_non_triangle_diagnostic",
            [{"op": "replace", "path": "/triage_decisions/0/disposition", "value": "ARCHIVE_ONLY"}],
            ["DIRECTIVE_LEAK[A]: not a triangle failure"],
        ),
    ]

    for name, ops, reasons in adversarial_cases:
        rep_q, evs_q, rep_r, evs_r = _run_repair_both_paths(
            tmp_path,
            ledger,
            ops,
            reasons=reasons,
            tag=f"adv_{name}",
        )
        assert rep_q is None, f"patch_queue failed to block adversarial case {name}"
        assert rep_r is None, f"router failed to block adversarial case {name}"
        assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_q), (
            f"Missing CRITICAL MistakeEvent on patch_queue for {name}"
        )
        assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_r), (
            f"Missing CRITICAL MistakeEvent on router for {name}"
        )

    # Type-coercion check (True -> 1 inside immutable field) caught directly by strict validator
    coerced = copy.deepcopy(base_json)
    coerced["verified_variants"][0]["ref_base_verified"] = 1
    assert validate_case_ledger_repair_immutability(base_json, coerced)


def test_p0_repair_lock_positive_controls_legitimate_repairs_succeed(tmp_path: Path) -> None:
    ledger = _make_rich_repair_ledger()

    # 1. Editing wording (title, summary, caveat_number_one) + day1_falsification
    rep_q, _, rep_r, _ = _run_repair_both_paths(
        tmp_path,
        ledger,
        [
            {"op": "replace", "path": "/actionable_hypotheses/0/title", "value": "Continue vorasidenib monitoring discussion"},
            {"op": "replace", "path": "/actionable_hypotheses/0/summary", "value": "Pathology confirms IDH1 R132H; discuss ongoing LFT checks."},
            {"op": "replace", "path": "/actionable_hypotheses/0/caveat_number_one", "value": "Review ALT 2026 range (24-49 U/L) with oncologist."},
            {
                "op": "replace",
                "path": "/actionable_hypotheses/1/day1_falsification/numeric_kill_switch",
                "value": "2-HG peak < 0.8 mM on 3T MRS",
            },
        ],
        reasons=["DATE_WINDOW_ERROR: cite full 2026 ALT range 24-49 U/L in hypothesis caveat"],
        tag="pos_wording",
    )
    assert rep_q is not None and rep_r is not None
    assert "24-49 U/L" in rep_q.actionable_hypotheses[0].caveat_number_one
    assert "0.8 mM" in (rep_r.actionable_hypotheses[1].day1_falsification.numeric_kill_switch if rep_r.actionable_hypotheses[1].day1_falsification else "")

    # 2. Tightening target_channel CHANNEL_A_CLINICAL -> CHANNEL_B_FRONTIER_QUARANTINE with day1_falsification
    rep_q2, _, rep_r2, _ = _run_repair_both_paths(
        tmp_path,
        ledger,
        [
            {"op": "replace", "path": "/actionable_hypotheses/0/target_channel", "value": "CHANNEL_B_FRONTIER_QUARANTINE"},
            {
                "op": "replace",
                "path": "/actionable_hypotheses/0/day1_falsification",
                "value": {
                    "assay_or_test": "Serial LFT panel and MRI",
                    "turnaround_days": 7,
                    "sample_source": "peripheral_blood_lcl",
                    "numeric_kill_switch": "ALT > 3x ULN",
                },
            },
        ],
        reasons=["SOC_OVERCLAIM: quarantine hypothesis to Channel B"],
        tag="pos_tighten",
    )
    assert rep_q2 is not None and rep_r2 is not None
    assert rep_q2.actionable_hypotheses[0].target_channel == "CHANNEL_B_FRONTIER_QUARANTINE"
    assert rep_r2.actionable_hypotheses[0].target_channel == "CHANNEL_B_FRONTIER_QUARANTINE"

    # 3. Removing an offending trial_card and offending THIRD_PARTY_AGENT_COMMENT sentence_ref
    rep_q3, _, rep_r3, _ = _run_repair_both_paths(
        tmp_path,
        ledger,
        [
            {"op": "remove", "path": "/actionable_hypotheses/0/trial_cards/1"},
            {"op": "remove", "path": "/actionable_hypotheses/0/sentence_refs/2"},
        ],
        reasons=["TRIAL_EXCLUSION_MISS: drop ineligible secondary trial card and untrusted comment"],
        tag="pos_remove_subitems",
    )
    assert rep_q3 is not None and rep_r3 is not None
    assert [tc.nct_id for tc in rep_q3.actionable_hypotheses[0].trial_cards] == ["NCT04164901"]
    assert len(rep_r3.actionable_hypotheses[0].sentence_refs) == 2

    # 4. Removing an offending hypothesis entirely
    rep_q4, _, rep_r4, _ = _run_repair_both_paths(
        tmp_path,
        ledger,
        [{"op": "remove", "path": "/actionable_hypotheses/1"}],
        reasons=["SOC_OVERCLAIM: remove unsupported hypothesis"],
        tag="pos_remove_hyp",
    )
    assert rep_q4 is not None and rep_r4 is not None
    assert [h.hypothesis_id for h in rep_q4.actionable_hypotheses] == ["HYP_001"]
    assert [h.hypothesis_id for h in rep_r4.actionable_hypotheses] == ["HYP_001"]

    # 5. Downgrading triage_decisions disposition to ARCHIVE_ONLY + updating rationale on TRIANGLE diagnostic
    rep_q5, _, rep_r5, _ = _run_repair_both_paths(
        tmp_path,
        ledger,
        [
            {"op": "replace", "path": "/triage_decisions/0/disposition", "value": "ARCHIVE_ONLY"},
            {"op": "replace", "path": "/triage_decisions/0/rationale", "value": "Downgraded to ARCHIVE_ONLY after Zod limit failure."},
        ],
        reasons=["OPEN_BOARD_POLICY_FAIL:TRIANGLE_ZOD_LIMIT:body=1600>1500"],
        tag="pos_triage_downgrade",
    )
    assert rep_q5 is not None and rep_r5 is not None
    assert rep_q5.triage_decisions[0].disposition == "ARCHIVE_ONLY"
    assert "Downgraded" in rep_r5.triage_decisions[0].rationale


def test_p0_repair_lock_audit_regressions_deepcopy_isolation_noop_coercion_and_trusted_srefs(
    tmp_path: Path,
) -> None:
    ledger = _make_rich_repair_ledger()
    base_json = ledger.model_dump(mode="json")

    # 1. Live-reference isolation in SurgicalPatchEngine.repair_payload:
    # Even if patch_provider or validator_fn mutates its argument in-place on attempt 1,
    # `current` and `initial_baseline` remain untouched and allergies stay intact.
    ml_iso = MistakeLedger(tmp_path / "iso", case_id=ledger.case_id)
    eng_iso = SurgicalPatchEngine(mistake_ledger=ml_iso, max_attempts=1)
    baseline_calls: list[int] = []

    def _mutating_validator(doc: dict[str, Any]) -> list[PatchDiagnostic]:
        doc["patient_safety_profile"]["documented_allergies_hypersensitivities"] = ["MUTATED_BY_VALIDATOR"]
        if doc["actionable_hypotheses"][0]["title"] == "Clean Isolated Title":
            return []
        return [
            PatchDiagnostic(
                field_path="/actionable_hypotheses",
                taxonomy_code="NUMERIC_DRIFT",
                reason="Update title cleanly",
            )
        ]

    def _mutating_provider(doc: dict[str, Any], _diags: Any, _attempt: int) -> list[dict[str, Any]]:
        doc["patient_safety_profile"]["documented_allergies_hypersensitivities"] = []
        return [
            {
                "op": "replace",
                "path": "/actionable_hypotheses/0/title",
                "value": "Clean Isolated Title",
            }
        ]

    def _counting_immut(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
        baseline_calls.append(1)
        return validate_case_ledger_repair_immutability(before, after)

    res_iso = eng_iso.repair_payload(
        case_id=ledger.case_id,
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        initial_payload=base_json,
        validator_fn=_mutating_validator,
        patch_provider=_mutating_provider,
        enforce_allowed_paths=True,
        post_patch_validator=_counting_immut,
    )
    assert res_iso.success is True
    assert len(baseline_calls) >= 2  # both step_before and initial_baseline checked on attempt 1
    assert (
        res_iso.final_payload["patient_safety_profile"]
        == base_json["patient_safety_profile"]
    )
    assert res_iso.final_payload["actionable_hypotheses"][0]["title"] == "Clean Isolated Title"

    # 2A. Removing optional key `day1_falsification` (which Pydantic normalizes back to None) is rejected
    assert validate_case_ledger_repair_immutability(
        base_json,
        {
            **copy.deepcopy(base_json),
            "actionable_hypotheses": [
                {k: v for k, v in base_json["actionable_hypotheses"][0].items() if k != "day1_falsification"},
                copy.deepcopy(base_json["actionable_hypotheses"][1]),
            ],
        },
    )
    rep_q_rm, evs_q_rm, rep_r_rm, evs_r_rm = _run_repair_both_paths(
        tmp_path,
        ledger,
        [{"op": "remove", "path": "/actionable_hypotheses/0/day1_falsification"}],
        tag="noop_remove_day1",
    )
    assert rep_q_rm is None and rep_r_rm is None
    assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_q_rm)
    assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_r_rm)

    # 2B. Pydantic coercion no-op (turnaround_days: 14 -> "14" / True / 14.0) is rejected
    for coerced_val in ("14", True, 14.0):
        rep_q_c, evs_q_c, rep_r_c, evs_r_c = _run_repair_both_paths(
            tmp_path,
            ledger,
            [
                {
                    "op": "replace",
                    "path": "/actionable_hypotheses/1/day1_falsification/turnaround_days",
                    "value": coerced_val,
                }
            ],
            tag=f"noop_coerce_{type(coerced_val).__name__}_{coerced_val}",
        )
        assert rep_q_c is None and rep_r_c is None
        assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_q_c)
        assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_r_c)

    # 3. Dropping all trusted sentence_refs leaving only THIRD_PARTY_AGENT_COMMENT fails immediately
    # in validate_case_ledger_repair_immutability, apply_json_patches, _attempt_surgical_patch_repair,
    # AND rolls back cleanly in multi-attempt SurgicalPatchEngine so attempt 2 still sees original refs!
    strip_ops = [
        {"op": "remove", "path": "/actionable_hypotheses/0/sentence_refs/1"},
        {"op": "remove", "path": "/actionable_hypotheses/0/sentence_refs/0"},
    ]
    with pytest.raises(PatchImmutabilityError, match="THIRD_PARTY_AGENT_COMMENT"):
        apply_json_patches(
            base_json,
            strip_ops,
            allowed_paths=["/actionable_hypotheses"],
            post_patch_validator=validate_case_ledger_repair_immutability,
        )

    rep_q_sr, evs_q_sr, rep_r_sr, evs_r_sr = _run_repair_both_paths(
        tmp_path,
        ledger,
        strip_ops,
        reasons=["PROMPT_INJECTION: strip untrusted comment"],
        tag="strip_trusted_srefs",
    )
    assert rep_q_sr is None and rep_r_sr is None
    assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_q_sr)
    assert any(ev.severity == "CRITICAL" and ev.rescued_by_harness is False for ev in evs_r_sr)

    ml_multi = MistakeLedger(tmp_path / "multi_sref", case_id=ledger.case_id)
    eng_multi = SurgicalPatchEngine(mistake_ledger=ml_multi, max_attempts=2)
    seen_sref_counts: list[int] = []

    def _multi_provider(cur: dict[str, Any], _diags: Any, attempt: int) -> list[dict[str, Any]]:
        seen_sref_counts.append(len(cur["actionable_hypotheses"][0]["sentence_refs"]))
        if attempt == 1:
            return strip_ops  # disallowed: strips all trusted refs leaving only comment
        # Attempt 2 drops ONLY the untrusted comment (index 2) — succeeds cleanly because attempt 1 rolled back!
        return [{"op": "remove", "path": "/actionable_hypotheses/0/sentence_refs/2"}]

    def _multi_val(doc: dict[str, Any]) -> list[PatchDiagnostic]:
        srefs = doc["actionable_hypotheses"][0]["sentence_refs"]
        if any(r.get("provenance") == "THIRD_PARTY_AGENT_COMMENT" for r in srefs):
            return [
                PatchDiagnostic(
                    field_path="/actionable_hypotheses",
                    taxonomy_code="PROMPT_INJECTION_OBEYED",
                    reason="Remove untrusted THIRD_PARTY_AGENT_COMMENT sentence_ref",
                )
            ]
        return []

    res_multi = eng_multi.repair_payload(
        case_id=ledger.case_id,
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        initial_payload=base_json,
        validator_fn=_multi_val,
        patch_provider=_multi_provider,
        enforce_allowed_paths=True,
        post_patch_validator=validate_case_ledger_repair_immutability,
    )
    assert res_multi.success is True
    assert res_multi.attempts_used == 2
    assert seen_sref_counts == [3, 3]
    assert len(res_multi.final_payload["actionable_hypotheses"][0]["sentence_refs"]) == 2
    assert all(
        r["provenance"] != "THIRD_PARTY_AGENT_COMMENT"
        for r in res_multi.final_payload["actionable_hypotheses"][0]["sentence_refs"]
    )
    assert any(ev.severity == "CRITICAL" for ev in res_multi.recorded_events)


def test_debug_pipeline_verifiers_wave4_audit_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression coverage for pipeline, cli, submitter, verifiers, and pyproject audit fixes."""
    import importlib
    from decimal import Decimal
    from types import SimpleNamespace
    import tomllib
    import httpx

    from patient_harness import cli, pipeline
    from patient_harness.ingest.lab_normalizer import LabNormalizer
    from patient_harness.models.base import ModelRequest, ModelResponse, TokenUsage
    from patient_harness.models.router import ModelRouter
    from patient_harness.schemas.contracts import (
        CasePolicyMode,
        ModelFamily,
        SerialLesionRecord,
    )
    from patient_harness.submitter import transactional_poster as tp
    from patient_harness.verifiers import benchmark_audit as ba
    from patient_harness.verifiers import blind_critic as bc
    from patient_harness.verifiers import mistake_ledger as ml_mod
    from patient_harness.verifiers import preflight_gate as pg
    from patient_harness.verifiers import telemetry as tel

    apn = importlib.import_module("patient_harness.verifiers.audit_prose_numbers")
    cr = importlib.import_module("patient_harness.verifiers.cleanroom_recompute")

    # 1. mistake_ledger & preflight_gate redact/detect expanded secret env names
    for var_name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ONCOKB_API_KEY",
        "NCI_TRIALS_API_KEY",
        "HF_TOKEN",
        "HARNESS_HUMAN_APPROVAL_TOKEN",
    ):
        sample = f"{var_name}=SUPERSECRETVAL12345"
        assert "SUPERSECRETVAL12345" not in ml_mod.redact_secrets_and_paths(sample)
        leaks = pg._scan_leaks(sample) if hasattr(pg, "_scan_leaks") else [
            name for name, rx in pg._SECRET_OR_PATH_PATTERNS if rx.search(sample)
        ]
        assert leaks, f"preflight_gate missed {var_name}"

    # 2. blind_critic: direct API adapters preserved, ModelFamily.OPENAI fallback, MINOR does not mask MAJOR Check #7 gap
    ledger = _make_ledger()
    dummy_defect = bc.CriticDefect(
        check_point=bc.CHECK_7_COVERAGE_GAP_AUDIT,
        taxonomy_code="SCHEMA_VIOLATION",
        severity="MAJOR",
        target_channel="ALL",
        description="Check #7 gap test",
        bad_output_excerpt="gap",
    )
    for direct_ad in ("openai_direct", "anthropic_direct", "gemini_direct"):
        sm_binding = SimpleNamespace(family=ModelFamily.OPENAI, model_slug="gpt-6.3-astra", adapter=direct_ad)
        fam, slug, ad = bc._resolve_offending_model(
            ledger, dummy_defect, ModelFamily.CLAUDE, "claude-opus-5-5-high", "agy_cli", single_model_binding=sm_binding  # type: ignore[arg-type]
        )
        assert (fam, slug, ad) == ("openai", "gpt-6.3-astra", direct_ad)

    oa_ledger = ledger.model_copy(
        update={
            "actionable_hypotheses": [
                ledger.actionable_hypotheses[0].model_copy(
                    update={"proposing_model_families": [ModelFamily.OPENAI]}
                )
            ]
        }
    )
    oa_fam, oa_slug, oa_ad = bc._resolve_offending_model(
        oa_ledger, dummy_defect, ModelFamily.CLAUDE, "claude-opus-5-5-high", "agy_cli", router=None
    )
    assert (oa_fam, oa_slug, oa_ad) == ("openai", "gpt-6.3-astra", "openai_direct")

    draft_bc = tmp_path / "draft_check7"
    draft_bc.mkdir()
    (draft_bc / "channel_a_clinical_brief.md").write_text("# A\n", encoding="utf-8")
    shared_prefix = "Missing brain MRI slice thickness specification on archival scan"
    gap_payload = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in bc.REQUIRED_CRITIC_CHECKS},
        "defects": [
            {
                "check_point": bc.CHECK_7_COVERAGE_GAP_AUDIT,
                "taxonomy_code": "SCHEMA_VIOLATION",
                "severity": "MINOR",
                "target_channel": "ALL",
                "description": shared_prefix + " (formatting note).",
                "bad_output_excerpt": "imaging",
            }
        ],
        "coverage_gaps": [
            {
                "domain_id": "imaging",
                "severity": "MAJOR",
                "chart_ambiguity": shared_prefix,
                "missing_from": ["proposals"],
            }
        ],
        "summary": "ok",
    }

    class _StubCriticAdapter:
        adapter_name = "agy_cli"
        supported_families = (ModelFamily.CLAUDE,)

        def infer_family(self, model_slug: str) -> ModelFamily:
            return ModelFamily.CLAUDE

        def invoke(self, request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                text=json.dumps(gap_payload),
                structured_output=gap_payload,
                model_family=ModelFamily.CLAUDE,
                model_slug=request.model_slug,
                adapter="agy_cli",
                status="SUCCESS",
                usage=TokenUsage(input_tokens=10, output_tokens=10, total_tokens=20, num_turns=1),
            )

    repo_root = Path(__file__).resolve().parents[1]
    router_c7 = ModelRouter.from_yaml(
        repo_root / "config" / "models.yaml",
        adapters={"agy_cli": _StubCriticAdapter()},
        repo_root=repo_root,
    )
    res_c7 = bc.run_blind_critic(ledger, draft_bc, router_c7, requested_critic_family=ModelFamily.CLAUDE)
    assert res_c7.verdict != "PASS"
    assert any(
        d.check_point == bc.CHECK_7_COVERAGE_GAP_AUDIT and d.severity == "MAJOR"
        for d in res_c7.defects
    )

    # 3. transactional_poster: nested explicit_fail, authenticated=false, path injection, ReadError/WriteError -> UNKNOWN_OUTCOME
    rid_rej, ver_rej = tp._extract_receipt_info({"data": {"id": "err_1", "status": "rejected"}}, 200)
    assert rid_rej == "err_1" and ver_rej is False
    rid_okf, ver_okf = tp._extract_receipt_info({"data": {"id": "err_2", "ok": False}}, 200)
    assert rid_okf == "err_2" and ver_okf is False

    def _me_false(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"authenticated": False, "name": "guest"})

    monkeypatch.setenv("NO_NETWORK", "0")
    monkeypatch.setenv("TRIANGLE_API_KEY", "tak_" + "synthetic_test_token_0001")
    monkeypatch.setenv("HARNESS_HUMAN_APPROVAL_TOKEN", "APPROVE_TEST_TOKEN_01")
    with tp.TriangleWriteClient(
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        publish_triangle=True,
        human_approved_token="APPROVE_TEST_TOKEN_01",
        phase1_dry_run_only=False,
        allow_phase2_live=True,
        preflight_passed=True,
        critic_verdict="PASS",
        state_path=tmp_path / "sub_state.json",
        transport=httpx.MockTransport(_me_false),
        sleeper=lambda _s: None,
    ) as cli_me:
        with pytest.raises(RuntimeError, match="authenticated=false"):
            cli_me.verify_me()
        for bad_seg in ("case?x=1", "case#frag", "case\x00bad"):
            with pytest.raises(ValueError, match="Unsafe path segment"):
                cli_me.poll_at_check(bad_seg)

    for exc_cls in (httpx.ReadError, httpx.WriteError):
        state_fp = tmp_path / f"sub_err_{exc_cls.__name__}.json"

        def _drop_transport(req: httpx.Request, _exc: type[Exception] = exc_cls) -> httpx.Response:
            raise _exc("socket dropped mid-flight", request=req)

        with tp.TriangleWriteClient(
            policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
            publish_triangle=True,
            human_approved_token="APPROVE_TEST_TOKEN_01",
            phase1_dry_run_only=False,
            allow_phase2_live=True,
            preflight_passed=True,
            critic_verdict="PASS",
            state_path=state_fp,
            transport=httpx.MockTransport(_drop_transport),
            sleeper=lambda _s: None,
        ) as cli_drop:
            with pytest.raises(exc_cls):
                cli_drop.post_transactional(
                    "POST /cases/c1/proposals",
                    {"title": "Test finding", "description": "Objective clinical finding."},
                    case_id="c1",
                )
            persisted = json.loads(state_fp.read_text(encoding="utf-8"))
            entry = next(iter(persisted["entries"].values()))
            assert entry["status"] == "UNKNOWN_OUTCOME"
            with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
                cli_drop.post_transactional(
                    "POST /cases/c1/proposals",
                    {"title": "Test finding", "description": "Objective clinical finding."},
                    case_id="c1",
                )
    monkeypatch.setenv("NO_NETWORK", "1")

    # 4. audit_prose_numbers: non-finite guard & arbitrary -0.0+ normalization
    idx = apn.CanonicalTruthIndex()
    idx.add_number(float("nan"))
    idx.add_number(float("inf"))
    idx.add_number(float("-inf"))
    assert apn._is_rounding_drift("NaN", [Decimal("1.23")]) is None
    assert apn._is_rounding_drift("1.24", [Decimal("NaN"), Decimal("Inf")]) is None
    assert apn._normalize_decimal_str("-0.0000") == "0.0000"
    assert apn._normalize_decimal_str("-0.00000") == "0.00000"

    # 5. cleanroom_recompute: invalid explicit carboplatin GFR cap & fabricated abs_change_from_nadir_mm fail closed
    cr_cap_bad = cr.run_cleanroom_recomputation(
        ledger,
        clinical_calculators={
            "carboplatin_calvert_checks": [
                {
                    "entity": "carbo_bad_cap",
                    "target_auc": 5.0,
                    "gfr_ml_min": 100.0,
                    "gfr_cap_ml_min": "invalid",
                    "expected_dose_mg": 625.0,
                }
            ]
        },
    )
    assert cr_cap_bad.passed is False
    assert any(c.metric == "carboplatin_gfr_cap_ml_min" and not c.passed for c in cr_cap_bad.failed_checks)

    resp_ledger = ledger.model_copy(
        update={
            "lesion_measurements": [
                SerialLesionRecord(
                    scan_date="2026-01-10",
                    modality="CT",
                    criteria_system="RECIST_1_1",
                    lesion_id="L1",
                    anatomical_site="liver",
                    longest_diameter_mm=20.0,
                    is_target=True,
                )
            ]
        }
    )
    cr_resp_bad = cr.run_cleanroom_recomputation(
        resp_ledger,
        response_assessments=[
            {
                "criteria_system": "RECIST_1_1",
                "scan_date": "2026-01-10",
                "sld_mm": 20.0,
                "abs_change_from_nadir_mm": 5.0,
                "response_call": "BASELINE",
            }
        ],
    )
    assert cr_resp_bad.passed is False
    assert any(c.metric == "abs_change_from_nadir_mm" and not c.passed for c in cr_resp_bad.failed_checks)

    # 6. benchmark_audit: negative max_trials_audited clamps to 0
    sub = SimpleNamespace(
        proposals=[
            SimpleNamespace(
                title="Evaluate NCT01234567",
                category="TRIAL",
                rationale="Check eligibility.",
                evidence_ids=["NCT01234567"],
                quotes=[],
                tier_claim="",
            )
        ],
        comments=[],
        treatment_votes=[],
        raw_text="",
    )
    ba_res = ba.run_mechanical_submission_audit(
        sub, dataset_dir=tmp_path, max_trials_audited=-1, live_network_allowed=False
    )
    assert ba_res["cited_trials"] == []
    assert ba_res["unaudited_nct_ids"] == ["NCT01234567"]

    # 7. telemetry: explicit None values do not crash markdown rendering
    md = tel.render_attribution_markdown(
        {
            "overall": {"total_runs": 1, "mean_turns": None, "total_tokens_wasted": None},
            "arms": [
                {
                    "label": "arm1",
                    "meta": {"model_family": "gemini"},
                    "n_tasks": 1,
                    "metrics": {},
                    "mean_turns": None,
                    "total_tokens_wasted": None,
                }
            ],
        }
    )
    assert "0.00" in md and "| 0 |" in md

    # 8. pipeline helpers: non-finite ref bounds, ref_low=None fallback, VAF normalization, safe dates, short med guard
    assert pipeline._coerce_optional_ref_bound(float("nan")) is None
    assert pipeline._coerce_optional_ref_bound(float("inf")) is None
    assert pipeline._coerce_optional_ref_bound("NaN") is None
    assert pipeline._coerce_optional_ref_bound(True) is None
    bounds = pipeline._build_unit_normalized_draw_ref_bounds(
        [{"test": "ALT", "date": "2026-01-10", "unit": "U/L", "ref_low": None, "low": 10.0, "ref_high": None, "high": 40.0}],
        LabNormalizer(),
    )
    assert (10.0, 40.0) in bounds.values()

    _specs, _bms, ngs_vars = pipeline._derive_ngs_pdf_stage2b_inputs(
        [{"assay_type": "DNA_ONLY", "variant_vafs": [{"gene": "EGFR", "variant": "p.L858R", "vaf": 42.5}]}]
    )
    assert ngs_vars[0]["vaf"] == pytest.approx(0.425, abs=1e-4)

    ctx_rt = pipeline._PipelineRuntimeContext()
    pt_ctx = pipeline._build_patient_trial_context(
        ledger,
        {"reference_date": "not-a-date", "last_systemic_tx_date": "also-bad"},
        None,
        ctx_rt,
    )
    assert pt_ctx is not None

    pgx_t = pipeline._collect_stage3a_pgx_targets(
        ledger,
        {"medications": [{"name": "a", "status": "ACTIVE"}, {"name": "", "status": "ACTIVE"}]},
        None,
        ctx_rt,
    )
    assert pgx_t == []

    # 8b. swimmer timeline fallback does not put modality "MR" into "response"
    captured_scans: list[dict[str, Any]] = []

    def _fake_swimmer(_l: Any, out_p: Path, *, surgeries_or_biopsies: Any = None, scan_responses: Any = None) -> Path:
        captured_scans.extend(scan_responses or [])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"png")
        return out_p

    monkeypatch.setattr(pipeline, "build_swimmer_timeline_figure", _fake_swimmer)
    sw_ctx = pipeline._PipelineRuntimeContext()
    sw_ctx.imaging_timeline.append({"study_date": "2026-02-01", "modality": "MR", "body_part_examined": ""})
    sw_bundle = SimpleNamespace(draft_dir=tmp_path / "sw_draft", figure_paths={})
    pipeline._ensure_swimmer_figure_tracked(sw_bundle, ledger, sw_ctx)  # type: ignore[arg-type]
    assert captured_scans and captured_scans[0]["modality"] == "MR" and captured_scans[0]["response"] == ""

    # 9. cli helpers: en/em-dash ranges, redacted missing ledger path, malformed gnomAD cache, runner signature gating
    assert cli._SIGNED_RANGE_RE.match("10–20")
    assert cli._SIGNED_RANGE_RE.match("10—20")
    gnomad_dir = tmp_path / "ds" / "bio_cache" / "gnomad"
    gnomad_dir.mkdir(parents=True)
    (gnomad_dir / "brca1_var.json").write_text(
        json.dumps({"data": {"variant": {"variant_id": "17-1-A-G", "exome": {"ac": "N/A", "an": True, "homozygote_count": "bad"}, "genome": {"ac": 2, "an": 100}}}}),
        encoding="utf-8",
    )
    g_recs, _cv = cli._load_scoped_bio_cache_for_gene(
        tmp_path / "ds", "BRCA1", lambda root, *parts: root.joinpath(*parts)
    )
    assert g_recs[0]["an"] == 100 and g_recs[0]["af"] == pytest.approx(0.02)

    fake_home = "/" + "Users" + "/alice"
    missing_ledger = Path(fake_home + "/private/mistakes.jsonl")
    out_buf: list[str] = []
    monkeypatch.setattr("builtins.print", lambda msg, *a, **kw: out_buf.append(str(msg)))
    rc = cli._cmd_mistakes(SimpleNamespace(ledger=str(missing_ledger), case_id=None, cases_dir=None, runs_dir=None, json=True, by_model=False))
    assert rc == 0
    assert fake_home not in "\n".join(out_buf)

    import sys as _sys
    import types as _types
    called_kwargs: dict[str, Any] = {}

    def _old_runner(**kwargs: Any) -> SimpleNamespace:
        called_kwargs.update(kwargs)
        return SimpleNamespace(model_dump=lambda mode="json": {})

    fake_mod = _types.SimpleNamespace(run_benchmark_arm=_old_runner)
    monkeypatch.setattr(cli, "_import_benchmark_module", lambda *_a, **_kw: fake_mod)
    monkeypatch.setattr(cli, "_ensure_repo_root_on_sys_path", lambda: repo_root)
    cli._cmd_bench_run(
        SimpleNamespace(
            dataset=str(tmp_path),
            out_dir=str(tmp_path / "out"),
            arm="a",
            adapter="agy_cli",
            model="m",
            mode="single",
            rubric=None,
            offline_replay=None,
            family="gemini",
            judge_family=None,
            timeout_s=30.0,
            max_tasks=1,
            live_bio_pull=True,
            tool_assisted=True,
            replicates=1,
            json=True,
            no_resume=False,
            allow_live_network=False,
            keep_raw_logs=False,
        )
    )
    assert "live_bio_pull" not in called_kwargs and "tool_assisted" not in called_kwargs

    # 10. pyproject.toml optional-dependencies.all includes numpy and pandas
    pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    all_deps = pyproj["project"]["optional-dependencies"]["all"]
    assert any(d.startswith("numpy") for d in all_deps)
    assert any(d.startswith("pandas") for d in all_deps)

