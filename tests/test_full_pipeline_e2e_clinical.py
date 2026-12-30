"""End-to-end full-pipeline clinical integration tests (`run_pipeline` Stages 0 -> 7/7D).

Exercises cross-stage clinical handshakes on real-structure folder datasets and pan-oncology
clinical traps completely offline (`NO_NETWORK=1`):
  1. `benchmarks/kind_fern_shore/dataset` folder execution -> Stage 7 sealed `final/channel_{a,b,c}.{md,pdf}`
     + `SHA256SUMS.txt` + `swimmer_timeline.png` / `lab_trajectory.png` + Stage 6A/6B/6C `PASS`,
     verifying non-VCF variant promotion, ELISPOT `SI` auto-extraction, HBV serology, vaccine allergy,
     medication timeline hydration, structured MSS reconciliation, and CNS workup-gap gating.
  2. Emergent radiology red-flag triage on a folder WITHOUT any lab CSV (`normalized_labs is None`).
  3. Live Stage 5A auto-wired pharmacology & safety gates when `pharmacology_candidates` is absent
     (`DPYD *2A` + capecitabine `REJECT_SAFETY_COLLISION`, `T2` ungrounded-PK -> `PASS_WITH_CAVEATS`
     Channel B quarantine, `T4`/`E3` ungrounded-PK -> `REJECT_UNGROUNDED_PK` `ruled_out`).
  4. Stage 2C-before-2B execution ordering & auto-generated `BamLocusQuery` specs feeding `raw_bam_metrics_neutral`.
  5. `--resume` checkpoint restoration of `normalized_labs` and `raw_labs` across `PAUSED_QUOTA` into Stage 6B.
  6. `PRIVATE_CASE` HIPAA BAA / Colab / cloud guardrails and zero workspace-global `telemetry/mistakes.jsonl` leak.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

from patient_harness.core.policy import PolicyViolationError
from patient_harness.models.base import ModelRequest, ModelResponse, QuotaPauseError, TokenUsage
from patient_harness.models.router import ModelRouter
from patient_harness.pipeline import PipelineHooks, run_pipeline
from patient_harness.schemas.contracts import CaseLedger, CasePolicyMode, ModelFamily
from patient_harness.verifiers.blind_critic import REQUIRED_CRITIC_CHECKS

REPO_ROOT = Path(__file__).resolve().parents[1]
KIND_FERN_SHORE_DATASET = REPO_ROOT / "benchmarks" / "kind_fern_shore" / "dataset"


def _pass_critic_payload() -> dict[str, Any]:
    return {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "All rendered PDFs and figures passed visual layout inspection.",
        "defects": [],
        "coverage_gaps": [],
        "summary": "All 7 independent clinical verification checks passed cleanly.",
    }


def _empty_lane_payload() -> dict[str, Any]:
    return {
        "proposals": [],
        "ruled_out": [],
        "artifact_and_trap_veto_list": [],
        "board_comments": [],
        "treatment_votes": [],
        "domain_coverage": [],
    }


class _SequentialMockAdapter:
    """Offline mock adapter supporting single-turn quota pause then clean resume."""

    def __init__(
        self,
        adapter_name: str,
        supported_families: tuple[ModelFamily, ...],
        queue: list[Any],
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families
        self._queue = list(queue)

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = (model_slug or "").lower()
        if "claude" in low:
            return ModelFamily.CLAUDE
        if "kimi" in low or "k3" in low:
            return ModelFamily.KIMI
        return ModelFamily.GEMINI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        fam = self.infer_family(request.model_slug)
        item = self._queue.pop(0) if self._queue else _empty_lane_payload()
        if isinstance(item, Exception):
            raise item
        txt = item if isinstance(item, str) else json.dumps(item)
        return ModelResponse(
            text=txt,
            structured_output=item if isinstance(item, dict) else None,
            model_family=fam,
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=200, output_tokens=100, total_tokens=300, num_turns=1),
        )


def test_full_pipeline_e2e_kind_fern_shore_folder_sealed_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not KIND_FERN_SHORE_DATASET.is_dir():
        pytest.skip("Local benchmarks/kind_fern_shore/dataset directory is not present")

    monkeypatch.setenv("NO_NETWORK", "1")
    ws_root = tmp_path / "ws"
    runs_dir = ws_root / "runs"
    ws_root.mkdir(parents=True, exist_ok=True)

    lane1_resp = {
        "gemini": {
            "proposals": [
                {
                    "entity_name": "continue_vorasidenib_monitoring",
                    "title": "Continue active vorasidenib with routine MRI and hepatic laboratory monitoring",
                    "summary": "Stable neuroimaging and normalized hepatic transaminases support continuing active targeted therapy with scheduled oncology follow-up.",
                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                    "access_tier": "T1_ON_LABEL_SOC",
                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                    "target_channel": "CHANNEL_A_CLINICAL",
                    "caveat_number_one": "Continue scheduled hepatic panel monitoring with the treating neuro-oncology team.",
                    "sentence_refs": [{"doc_id": "clinical_timeline", "sentence_ids": [1]}],
                }
            ],
            "ruled_out": [],
            "artifact_and_trap_veto_list": [],
        },
        "kimi": _empty_lane_payload(),
    }
    replay_bundle_path = tmp_path / "kfs_replay_bundle.json"
    replay_bundle_path.write_text(
        json.dumps(
            {
                "enable_live_ideation": True,
                "ideation_responses": {
                    "LANE1_SOC_AUDIT": lane1_resp,
                    "LANE2_TRIAL_REPURPOSING": {"gemini": _empty_lane_payload(), "kimi": _empty_lane_payload()},
                    "LANE3_FRONTIER_MECHANISTIC": {"gemini": _empty_lane_payload(), "kimi": _empty_lane_payload()},
                    "LANE4_ASSAY_MONITORING": {"gemini": _empty_lane_payload(), "kimi": _empty_lane_payload()},
                },
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    res = run_pipeline(
        folder_path=KIND_FERN_SHORE_DATASET,
        offline_bundle_path=replay_bundle_path,
        case_id_override="kfs-e2e-clinical",
        policy_mode_override="PRIVATE_CASE",
        runs_dir=runs_dir,
        workspace_root=ws_root,
        single_model=False,
    )

    assert res.status == "COMPLETED", f"Expected COMPLETED, got {res.status}: {res.error_message}"
    assert res.preflight_passed is True
    assert res.blind_critic_verdict == "PASS"
    assert res.cleanroom_max_rel_diff is not None and res.cleanroom_max_rel_diff <= 0.001

    final_dir = Path(res.final_dir or "")
    assert final_dir.is_dir()
    for fname in (
        "channel_a_clinical_brief.md",
        "channel_b_frontier_dossier.md",
        "channel_c_patient_guide.md",
        "channel_a_clinical_brief.pdf",
        "channel_b_frontier_dossier.pdf",
        "channel_c_patient_guide.pdf",
        "SHA256SUMS.txt",
    ):
        fpath = final_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing sealed deliverable {fname}"

    assert (final_dir / "figures" / "lab_trajectory.png").is_file()
    assert (final_dir / "figures" / "swimmer_timeline.png").is_file()

    run_dir = Path(res.run_dir)
    ledger = CaseLedger.model_validate_json(
        (run_dir / "state" / "checkpoint_ledger.json").read_text(encoding="utf-8")
    )

    # 1. Non-VCF variants promoted from structured clinical records (`IDH1`, `TP53`, `ATRX`)
    var_genes = {v.gene.upper() for v in ledger.verified_variants}
    assert {"IDH1", "TP53", "ATRX"}.issubset(var_genes), f"Expected IDH1/TP53/ATRX in {var_genes}"
    # Germline Li-Fraumeni TP53 p.C229R MUST carry origin == "germline" (never "somatic")
    tp53_c229r = [
        v for v in ledger.verified_variants
        if v.gene.upper() == "TP53" and v.hgvs_p and ("229" in v.hgvs_p)
    ]
    assert len(tp53_c229r) == 1 and tp53_c229r[0].origin == "germline"
    # Frameshift aliases (`p.Q144fs` vs `p.Gln144CysfsTer27`) deduplicated & zero bare-gene placeholders
    tp53_q144 = [
        v for v in ledger.verified_variants
        if v.gene.upper() == "TP53" and v.hgvs_p and ("144" in v.hgvs_p)
    ]
    assert len(tp53_q144) == 1 and tp53_q144[0].origin == "somatic"
    assert not any(v.gene.upper() in {"ATRX", "TP53"} and v.hgvs_p is None for v in ledger.verified_variants)

    # 2. ELISPOT `SI` series auto-extracted from structured lab results
    assert len(ledger.immunomonitoring_assays) >= 5

    # 3. Safety profile enriched with HBV serology, baseline QTcF (or ECG), and vaccine hypersensitivity
    psp = ledger.patient_safety_profile
    assert psp.hbv_serology_status and "anti-HBc" in psp.hbv_serology_status
    assert psp.documented_allergies_hypersensitivities

    # 4. Medication timeline hydration (vorasidenib start/hold/restart dates)
    vora = next((m for m in ledger.medications if "vorasidenib" in m.canonical_name.lower()), None)
    assert vora is not None
    assert vora.start_date is not None

    # 5. Structured MSS preserved (never overridden by unverified `(notes)` MSI-H) & CNS workup gaps gated
    msi_entries = [b for b in ledger.pan_tumor_biomarker_audit if (b.biomarker_id or "").upper() == "MSI_H_DMMR"]
    if msi_entries:
        assert msi_entries[0].status == "TESTED_NEGATIVE"
    major_gap_ids = {g.gap_id.lower() for g in ledger.workup_completeness_gaps if g.severity == "MAJOR"}
    assert not any("her2_ihc_3plus" in gid or "pole_pold1" in gid for gid in major_gap_ids)

    # 6. Stage 6C fact sheet embeds Stage 1 SentenceIndex clinical sentences
    fact_sheet = json.loads((run_dir / "drafts" / "patient_fact_sheet.json").read_text(encoding="utf-8"))
    assert "indexed_clinical_sentences" in fact_sheet and fact_sheet["indexed_clinical_sentences"]

    # 7. PRIVATE_CASE never writes to workspace-global telemetry/mistakes.jsonl
    global_mistakes = ws_root / "telemetry" / "mistakes.jsonl"
    assert not global_mistakes.exists() or global_mistakes.read_text(encoding="utf-8").strip() == ""


def test_e2e_folder_emergent_radiology_red_flag_without_labs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    patient_folder = tmp_path / "rad_only_folder"
    patient_folder.mkdir(parents=True)
    (patient_folder / "question.txt").write_text(
        "What urgent imaging findings should we discuss with our neuro-oncology team today?",
        encoding="utf-8",
    )
    (patient_folder / "2026-05-01_brain_mri_diagnostic_report.txt").write_text(
        "BRAIN MRI WITH CONTRAST (2026-05-01)\n"
        "FINDINGS: Enlarging left frontal mass with surrounding vasogenic edema.\n"
        "IMPRESSION: Acute 11 mm rightward midline shift and early uncal herniation requiring urgent neurosurgical evaluation.\n",
        encoding="utf-8",
    )

    replay_bundle = tmp_path / "rad_replay.json"
    replay_bundle.write_text(
        json.dumps(
            {
                "enable_live_ideation": True,
                "ideation_responses": {
                    "LANE1_SOC_AUDIT": {
                        "single_model": {
                            "proposals": [
                                {
                                    "entity_name": "urgent_neurosurgical_triage",
                                    "title": "Urgent neuro-oncology and neurosurgical evaluation of acute midline shift",
                                    "summary": "Brain MRI documents acute mass effect requiring immediate treating-team evaluation.",
                                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                                    "access_tier": "T1_ON_LABEL_SOC",
                                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                                    "target_channel": "CHANNEL_A_CLINICAL",
                                    "caveat_number_one": "Seek immediate emergency medical care for acute neurologic symptoms.",
                                    "sentence_refs": [
                                        {
                                            "doc_id": "doc_001_2026-05-01_brain_mri_diagnostic_report",
                                            "sentence_ids": [2],
                                        }
                                    ],
                                }
                            ],
                            "ruled_out": [],
                            "artifact_and_trap_veto_list": [],
                        }
                    }
                },
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    res = run_pipeline(
        folder_path=patient_folder,
        offline_bundle_path=replay_bundle,
        case_id_override="rad-no-labs-e2e",
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path / "ws",
        single_model=True,
        single_model_explicit=True,
    )
    assert res.status == "COMPLETED", f"Pipeline failed: {res.error_message}"
    ledger = CaseLedger.model_validate_json(
        (Path(res.run_dir) / "state" / "checkpoint_ledger.json").read_text(encoding="utf-8")
    )
    assert ledger.lab_audits == []
    assert any(
        "midline shift" in rf.lower() or "herniation" in rf.lower()
        for rf in ledger.patient_safety_profile.acute_red_flags
    )
    ch_a = (Path(res.final_dir or "") / "channel_a_clinical_brief.md").read_text(encoding="utf-8")
    assert "midline shift" in ch_a.lower() or "herniation" in ch_a.lower()


def test_e2e_live_stage5a_auto_gating_pgx_safety_collision_and_stratified_ungrounded_pk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Stage 5A auto-constructs candidate specs when `pharmacology_candidates` is absent."""
    monkeypatch.setenv("NO_NETWORK", "1")
    folder = tmp_path / "crc_dpyd_folder"
    folder.mkdir(parents=True)
    (folder / "question.txt").write_text(
        "Which systemic therapies are safe given our germline DPYD result?",
        encoding="utf-8",
    )
    (folder / "2026-03-10_oncology_note.txt").write_text(
        "Diagnosis: Metastatic colorectal adenocarcinoma (KRAS G12D, MSS).\n"
        "Pharmacogenomics: Confirmed germline DPYD c.1905+1G>A (*2A) poor/intermediate metabolizer hazard.\n"
        "Plan: Evaluate systemic therapy options avoiding fluoropyrimidine toxicity.\n",
        encoding="utf-8",
    )

    doc_id = "doc_001_2026-03-10_oncology_note"
    replay_bundle = tmp_path / "stage5a_auto_replay.json"
    replay_bundle.write_text(
        json.dumps(
            {
                "primary_condition": "Metastatic colorectal adenocarcinoma",
                "patient_safety_profile": {
                    "age_years_or_bracket": "58",
                    "germline_predisposition_hazards": ["Germline DPYD *2A (c.1905+1G>A) deficiency"],
                },
                "enable_live_ideation": True,
                # Deliberately OMIT `pharmacology_candidates` so Stage 5A auto-wires all 3 drugs!
                "ideation_responses": {
                    "LANE2_TRIAL_REPURPOSING": {
                        "single_model": {
                            "proposals": [
                                {
                                    "entity_name": "capecitabine_monotherapy",
                                    "title": "Capecitabine fluoropyrimidine chemotherapy option",
                                    "summary": "Oral fluoropyrimidine option evaluated against patient PGx profile.",
                                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                                    "access_tier": "T1_ON_LABEL_SOC",
                                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                                    "target_channel": "CHANNEL_A_CLINICAL",
                                    "caveat_number_one": "Requires DPYD pharmacogenomic clearance.",
                                    "sentence_refs": [{"doc_id": doc_id, "sentence_ids": [2]}],
                                },
                                {
                                    "entity_name": "trametinib_off_label",
                                    "title": "Trametinib off-label MEK inhibition discussion",
                                    "summary": "Approved MEK inhibitor without quantitative unbound PK table in local chart.",
                                    "epistemic_tier": "TIER_2_RAW_SEQUENCING",
                                    "access_tier": "T2_OFF_LABEL_APPROVED",
                                    "evidence_stratum": "E2_HUMAN_TRIAL_OR_CASE_SIGNAL",
                                    "target_channel": "CHANNEL_A_CLINICAL",
                                    "caveat_number_one": "Requires oncology pharmacist unbound PK/exposure verification.",
                                    "day1_falsification": {
                                        "assay_or_test": "Oncology clinical pharmacist PK exposure & MEK pathway review",
                                        "turnaround_days": 5,
                                        "sample_source": "clinical_evaluation",
                                        "numeric_kill_switch": "Unbound plasma Cmax,u below cellular IC50 threshold",
                                    },
                                    "sentence_refs": [{"doc_id": doc_id, "sentence_ids": [1]}],
                                },
                                {
                                    "entity_name": "safusidenib_preclinical_n_of_1",
                                    "title": "Safusidenib experimental N-of-1 mechanistic probe",
                                    "summary": "Preclinical/N-of-1 hypothesis lacking grounded human unbound PK parameters.",
                                    "epistemic_tier": "TIER_4_IN_SILICO",
                                    "access_tier": "T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER",
                                    "evidence_stratum": "E3_NOVEL_MECHANISTIC_FRONTIER",
                                    "target_channel": "CHANNEL_B_FRONTIER_QUARANTINE",
                                    "caveat_number_one": "Ungrounded preclinical exposure.",
                                    "day1_falsification": {
                                        "assay_or_test": "Validated human unbound plasma LC-MS/MS PK parameter lookup",
                                        "turnaround_days": 7,
                                        "sample_source": "clinical_evaluation",
                                        "numeric_kill_switch": "Absence of peer-reviewed human fu,p and Cmax",
                                    },
                                    "sentence_refs": [{"doc_id": doc_id, "sentence_ids": [3]}],
                                },
                            ],
                            "ruled_out": [],
                            "artifact_and_trap_veto_list": [],
                        }
                    }
                },
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    res = run_pipeline(
        folder_path=folder,
        offline_bundle_path=replay_bundle,
        case_id_override="crc-stage5a-auto",
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path / "ws",
        single_model=True,
        single_model_explicit=True,
    )
    assert res.status == "COMPLETED", f"Pipeline failed: {res.error_message}"
    ledger = CaseLedger.model_validate_json(
        (Path(res.run_dir) / "state" / "checkpoint_ledger.json").read_text(encoding="utf-8")
    )

    # 1. Capecitabine rejected by DPYD safety collision -> ruled_out
    ro_by_cand = {str(r.get("candidate") or "").lower(): str(r.get("verdict") or "") for r in ledger.ruled_out}
    assert ro_by_cand.get("capecitabine") == "REJECT_SAFETY_COLLISION"

    # 2. T4/E3 ungrounded-PK candidate rejected -> ruled_out (`REJECT_UNGROUNDED_PK`)
    assert ro_by_cand.get("safusidenib") == "REJECT_UNGROUNDED_PK"

    # 3. T2 approved drug without PK survives as `PASS_WITH_CAVEATS` (`pk_ungrounded_pharmacist_review=True`)
    #    and is automatically quarantined into `CHANNEL_B_FRONTIER_QUARANTINE`!
    assert len(ledger.actionable_hypotheses) == 1
    surv = ledger.actionable_hypotheses[0]
    assert "trametinib" in surv.title.lower()
    assert surv.pharmacology_gate is not None
    assert surv.pharmacology_gate.verdict == "PASS_WITH_CAVEATS"
    assert surv.pharmacology_gate.pk_ungrounded_pharmacist_review is True
    assert surv.target_channel == "CHANNEL_B_FRONTIER_QUARANTINE"


def test_e2e_stage2c_before_stage2b_ordering_and_auto_loci_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    monkeypatch.setattr("shutil.which", lambda tool: f"/usr/local/bin/{tool}")
    monkeypatch.setattr(
        "patient_harness.compute.backends.check_local_disk_preflight",
        lambda *_a, **_kw: (True, 100 * (1024**3), 20 * (1024**3)),
    )

    gen_dir = tmp_path / "genomics"
    gen_dir.mkdir(parents=True)
    (gen_dir / "tumor.bam").write_bytes(b"BAM\x01mock")
    (gen_dir / "tumor.bam.bai").write_bytes(b"BAI\x01mock")
    (gen_dir / "calls.vcf").write_text(
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
        "chr2\t208248389\t.\tC\tT\t99\tPASS\tGENE=IDH1\tGT:AD:DP:AF\t0/1:40,35:75:0.467\n",
        encoding="utf-8",
    )

    folder = tmp_path / "case_folder"
    folder.mkdir(parents=True)
    (folder / "question.txt").write_text("Review sequencing metrics.", encoding="utf-8")
    (folder / "note.txt").write_text("Primary IDH1-mutant glioma sequencing workup.", encoding="utf-8")

    seen_commands: list[list[str]] = []

    def _fake_bam_runner(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_commands.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    execution_order: list[str] = []

    def _stage2b_spy(ledger: CaseLedger, bundle: dict[str, Any]) -> CaseLedger:
        execution_order.append("stage2b")
        return ledger

    replay_bundle = tmp_path / "bam_order_bundle.json"
    replay_bundle.write_text(
        json.dumps(
            {
                "genomics_dir": str(gen_dir),
                "ideation_responses": {"LANE1_SOC_AUDIT": {"single_model": _empty_lane_payload()}},
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    res = run_pipeline(
        folder_path=folder,
        offline_bundle_path=replay_bundle,
        case_id_override="bam-before-2b",
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path / "ws",
        single_model=True,
        single_model_explicit=True,
        stage2c_runner=_fake_bam_runner,
        hooks=PipelineHooks(
            stage2b_vcf_forensics=lambda ldg, bnd: (
                execution_order.append(f"stage2b_after_cmds_{len(seen_commands)}") or _stage2b_spy(ldg, bnd)
            )
        ),
    )
    assert res.status == "COMPLETED", f"Pipeline failed: {res.error_message}"
    assert res.stages_summary["stage2c_bam_fastq"] == "PASSED"
    # Stage 2C ran samtools commands BEFORE Stage 2B hook executed!
    assert seen_commands, "Expected auto-generated Stage 2C BamLocusQuery commands to run"
    assert execution_order[0] == f"stage2b_after_cmds_{len(seen_commands)}"


def test_e2e_resume_restores_normalized_labs_for_stage6b_cleanroom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    folder = tmp_path / "resume_labs_folder"
    folder.mkdir(parents=True)
    (folder / "question.txt").write_text("Are my liver labs stable?", encoding="utf-8")
    (folder / "note.txt").write_text("2026 hepatic monitoring note: patient clinically stable.", encoding="utf-8")
    (folder / "labs.csv").write_text(
        "date,test_name,value,unit,ref_low,ref_high\n"
        "2026-01-15,ALT,28,U/L,7,56\n"
        "2026-03-15,ALT,34,U/L,7,56\n"
        "2026-01-15,AST,22,U/L,10,40\n"
        "2026-03-15,AST,25,U/L,10,40\n",
        encoding="utf-8",
    )

    runs_dir = tmp_path / "runs"
    ws_root = tmp_path / "ws"
    trigger_bundle = tmp_path / "resume_trigger.json"
    trigger_bundle.write_text(json.dumps({"enable_live_ideation": True}), encoding="utf-8")

    pausing_adapter = _SequentialMockAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [
            QuotaPauseError(
                "Simulated Stage 4 quota exhaustion",
                policy="no_downgrade_pause",
                adapter="agy_cli",
                model_slug="gemini-4-neon-xhigh",
            )
        ],
    )
    router_1 = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": pausing_adapter, "kimi_code_cli": _SequentialMockAdapter("kimi_code_cli", (ModelFamily.KIMI,), [])},
        repo_root=REPO_ROOT,
    )
    paused_res = run_pipeline(
        folder_path=folder,
        offline_bundle_path=trigger_bundle,
        case_id_override="resume-cleanroom-labs",
        runs_dir=runs_dir,
        workspace_root=ws_root,
        router=router_1,
        single_model=True,
        single_model_explicit=True,
    )
    assert paused_res.status == "PAUSED_QUOTA"
    assert paused_res.paused_stage == "stage4_ideation"

    # Resume in a brand-new run_pipeline call: Stage 1 & 2A are skipped (already PASSED),
    # so Stage 6B cleanroom relies on restored `ctx.normalized_labs` & `ctx.raw_labs`!
    resuming_adapter = _SequentialMockAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [
            _empty_lane_payload(),
            _empty_lane_payload(),
            _empty_lane_payload(),
            _empty_lane_payload(),
            _pass_critic_payload(),
        ],
    )
    router_2 = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": resuming_adapter, "kimi_code_cli": _SequentialMockAdapter("kimi_code_cli", (ModelFamily.KIMI,), [])},
        repo_root=REPO_ROOT,
    )
    resumed_res = run_pipeline(
        folder_path=folder,
        offline_bundle_path=trigger_bundle,
        case_id_override="resume-cleanroom-labs",
        runs_dir=runs_dir,
        workspace_root=ws_root,
        router=router_2,
        resume=True,
        single_model=True,
        single_model_explicit=True,
    )
    assert resumed_res.status == "COMPLETED", f"Resume failed: {resumed_res.error_message}"
    cr_report = json.loads(
        (Path(resumed_res.run_dir) / "state" / "stage6b_cleanroom_cycle_1.json").read_text(encoding="utf-8")
    )
    assert cr_report["passed"] is True
    assert cr_report["checks_run"] >= 2


def test_e2e_private_case_hipaa_baa_guardrail_and_zero_global_mistake_telemetry_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    folder = tmp_path / "private_phi_folder"
    folder.mkdir(parents=True)
    (folder / "question.txt").write_text("Review private chart safely.", encoding="utf-8")
    (folder / "note.txt").write_text("Stable clinical follow-up visit.", encoding="utf-8")

    # 1. PRIVATE_CASE hard-blocks ComputeBackend.COLAB even with hipaa_baa_confirmed=True
    with pytest.raises(PolicyViolationError, match="COLAB"):
        run_pipeline(
            folder_path=folder,
            case_id_override="priv-colab-block",
            policy_mode_override=CasePolicyMode.PRIVATE_CASE,
            compute_backend_override="colab",
            hipaa_baa_confirmed=True,
            ingest_only=True,
            runs_dir=tmp_path / "runs",
            workspace_root=tmp_path / "ws",
        )

    # 2. PRIVATE_CASE blocks external cloud LLM gate when enforce_hipaa_baa_gate=True and BAA is unconfirmed
    baa_bundle = tmp_path / "baa_gate.json"
    baa_bundle.write_text(
        json.dumps(
            {
                "enforce_hipaa_baa_gate": True,
                "ideation_responses": {"LANE1_SOC_AUDIT": {"single_model": _empty_lane_payload()}},
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PolicyViolationError, match="hipaa-baa-confirmed"):
        run_pipeline(
            folder_path=folder,
            offline_bundle_path=baa_bundle,
            case_id_override="priv-no-baa",
            policy_mode_override=CasePolicyMode.PRIVATE_CASE,
            runs_dir=tmp_path / "runs",
            workspace_root=tmp_path / "ws",
            single_model=True,
            single_model_explicit=True,
        )

    # 3. Succeeds when `hipaa_baa_confirmed=True` (or `deidentify_cloud_prompts=True`) and isolates MistakeEvents
    bad_then_repaired_bundle = tmp_path / "priv_repair.json"
    bad_then_repaired_bundle.write_text(
        json.dumps(
            {
                "enforce_hipaa_baa_gate": True,
                "enable_live_ideation": True,
                "ideation_responses": {
                    "LANE1_SOC_AUDIT": {
                        "single_model": {
                            "proposals": [
                                {
                                    "entity_name": "follow_up_discussion",
                                    "title": "Follow-up discussion topic",
                                    "summary": "You must stop taking your medicine immediately.",
                                    "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                                    "access_tier": "T1_ON_LABEL_SOC",
                                    "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                                    "target_channel": "CHANNEL_A_CLINICAL",
                                    "caveat_number_one": "Discuss with oncology team.",
                                    "sentence_refs": [{"doc_id": "doc_001_note", "sentence_ids": [1]}],
                                }
                            ],
                            "ruled_out": [],
                            "artifact_and_trap_veto_list": [],
                        }
                    }
                },
                "repair_patch_responses": [
                    {
                        "patches": [
                            {
                                "op": "replace",
                                "path": "/actionable_hypotheses/0/summary",
                                "value": "Stable clinical follow-up visit documented for discussion with the oncology care team.",
                            }
                        ]
                    }
                ],
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    ws_root = tmp_path / "ws_isolated"
    ok_res = run_pipeline(
        folder_path=folder,
        offline_bundle_path=bad_then_repaired_bundle,
        case_id_override="priv-baa-confirmed",
        policy_mode_override=CasePolicyMode.PRIVATE_CASE,
        hipaa_baa_confirmed=True,
        deidentify_cloud_prompts=True,
        runs_dir=ws_root / "runs",
        workspace_root=ws_root,
        single_model=True,
        single_model_explicit=True,
    )
    assert ok_res.status == "COMPLETED", f"Expected COMPLETED after repair: {ok_res.error_message}"
    case_mistakes = Path(ok_res.mistakes_ledger_path or "")
    assert case_mistakes.is_file() and case_mistakes.read_text(encoding="utf-8").strip() != ""
    global_telemetry = ws_root / "telemetry" / "mistakes.jsonl"
    assert not global_telemetry.exists() or global_telemetry.read_text(encoding="utf-8").strip() == ""


def test_stage2a_to_stage6b_cleanroom_missing_target_ne_parity_all_four_criteria() -> None:
    """Verify Stage 2A -> Stage 6B cleanroom parity on missing-target `NE` scans across RECIST 1.1, iRECIST, RANO 2.0, and Lugano."""
    from datetime import date, datetime, timezone
    from patient_harness.forensics.response_criteria import compute_serial_response_assessments
    from patient_harness.schemas.contracts import CoverageManifest, PatientSafetyProfile, SerialLesionRecord
    from patient_harness.verifiers.cleanroom_recompute import run_cleanroom_recomputation

    for crit, is_bidim, mod in (
        ("RECIST_1_1", False, "CT"),
        ("IRECIST", False, "CT"),
        ("RANO_2_0", True, "MRI"),
        ("LUGANO", True, "CT"),
    ):
        lesions = [
            SerialLesionRecord(
                lesion_id="L1",
                anatomical_site="liver",
                scan_date=date(2026, 1, 1),
                modality=mod,
                is_target=True,
                longest_diameter_mm=20.0,
                perpendicular_diameter_mm=(20.0 if is_bidim else None),
            ),
            SerialLesionRecord(
                lesion_id="L2",
                anatomical_site="lung",
                scan_date=date(2026, 1, 1),
                modality=mod,
                is_target=True,
                longest_diameter_mm=20.0,
                perpendicular_diameter_mm=(20.0 if is_bidim else None),
            ),
            SerialLesionRecord(
                lesion_id="L3",
                anatomical_site="spleen",
                scan_date=date(2026, 1, 1),
                modality=mod,
                is_target=True,
                longest_diameter_mm=20.0,
                perpendicular_diameter_mm=(20.0 if is_bidim else None),
            ),
            # Follow-up scan omits baseline target L3 -> NE with pct_change_from_baseline=None
            SerialLesionRecord(
                lesion_id="L1",
                anatomical_site="liver",
                scan_date=date(2026, 3, 1),
                modality=mod,
                is_target=True,
                longest_diameter_mm=21.0,
                perpendicular_diameter_mm=(21.0 if is_bidim else None),
            ),
            SerialLesionRecord(
                lesion_id="L2",
                anatomical_site="lung",
                scan_date=date(2026, 3, 1),
                modality=mod,
                is_target=True,
                longest_diameter_mm=21.0,
                perpendicular_diameter_mm=(21.0 if is_bidim else None),
            ),
        ]
        ras = compute_serial_response_assessments(lesions, criteria_system=crit)
        assert ras[-1].response_call == "NE"
        assert ras[-1].pct_change_from_baseline is None

        ldg = CaseLedger(
            case_id=f"ne-parity-{crit.lower()}",
            policy_mode=CasePolicyMode.PRIVATE_CASE,
            patient_question="Assess response",
            coverage_manifest=CoverageManifest(
                case_id=f"ne-parity-{crit.lower()}",
                captured_at_utc=datetime(2026, 3, 5, tzinfo=timezone.utc),
                docs_total=1,
                docs_extracted=1,
            ),
            patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="50"),
            lesion_measurements=lesions,
            response_assessments=ras,
        )
        cr = run_cleanroom_recomputation(ldg)
        assert cr.passed is True, f"Stage 6B cleanroom failed for missing-target NE ({crit}): {cr.failed_checks}"
        assert cr.max_rel_diff <= 0.001
