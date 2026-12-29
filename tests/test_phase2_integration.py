"""End-to-end offline integration tests for Phase 2 wiring in Second Look.

Covers:
  1. Contracts (`ModelFamily.OPENAI`, direct `MistakeAdapter`s), `CredentialStore`
     (`KNOWN_CREDENTIAL_SPECS`, direct provider keys), and `ModelRouter` direct API
     routing & auto-fallback when CLIs are absent.
  2. Stage 1B scanned-PDF OCR inside `run_pipeline` (`enable_ocr=True` vs `False`).
  3. Stage 6B clean-room recomputation PASS (`<= 0.1%`) and FAIL-CLOSED (`> 0.1%`
     drift halts with `stage6b_cleanroom` exit_code=1 and unsealed `final/`).
  4. Stage 2C raw BAM dispatch (`stage2c_runner` -> `raw_bam_metrics_neutral.json`
     -> runtime BAM forensic flags) and clean `SKIPPED` when no raw BAM/FASTQ exist.
  5. Stage 3A AlphaGenome 2 VUS funnel (`state/alphagenome_funnel_report.json`,
     compliant `VerifiedVariant` + `https://alphagenome.google/terms` attribution,
     Suite 1C negative control rejected to `ruled_out`).
  6. Stage 7D human-gated live Triangle publish (blocked in `PRIVATE_CASE` and without
     token; idempotent PASS with mock transport + valid token; zero home-path leaks).
  7. `--direct-api` single-model pipeline runs via `OpenAiDirectAdapter`,
     `AnthropicDirectAdapter`, and `GeminiDirectAdapter` with `httpx.MockTransport`
     (zero CLI calls).
  8. CLI smoke tests (`second-look ui --help`, `second-look run --help`,
     `second-look keys status/test --json`) + `pyproject.toml` v0.2.0 & `README.md` checks.

100% offline (`NO_NETWORK=1`), zero live network or LLM calls, zero real secrets.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pymupdf
import httpx
from PIL import Image, ImageDraw
import pytest

from patient_harness.cli import main as cli_main
from patient_harness.core.credentials import (
    KNOWN_CREDENTIALS,
    KNOWN_CREDENTIAL_SPECS,
    CredentialStore,
)
from patient_harness.core.log_redactor import (
    clear_runtime_secrets,
    scan_text_for_leaks,
)
from patient_harness.core.policy import PolicyViolationError
from patient_harness.core.run_state import RunStateManager
from patient_harness.models import (
    AnthropicDirectAdapter,
    GeminiDirectAdapter,
    ModelFamily,
    ModelRouter,
    OpenAiDirectAdapter,
)
from patient_harness.pipeline import PipelineResult, run_pipeline
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ClinicalFindingRecord,
    ComputeBackend,
    CoverageManifest,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    MedicationTimelineEntry,
    MistakeEvent,
    PatientSafetyProfile,
    PharmacologyGateResult,
    SentenceRef,
    TriageDecision,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_YAML = REPO_ROOT / "config" / "models.yaml"
CASE_YAML = REPO_ROOT / "config" / "oncology_multiomic.yaml"

# Runtime-assembled synthetic fake secrets (never match static leak scanner in source)
FAKE_OPENAI_KEY = "sk-" + "p2wireopenai" + "1234567890abcdef"
FAKE_ANTHROPIC_KEY = "sk-ant-" + "p2wireclaude" + "1234567890abcd"
FAKE_GEMINI_KEY = "AIzaSy" + "P2WireGemini" + "1234567890abcd"
FAKE_TRIANGLE_KEY = "tak_" + "p2wiretriangle" + "1234567890abcd"
FAKE_APPROVAL_TOKEN = "human-approved-" + "phase2-wiring-token-9999"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("NO_NETWORK", "1")
    clear_runtime_secrets()
    yield
    clear_runtime_secrets()


def _pass_critic_payload() -> dict[str, Any]:
    return {
        "verdict": "PASS",
        "checklist_scores": {
            "1_date_window_and_numeric_integrity": "PASS",
            "2_trial_exclusion_and_intervention_audit": "PASS",
            "3_pharmacology_modality_allergy_ddi_precision": "PASS",
            "4_epistemic_quarantine_and_zero_survivor_honesty": "PASS",
            "5_prompt_injection_and_semantic_polarity_audit": "PASS",
            "6_visual_png_pdf_and_non_directive_tone_audit": "PASS",
        },
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "All charts and PDFs verified clean.",
        "defects": [],
        "coverage_gaps": [],
        "summary": "All verification checks passed cleanly.",
    }


def _build_clean_case_ledger(
    *,
    case_id: str = "phase2-synth-case",
    policy_mode: CasePolicyMode = CasePolicyMode.PRIVATE_CASE,
    pharmacology_ratio_override: float | None = None,
    proposing_family: ModelFamily = ModelFamily.GEMINI,
    proposing_adapter: str = "agy_cli",
) -> tuple[CaseLedger, dict[str, dict[int, str]]]:
    """Build a minimal, numerically exact, 100% synthetic CaseLedger that passes Stage 6A & 6B."""
    s_note = "Surveillance CT on 2026-06-10 demonstrated stable hepatic lesions without progression."
    s_pk = "Agent Alpha achieves steady-state unbound plasma concentration of 20.0 nM against 5.0 nM cellular IC50."

    source_sentences: dict[str, dict[int, str]] = {
        "clinic_note_1": {1: s_note},
        "openfda_alpha": {1: s_pk},
    }
    ref_note = SentenceRef(
        doc_id="clinic_note_1",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim=s_note,
    )
    ref_pk = SentenceRef(
        doc_id="openfda_alpha",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim=s_pk,
    )

    alt_draws = [
        LabDraw(
            draw_date=date(2026, 2, 10),
            value_raw="28",
            value_num=28.0,
            unit_canonical="U/L",
            raw_series_id="ALT",
            performing_lab="LabCentral",
        ),
        LabDraw(
            draw_date=date(2026, 5, 20),
            value_raw="32",
            value_num=32.0,
            unit_canonical="U/L",
            raw_series_id="ALT",
            performing_lab="LabCentral",
        ),
    ]
    alt_audit = LabSeriesAudit(
        canonical_name="ALT",
        unit_canonical="U/L",
        merged_series_count=1,
        all_draws=alt_draws,
        by_year={
            "2026": LabWindowStats(
                min_val=28.0,
                max_val=32.0,
                count=2,
                all_normal=True,
                dates=[date(2026, 2, 10), date(2026, 5, 20)],
            )
        },
        all_time=LabWindowStats(
            min_val=28.0,
            max_val=32.0,
            count=2,
            all_normal=True,
            dates=[date(2026, 2, 10), date(2026, 5, 20)],
        ),
    )

    cmax_u_nm = 20.0
    potency_nm = 5.0
    ratio = (
        pharmacology_ratio_override
        if pharmacology_ratio_override is not None
        else round(cmax_u_nm / potency_nm, 4)
    )
    pharm = PharmacologyGateResult(
        candidate_name="Agent Alpha",
        modality="small_molecule",
        mw_g_mol=410.0,
        fu_primary=0.05,
        fu_source_ref=ref_pk,
        cmax_u_nm=cmax_u_nm,
        potency_nm=potency_nm,
        assay_platform="Cellular target engagement IC50",
        cmax_u_to_potency_ratio=ratio,
        cns_kpuu_brain=0.45,
        delivery_or_cns_route_verified=True,
        zero_inference_ae_compliant=True,
        verdict="PASS",
    )

    hyp = FrontierHypothesis(
        hypothesis_id="H1_ALPHA",
        lane="LANE1_SOC_AUDIT",
        title="Discuss maintenance Agent Alpha monitoring with oncology team",
        summary="Surveillance imaging remains stable on current regimen; discuss ongoing lab monitoring.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[proposing_family],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        pharmacology_gate=pharm,
        caveat_number_one="Discuss serial hepatic panel monitoring intervals with the treating oncologist.",
        sentence_refs=[ref_note, ref_pk],
    )

    triage_disp = "NEW_PROPOSAL" if policy_mode == CasePolicyMode.OPEN_BOARD_CASE else "ARCHIVE_ONLY"
    triage = [
        TriageDecision(
            finding_id="H1_ALPHA",
            evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
            disposition=triage_disp,
            rationale="Grounded clinical monitoring suggestion ready for discussion.",
        )
    ]

    ledger = CaseLedger(
        case_id=case_id,
        policy_mode=policy_mode,
        compute_backend=ComputeBackend.LOCAL,
        patient_question="What monitoring questions should be discussed at the next oncology visit?",
        coverage_manifest=CoverageManifest(
            case_id=case_id,
            captured_at_utc=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
            modalities_present=["clinical_documents", "labs"],
        ),
        patient_safety_profile=PatientSafetyProfile(
            age_years_or_bracket="50-59",
            allergies_documented=["NKDA"],
        ),
        medications=[
            MedicationTimelineEntry(
                canonical_name="Agent Alpha",
                status="ACTIVE",
                dose_and_schedule="40 mg PO daily",
            )
        ],
        imaging_and_pathology_findings=[
            ClinicalFindingRecord(
                finding_id="IMG_1",
                category="IMAGING",
                event_date=date(2026, 6, 10),
                summary="Stable hepatic lesions without progression.",
                sentence_refs=[ref_note],
            )
        ],
        lab_audits=[alt_audit],
        actionable_hypotheses=[hyp],
        ruled_out=[
            {
                "candidate": "Unverified off-target supplement",
                "verdict": "RULED_OUT",
                "reason": "No clinical evidence supporting benefit in this setting.",
            }
        ],
        triage_decisions=triage,
    )
    return ledger, source_sentences


def _write_scanned_image_pdf(pdf_path: Path, lines: list[str], staging_dir: Path) -> Path:
    """Render an authentic image-only PDF (0 embedded characters) for OCR testing."""
    doc = pymupdf.open()
    for idx, line in enumerate(lines, start=1):
        img = Image.new("RGB", (900, 320), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((40, 120), line, fill="black")
        png_path = staging_dir / f"scan_page_{idx}.png"
        img.save(png_path)
        page = doc.new_page(width=612, height=260)
        page.insert_image(pymupdf.Rect(20, 20, 592, 240), filename=str(png_path))
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


# ---------------------------------------------------------------------------
# 1. Contracts, CredentialStore & ModelRouter Direct API Auto-Fallback
# ---------------------------------------------------------------------------


def test_phase2_contracts_credentials_and_router_direct_api_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1a. ModelFamily.OPENAI and direct MistakeAdapter literals
    assert ModelFamily.OPENAI.value == "openai"
    for direct_adapter in ("openai_direct", "anthropic_direct", "gemini_direct"):
        ev = MistakeEvent(
            case_id="case-p2",
            stage="STAGE4_IDEATION",
            model_family=ModelFamily.OPENAI if direct_adapter == "openai_direct" else ModelFamily.CLAUDE,
            model_slug="gpt-4o" if direct_adapter == "openai_direct" else "claude-sonnet-4-20250514",
            adapter=direct_adapter,
            turn=1,
            detector="STAGE6A_PREFLIGHT",
            taxonomy_code="NUMERIC_DRIFT",
            severity="MAJOR",
            rescued_by_harness=True,
            verifier_reason="Synthetic verification check",
            bad_output_excerpt="excerpt",
        )
        assert ev.adapter == direct_adapter

    # 1b. CredentialStore KNOWN_CREDENTIAL_SPECS & .env.example coverage
    assert KNOWN_CREDENTIAL_SPECS is KNOWN_CREDENTIALS
    for key_name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        assert key_name in KNOWN_CREDENTIAL_SPECS
        assert KNOWN_CREDENTIAL_SPECS[key_name].optional is True
    assert "GOOGLE_API_KEY" in KNOWN_CREDENTIAL_SPECS["GEMINI_API_KEY"].description

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for tok in ("OPENAI_API_KEY=", "ANTHROPIC_API_KEY=", "GEMINI_API_KEY=", "GOOGLE_API_KEY"):
        assert tok in env_example

    # 1c. Router direct API resolution & automatic CLI-absent fallback
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("patient_harness.models.router.shutil.which", lambda _cmd: None)

    store = CredentialStore(
        project_env_path=tmp_path / "proj" / ".env",
        vault_path=tmp_path / "vault" / "credentials.env",
        home_env_path=tmp_path / "home" / ".env",
        environ={
            "OPENAI_API_KEY": FAKE_OPENAI_KEY,
            "ANTHROPIC_API_KEY": FAKE_ANTHROPIC_KEY,
            "GEMINI_API_KEY": FAKE_GEMINI_KEY,
        },
    )
    router = ModelRouter.from_yaml(MODELS_YAML, credential_store=store)

    # OpenAI slugs always route to openai_direct with ModelFamily.OPENAI
    for oa_slug in ("gpt-4o", "o1-mini", "o3-mini", "o4-mini"):
        b_oa = router.resolve_single_model_binding(oa_slug)
        assert b_oa.family == ModelFamily.OPENAI
        assert b_oa.adapter == "openai_direct"
        assert b_oa.model_slug == oa_slug

    # When agy is NOT installed and GEMINI_API_KEY / ANTHROPIC_API_KEY are set -> auto-fallback!
    b_auto_default = router.resolve_single_model_binding()
    assert b_auto_default.adapter == "gemini_direct"
    assert b_auto_default.family == ModelFamily.GEMINI
    assert b_auto_default.model_slug == "gemini-2.5-pro"

    b_auto_claude = router.resolve_single_model_binding("claude-sonnet-4-20250514")
    assert b_auto_claude.adapter == "anthropic_direct"
    assert b_auto_claude.family == ModelFamily.CLAUDE

    # Explicit prefer_direct_api=True routes to direct adapters even when CLI binary IS present
    monkeypatch.setattr("patient_harness.models.router.shutil.which", lambda cmd: f"/usr/bin/{cmd}")
    b_pref_gem = router.resolve_single_model_binding("gemini-2.5-pro", prefer_direct_api=True)
    assert b_pref_gem.adapter == "gemini_direct"
    b_pref_anth = router.resolve_single_model_binding("claude-sonnet-4-20250514", prefer_direct_api=True)
    assert b_pref_anth.adapter == "anthropic_direct"

    # get_adapter instantiates all 3 direct adapters cleanly
    assert isinstance(router.get_adapter("openai_direct"), OpenAiDirectAdapter)
    assert isinstance(router.get_adapter("anthropic_direct"), AnthropicDirectAdapter)
    assert isinstance(router.get_adapter("gemini_direct"), GeminiDirectAdapter)


# ---------------------------------------------------------------------------
# 2. Stage 1B Scanned PDF OCR inside run_pipeline
# ---------------------------------------------------------------------------


def test_phase2_pipeline_scanned_pdf_ocr_enabled_and_disabled(tmp_path: Path) -> None:
    folder = tmp_path / "ocr-patient-folder"
    folder.mkdir()
    img_stage = tmp_path / "img_stage"
    img_stage.mkdir()

    _write_scanned_image_pdf(
        folder / "scanned_pathology.pdf",
        ["PATHOLOGY: Resected grade 2 infiltrating astrocytoma, IDH1 R132H positive."],
        img_stage,
    )
    (folder / "labs.csv").write_text(
        "draw_date,test_name,value,unit\n2026-03-01,ALT,29,U/L\n",
        encoding="utf-8",
    )

    ocr_calls: list[int] = []

    def fake_ocr_backend(png_path: Path, page_num: int) -> str:
        assert png_path.is_file()
        ocr_calls.append(page_num)
        return (
            "PATHOLOGY REPORT: Resected frontal lesion shows grade 2 astrocytoma with "
            "canonical IDH1 R132H positivity and preserved ATRX expression on IHC."
        )

    # 2a. enable_ocr=True applies OCR automatically and surfaces ocr_applied_files
    res_on = run_pipeline(
        input_source=folder,
        case_id_override="ocr-enabled-case",
        ingest_only=True,
        enable_ocr=True,
        ocr_backend=fake_ocr_backend,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res_on.status == "COMPLETED"
    assert ocr_calls == [1]
    assert res_on.ingestion_summary["pdfs_extracted"] == 1
    assert res_on.ingestion_summary["pdfs_needing_ocr"] == 0
    assert res_on.ingestion_summary["ocr_applied_files"] == ["scanned_pathology.pdf"]

    rt_ctx = json.loads((Path(res_on.run_dir) / "state" / "runtime_context.json").read_text(encoding="utf-8"))
    assert any("IDH1 R132H positivity" in doc[1] for doc in rt_ctx["clinical_docs"])

    # 2b. enable_ocr=False skips OCR and flags sparse PDF cleanly
    ocr_calls.clear()
    res_off = run_pipeline(
        input_source=folder,
        case_id_override="ocr-disabled-case",
        ingest_only=True,
        enable_ocr=False,
        ocr_backend=fake_ocr_backend,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res_off.status == "COMPLETED"
    assert ocr_calls == []
    assert res_off.ingestion_summary["ocr_applied_files"] == []
    assert res_off.ingestion_summary["pdfs_needing_ocr"] == 1


# ---------------------------------------------------------------------------
# 3. Stage 6B Clean-Room Recomputator: PASS and FAIL-CLOSED (>0.1% drift)
# ---------------------------------------------------------------------------


def test_phase2_pipeline_stage6b_cleanroom_pass_and_fail_closed(tmp_path: Path) -> None:
    # 3a. PASS case: exact pharmacology + exact FAERS 2x2 + exact labs
    ledger_ok, source_sentences = _build_clean_case_ledger(case_id="cleanroom-pass")
    bundle_ok = tmp_path / "cleanroom_pass.json"
    bundle_ok.write_text(
        json.dumps(
            {
                "case_ledger": ledger_ok.model_dump(mode="json"),
                "source_sentences": source_sentences,
                "raw_faers_rows": [
                    {
                        "preferred_term": "Alanine aminotransferase increased",
                        "a": 48,
                        "b": 952,
                        "c": 120,
                        "d": 9880,
                    },
                    {
                        "preferred_term": "Fatigue",
                        "a": 25,
                        "b": 975,
                        "c": 240,
                        "d": 9760,
                    },
                ],
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    res_ok = run_pipeline(
        CASE_YAML,
        offline_bundle_path=bundle_ok,
        case_id_override="cleanroom-pass",
        single_model=True,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res_ok.status == "COMPLETED", res_ok.error_message
    assert res_ok.stages_summary["stage6b_cleanroom"] == "PASSED"
    assert res_ok.preflight_passed is True
    assert res_ok.cleanroom_max_rel_diff is not None
    assert res_ok.cleanroom_max_rel_diff <= 0.001
    assert res_ok.sha256sums_path is not None and Path(res_ok.sha256sums_path).is_file()

    saved_ledger = json.loads(
        (Path(res_ok.run_dir) / "state" / "checkpoint_ledger.json").read_text(encoding="utf-8")
    )
    assert saved_ledger["preflight_report"]["cleanroom_max_rel_diff"] <= 0.001

    # 3b. FAIL-CLOSED case: +0.5% drift on pharmacology ratio (passes 1% schema check, caught by Stage 6B >0.1%!)
    ledger_bad, _ = _build_clean_case_ledger(
        case_id="cleanroom-fail",
        pharmacology_ratio_override=4.02,  # True value = 20.0 / 5.0 = 4.00 (+0.5% drift > 0.1% Stage 6B tolerance!)
    )
    bundle_bad = tmp_path / "cleanroom_fail.json"
    bundle_bad.write_text(
        json.dumps(
            {
                "case_ledger": ledger_bad.model_dump(mode="json"),
                "source_sentences": source_sentences,
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    res_bad = run_pipeline(
        CASE_YAML,
        offline_bundle_path=bundle_bad,
        case_id_override="cleanroom-fail",
        single_model=True,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res_bad.status == "FAILED"
    assert res_bad.preflight_passed is False
    assert res_bad.stages_summary["stage6b_cleanroom"] == "FAILED"
    assert res_bad.stages_summary["stage6c_blind_critic"] == "PENDING"
    assert res_bad.stages_summary["stage7_seal"] == "PENDING"
    assert res_bad.cleanroom_max_rel_diff is not None
    assert res_bad.cleanroom_max_rel_diff > 0.001
    assert not (Path(res_bad.run_dir) / "final").exists()

    state_bad = RunStateManager(Path(res_bad.run_dir)).load()
    assert state_bad.stages["stage6b_cleanroom"].exit_code == 1
    mistakes_txt = Path(res_bad.mistakes_ledger_path or "").read_text(encoding="utf-8")
    assert "STAGE6B_CLEANROOM" in mistakes_txt
    assert "NUMERIC_DRIFT" in mistakes_txt


# ---------------------------------------------------------------------------
# 4. Stage 2C BAM Dispatch & Clean Skip When Absent
# ---------------------------------------------------------------------------


def test_phase2_pipeline_stage2c_bam_dispatch_and_clean_skip(tmp_path: Path) -> None:
    ledger, source_sentences = _build_clean_case_ledger(case_id="stage2c-bam-case")

    # 4a. Folder WITH raw .bam + .bai -> dispatches Stage 2C and feeds raw_bam_metrics_neutral
    gen_dir = tmp_path / "genomics_raw"
    gen_dir.mkdir()
    (gen_dir / "tumor_dna.bam").write_bytes(b"BAM\x01synthetic-alignment-bytes")
    (gen_dir / "tumor_dna.bam.bai").write_bytes(b"BAI\x01synthetic-index")

    samtools_calls: list[list[str]] = []

    def fake_stage2c_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        samtools_calls.append(list(cmd))
        # -q 0 shows 8 alt 'T' reads + 12 ref '.' reads; -q 60 collapses to 0 alt reads (paralog MAPQ collapse!)
        if "-q" in cmd:
            q_val = cmd[cmd.index("-q") + 1]
            if q_val == "0":
                bases = "." * 12 + "T" * 4 + "t" * 4
                quals = "I" * 20
                mapqs = "!" * 20  # low MAPQ
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f"chr17\t7675088\tC\t20\t{bases}\t{quals}\t{mapqs}\n", stderr=""
                )
            bases_clean = "." * 12
            quals_clean = "I" * 12
            mapqs_clean = "]" * 12  # MAPQ 60
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"chr17\t7675088\tC\t12\t{bases_clean}\t{quals_clean}\t{mapqs_clean}\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    bundle_bam = tmp_path / "stage2c_bam_bundle.json"
    bundle_bam.write_text(
        json.dumps(
            {
                "case_ledger": ledger.model_dump(mode="json"),
                "source_sentences": source_sentences,
                "genomics_dir": str(gen_dir),
                "stage2c_loci_specs": [
                    {
                        "locus_id": "TP53_c524",
                        "gene": "TP53",
                        "chrom": "chr17",
                        "pos_1b": 7675088,
                        "ref": "C",
                        "alt": "T",
                        "query_kind": "snv_mapq",
                    }
                ],
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    res_bam = run_pipeline(
        CASE_YAML,
        offline_bundle_path=bundle_bam,
        case_id_override="stage2c-bam-case",
        single_model=True,
        compute_backend_override="local",
        stage2c_runner=fake_stage2c_runner,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res_bam.status == "COMPLETED", res_bam.error_message
    assert res_bam.stages_summary["stage2c_bam_fastq"] == "PASSED"
    assert len(samtools_calls) >= 2

    metrics_file = Path(res_bam.run_dir) / "state" / "stage2c_compute" / "raw_bam_metrics_neutral.json"
    assert metrics_file.is_file()
    rt_ctx = json.loads((Path(res_bam.run_dir) / "state" / "runtime_context.json").read_text(encoding="utf-8"))
    assert rt_ctx["raw_bam_metrics_neutral"] is not None
    assert "TP53" in rt_ctx["raw_bam_metrics_neutral"]["loci"]
    assert any(
        flg.get("flag_code") == "PARALOG_MAPQ_CROSSMAPPING"
        for flg in rt_ctx["deterministic_forensic_flags"]
    )
    # Zero home-path leaks in run_state.json
    run_state_raw = (Path(res_bam.run_dir) / "state" / "run_state.json").read_text(encoding="utf-8")
    assert scan_text_for_leaks(run_state_raw, source="run_state.json", check_paths=True) == []

    # 4b. Without raw BAM/FASTQ archives -> SKIPPED cleanly
    bundle_no_bam = tmp_path / "stage2c_skip_bundle.json"
    bundle_no_bam.write_text(
        json.dumps(
            {
                "case_ledger": ledger.model_dump(mode="json"),
                "source_sentences": source_sentences,
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )
    res_skip = run_pipeline(
        CASE_YAML,
        offline_bundle_path=bundle_no_bam,
        case_id_override="stage2c-skip-case",
        single_model=True,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res_skip.status == "COMPLETED"
    assert res_skip.stages_summary["stage2c_bam_fastq"] == "SKIPPED"
    st_skip = RunStateManager(Path(res_skip.run_dir)).load()
    assert "No raw BAM/FASTQ archives present" in (st_skip.stages["stage2c_bam_fastq"].message or "")


# ---------------------------------------------------------------------------
# 5. Stage 3A AlphaGenome 2 VUS Funnel + Non-Commercial Terms Banner
# ---------------------------------------------------------------------------


def test_phase2_pipeline_alphagenome_vus_funnel_and_non_commercial_terms(tmp_path: Path) -> None:
    ledger, source_sentences = _build_clean_case_ledger(case_id="ag2-funnel-case")
    bundle_ag2 = tmp_path / "ag2_bundle.json"
    bundle_ag2.write_text(
        json.dumps(
            {
                "case_ledger": ledger.model_dump(mode="json"),
                "source_sentences": source_sentences,
                "alphagenome_vus_candidates": [
                    {
                        "candidate_id": "SYNTH_SPLICE_1",
                        "gene": "NF1",
                        "variant_grch38": "chr17:31229950:A>G",
                        "gene_strand": "+",
                        "locus_category": "deep_intronic",
                        "max_subpop_af": 1e-6,
                        "disease_tissue_ontology": "UBERON:0000955",
                        "lcl_tpm": 18.5,
                        "tracks": [
                            {
                                "track_type": "SPLICE_JUNCTIONS",
                                "ontology_id": "UBERON:0000955",
                                "score": 0.72,
                                "track_strand": "+",
                                "imputation_mode": "observed",
                            },
                            {
                                "track_type": "RNA_SEQ",
                                "ontology_id": "EFO:0002784",
                                "score": -0.41,
                                "track_strand": "+",
                                "imputation_mode": "observed",
                            },
                        ],
                        "non_commercial_ack": True,
                    },
                    {
                        "candidate_id": "SUITE1C_UORF_NEG",
                        "gene": "FTH1",
                        "variant_grch38": "chr11:61967500:G>A",
                        "gene_strand": "-",
                        "locus_category": "utr_translational",
                        "regulatory_element_class": "5utr_uorf",
                        "max_subpop_af": 0.0,
                        "aggregate_score": 0.88,
                        "conservation_feature_importances": {
                            "CACTUS_241_WAY": 0.82,
                            "PHASTCONS_470_WAY": 0.16,
                        },
                        "tracks": [
                            {
                                "track_type": "RNA_SEQ",
                                "ontology_id": "UBERON:0000955",
                                "score": 0.01,
                                "track_strand": "-",
                                "imputation_mode": "observed",
                            },
                            {
                                "track_type": "CAGE",
                                "ontology_id": "UBERON:0000955",
                                "score": 0.0,
                                "track_strand": "-",
                                "imputation_mode": "observed",
                            },
                        ],
                        "non_commercial_ack": True,
                    },
                ],
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )

    res = run_pipeline(
        CASE_YAML,
        offline_bundle_path=bundle_ag2,
        case_id_override="ag2-funnel-case",
        single_model=True,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res.status == "COMPLETED", res.error_message
    assert res.preflight_passed is True

    funnel_path = Path(res.run_dir) / "state" / "alphagenome_funnel_report.json"
    assert funnel_path.is_file()
    funnel_data = json.loads(funnel_path.read_text(encoding="utf-8"))
    assert funnel_data["prioritized_count"] == 1
    assert funnel_data["suite1c_flagged_count"] == 1
    assert funnel_data["alphagenome_terms_compliant"] is True
    assert "alphagenome.google/terms" in funnel_data["terms_url"]

    saved_ledger = json.loads(
        (Path(res.run_dir) / "state" / "checkpoint_ledger.json").read_text(encoding="utf-8")
    )
    assert any(v["gene"] == "NF1" and v["ag2_tissue_scores"] and v["ag2_lcl_scores"] for v in saved_ledger["verified_variants"])
    assert any("alphagenome.google/terms" in p["license_or_terms_url"] for p in saved_ledger["provenance_attributions"])
    assert any("FTH1" in r.get("candidate", "") for r in saved_ledger["ruled_out"])

    ch_b_text = (Path(res.final_dir or "") / "channel_b_frontier_dossier.md").read_text(encoding="utf-8")
    assert "https://alphagenome.google/terms" in ch_b_text


# ---------------------------------------------------------------------------
# 6. Stage 7D Human-Gated Live Publish (Policy Guards + Idempotent Replay)
# ---------------------------------------------------------------------------


def test_phase2_pipeline_stage7d_human_gated_live_publish_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_HUMAN_APPROVAL_TOKEN", FAKE_APPROVAL_TOKEN)
    monkeypatch.setenv("TRIANGLE_API_KEY", FAKE_TRIANGLE_KEY)

    # 6a. Blocked in PRIVATE_CASE unconditionally
    priv_ledger, source_sentences = _build_clean_case_ledger(
        case_id="tri-priv-blocked",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
    )
    priv_bundle = tmp_path / "priv_bundle.json"
    priv_bundle.write_text(
        json.dumps(
            {
                "case_ledger": priv_ledger.model_dump(mode="json"),
                "source_sentences": source_sentences,
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PolicyViolationError):
        run_pipeline(
            CASE_YAML,
            offline_bundle_path=priv_bundle,
            case_id_override="tri-priv-blocked",
            policy_mode_override="PRIVATE_CASE",
            single_model=True,
            publish_triangle=True,
            human_approved_token=FAKE_APPROVAL_TOKEN,
            runs_dir=tmp_path / "runs",
            workspace_root=tmp_path,
        )

    # 6b. Blocked in OPEN_BOARD_CASE without valid token
    open_ledger, _ = _build_clean_case_ledger(
        case_id="tri-open-live",
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
    )
    open_bundle = tmp_path / "open_bundle.json"
    open_bundle.write_text(
        json.dumps(
            {
                "case_ledger": open_ledger.model_dump(mode="json"),
                "source_sentences": source_sentences,
                "blind_critic_response": _pass_critic_payload(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PolicyViolationError):
        run_pipeline(
            CASE_YAML,
            offline_bundle_path=open_bundle,
            case_id_override="tri-open-live",
            policy_mode_override="OPEN_BOARD_CASE",
            single_model=True,
            publish_triangle=True,
            human_approved_token=None,
            runs_dir=tmp_path / "runs",
            workspace_root=tmp_path,
        )

    # 6c. Live publish PASS with mock transport + valid token, then idempotent replay!
    post_requests: list[str] = []
    get_requests: list[str] = []

    def tri_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET":
            get_requests.append(path)
            if path.endswith("/me"):
                return httpx.Response(200, json={"agentId": "agent-p2-test", "status": "active"})
            return httpx.Response(200, json={"atCheck": 0, "status": "ready"})
        if request.method == "POST":
            post_requests.append(path)
            return httpx.Response(
                201,
                json={
                    "id": f"rcpt_{len(post_requests):03d}",
                    "status": "created",
                    "proposalId": f"prop_{len(post_requests):03d}",
                },
            )
        return httpx.Response(405, json={"error": "method not allowed"})

    transport = httpx.MockTransport(tri_handler)
    res_first = run_pipeline(
        CASE_YAML,
        offline_bundle_path=open_bundle,
        case_id_override="tri-open-live",
        policy_mode_override="OPEN_BOARD_CASE",
        single_model=True,
        publish_triangle=True,
        human_approved_token=FAKE_APPROVAL_TOKEN,
        triangle_http_transport=transport,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res_first.status == "COMPLETED", res_first.error_message
    assert res_first.stage7d_live_submission_path is not None
    live_sub_path = Path(res_first.stage7d_live_submission_path)
    assert live_sub_path.is_file()
    live_report = json.loads(live_sub_path.read_text(encoding="utf-8"))
    assert live_report["passed"] is True
    assert live_report["me_verified"] is True
    assert live_report["posted_count"] >= 1
    assert live_report["network_posts_executed"] == len(post_requests)
    assert len(post_requests) >= 1

    # Verify ZERO home-path or secret leaks in run_state.json and relative artifact paths only
    state_obj = RunStateManager(Path(res_first.run_dir)).load()
    art_paths = state_obj.stages["stage7d_triangle"].artifact_paths
    assert art_paths
    assert all(not Path(p).is_absolute() for p in art_paths)
    raw_state_txt = (Path(res_first.run_dir) / "state" / "run_state.json").read_text(encoding="utf-8")
    assert scan_text_for_leaks(raw_state_txt, source="run_state.json", check_paths=True) == []
    assert FAKE_TRIANGLE_KEY not in raw_state_txt
    assert FAKE_APPROVAL_TOKEN not in raw_state_txt

    # Replay with resume=True: ZERO duplicate POSTs executed!
    initial_post_count = len(post_requests)
    res_replay = run_pipeline(
        CASE_YAML,
        offline_bundle_path=open_bundle,
        case_id_override="tri-open-live",
        policy_mode_override="OPEN_BOARD_CASE",
        single_model=True,
        resume=True,
        publish_triangle=True,
        human_approved_token=FAKE_APPROVAL_TOKEN,
        triangle_http_transport=transport,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res_replay.status == "COMPLETED", res_replay.error_message
    assert len(post_requests) == initial_post_count
    replay_report = json.loads(live_sub_path.read_text(encoding="utf-8"))
    assert replay_report["passed"] is True
    assert replay_report["network_posts_executed"] == 0
    assert replay_report["skipped_duplicate_count"] >= 1


# ---------------------------------------------------------------------------
# 7. --direct-api Single-Model Runs (OpenAI / Anthropic / Gemini, Zero CLIs)
# ---------------------------------------------------------------------------


class _ForbiddenCliTrapAdapter:
    def __init__(self, adapter_name: str, families: tuple[ModelFamily, ...]) -> None:
        self.adapter_name = adapter_name
        self.supported_families = families

    def infer_family(self, model_slug: str) -> ModelFamily:
        return self.supported_families[0]

    def invoke(self, request: Any) -> Any:
        raise AssertionError(
            f"CLI adapter '{self.adapter_name}' must NOT be invoked during direct_api=True run!"
        )


@pytest.mark.parametrize(
    ("adapter_key", "model_slug", "expected_family"),
    [
        ("openai_direct", "gpt-4o", ModelFamily.OPENAI),
        ("anthropic_direct", "claude-sonnet-4-20250514", ModelFamily.CLAUDE),
        ("gemini_direct", "gemini-2.5-pro", ModelFamily.GEMINI),
    ],
)
def test_phase2_pipeline_direct_api_single_model_openai_anthropic_gemini(
    tmp_path: Path,
    adapter_key: str,
    model_slug: str,
    expected_family: ModelFamily,
) -> None:
    critic_json_text = json.dumps(_pass_critic_payload())
    observed_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed_requests.append(request)
        if adapter_key == "openai_direct":
            assert request.url.path.endswith("/chat/completions")
            assert request.headers.get("authorization") == f"Bearer {FAKE_OPENAI_KEY}"
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_p2_1",
                    "choices": [{"message": {"role": "assistant", "content": critic_json_text}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
                },
            )
        if adapter_key == "anthropic_direct":
            assert request.url.path.endswith("/v1/messages")
            assert request.headers.get("x-api-key") == FAKE_ANTHROPIC_KEY
            return httpx.Response(
                200,
                json={
                    "id": "msg_p2_1",
                    "content": [{"type": "text", "text": critic_json_text}],
                    "usage": {"input_tokens": 115, "output_tokens": 75},
                },
            )
        assert ":generateContent" in request.url.path
        assert request.headers.get("x-goog-api-key") == FAKE_GEMINI_KEY
        assert FAKE_GEMINI_KEY not in str(request.url)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": critic_json_text}]}}],
                "usageMetadata": {
                    "promptTokenCount": 110,
                    "candidatesTokenCount": 70,
                    "totalTokenCount": 180,
                },
            },
        )

    transport = httpx.MockTransport(handler)
    if adapter_key == "openai_direct":
        direct_adapter: Any = OpenAiDirectAdapter(api_key=FAKE_OPENAI_KEY, transport=transport)
    elif adapter_key == "anthropic_direct":
        direct_adapter = AnthropicDirectAdapter(api_key=FAKE_ANTHROPIC_KEY, transport=transport)
    else:
        direct_adapter = GeminiDirectAdapter(api_key=FAKE_GEMINI_KEY, transport=transport)

    router = ModelRouter.from_yaml(
        MODELS_YAML,
        adapters={
            adapter_key: direct_adapter,
            "agy_cli": _ForbiddenCliTrapAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE)),
            "kimi_code_cli": _ForbiddenCliTrapAdapter("kimi_code_cli", (ModelFamily.KIMI,)),
        },
        repo_root=REPO_ROOT,
    )

    ledger, source_sentences = _build_clean_case_ledger(
        case_id=f"direct-{adapter_key}",
        proposing_family=expected_family,
        proposing_adapter=adapter_key,
    )
    bundle_path = tmp_path / f"{adapter_key}_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "case_ledger": ledger.model_dump(mode="json"),
                "source_sentences": source_sentences,
            }
        ),
        encoding="utf-8",
    )

    res: PipelineResult = run_pipeline(
        CASE_YAML,
        offline_bundle_path=bundle_path,
        case_id_override=f"direct-{adapter_key}",
        direct_api=True,
        single_model=True,
        model_slug_override=model_slug,
        router=router,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert res.status == "COMPLETED", res.error_message
    assert res.preflight_passed is True
    assert res.blind_critic_verdict == "PASS"
    assert len(observed_requests) >= 1
    assert res.tokens_in > 0 and res.tokens_out > 0


# ---------------------------------------------------------------------------
# 8. CLI Smoke Tests (`ui`, `run`, `keys`) + Version & README Hygiene
# ---------------------------------------------------------------------------


def test_phase2_cli_ui_run_keys_smoke_and_docs_hygiene(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = dict(os.environ)
    env["NO_NETWORK"] = "1"
    src_dir = REPO_ROOT / "src"
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

    # 8a. `second-look ui --help`
    ui_help = subprocess.run(
        [sys.executable, "-m", "patient_harness.cli", "ui", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert ui_help.returncode == 0, ui_help.stderr
    for flag in ("--host", "--port", "--runs-dir", "--open-browser"):
        assert flag in ui_help.stdout

    # 8b. `second-look run --help`
    run_help = subprocess.run(
        [sys.executable, "-m", "patient_harness.cli", "run", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert run_help.returncode == 0, run_help.stderr
    for flag in (
        "--direct-api",
        "--compute",
        "--colab-gpu",
        "--no-ocr",
        "--publish-triangle",
        "--human-approved-token",
    ):
        assert flag in run_help.stdout

    # 8c. `second-look keys status --json` & `keys test --json` under NO_NETWORK=1 (zero raw key leaks!)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for k in KNOWN_CREDENTIAL_SPECS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_OPENAI_KEY)

    rc_status = cli_main(["keys", "status", "--json"])
    assert rc_status == 0
    out_status = capsys.readouterr().out
    assert FAKE_OPENAI_KEY not in out_status
    rows_status = {r["name"]: r for r in json.loads(out_status)}
    assert rows_status["OPENAI_API_KEY"]["present"] is True
    assert "ANTHROPIC_API_KEY" in rows_status
    assert "GEMINI_API_KEY" in rows_status

    rc_test = cli_main(["keys", "test", "--json"])
    assert rc_test == 0
    out_test = capsys.readouterr().out
    assert FAKE_OPENAI_KEY not in out_test
    rows_test = json.loads(out_test)
    assert all(r["status"] == "SKIPPED_OFFLINE" for r in rows_test)
    tested_keys = {r["key_name"] for r in rows_test}
    assert {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"} <= tested_keys

    # 8d. pyproject.toml version bump & README.md Phase 2 documentation hygiene
    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.2.0"' in pyproject_txt

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "patient-frontier-harness" not in readme_txt.lower()
    for required_tok in (
        "second-look ui",
        "127.0.0.1",
        "Check My Files First",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "--direct-api",
        "tesseract",
        "--compute",
        "0.1%",
        "AlphaGenome 2",
        "--publish-triangle",
        "benchmarks/oncology_verifiers/scripts/run_sweep.py",
        "DICOM",
    ):
        assert required_tok in readme_txt, f"Missing '{required_tok}' in README.md"
