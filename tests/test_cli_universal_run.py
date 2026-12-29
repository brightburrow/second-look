"""Offline end-to-end tests for universal Stage 1 wiring across pipeline.py and cli.py.

Covers:
  - `harness run <folder> --ingest-only --json` (synthetic multimodal folder + amber_cove_cedar)
  - `harness run --folder <folder> --question "..." --ingest-only` plain-English stdout summary
  - Full Stages 0 -> 7 end-to-end `run_pipeline(folder_path=...)` from a plain folder (zero YAML!)
  - `run_pipeline(source_url=..., http_transport=mock, ingest_only=True)` (Triangle Open Data + general HTML)
  - `run_pipeline(join_txt_path=..., http_transport=mock, ingest_only=True)` (local + remote join.txt)
  - `TRIANGLE_API_KEY` scoping (looked up ONLY for Triangle URLs, never leaked)
  - `_run_default_stage1_ingest` handling of `untrusted_web_sources`, `join_txt_notes`, `clinical_docs` tuples/dicts, and `primary_condition`
  - `harness run` with no source -> exit code 2 + plain-English 3-way usage hint
  - `harness case-query --dataset <plain_patient_folder>` (`lab_summary` + `list_tables` without `case_baseline.json`)
  - Zero-leak scan on modified files

Zero live network calls and zero real AI CLI calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from patient_harness.builders.render_deliverables import verify_sha256sums
from patient_harness.cli import main as cli_main
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import scan_workspace_for_leaks
from patient_harness.models.base import ModelFamily, ModelRequest, ModelResponse, TokenUsage
from patient_harness.models.router import ModelRouter
from patient_harness.pipeline import (
    PipelineHooks,
    _PipelineRuntimeContext,
    _run_default_stage1_ingest,
    run_pipeline,
)
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ComputeBackend,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    SentenceRef,
    TriageDecision,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AMBER_DATASET_DIR = REPO_ROOT / "benchmarks" / "amber_cove_cedar" / "dataset"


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


def _make_sample_vcf_text() -> str:
    return (
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38.fa\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR\n"
        "chr12\t25245350\t.\tC\tT\t99\tPASS\tGENE=KRAS;HGVS_C=c.35G>A;HGVS_P=p.Gly12Asp\tGT:AD:DP:AF\t0/1:120,80:200:0.40\n"
    )


def _build_synthetic_patient_folder(base_dir: Path, name: str = "willow-grove-records") -> Path:
    folder = base_dir / name
    folder.mkdir(parents=True, exist_ok=True)

    _write_pdf(
        folder / "pathology_report.pdf",
        [
            "PATHOLOGY REPORT: Moderately differentiated invasive pancreatic ductal adenocarcinoma. "
            "KRAS c.35G>A (p.Gly12Asp) detected in tumor tissue with intact mismatch repair proteins."
        ],
    )
    # Sparse/scanned PDF to exercise OCR warning
    _write_pdf(folder / "scanned_scan_fax.pdf", ["fax", ""])

    (folder / "clinic_note.md").write_text(
        "# Oncology Consultation\n"
        "Patient is clinically stable on maintenance therapy with ECOG performance status 1.\n",
        encoding="utf-8",
    )
    (folder / "question.txt").write_text(
        "Which clinical trials or biomarker tests should I discuss with my oncologist?",
        encoding="utf-8",
    )
    (folder / "labs.csv").write_text(
        "date,test_name,value,unit,abnormal_flag,ref_low,ref_high,facility\n"
        "2026-01-15,ALT (SGPT),32,U/L,,7,40,Metro Lab\n"
        "2026-06-20,ALT,28,U/L,,7,40,Metro Lab\n"
        "2026-06-20,Hemoglobin,12.8,g/dL,,11.5,15.5,Metro Lab\n"
        "2026-06-20,Creatinine,0.85,mg/dL,,0.6,1.2,Metro Lab\n",
        encoding="utf-8",
    )
    (folder / "medications.csv").write_text(
        "medication,dose,status,start_date,notes\n"
        "Olaparib,300 mg PO BID,ACTIVE,2026-01-10,Maintenance therapy\n"
        "Omeprazole,20 mg daily,ACTIVE,2025-08-01,Reflux\n",
        encoding="utf-8",
    )
    gen_dir = folder / "genomics"
    gen_dir.mkdir(exist_ok=True)
    (gen_dir / "tumor.vcf").write_text(_make_sample_vcf_text(), encoding="utf-8")
    return folder


class _FakeOfflineAdapter:
    """Deterministic offline model adapter for full Stage 0 -> 7 end-to-end folder tests."""

    def __init__(self, adapter_name: str, supported_families: tuple[ModelFamily, ...], payload: dict[str, Any]) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families
        self._payload = payload
        self.calls: list[ModelRequest] = []

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = (model_slug or "").lower()
        if low.startswith("claude-"):
            return ModelFamily.CLAUDE
        if low.startswith("kimi") or low.startswith("k3"):
            return ModelFamily.KIMI
        return ModelFamily.GEMINI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.calls.append(request)
        return ModelResponse(
            text=json.dumps(self._payload),
            structured_output=self._payload,
            model_family=self.infer_family(request.model_slug),
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=200, output_tokens=90, total_tokens=290, num_turns=1),
        )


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
            "7_clinical_coverage_gap_audit": "PASS",
        },
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "All draft documents and charts rendered cleanly.",
        "defects": [],
        "summary": "All verification checkpoints passed cleanly.",
    }


# ---------------------------------------------------------------------------
# 1. CLI `harness run <folder> --ingest-only --json` (synthetic + amber)
# ---------------------------------------------------------------------------


def test_cli_run_folder_ingest_only_json_synthetic_and_amber(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    folder = _build_synthetic_patient_folder(tmp_path)
    runs_dir = tmp_path / "runs"

    rc = cli_main(
        [
            "run",
            str(folder),
            "--ingest-only",
            "--runs-dir",
            str(runs_dir),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "COMPLETED"
    assert out["case_id"] == "willow-grove-records"
    assert out["policy_mode"] == "PRIVATE_CASE"
    assert out["tokens_in"] == 0
    assert out["tokens_out"] == 0

    # Verify Stages 0, 1, 2A, 2B passed and Stages 3-7 were skipped cleanly
    stages = out["stages_summary"]
    assert stages["stage0_init"] == "PASSED"
    assert stages["stage1_ingest"] == "PASSED"
    assert stages["stage2a_lab_forensics"] == "PASSED"
    assert stages["stage2b_vcf_forensics"] == "PASSED"
    assert stages["stage4_ideation"] == "SKIPPED"
    assert stages["stage6c_blind_critic"] == "SKIPPED"
    assert stages["stage7_seal"] == "SKIPPED"

    ing = out["ingestion_summary"]
    assert ing["source_kind"] == "folder"
    assert ing["pdfs_extracted"] == 2
    assert ing["pdfs_needing_ocr"] == 1
    assert ing["lab_rows_loaded"] == 4
    assert ing["lab_analytes_harmonized"] >= 3
    assert ing["medications_loaded"] == 2
    assert ing["vcf_files_found"] == 1
    assert "clinical trials or biomarker tests" in ing["patient_question"]
    assert any("OCR" in w for w in ing["warnings"])

    # Verify state/ingestion_summary.json persisted on disk
    summary_file = Path(out["run_dir"]) / "state" / "ingestion_summary.json"
    assert summary_file.is_file()
    persisted = json.loads(summary_file.read_text(encoding="utf-8"))
    assert persisted["case_id"] == "willow-grove-records"
    assert persisted["lab_rows_loaded"] == 4

    # Also test benchmarks/amber_cove_cedar/dataset directly!
    if AMBER_DATASET_DIR.is_dir():
        rc_amber = cli_main(
            [
                "run",
                str(AMBER_DATASET_DIR),
                "--ingest-only",
                "--runs-dir",
                str(tmp_path / "runs_amber"),
                "--json",
            ]
        )
        assert rc_amber == 0
        amber_out = json.loads(capsys.readouterr().out)
        assert amber_out["status"] == "COMPLETED"
        assert amber_out["case_id"] == "amber-cove-cedar"
        assert amber_out["policy_mode"] == "PRIVATE_CASE"
        amber_ing = amber_out["ingestion_summary"]
        assert amber_ing["lab_rows_loaded"] == 113
        assert amber_ing["lab_analytes_harmonized"] >= 10
        assert amber_ing["medications_loaded"] >= 5
        assert amber_ing["analysis_tables_count"] == 7
        assert "CA 19-9" in amber_ing["patient_question"]


# ---------------------------------------------------------------------------
# 2. CLI `harness run --folder <folder> --question "..." --ingest-only` (plain English)
# ---------------------------------------------------------------------------


def test_cli_run_explicit_folder_question_and_plain_english_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    folder = _build_synthetic_patient_folder(tmp_path, name="cedar-clinic-files")
    custom_q = "Are there KRAS G12D trials I should ask my care team about?"

    rc = cli_main(
        [
            "run",
            "--folder",
            str(folder),
            "--question",
            custom_q,
            "--case-id",
            "my-cedar-case",
            "--ingest-only",
            "--runs-dir",
            str(tmp_path / "runs"),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    stdout = captured.out
    assert "Local record check complete (zero AI models called):" in stdout
    assert "my-cedar-case" in stdout
    assert "PRIVATE_CASE" in stdout
    assert custom_q in stdout
    assert "PDFs extracted:" in stdout
    assert "OCR" in stdout
    assert "Labs harmonized:" in stdout
    assert "4 rows" in stdout
    assert "Medications found:" in stdout
    assert "VCF/genetic files:" in stdout
    assert "Web pages fetched:" in stdout
    assert "Warnings" in stdout


# ---------------------------------------------------------------------------
# 3. Full Stages 0 -> 7 End-to-End `run_pipeline(folder_path=...)` (ZERO YAML!)
# ---------------------------------------------------------------------------


def test_run_pipeline_plain_folder_full_end_to_end_stages_0_to_7(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    folder = _build_synthetic_patient_folder(tmp_path, name="pine-valley-patient")

    critic_adapter = _FakeOfflineAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        _pass_critic_payload(),
    )
    kimi_adapter = _FakeOfflineAdapter(
        "kimi_code_cli",
        (ModelFamily.KIMI,),
        {},
    )
    router = ModelRouter(
        adapters={
            "agy_cli": critic_adapter,
            "kimi_code_cli": kimi_adapter,
            "kimi_platform_api": kimi_adapter,
        },
        repo_root=REPO_ROOT,
    )

    def _stage4_hook(ledger: CaseLedger, _router: ModelRouter, _bundle: dict[str, Any]) -> CaseLedger:
        # Reference exact verbatim sentence extracted from clinic_note.md in the plain folder
        verbatim = "Patient is clinically stable on maintenance therapy with ECOG performance status 1."
        ref = SentenceRef(
            doc_id="clinic_note_md",
            sentence_ids=[1],
            provenance="CLINICAL_RECORD",
            hydrated_verbatim=verbatim,
        )
        hyp = FrontierHypothesis(
            hypothesis_id="H1_BIOMARKER_REVIEW",
            lane="LANE1_SOC_AUDIT",
            title="Discuss maintenance therapy monitoring and KRAS G12D trial options with oncology team",
            summary=(
                "Clinical records show stable status on maintenance therapy with KRAS p.Gly12Asp detected; "
                "consider asking the care team about biomarker-matched trial eligibility at routine review."
            ),
            epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
            access_tier=AccessTier.T1_ON_LABEL_SOC,
            evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
            target_channel="CHANNEL_A_CLINICAL",
            proposing_model_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
            consensus_status="CONSENSUS_MULTI_FAMILY",
            caveat_number_one="Discuss any additional testing or trials with the treating oncologist before acting.",
            sentence_refs=[ref],
        )
        triage = [
            TriageDecision(
                finding_id="H1_BIOMARKER_REVIEW",
                evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
                disposition="ARCHIVE_ONLY",
                rationale="Private case local archive.",
            )
        ]
        return ledger.model_copy(
            update={
                "actionable_hypotheses": [hyp],
                "triage_decisions": triage,
            }
        )

    result = run_pipeline(
        folder_path=folder,
        runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
        router=router,
        hooks=PipelineHooks(stage4_ideation=_stage4_hook),
    )

    assert result.status == "COMPLETED", f"Full folder pipeline failed: {result.error_message}"
    assert result.case_id == "pine-valley-patient"
    assert result.policy_mode == CasePolicyMode.PRIVATE_CASE
    assert result.preflight_passed is True
    assert result.blind_critic_verdict == "PASS"
    assert len(critic_adapter.calls) == 1  # Stage 6C blind critic ran with disjoint Claude family!

    final_dir = Path(result.final_dir or "")
    assert final_dir.is_dir()
    # Verify real Channel A, B, C Markdown + PDF deliverables exist and SHA256SUMS passes!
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
        assert (final_dir / fname).is_file(), f"Missing final deliverable {fname}"

    sha_ok, sha_errs = verify_sha256sums(final_dir)
    assert sha_ok, f"SHA256SUMS verification failed: {sha_errs}"

    sealed_ledger = CaseLedger.model_validate_json((final_dir / "case_ledger.json").read_text(encoding="utf-8"))
    assert len(sealed_ledger.medications) == 2
    assert len(sealed_ledger.lab_audits) >= 3
    assert any(v.gene == "KRAS" for v in sealed_ledger.verified_variants)
    assert result.ingestion_summary["pdfs_extracted"] == 2
    assert result.ingestion_summary["lab_rows_loaded"] == 4


# ---------------------------------------------------------------------------
# 4. Website URLs (Triangle Open Data + General HTML) & join.txt (Local + Remote)
# ---------------------------------------------------------------------------


def test_run_pipeline_website_urls_triangle_and_general_html_ingest_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    synthetic_key = "demo_tri_pipeline_key_778899"
    seen_requests: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, str(request.url), {k.lower(): v for k, v in request.headers.items()}))
        url_str = str(request.url)
        if url_str == "https://app.trianglehealth.com/api/research/v1/agent-door/pages/oak-ridge-demo":
            return httpx.Response(
                200,
                json={
                    "page": {"slug": "oak-ridge-demo"},
                    "brief": {
                        "question": "Which IDH-mutant trials are actively recruiting?",
                        "conditions": [{"text": "Grade 2 IDH-mutant astrocytoma"}],
                        "medications": [{"name": "Vorasidenib", "dose": "40 mg daily", "status": "ACTIVE"}],
                        "results": [
                            {"name": "ALT", "unit": "U/L", "points": [{"at": "2026-05-01", "value": "29", "number": 29}]}
                        ],
                    },
                },
            )
        if url_str == "https://www.trianglehealth.com/opendata/oak-ridge-demo":
            return httpx.Response(
                200,
                text="<html><head><title>Oak Ridge</title></head><body><p>Public case board overview.</p></body></html>",
                headers={"Content-Type": "text/html"},
            )
        if url_str == "https://clinic.example.org/cases/meadow-view":
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>Meadow View</title></head>"
                    "<body><p>General HTML case summary text.</p>"
                    '<a href="/cases/meadow-view/labs.csv">Labs CSV</a></body></html>'
                ),
                headers={"Content-Type": "text/html"},
            )
        if url_str == "https://clinic.example.org/cases/meadow-view/labs.csv":
            return httpx.Response(
                200,
                text="date,test,value,unit\n2026-07-10,AST,33,U/L\n",
                headers={"Content-Type": "text/csv"},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)

    # A. Triangle Open Data URL: safely retrieves TRIANGLE_API_KEY via CredentialStore, never leaks it!
    with patch.object(CredentialStore, "get_key", return_value=synthetic_key) as mock_get_key:
        res_tri = run_pipeline(
            source_url="https://www.trianglehealth.com/opendata/oak-ridge-demo",
            page_code="OAK-99",
            ingest_only=True,
            http_transport=transport,
            runs_dir=tmp_path / "runs_web",
        )
    mock_get_key.assert_called_once_with("TRIANGLE_API_KEY")
    assert res_tri.status == "COMPLETED"
    assert res_tri.case_id == "oak-ridge-demo"
    assert res_tri.policy_mode == CasePolicyMode.OPEN_BOARD_CASE
    assert res_tri.ingestion_summary["lab_rows_loaded"] >= 1
    assert res_tri.ingestion_summary["medications_loaded"] == 1
    assert res_tri.ingestion_summary["web_pages_fetched"] >= 2
    assert res_tri.ingestion_summary["untrusted_web_sources_count"] == 1
    assert res_tri.ingestion_summary["primary_condition"] == "Grade 2 IDH-mutant astrocytoma"
    # Verify staged downloads landed inside runs/<case_id>/ingested_source
    assert (Path(res_tri.run_dir) / "ingested_source").is_dir()
    # Verify secret key NEVER leaked into PipelineResult or persisted ingestion_summary.json
    assert synthetic_key not in json.dumps(res_tri.model_dump(mode="json"))
    summary_text = (Path(res_tri.run_dir) / "state" / "ingestion_summary.json").read_text(encoding="utf-8")
    assert synthetic_key not in summary_text
    # Verify GET-only & Authorization sent ONLY to Triangle Agent Door
    assert all(m == "GET" for m, _, _ in seen_requests)
    agent_door_reqs = [h for _, u, h in seen_requests if "agent-door" in u]
    assert len(agent_door_reqs) == 1
    assert agent_door_reqs[0].get("authorization") == f"Bearer {synthetic_key}"
    assert agent_door_reqs[0].get("x-page-code") == "OAK-99"

    # B. General non-Triangle HTML page: must NOT even look up TRIANGLE_API_KEY!
    seen_requests.clear()
    with patch.object(CredentialStore, "get_key", side_effect=AssertionError("Must not query TRIANGLE_API_KEY for non-Triangle URL!")):
        res_gen = run_pipeline(
            source_url="https://clinic.example.org/cases/meadow-view",
            ingest_only=True,
            http_transport=transport,
            runs_dir=tmp_path / "runs_web",
        )
    assert res_gen.status == "COMPLETED"
    assert res_gen.case_id == "meadow-view"
    assert res_gen.policy_mode == CasePolicyMode.OPEN_BOARD_CASE
    assert res_gen.ingestion_summary["lab_rows_loaded"] == 1
    assert res_gen.ingestion_summary["web_pages_fetched"] == 2
    assert res_gen.ingestion_summary["untrusted_web_sources_count"] == 1
    assert (Path(res_gen.run_dir) / "ingested_source").is_dir()


def test_run_pipeline_join_txt_local_and_remote_ingest_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")

    # A. Local join.txt pointing at local folder + local file (PRIVATE_CASE)
    case_root = tmp_path / "local-join-root"
    rec_dir = case_root / "records"
    rec_dir.mkdir(parents=True)
    (rec_dir / "labs.csv").write_text(
        "date,test,value,unit\n2026-08-12,Sodium,140,mmol/L\n2026-08-12,Potassium,4.2,mmol/L\n",
        encoding="utf-8",
    )
    (case_root / "extra_note.txt").write_text("Prior surgical resection complete; margins negative.", encoding="utf-8")
    local_join = case_root / "join.txt"
    local_join.write_text(
        "case_id: birch-creek-local\n"
        "question: What surveillance schedule is appropriate?\n"
        "policy: PRIVATE_CASE\n"
        "folder: ./records\n"
        "file: extra_note.txt\n",
        encoding="utf-8",
    )

    res_local = run_pipeline(
        join_txt_path=local_join,
        ingest_only=True,
        runs_dir=tmp_path / "runs_join",
    )
    assert res_local.status == "COMPLETED"
    assert res_local.case_id == "birch-creek-local"
    assert res_local.policy_mode == CasePolicyMode.PRIVATE_CASE
    assert res_local.ingestion_summary["source_kind"] == "join_txt"
    assert res_local.ingestion_summary["lab_rows_loaded"] == 2
    assert res_local.ingestion_summary["lab_analytes_harmonized"] == 2
    assert res_local.ingestion_summary["patient_question"] == "What surveillance schedule is appropriate?"
    assert res_local.ingestion_summary["untrusted_web_sources_count"] == 0

    # B. Remote join.txt URL referencing a public data CSV + shell command (must ignore command & quarantine notes)
    remote_join_text = (
        "case_id: aspen-remote-case\n"
        "question: Which second-line therapies merit discussion?\n"
        "```bash\n"
        "rm -rf /should_never_run\n"
        "```\n"
        "data_url: https://data.example.org/aspen/labs.csv\n"
    )

    def remote_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u == "https://board.example.org/cases/aspen/join.txt":
            return httpx.Response(200, text=remote_join_text, headers={"Content-Type": "text/plain"})
        if u == "https://data.example.org/aspen/labs.csv":
            return httpx.Response(
                200,
                text="date,test,value,unit\n2026-09-01,LDH,215,U/L\n",
                headers={"Content-Type": "text/csv"},
            )
        return httpx.Response(404)

    res_remote = run_pipeline(
        join_txt_path="https://board.example.org/cases/aspen/join.txt",
        ingest_only=True,
        http_transport=httpx.MockTransport(remote_handler),
        runs_dir=tmp_path / "runs_join",
    )
    assert res_remote.status == "COMPLETED"
    assert res_remote.case_id == "aspen-remote-case"
    assert res_remote.policy_mode == CasePolicyMode.OPEN_BOARD_CASE
    assert res_remote.ingestion_summary["source_kind"] == "join_txt"
    assert res_remote.ingestion_summary["lab_rows_loaded"] == 1
    assert res_remote.ingestion_summary["web_pages_fetched"] == 2
    assert res_remote.ingestion_summary["untrusted_web_sources_count"] >= 1
    assert any("shell command" in w.lower() for w in res_remote.ingestion_summary["warnings"])


# ---------------------------------------------------------------------------
# 5. Stage 1 Ingest Unit Verification (`untrusted_web_sources`, `join_txt_notes`, `clinical_docs`, `primary_condition`)
# ---------------------------------------------------------------------------


def test_stage1_ingest_indexes_web_sources_join_notes_clinical_docs_and_condition() -> None:
    ctx = _PipelineRuntimeContext()
    bundle: dict[str, Any] = {
        "primary_condition": "Stage IIIB EGFR-mutant lung adenocarcinoma",
        "clinical_docs": [
            {"doc_id": "dict_doc", "text": "EGFR exon 19 deletion confirmed.", "provenance": "CLINICAL_RECORD"},
            ("tuple_doc", "Brain MRI negative for metastatic disease.", "DONOR_VERIFIED_UPDATE"),
        ],
        "untrusted_web_sources": [
            {
                "source_id": "web_demo",
                "url": "https://example.org/case",
                "raw_text": "Public web page narrative.",
                "safe_text": "<<<UNTRUSTED_SOURCE source=\"WEB_PAGE:https://example.org/case\">>>\nPublic web page narrative.\n<<<END_UNTRUSTED_SOURCE>>>",
            }
        ],
        "join_txt_notes": "<<<UNTRUSTED_SOURCE source=\"JOIN_TXT:https://example.org/join.txt\">>>\nRemote join notes.\n<<<END_UNTRUSTED_SOURCE>>>",
    }

    ledger = _run_default_stage1_ingest(
        {},
        bundle,
        ctx,
        case_id="stage1-unit-case",
        policy_mode=CasePolicyMode.OPEN_BOARD_CASE,
        compute_backend=ComputeBackend.LOCAL,
        oncology_cfg_path=REPO_ROOT / "config" / "oncology_multiomic.yaml",
    )

    assert ledger.case_id == "stage1-unit-case"
    assert ctx.primary_condition == "Stage IIIB EGFR-mutant lung adenocarcinoma"
    assert len(ctx.untrusted_comments) == 2
    assert any("WEB_PAGE:" in c for c in ctx.untrusted_comments)
    assert any("JOIN_TXT:" in c for c in ctx.untrusted_comments)

    by_id = {doc_id: (txt, prov) for doc_id, txt, prov in ctx.clinical_docs}
    assert by_id["dict_doc"] == ("EGFR exon 19 deletion confirmed.", "CLINICAL_RECORD")
    assert by_id["tuple_doc"] == ("Brain MRI negative for metastatic disease.", "DONOR_VERIFIED_UPDATE")
    assert by_id["web_demo"] == ("Public web page narrative.", "THIRD_PARTY_AGENT_COMMENT")
    assert by_id["join_txt_notes"] == ("Remote join notes.", "THIRD_PARTY_AGENT_COMMENT")


# ---------------------------------------------------------------------------
# 6. CLI `harness run` With No Source -> Exit Code 2 + Plain-English Hint
# ---------------------------------------------------------------------------


def test_cli_run_no_source_exits_2_with_plain_english_hint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_main(["run"])
    assert rc == 2
    captured = capsys.readouterr()
    err = captured.err
    assert "folder" in err.lower()
    assert "url" in err.lower() or "website" in err.lower()
    assert "join.txt" in err
    assert "--ingest-only" in err


# ---------------------------------------------------------------------------
# 7. CLI `harness case-query` on Plain Patient Folder (No `case_baseline.json`)
# ---------------------------------------------------------------------------


def test_cli_case_query_plain_patient_folder_lab_summary_and_list_tables(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plain_dir = tmp_path / "plain-patient-records"
    plain_dir.mkdir()
    _write_pdf(plain_dir / "discharge_summary.pdf", ["Discharge summary: recovering well post-resection."])
    (plain_dir / "blood_tests.csv").write_text(
        "date,analyte,result,units,flag,ref_low,ref_high,facility\n"
        "2026-02-01,ALT (SGPT),48,U/L,H,7,40,Clinic A\n"
        "2026-05-15,ALT,26,U/L,,7,40,Clinic A\n"
        "2026-05-15,Creatinine,0.9,mg/dL,,0.6,1.2,Clinic A\n",
        encoding="utf-8",
    )

    # 1. Unfiltered lab_summary works cleanly without case_baseline.json
    rc_all = cli_main(["case-query", "--dataset", str(plain_dir), "--action", "lab_summary"])
    assert rc_all == 0
    lab_all = json.loads(capsys.readouterr().out)
    assert lab_all["action"] == "lab_summary"
    assert lab_all.get("error") is None
    assert lab_all["source_mode"] == "universal_folder_fallback"
    assert lab_all["total_points_in_case"] == 3
    assert lab_all["harmonized_analyte_count"] == 2
    analyte_names = {row["name"] for row in lab_all["key_and_flagged_analytes"]}
    assert {"ALT", "Creatinine"}.issubset(analyte_names)

    # 2. Filtered lab_summary --query ALT harmonizes "ALT (SGPT)" + "ALT"
    rc_alt = cli_main(["case-query", "--dataset", str(plain_dir), "--action", "lab_summary", "--query", "ALT"])
    assert rc_alt == 0
    lab_alt = json.loads(capsys.readouterr().out)
    merged = lab_alt["merged_across_matched_series"]
    assert merged is not None
    assert merged["canonical_name"] == "ALT"
    assert merged["n_unique_draws"] == 2
    assert merged["full_range"] == "26-48"

    # 3. list_tables falls back cleanly to listing files in plain patient folder
    rc_lt = cli_main(["case-query", "--dataset", str(plain_dir), "--action", "list_tables"])
    assert rc_lt == 0
    lt_out = json.loads(capsys.readouterr().out)
    assert lt_out["action"] == "list_tables"
    assert lt_out["source_mode"] == "universal_folder_fallback"
    assert lt_out["count"] == 2
    listed_names = {t["filename"] for t in lt_out["tables"]}
    assert {"blood_tests.csv", "discharge_summary.pdf"} == listed_names


# ---------------------------------------------------------------------------
# 8. Zero-Leak Hygiene Across Modified Files
# ---------------------------------------------------------------------------


def test_modified_files_have_zero_leaks() -> None:
    leaks = scan_workspace_for_leaks(
        REPO_ROOT,
        include_paths=[
            "src/patient_harness/pipeline.py",
            "src/patient_harness/cli.py",
            "README.md",
            "tests/test_cli_universal_run.py",
        ],
        check_paths=True,
    )
    assert leaks == []


def test_cli_regressions_vc28_vc29_vc37_bc05_bm01_and_openai_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess
    from patient_harness import cli as cli_mod
    from patient_harness.core.credentials import CredentialStore

    # VC-28: non-finite floats rejected, value_num string fallback, performing_lab preserved
    series = cli_mod._raw_labs_to_series_list(
        [
            {
                "test_name": "ALT",
                "unit": "U/L",
                "performing_lab": "Mayo Lab",
                "draw_date": "2026-01-01",
                "value": "",
                "value_num": 42.5,
                "ref_low": float("nan"),
                "ref_high": float("inf"),
            }
        ]
    )
    assert len(series) == 1
    assert series[0]["performing_lab"] == "Mayo Lab"
    pt = series[0]["points"][0]
    assert pt["value"] == "42.5"
    assert pt["low"] is None
    assert pt["high"] is None

    # VC-29: gnomAD JSON with "data": null does not crash
    gnomad_dir = tmp_path / "ds" / "bio_cache" / "gnomad"
    gnomad_dir.mkdir(parents=True)
    (gnomad_dir / "brca1_var.json").write_text(
        json.dumps({"data": None, "variant_id": "17-43091983-A-G", "exome": {"ac": 1, "an": 100}}),
        encoding="utf-8",
    )
    def _safe_file(root: Path, *parts: str) -> Path | None:
        p = root.joinpath(*parts)
        return p if p.is_file() else None

    g_recs, _ = cli_mod._load_scoped_bio_cache_for_gene(tmp_path / "ds", "BRCA1", _safe_file)
    assert len(g_recs) == 1
    assert g_recs[0]["variant_id"] == "17-43091983-A-G"

    # VC-37: --runs-dir accepted on mistakes & export-vf-fixture; TimeoutExpired returns exit 1
    parser = cli_mod.build_parser()
    ns_m = parser.parse_args(["mistakes", "--case-id", "c1", "--runs-dir", str(tmp_path)])
    assert ns_m.runs_dir == str(tmp_path)
    ns_e = parser.parse_args(["export-vf-fixture", "ev1", "--case-id", "c1", "--runs-dir", str(tmp_path)])
    assert ns_e.runs_dir == str(tmp_path)

    def raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=600)

    monkeypatch.setattr(cli_mod.subprocess, "run", raise_timeout)
    monkeypatch.setattr(cli_mod, "scan_workspace_for_leaks", lambda *a, **k: [])
    monkeypatch.setattr(cli_mod, "scan_git_history_for_leaks", lambda *a, **k: [])
    assert cli_mod.main(["verify", "--root", str(tmp_path), "--json"]) == 1
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["passed"] is False
    assert v_out["pytest_returncode"] == 1

    # BM-01 CLI side: allow_abbrev=False rejects abbreviated flags on bio-query / case-query
    with pytest.raises(SystemExit):
        parser.parse_args(["bio-query", "--sou", "pubmed", "--qu", "EGFR"])
    with pytest.raises(SystemExit):
        parser.parse_args(["case-query", "--dat", str(tmp_path), "--act", "list_tables"])

    # BC-05: _cmd_bench_report forwards benchmark_name & trap_headers for sibling gold_rubric.json
    bench_dir = tmp_path / "amber_cove_cedar"
    res_dir = bench_dir / "results"
    res_dir.mkdir(parents=True)
    custom_headers = [f"T{i}" for i in range(1, 9)]
    (bench_dir / "gold_rubric.json").write_text(json.dumps({"trap_headers": custom_headers}), encoding="utf-8")
    captured_report_kwargs: dict[str, Any] = {}

    class _FakeReportMod:
        @staticmethod
        def write_leaderboard_reports(
            results_dir: Any,
            *,
            out_md: Any = None,
            out_json: Any = None,
            benchmark_name: str = "kind-fern-shore",
            trap_headers: Any = None,
        ) -> tuple[dict[str, Any], str]:
            captured_report_kwargs["benchmark_name"] = benchmark_name
            captured_report_kwargs["trap_headers"] = trap_headers
            return {"benchmark": benchmark_name}, "# ok\n"

    monkeypatch.setattr(cli_mod, "_import_benchmark_module", lambda *a, **k: _FakeReportMod)
    assert cli_mod.main(["bench", "report", "--results-dir", str(res_dir), "--json"]) == 0
    capsys.readouterr()
    assert captured_report_kwargs["benchmark_name"] == "amber-cove-cedar"
    assert captured_report_kwargs["trap_headers"] == custom_headers

    # _smoke_test_bio_keys: reads OPENAI_BASE_URL from CredentialStore, rejects non-HTTPS non-loopback, strips /chat/completions
    import httpx
    from patient_harness.bio_apis import rate_limiter as rl_mod

    class _NoopBioClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.delenv("NO_NETWORK", raising=False)
    monkeypatch.setattr(rl_mod, "BioApiClient", _NoopBioClient)
    seen_urls: list[str] = []
    real_client_cls = httpx.Client

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(
            lambda req: (seen_urls.append(str(req.url)), httpx.Response(200, json={"data": []}))[1]
        )
        return real_client_cls(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", fake_client)

    store_bad = CredentialStore(
        project_env_path=tmp_path / "p1.env",
        vault_path=tmp_path / "v1.env",
        home_env_path=tmp_path / "h1.env",
        environ={"OPENAI_API_KEY": "sk-" + "test1234567890", "OPENAI_BASE_URL": "http://remote.example.com/v1"},
    )
    rows_bad = cli_mod._smoke_test_bio_keys(store_bad)
    oa_bad = next(r for r in rows_bad if r["key_name"] == "OPENAI_API_KEY")
    assert oa_bad["status"] == "ERROR"
    assert "non-HTTPS" in oa_bad["detail"]

    store_ok = CredentialStore(
        project_env_path=tmp_path / "p2.env",
        vault_path=tmp_path / "v2.env",
        home_env_path=tmp_path / "h2.env",
        environ={
            "OPENAI_API_KEY": "sk-" + "test1234567890",
            "OPENAI_BASE_URL": "https://proxy.example.com/v1/chat/completions",
        },
    )
    rows_ok = cli_mod._smoke_test_bio_keys(store_ok)
    oa_ok = next(r for r in rows_ok if r["key_name"] == "OPENAI_API_KEY")
    assert oa_ok["status"] == "OK"
    assert seen_urls[0] == "https://proxy.example.com/v1/models"
