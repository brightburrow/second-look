"""Offline regression tests for Phase 2 Stage 1B (Scanned-PDF OCR) & Stage 6B (Clean-Room Re-Computation).

100% offline (`NO_NETWORK=1`), 100% case-agnostic, zero live API calls, zero secrets/leaks.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
import subprocess
from typing import Any

from PIL import Image, ImageDraw
from pydantic import ValidationError
import pytest

from patient_harness.bio_apis.literature_and_fda import audit_faers_panel
from patient_harness.forensics.lab_forensics import run_lab_forensics
from patient_harness.gates.pharmacology_gate import compute_0atp_occupancy_upper_bound
from patient_harness.grounding.sentence_index import SentenceIndex
from patient_harness.ingest.clinical_folder_adapter import (
    extract_pdf_with_density,
    ingest_clinical_folder,
)
from patient_harness.ingest.lab_normalizer import LabNormalizer
from patient_harness.ingest.pdf_ocr import (
    TESSERACT_INSTALL_WARNING,
    PdfOcrResult,
    run_pdf_ocr,
)
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    ModelFamily,
    PatientSafetyProfile,
    PharmacologyGateResult,
    PreflightReport,
    SentenceRef,
)
from patient_harness.verifiers.cleanroom_recompute import (
    CleanRoomCheckItem,
    CleanRoomReport,
    compute_rel_diff,
    run_cleanroom_recomputation,
)


# ---------------------------------------------------------------------------
# Helpers: Offline PDF & CaseLedger builders
# ---------------------------------------------------------------------------


def _import_pymupdf() -> Any:
    try:
        import pymupdf as _pdf_mod  # type: ignore[import-untyped]
    except ImportError:
        import fitz as _pdf_mod  # type: ignore[import-untyped]
    return _pdf_mod


def _write_text_pdf(path: Path, page_texts: list[str]) -> Path:
    pdf_mod = _import_pymupdf()
    doc = pdf_mod.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def _write_scanned_image_pdf(path: Path, page_labels: list[str], tmp_dir: Path) -> Path:
    """Create a genuine image-only PDF (0 embedded text characters) using Pillow + PyMuPDF."""
    pdf_mod = _import_pymupdf()
    doc = pdf_mod.open()
    for idx, label in enumerate(page_labels, start=1):
        img = Image.new("RGB", (800, 300), "white")
        draw = ImageDraw.Draw(img)
        draw.rectangle([(20, 20), (780, 280)], outline="black", width=2)
        draw.text((40, 80), label, fill="black")
        img_path = tmp_dir / f"_scan_src_p{idx}.png"
        img.save(img_path)

        page = doc.new_page(width=612, height=792)
        page.insert_image(page.rect, filename=str(img_path))
    doc.save(path)
    doc.close()
    return path


def _build_clean_case_fixtures() -> tuple[CaseLedger, Any, list[Any]]:
    """Construct a case-agnostic valid CaseLedger + raw NormalizedLabBundle + audited FAERS panel."""
    normalizer = LabNormalizer()
    raw_labs = [
        {"test_name": "ALT", "date": "2025-02-10", "value": "32", "unit": "U/L"},
        {"test_name": "ALT (SGPT)", "date": "2025-05-14", "value": "148 H", "unit": "IU/L"},
        {"test_name": "ALT", "date": "2025-09-20", "value": "40", "unit": "U/L"},
        {"test_name": "ALT", "date": "2026-01-15", "value": "52 H", "unit": "U/L"},
        {"test_name": "ALT", "date": "2026-04-18", "value": "38", "unit": "U/L"},
        {"test_name": "ALT", "date": "2026-08-22", "value": "29", "unit": "U/L"},
        {"test_name": "ALT", "date": "2026-11-05", "value": "24", "unit": "U/L"},
        {"test_name": "Hemoglobin", "date": "2026-01-15", "value": "13.6", "unit": "g/dL"},
        {"test_name": "Hemoglobin", "date": "2026-08-22", "value": "14.4", "unit": "g/dL"},
    ]
    norm_bundle = normalizer.normalize_records(raw_labs)
    lab_report = run_lab_forensics(norm_bundle)

    faers_inputs = [
        {"preferred_term": "Alanine aminotransferase increased", "a": 120, "b": 880, "c": 500, "d": 99500},
        {"preferred_term": "Fatigue", "a": 30, "b": 970, "c": 2200, "d": 97800},
        {"preferred_term": "Headache", "a": 14, "b": 986, "c": 1600, "d": 98400},
        {"preferred_term": "Nausea", "a": 9, "b": 991, "c": 1400, "d": 98600},
    ]
    audited_faers = audit_faers_panel(faers_inputs, alpha=0.05)

    ref = SentenceRef(doc_id="fda_label_01", sentence_ids=[1], provenance="BIO_API_GROUNDED")
    cmax_u = 240.0
    potency = 40.0
    occ_est = compute_0atp_occupancy_upper_bound(cmax_u, potency)

    gate_primary = PharmacologyGateResult(
        candidate_name="compound-alpha",
        modality="small_molecule",
        mw_g_mol=450.0,
        fu_primary=0.05,
        fu_source_ref=ref,
        cmax_u_nm=cmax_u,
        potency_nm=potency,
        assay_platform="cellular_ic50",
        cmax_u_to_potency_ratio=cmax_u / potency,
        occ_0atp_upper_bound_pct=occ_est.occ_0atp_upper_bound_pct,
        cns_kpuu_brain=0.45,
        zero_inference_ae_compliant=True,
        verdict="PASS",
    )

    comp_a = PharmacologyGateResult(
        candidate_name="combo-part-a",
        modality="small_molecule",
        mw_g_mol=400.0,
        fu_primary=0.10,
        fu_source_ref=ref,
        cmax_u_nm=150.0,
        potency_nm=50.0,
        assay_platform="cellular_ic50",
        cmax_u_to_potency_ratio=3.0,
        cns_kpuu_brain=0.5,
        zero_inference_ae_compliant=True,
        verdict="PASS",
    )
    comp_b = PharmacologyGateResult(
        candidate_name="combo-part-b",
        modality="biologic_mab_adc",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        zero_inference_ae_compliant=True,
        verdict="PASS",
    )
    gate_combo = PharmacologyGateResult(
        candidate_name="combo-regimen-ab",
        modality="combination",
        component_gates=[comp_a, comp_b],
        zero_inference_ae_compliant=True,
        verdict="PASS",
    )

    hyp_1 = FrontierHypothesis(
        hypothesis_id="HYP_01",
        lane="LANE1_SOC_AUDIT",
        title="Standard targeted therapy exposure verification",
        summary="Unbound Cmax exceeds cellular potency by 6.0x.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
        consensus_status="CONSENSUS_MULTI_FAMILY",
        pharmacology_gate=gate_primary,
        caveat_number_one="Monitor transaminases per label schedule.",
        sentence_refs=[ref],
    )
    hyp_2 = FrontierHypothesis(
        hypothesis_id="HYP_02",
        lane="LANE2_TRIAL_REPURPOSING",
        title="Combination contingency regimen audit",
        summary="Component gates independently audited.",
        epistemic_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        access_tier=AccessTier.T3_RECRUITING_TRIAL,
        evidence_stratum=EvidenceStratum.E2_HUMAN_TRIAL_OR_CASE_SIGNAL,
        target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        pharmacology_gate=gate_combo,
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="Archival IHC target confirmation",
            turnaround_days=7,
            sample_source="archival_ffpe",
            numeric_kill_switch="Abort if H-score < 50.",
        ),
        caveat_number_one="Combination toxicity requires Phase 1 dosing confirmation.",
        sentence_refs=[ref],
    )

    manifest = CoverageManifest(
        case_id="synthetic-cleanroom-01",
        captured_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        docs_total=4,
        docs_extracted=4,
        docs_ocr_fallback=0,
        tables_total=3,
        tables_downloaded=2,
        tables_413_capped=["huge_pileup_table"],
        raw_archives_md5_verified={
            "somatic.vcf": "PASS",
            "corrupted_export.txt": "FAIL",
        },
        fallback_mappings={"huge_pileup_table": "server_size_cap_413:raw_archive_fallback"},
        modalities_present=["clinical_pdf", "tabular_labs_or_clinical"],
        modalities_absent=[],
        unread_items=["checksum_fail:corrupted_export.txt"],
    )

    ledger = CaseLedger(
        case_id="synthetic-cleanroom-01",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Are current exposure ratios and lab trends verified?",
        coverage_manifest=manifest,
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="50-59"),
        lab_audits=lab_report.lab_audits,
        actionable_hypotheses=[hyp_1, hyp_2],
    )
    return ledger, norm_bundle, audited_faers


# ---------------------------------------------------------------------------
# Stage 1B Tests: Automatic Scanned-PDF OCR + clinical_folder_adapter wiring
# ---------------------------------------------------------------------------


def test_scanned_image_only_pdf_auto_ocr_via_custom_backend_and_folder_indexing(tmp_path: Path) -> None:
    """Scanned image-only PDF -> detected sparse -> OCR'd via injectable backend -> indexed cleanly."""
    case_dir = tmp_path / "case_ocr"
    case_dir.mkdir()
    src_img_dir = tmp_path / "img_staging"
    src_img_dir.mkdir()

    # 1. Dense native PDF (should NOT trigger OCR even when enable_ocr=True)
    _write_text_pdf(
        case_dir / "dense_consult.pdf",
        [
            "ONCOLOGY CONSULTATION NOTE: Baseline clinical assessment is stable on current systemic regimen. "
            "Recent surveillance imaging confirms no new lesions and normal organ function.",
        ],
    )

    # 2. Scanned image-only 2-page PDF (0 embedded characters)
    scanned_pdf = _write_scanned_image_pdf(
        case_dir / "scanned_pathology.pdf",
        ["PAGE 1: SCANNED PATHOLOGY REPORT", "PAGE 2: MOLECULAR ADDENDUM"],
        src_img_dir,
    )

    # Verify raw embedded extraction sees 0 chars/page and flags sparse
    raw_text, raw_pages, raw_cpp, raw_ocr_req = extract_pdf_with_density(
        scanned_pdf, min_chars_per_page=50.0
    )
    assert raw_pages == 2
    assert raw_cpp == 0.0
    assert raw_text.strip() == ""
    assert raw_ocr_req is True

    # Injectable custom OCR backend verifying real rasterized PNG inputs and temp cleanup
    observed_calls: list[tuple[Path, int, tuple[int, int]]] = []
    ocr_pages = {
        1: (
            "SURGICAL PATHOLOGY REPORT: Resected frontal lobe lesion demonstrates grade 2 "
            "infiltrating glioma with preserved mismatch repair proteins."
        ),
        2: (
            "MOLECULAR ADDENDUM: Targeted NGS panel confirms canonical driver alteration at 31% VAF "
            "with microsatellite stability and low tumor mutational burden."
        ),
    }

    def fake_ocr_backend(png_path: Path, page_num: int) -> str:
        assert png_path.is_file()
        assert png_path.suffix == ".png"
        with Image.open(png_path) as im:
            dims = im.size
        assert dims[0] > 100 and dims[1] > 100
        observed_calls.append((png_path, page_num, dims))
        return ocr_pages[page_num]

    # Direct run_pdf_ocr check
    ocr_res = run_pdf_ocr(scanned_pdf, dpi=200, ocr_backend=fake_ocr_backend)
    assert isinstance(ocr_res, PdfOcrResult)
    assert ocr_res.page_count == 2
    assert ocr_res.ocr_attempted is True
    assert ocr_res.ocr_applied is True
    assert ocr_res.ocr_engine == "custom_backend"
    assert ocr_res.chars_per_page_after_ocr >= 50.0
    assert ocr_res.warnings == []
    assert "SURGICAL PATHOLOGY REPORT" in ocr_res.extracted_text
    assert "MOLECULAR ADDENDUM" in ocr_res.extracted_text
    assert [c[1] for c in observed_calls] == [1, 2]
    # Temporary PNG directory must be cleaned up automatically
    assert all(not png_p.exists() for png_p, _, _ in observed_calls)

    # extract_pdf_with_density with enable_ocr=True resolves sparse PDF automatically
    ocr_text, pages_after, cpp_after, ocr_req_after = extract_pdf_with_density(
        scanned_pdf,
        min_chars_per_page=50.0,
        enable_ocr=True,
        ocr_backend=fake_ocr_backend,
    )
    assert pages_after == 2
    assert cpp_after >= 50.0
    assert ocr_req_after is False
    assert "SURGICAL PATHOLOGY REPORT" in ocr_text

    # Full folder ingestion with enable_ocr=True only OCRs the sparse scanned PDF (not dense PDF!)
    observed_calls.clear()
    folder_res = ingest_clinical_folder(
        case_dir,
        case_id="ocr-case-01",
        min_chars_per_page=50.0,
        enable_ocr=True,
        ocr_backend=fake_ocr_backend,
    )
    assert len(observed_calls) == 2  # only the 2 pages of scanned_pathology.pdf
    by_rel = {d.rel_path: d for d in folder_res.documents}

    dense_doc = by_rel["dense_consult.pdf"]
    assert dense_doc.ocr_applied is False
    assert dense_doc.ocr_engine is None
    assert dense_doc.ocr_fallback_required is False

    scanned_doc = by_rel["scanned_pathology.pdf"]
    assert scanned_doc.ocr_applied is True
    assert scanned_doc.ocr_engine == "custom_backend"
    assert scanned_doc.ocr_fallback_required is False
    assert scanned_doc.chars_per_page >= 50.0
    assert "SURGICAL PATHOLOGY REPORT" in scanned_doc.text
    assert "MOLECULAR ADDENDUM" in scanned_doc.text

    assert folder_res.ocr_applied_files == ["scanned_pathology.pdf"]
    assert folder_res.ocr_fallback_files == []
    assert "scanned_pathology.pdf" in folder_res.ocr_results
    assert folder_res.coverage_manifest.docs_total == 2
    assert folder_res.coverage_manifest.docs_extracted == 2
    assert folder_res.coverage_manifest.docs_ocr_fallback == 0
    assert folder_res.coverage_manifest.fallback_mappings["scanned_pathology.pdf"].startswith(
        "ocr_applied:custom_backend:"
    )

    # Verify extracted OCR text indexes cleanly into SentenceIndex
    sidx = SentenceIndex()
    sidx.index_document(scanned_doc.doc_id, scanned_doc.text, provenance="CLINICAL_RECORD")
    assert sidx.has_document(scanned_doc.doc_id)
    hydrated = sidx.hydrate_ref(scanned_doc.doc_id, [1])
    assert "SURGICAL PATHOLOGY REPORT" in (hydrated.hydrated_verbatim or "")


def test_pdf_ocr_graceful_unavailable_fallback_when_tesseract_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When tesseract is absent and no custom backend is provided, returns engine='unavailable' + clear warning."""
    monkeypatch.setattr("patient_harness.ingest.pdf_ocr.shutil.which", lambda _cmd: None)

    case_dir = tmp_path / "case_no_tess"
    case_dir.mkdir()
    staging = tmp_path / "staging_no_tess"
    staging.mkdir()
    scanned_pdf = _write_scanned_image_pdf(
        case_dir / "scanned_fax.pdf", ["UNREADABLE FAX PAGE"], staging
    )

    ocr_res = run_pdf_ocr(scanned_pdf)
    assert ocr_res.page_count == 1
    assert ocr_res.ocr_attempted is True
    assert ocr_res.ocr_applied is False
    assert ocr_res.ocr_engine == "unavailable"
    assert ocr_res.extracted_text == ""
    assert ocr_res.chars_per_page_after_ocr == 0.0
    assert TESSERACT_INSTALL_WARNING in ocr_res.warnings

    folder_res = ingest_clinical_folder(
        case_dir, case_id="ocr-no-tess", min_chars_per_page=50.0, enable_ocr=True
    )
    doc = folder_res.documents[0]
    assert doc.ocr_applied is False
    assert doc.ocr_engine == "unavailable"
    assert doc.ocr_fallback_required is True
    assert TESSERACT_INSTALL_WARNING in doc.ocr_warnings
    assert folder_res.ocr_fallback_files == ["scanned_fax.pdf"]
    assert folder_res.ocr_applied_files == []
    assert folder_res.coverage_manifest.docs_ocr_fallback == 1
    assert any(TESSERACT_INSTALL_WARNING in w for w in folder_res.ocr_warnings)


def test_pdf_ocr_tesseract_cli_invocation_max_pages_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When tesseract is present, invokes exact CLI args, honors max_pages cap, and handles timeout cleanly."""
    staging = tmp_path / "staging_tess"
    staging.mkdir()
    pdf_3p = _write_scanned_image_pdf(
        tmp_path / "three_pages.pdf", ["P1", "P2", "P3"], staging
    )

    monkeypatch.setattr("patient_harness.ingest.pdf_ocr.shutil.which", lambda _cmd: "/usr/local/bin/tesseract")
    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        assert kwargs.get("timeout", 0) > 0
        assert Path(cmd[1]).is_file()
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="Tesseract extracted clinical note with complete numeric laboratory panel results.",
            stderr="",
        )

    monkeypatch.setattr("patient_harness.ingest.pdf_ocr.subprocess.run", fake_run)

    res = run_pdf_ocr(pdf_3p, dpi=150, max_pages=2, timeout_s=30.0)
    assert res.ocr_attempted is True
    assert res.ocr_applied is True
    assert res.ocr_engine == "tesseract"
    assert res.page_count == 3
    assert len(seen_cmds) == 2  # capped at max_pages=2
    for cmd in seen_cmds:
        assert cmd[0] == "tesseract"
        assert cmd[1].endswith(".png")
        assert cmd[2:] == ["stdout", "--psm", "3", "tsv"]
    assert any("max_pages=2" in w for w in res.warnings)

    # Timeout handling must fail gracefully with warning instead of crashing
    def timeout_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1.0))

    monkeypatch.setattr("patient_harness.ingest.pdf_ocr.subprocess.run", timeout_run)
    res_to = run_pdf_ocr(pdf_3p, dpi=150, max_pages=2, timeout_s=5.0)
    assert res_to.ocr_attempted is True
    assert res_to.ocr_applied is False
    assert res_to.ocr_engine == "tesseract"
    assert any("timed out" in w.lower() for w in res_to.warnings)


def test_clinical_folder_adapter_default_enable_ocr_false_preserves_backwards_compat(
    tmp_path: Path,
) -> None:
    """Default enable_ocr=False never calls ocr_backend and flags sparse PDFs identically to Phase 1."""
    case_dir = tmp_path / "case_compat"
    case_dir.mkdir()
    staging = tmp_path / "staging_compat"
    staging.mkdir()
    _write_scanned_image_pdf(case_dir / "blank_scan.pdf", ["FAX"], staging)

    called = False

    def spy_backend(_png: Path, _page: int) -> str:
        nonlocal called
        called = True
        return "should not run"

    res = ingest_clinical_folder(
        case_dir,
        case_id="compat-01",
        min_chars_per_page=50.0,
        ocr_backend=spy_backend,
    )
    assert called is False
    assert res.ocr_fallback_files == ["blank_scan.pdf"]
    assert res.coverage_manifest.docs_ocr_fallback == 1
    assert res.documents[0].ocr_fallback_required is True
    assert res.documents[0].ocr_applied is False


# ---------------------------------------------------------------------------
# Stage 6B Tests: Blind Clean-Room Re-Computation
# ---------------------------------------------------------------------------


def test_cleanroom_recomputation_passes_exact_pharmacology_labs_faers_and_coverage() -> None:
    """Exact pharmacology, multi-year lab audits, FAERS 2x2 PRR/ROR/BH-FDR, and manifest pass with <= 0.1% diff."""
    ledger, norm_bundle, audited_faers = _build_clean_case_fixtures()

    report = run_cleanroom_recomputation(
        ledger,
        normalized_labs=norm_bundle,
        audited_faers=audited_faers,
    )
    assert isinstance(report, CleanRoomReport)
    assert report.passed is True
    assert report.failed_checks == []
    assert report.tolerance == pytest.approx(0.001)
    assert report.max_rel_diff <= 0.001
    assert report.checks_run >= 20
    assert "PASSED" in report.summary

    # Verify exact parity with PreflightReport cleanroom validator in contracts.py
    pf = PreflightReport(
        run_id="run_cleanroom_ok",
        prose_number_audit_passed=True,
        quote_checks_passed=True,
        citation_doi_title_checks_passed=True,
        live_nct_checks_passed=True,
        zero_leak_secret_passed=True,
        cleanroom_max_rel_diff=report.max_rel_diff,
        blind_critic_family=ModelFamily.CLAUDE,
        blind_critic_verdict="PASS",
        passed=True,
    )
    assert pf.passed is True

    # Also verify normalized_labs accepts flat NormalizedLabRecord-like dict sequences
    flat_records: list[dict[str, Any]] = []
    for series in norm_bundle.series.values():
        for draw in series.draws:
            flat_records.append(
                {
                    "canonical_name": series.canonical_name,
                    "draw_date": draw.draw_date,
                    "value_num": draw.value_num,
                    "unit_canonical": draw.unit_canonical,
                }
            )
    report_flat = run_cleanroom_recomputation(
        ledger,
        normalized_labs=flat_records,
        audited_faers=[item.model_dump(mode="python") for item in audited_faers],
    )
    assert report_flat.passed is True
    assert report_flat.max_rel_diff <= 0.001


def test_cleanroom_fails_closed_on_0_5_percent_pharmacology_ratio_drift() -> None:
    """A 0.5% drift (0.005 > 0.001) in cmax_u_to_potency_ratio passes 1% schema check but FAILS Stage 6B."""
    ledger, norm_bundle, audited_faers = _build_clean_case_fixtures()

    # Inject 0.5% drift into primary gate ratio (6.0 -> 6.03; within contracts.py 1% validator, > 0.1% cleanroom!)
    gate = ledger.actionable_hypotheses[0].pharmacology_gate
    assert gate is not None
    drifted_gate = gate.model_copy(update={"cmax_u_to_potency_ratio": 6.0 * 1.005})
    # Confirm drifted_gate is still valid under contracts.py's 1% Pydantic check
    PharmacologyGateResult.model_validate(drifted_gate.model_dump())
    ledger.actionable_hypotheses[0].pharmacology_gate = drifted_gate

    report = run_cleanroom_recomputation(
        ledger,
        normalized_labs=norm_bundle,
        audited_faers=audited_faers,
    )
    assert report.passed is False
    assert report.max_rel_diff == pytest.approx(0.005, rel=1e-6)
    assert len(report.failed_checks) == 1
    fail = report.failed_checks[0]
    assert fail.category == "pharmacology"
    assert fail.metric == "cmax_u_to_potency_ratio"
    assert fail.reported_value == pytest.approx(6.03)
    assert fail.expected_value == pytest.approx(6.0)
    assert fail.rel_diff == pytest.approx(0.005, rel=1e-6)

    # PreflightReport MUST reject passed=True with this cleanroom_max_rel_diff!
    with pytest.raises(ValidationError, match="cleanroom drift exceeds 0.1%"):
        PreflightReport(
            run_id="run_cleanroom_drift",
            prose_number_audit_passed=True,
            quote_checks_passed=True,
            citation_doi_title_checks_passed=True,
            live_nct_checks_passed=True,
            zero_leak_secret_passed=True,
            cleanroom_max_rel_diff=report.max_rel_diff,
            blind_critic_family=ModelFamily.CLAUDE,
            blind_critic_verdict="PASS",
            passed=True,
        )

    # Also verify 0.5% drift inside nested combination component_gates fails closed
    ledger2, norm2, faers2 = _build_clean_case_fixtures()
    combo_gate = ledger2.actionable_hypotheses[1].pharmacology_gate
    assert combo_gate is not None
    combo_gate.component_gates[0].cmax_u_to_potency_ratio = 3.0 * 1.005
    report2 = run_cleanroom_recomputation(ledger2, normalized_labs=norm2, audited_faers=faers2)
    assert report2.passed is False
    assert report2.max_rel_diff == pytest.approx(0.005, rel=1e-6)
    assert any("combo-part-a" in fc.entity for fc in report2.failed_checks)


def test_cleanroom_fails_closed_on_0_5_percent_lab_range_drift_and_count_mismatch() -> None:
    """0.5% drift in yearly/all-time lab range or draw-count mismatch fails Stage 6B closed."""
    ledger, norm_bundle, audited_faers = _build_clean_case_fixtures()
    alt_audit = next(a for a in ledger.lab_audits if a.canonical_name == "ALT")

    # 1. Inject 0.5% drift into 2026 max_val (52.0 -> 52.26)
    alt_audit.by_year["2026"].max_val = 52.0 * 1.005
    report = run_cleanroom_recomputation(
        ledger, normalized_labs=norm_bundle, audited_faers=audited_faers
    )
    assert report.passed is False
    assert report.max_rel_diff == pytest.approx(0.005, rel=1e-6)
    assert any(
        fc.category == "lab_audit" and fc.entity == "ALT" and fc.metric == "year_2026_max"
        for fc in report.failed_checks
    )

    # 2. Inject 0.5% drift into all_time min_val (24.0 -> 23.88)
    ledger_b, norm_b, faers_b = _build_clean_case_fixtures()
    alt_b = next(a for a in ledger_b.lab_audits if a.canonical_name == "ALT")
    alt_b.sub_windows["all_time"].min_val = 24.0 * 0.995
    report_b = run_cleanroom_recomputation(
        ledger_b, normalized_labs=norm_b, audited_faers=faers_b
    )
    assert report_b.passed is False
    assert report_b.max_rel_diff == pytest.approx(0.005, rel=1e-6)
    assert any(
        fc.category == "lab_audit" and fc.metric == "all_time_min"
        for fc in report_b.failed_checks
    )

    # 3. Inject partial-year draw count mismatch (report n=3 instead of n=4 for 2026)
    ledger_c, norm_c, faers_c = _build_clean_case_fixtures()
    alt_c = next(a for a in ledger_c.lab_audits if a.canonical_name == "ALT")
    alt_c.by_year["2026"].count = 3
    report_c = run_cleanroom_recomputation(
        ledger_c, normalized_labs=norm_c, audited_faers=faers_c
    )
    assert report_c.passed is False
    assert any(fc.metric == "year_2026_count" for fc in report_c.failed_checks)

    # 4. Missing series in normalized_labs fails closed
    ledger_d, _, faers_d = _build_clean_case_fixtures()
    report_d = run_cleanroom_recomputation(ledger_d, normalized_labs={}, audited_faers=faers_d)
    assert report_d.passed is False
    assert any(fc.metric == "raw_series_present" for fc in report_d.failed_checks)


def test_cleanroom_fails_closed_on_faers_prr_ror_drift_and_bh_fdr_violations() -> None:
    """FAERS 0.5% PRR/ROR drift, out-of-bounds q, q < p, and non-monotonic BH-FDR all fail closed."""
    ledger, norm_bundle, audited_faers = _build_clean_case_fixtures()

    # 1. Inject 0.5% PRR drift
    drifted_prr = [item.model_copy() for item in audited_faers]
    assert drifted_prr[0].prr is not None
    drifted_prr[0].prr = drifted_prr[0].prr * 1.005
    rep_prr = run_cleanroom_recomputation(
        ledger, normalized_labs=norm_bundle, audited_faers=drifted_prr
    )
    assert rep_prr.passed is False
    assert rep_prr.max_rel_diff == pytest.approx(0.005, abs=1e-4)
    assert any(fc.category == "faers" and fc.metric == "prr" for fc in rep_prr.failed_checks)

    # 2. Inject 0.5% ROR drift
    drifted_ror = [item.model_copy() for item in audited_faers]
    assert drifted_ror[1].ror is not None
    drifted_ror[1].ror = drifted_ror[1].ror * 1.005
    rep_ror = run_cleanroom_recomputation(
        ledger, normalized_labs=norm_bundle, audited_faers=drifted_ror
    )
    assert rep_ror.passed is False
    assert rep_ror.max_rel_diff == pytest.approx(0.005, abs=1e-4)
    assert any(fc.category == "faers" and fc.metric == "ror" for fc in rep_ror.failed_checks)

    # 3. Inject BH-FDR non-monotonicity (smaller p has larger q than larger p)
    non_mono_dicts = [item.model_dump(mode="python") for item in audited_faers]
    non_mono_dicts[0]["bh_fdr"] = 0.95  # smallest p-value given largest q-value!
    rep_mono = run_cleanroom_recomputation(
        ledger, normalized_labs=norm_bundle, audited_faers=non_mono_dicts
    )
    assert rep_mono.passed is False
    assert any(fc.metric == "bh_fdr_monotonicity" for fc in rep_mono.failed_checks)

    # 4. Inject out-of-bounds bh_fdr > 1.0
    oob_dicts = [item.model_dump(mode="python") for item in audited_faers]
    oob_dicts[0]["bh_fdr"] = 1.25
    rep_oob = run_cleanroom_recomputation(
        ledger, normalized_labs=norm_bundle, audited_faers=oob_dicts
    )
    assert rep_oob.passed is False
    assert any(fc.metric == "bh_fdr_bounds" for fc in rep_oob.failed_checks)

    # 5. Inject bh_fdr < p_value (impossible under BH step-up)
    q_lt_p = [item.model_dump(mode="python") for item in audited_faers]
    q_lt_p[-1]["bh_fdr"] = max(0.0, q_lt_p[-1]["p_value"] * 0.5)
    rep_q_lt_p = run_cleanroom_recomputation(
        ledger, normalized_labs=norm_bundle, audited_faers=q_lt_p
    )
    assert rep_q_lt_p.passed is False
    assert any(fc.metric == "bh_fdr_ge_p_value" for fc in rep_q_lt_p.failed_checks)


def test_cleanroom_fails_closed_on_coverage_manifest_accounting_invariants() -> None:
    """Violating docs_extracted <= docs_total, tables_downloaded <= tables_total, or unaccounted checksum FAIL fails closed."""
    # 1. docs_extracted > docs_total (direct mutation bypassing creation validator)
    ledger1, norm1, faers1 = _build_clean_case_fixtures()
    ledger1.coverage_manifest.docs_extracted = ledger1.coverage_manifest.docs_total + 1
    rep1 = run_cleanroom_recomputation(ledger1, normalized_labs=norm1, audited_faers=faers1)
    assert rep1.passed is False
    assert any(fc.metric == "docs_extracted_le_docs_total" for fc in rep1.failed_checks)

    # 2. tables_downloaded > tables_total
    ledger2, norm2, faers2 = _build_clean_case_fixtures()
    ledger2.coverage_manifest.tables_downloaded = ledger2.coverage_manifest.tables_total + 2
    rep2 = run_cleanroom_recomputation(ledger2, normalized_labs=norm2, audited_faers=faers2)
    assert rep2.passed is False
    assert any(fc.metric == "tables_downloaded_le_tables_total" for fc in rep2.failed_checks)

    # 3. Unaccounted checksum failure (FAIL in raw_archives_md5_verified absent from unread_items & fallback_mappings)
    ledger3, norm3, faers3 = _build_clean_case_fixtures()
    ledger3.coverage_manifest.unread_items = []
    rep3 = run_cleanroom_recomputation(ledger3, normalized_labs=norm3, audited_faers=faers3)
    assert rep3.passed is False
    assert any(fc.metric == "checksum_failures_accounted" for fc in rep3.failed_checks)


def test_cleanroom_report_validator_and_rel_diff_edge_cases() -> None:
    """CleanRoomReport enforces fail-closed invariants and compute_rel_diff handles zeros safely."""
    assert compute_rel_diff(0.0, 0.0) == 0.0
    assert compute_rel_diff(0.5, 0.0) >= 1.0
    assert compute_rel_diff(10.05, 10.0) == pytest.approx(0.005)

    with pytest.raises(ValidationError, match="max_rel_diff"):
        CleanRoomReport(passed=True, max_rel_diff=0.005, tolerance=0.001, checks_run=1)

    failing_item = CleanRoomCheckItem(
        check_id="cr_0001",
        category="pharmacology",
        entity="HYP_01:drug",
        metric="cmax_u_to_potency_ratio",
        reported_value=2.01,
        expected_value=2.0,
        rel_diff=0.005,
        tolerance=0.001,
        passed=False,
        reason="0.5% drift",
    )
    with pytest.raises(ValidationError, match="failed_checks"):
        CleanRoomReport(
            passed=True,
            max_rel_diff=0.0,
            tolerance=0.001,
            checks_run=1,
            failed_checks=[failing_item],
        )
