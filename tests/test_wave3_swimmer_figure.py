"""Comprehensive offline tests for Wave 3A Master Oncology Swimmer Timeline (`build_swimmer_timeline_figure`).

Covers:
  1. Full 3-panel 300-DPI Master Swimmer Timeline (systemic lines + ongoing arrow + hold/restart +
     discontinuation/toxicity badges + RT courses + surgery/biopsy/molecular events + serial imaging
     response badges + adaptive biomarker trajectory with reference threshold & peak/latest callouts).
  2. Exact shared chronological x-axis alignment across all stacked panels.
  3. Programmatic pixel bounding-box visual hygiene audit (zero overlapping text/badge collisions,
     zero legend-title collisions, zero clipped margins across dense, sparse, and long-label cases).
  4. Flexible calling conventions: `CaseLedger` (with optional Wave 3A fields), raw folder/ingest
     dicts (DICOM YYYYMMDD, ISO timestamps, slash dates), raw `lesion_assessments` aggregation
     (RECIST 1.1, iRECIST iUPD/iCPD, RANO 2.0, Lugano Deauville), and `build_all_figures`.
  5. Sparse/minimal cases (treatments+scans without labs, treatments-only, scans-only, biomarker-only,
     single-date timeline), graceful empty handling (`None` + explicit metadata status + optional
     placeholder PNG), dirty data (`NaN`/`Inf`/reversed dates/zero biomarker values), and figure-leak safety.
  6. Deterministic rendering (`PYTHONHASHSEED=0` identical SHA-256 across fresh subprocesses),
     Agg `2^16 px` height cap stress test, and zero-leak hygiene.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import matplotlib.pyplot as plt
from PIL import Image
import pytest

from patient_harness.builders.figure_builder import (
    _create_swimmer_timeline_figure,
    _swimmer_bboxes_overlap,
    _swimmer_parse_date,
    _swimmer_sanitize_text,
    build_all_figures,
    build_faers_volcano_figure,
    build_lab_trajectory_figure,
    build_swimmer_timeline_figure,
)
from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.forensics.response_criteria import compute_serial_response_assessments
from patient_harness.schemas.contracts import (
    CaseLedger,
    CasePolicyMode,
    ClinicalFindingRecord,
    ComputeBackend,
    CoverageManifest,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    MedicationTimelineEntry,
    PathologySpecimenRecord,
    PatientSafetyProfile,
    RadiationCourseRecord,
    SentenceRef,
    SerialLesionRecord,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
REPO_ROOT = Path(__file__).resolve().parent.parent


def _assert_valid_300dpi_png(path: Path, *, min_bytes: int = 10_240) -> tuple[int, int]:
    """Assert file is a non-empty valid PNG (> min_bytes) with 300-DPI metadata."""
    assert path.is_file(), f"Expected PNG file at {path}"
    raw = path.read_bytes()
    assert raw.startswith(PNG_MAGIC), "File does not start with valid PNG header"
    assert len(raw) > min_bytes, f"PNG too small ({len(raw)} bytes <= {min_bytes})"
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        dpi = img.info.get("dpi", (0.0, 0.0))
        assert dpi[0] >= 299.0 and dpi[1] >= 299.0, f"Expected 300 DPI, got {dpi}"
        return img.size


def _assert_zero_panel_text_collisions(fig: plt.Figure) -> None:
    """Programmatically verify zero overlapping data text/badges and zero clipped right/top edges."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer=renderer)

    # 1. Verify top figure legend (if any) never overlaps the topmost axes title (left/center/right)
    if fig.legends and fig.axes:
        leg_bb = fig.legends[0].get_window_extent(renderer=renderer)
        top_ax = fig.axes[0]
        title_artists = [
            t
            for t in (
                top_ax.title,
                getattr(top_ax, "_left_title", None),
                getattr(top_ax, "_right_title", None),
            )
            if t is not None and (t.get_text() or "").strip()
        ]
        for t_art in title_artists:
            top_title_bb = t_art.get_window_extent(renderer=renderer)
            assert not _swimmer_bboxes_overlap(leg_bb, top_title_bb, pad_px=2.0), (
                f"Figure legend {leg_bb} collided with top panel title {top_title_bb}"
            )

    # 2. Verify inside every panel: no two data text/annotation artists overlap, and none clip right/left spine
    for ax in fig.axes:
        ax_bb = ax.get_window_extent(renderer=renderer)
        data_texts = [
            t
            for t in ax.texts
            if t.get_visible() and (t.get_text() or "").strip()
        ]
        boxes = [(t.get_text().strip(), t.get_window_extent(renderer=renderer)) for t in data_texts]
        for i in range(len(boxes)):
            lbl_i, bb_i = boxes[i]
            # Data texts must stay cleanly inside axes horizontal frame and figure bounds
            assert bb_i.x0 >= ax_bb.x0 - 2.0, f"Label {lbl_i!r} clipped left axes edge"
            assert bb_i.x1 <= ax_bb.x1 + 2.0, f"Label {lbl_i!r} clipped right axes edge"
            assert bb_i.y0 >= fig_bb.y0 - 2.0 and bb_i.y1 <= fig_bb.y1 + 2.0, (
                f"Label {lbl_i!r} clipped outside figure canvas"
            )
            for j in range(i + 1, len(boxes)):
                lbl_j, bb_j = boxes[j]
                assert not _swimmer_bboxes_overlap(bb_i, bb_j, pad_px=0.5), (
                    f"Overlapping text labels in panel {ax.get_title()!r}: "
                    f"{lbl_i!r} {bb_i} vs {lbl_j!r} {bb_j}"
                )


def _make_lab_audit(name: str, unit: str, pts: list[tuple[date, float, str | None]]) -> LabSeriesAudit:
    draws = [
        LabDraw(
            draw_date=d,
            value_raw=str(v),
            value_num=v,
            unit_canonical=unit,
            raw_series_id=f"s_{name}",
            performing_lab=lab,
        )
        for d, v, lab in pts
    ]
    vals = [v for _, v, _ in pts]
    dates = [d for d, _, _ in pts]
    return LabSeriesAudit(
        canonical_name=name,
        unit_canonical=unit,
        merged_series_count=1,
        all_draws=draws,
        by_year={
            str(dates[0].year): LabWindowStats(
                min_val=min(vals),
                max_val=max(vals),
                count=len(vals),
                all_normal=False,
                dates=dates,
            )
        },
    )


def _make_sample_ledger(
    *,
    case_id: str = "SYNTH-SWIMMER-LEDGER",
    medications: list[MedicationTimelineEntry] | None = None,
    findings: list[ClinicalFindingRecord] | None = None,
    lab_audits: list[LabSeriesAudit] | None = None,
) -> CaseLedger:
    return CaseLedger(
        case_id=case_id,
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        compute_backend=ComputeBackend.LOCAL,
        patient_question="Summarize longitudinal treatment, imaging, and biomarker response.",
        coverage_manifest=CoverageManifest(
            case_id=case_id,
            captured_at_utc=datetime(2026, 1, 15, tzinfo=timezone.utc),
            docs_total=3,
            docs_extracted=3,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="60 to 69"),
        medications=medications or [],
        imaging_and_pathology_findings=findings or [],
        lab_audits=lab_audits or [],
    )


def _rich_oncology_kwargs() -> dict[str, Any]:
    return {
        "case_label": "SYNTH-PDAC-001",
        "treatments": [
            {
                "line": "1L",
                "regimen": "mFOLFIRINOX",
                "drug_class": "chemotherapy",
                "start_date": "2024-03-01",
                "end_date": "2024-09-15",
                "discontinuation_reason": "Stopped: Toxicity",
                "toxicity": "G3 neuropathy",
                "hold_dates": ["2024-06-10"],
                "restart_dates": ["2024-06-24"],
            },
            {
                "line": "2L",
                "regimen": "Gemcitabine + nab-Paclitaxel",
                "drug_class": "chemotherapy",
                "start_date": "2024-10-05",
                "end_date": "2025-05-20",
                "discontinuation_reason": "PD",
                "toxicity": "G3 neutropenia",
            },
            {
                "line": "3L",
                "regimen": "Targeted Inhibitor + Anti-PD-1",
                "drug_class": "targeted",
                "start_date": "2025-06-10",
                "ongoing": True,
                "toxicity": "G1 rash",
            },
        ],
        "radiation_courses": [
            {
                "target_site": "Liver Oligomet (Seg VII)",
                "modality": "SBRT",
                "start_date": "2024-09-20",
                "end_date": "2024-09-28",
                "total_dose_gy": 50.0,
                "fractions": 5,
                "intent": "Consolidation",
            },
            {
                "target_site": "Single Brain Met",
                "modality": "SRS",
                "start_date": "2025-06-01",
                "total_dose_gy": 20.0,
                "fractions": 1,
            },
        ],
        "surgeries_or_biopsies": [
            {"date": "2024-02-05", "type": "biopsy", "label": "EUS-FNB Pancreas"},
            {"date": "2024-02-12", "type": "molecular", "label": "NGS DNA+RNA (CGP)"},
            {"date": "2024-02-18", "type": "surgery", "label": "Staging Laparoscopy"},
            {"date": "2025-05-28", "type": "biopsy", "label": "Liver Met Core Bx"},
            {"date": "2025-06-02", "type": "molecular", "label": "Plasma ctDNA"},
        ],
        "scan_responses": [
            {"scan_date": "2024-02-20", "response": "BL", "sld_mm": 64},
            {"scan_date": "2024-05-25", "response": "PR", "pct_change_from_baseline": -42},
            {"scan_date": "2024-08-30", "response": "SD", "pct_change_from_baseline": -45},
            {"scan_date": "2025-01-15", "response": "SD", "pct_change_from_baseline": -38},
            {"scan_date": "2025-05-18", "response": "PD", "pct_change_from_baseline": 12, "pct_change_from_nadir": 34},
            {"scan_date": "2025-08-12", "response": "iUPD", "pct_change_from_baseline": 24},
            {"scan_date": "2025-09-10", "response": "PR", "pct_change_from_baseline": -36},
            {"scan_date": "2025-12-10", "response": "CR", "pct_change_from_baseline": -100},
        ],
        "biomarker_series": {
            "name": "CA 19-9",
            "unit": "U/mL",
            "ref_high": 37.0,
            "points": [
                {"date": "2024-02-22", "value": 4200},
                {"date": "2024-05-20", "value": 680},
                {"date": "2024-09-01", "value": 110},
                {"date": "2025-01-12", "value": 195},
                {"date": "2025-05-15", "value": 1850},
                {"date": "2025-08-10", "value": 920},
                {"date": "2025-09-15", "value": 145},
                {"date": "2025-12-08", "value": 24},
            ],
        },
    }


# ---------------------------------------------------------------------------
# 1. Full 3-Panel Rendering, Shared X-Axis Alignment & Visual Hygiene Audit
# ---------------------------------------------------------------------------


def test_full_three_panel_swimmer_png_dpi_alignment_and_zero_collisions(tmp_path: Path) -> None:
    plt.close("all")
    kwargs = _rich_oncology_kwargs()
    out_png = tmp_path / "swimmer_full.png"

    # First inspect live Figure artists for exact shared x-axis alignment and zero bbox overlap
    fig, meta = _create_swimmer_timeline_figure(**kwargs, dpi=300)
    try:
        assert fig is not None
        assert meta["status"] == "rendered"
        assert meta["panels"] == ["swimmer", "scan_response", "biomarker"]
        assert meta["counts"] == {
            "treatments": 3,
            "radiation_courses": 2,
            "surgeries_or_biopsies": 5,
            "scan_responses": 8,
            "biomarker_points": 8,
        }
        assert meta["biomarker_name"] == "CA 19-9"
        assert len(fig.axes) == 3

        # Shared chronological x-axis MUST match identically across all 3 stacked panels
        xlim0 = fig.axes[0].get_xlim()
        for ax in fig.axes[1:]:
            assert ax.get_xlim() == pytest.approx(xlim0, abs=1e-6)

        # Only the bottom panel displays visible x-tick labels
        for upper_ax in fig.axes[:-1]:
            assert all(not lbl.get_visible() for lbl in upper_ax.get_xticklabels())
        assert any(lbl.get_visible() for lbl in fig.axes[-1].get_xticklabels())

        # Zero text collisions & zero clipped margins
        _assert_zero_panel_text_collisions(fig)
    finally:
        plt.close(fig)

    # Now call public API (both Path return & metadata return)
    saved = build_swimmer_timeline_figure(output_path=out_png, dpi=300, **kwargs)
    assert isinstance(saved, Path) and saved == out_png
    _assert_valid_300dpi_png(saved)
    assert plt.get_fignums() == []


    meta_out = build_swimmer_timeline_figure(
        out_path := tmp_path / "swimmer_meta.png",
        dpi=300,
        return_metadata=True,
        **kwargs,
    )
    assert isinstance(meta_out, dict)
    assert meta_out["status"] == "rendered"
    assert meta_out["path"] == out_path
    assert meta_out["dpi"] == 300
    assert meta_out["date_min"] == "2024-02-05"
    _assert_valid_300dpi_png(out_path)
    assert plt.get_fignums() == []



# ---------------------------------------------------------------------------
# 2. Dense Crowded Timeline Collision Stress Test & Long Labels
# ---------------------------------------------------------------------------


def test_crowded_scans_procedures_and_long_labels_zero_overlap(tmp_path: Path) -> None:
    plt.close("all")
    kwargs: dict[str, Any] = {
        "case_label": "SYNTH-CROWDED-002",
        "treatments": [
            {
                "line": "1L",
                "regimen": "Carboplatin AUC 5 + Pemetrexed 500 mg/m2 + Pembrolizumab 200 mg Q3W",
                "drug_class": "immunotherapy",
                "start_date": "2025-01-10",
                "end_date": "2025-04-20",
                "discontinuation_reason": "Stopped: Grade 3 Immune Pneumonitis",
                "toxicity": "G3 pneumonitis",
            },
            {
                "line": "2L",
                "regimen": "Docetaxel + Ramucirumab",
                "drug_class": "chemotherapy",
                "start_date": "2025-05-05",
                "ongoing": True,
                "toxicity": "G2 fatigue",
            },
        ],
        "surgeries_or_biopsies": [
            {"date": "2025-01-02", "type": "biopsy", "label": "Excisional LN Bx"},
            {"date": "2025-01-04", "type": "biopsy", "label": "Bone Marrow Bx"},
            {"date": "2025-01-06", "type": "molecular", "label": "NGS DNA+RNA"},
            {"date": "2025-01-08", "type": "molecular", "label": "PD-L1 IHC + FISH"},
            {"date": "2025-04-24", "type": "biopsy", "label": "Progression Bx"},
            {"date": "2025-04-26", "type": "molecular", "label": "Plasma ctDNA"},
        ],
        "scan_responses": [
            {"scan_date": "2025-01-05", "response": "BL", "sld_mm": 72},
            {"scan_date": "2025-02-15", "response": "PR", "pct_change_from_baseline": -35},
            {"scan_date": "2025-03-01", "response": "PR", "pct_change_from_baseline": -41},
            {"scan_date": "2025-04-12", "response": "iUPD", "pct_change_from_nadir": 23},
            {"scan_date": "2025-04-28", "response": "iCPD", "pct_change_from_nadir": 38},
            {"scan_date": "2025-06-15", "response": "SD", "pct_change_from_baseline": -12},
            {"scan_date": "2025-07-02", "response": "PR", "pct_change_from_baseline": -48},
            {"scan_date": "2025-07-20", "response": "CMR", "deauville_score": 2},
        ],
        "biomarker_series": {
            "name": "CEA",
            "unit": "ng/mL",
            "ref_high": 5.0,
            "points": [
                {"date": "2025-01-04", "value": 48.2},
                {"date": "2025-02-14", "value": 18.5},
                {"date": "2025-04-14", "value": 64.9},
                {"date": "2025-04-28", "value": 71.3},
                {"date": "2025-06-16", "value": 12.1},
                {"date": "2025-07-20", "value": 3.4},
            ],
        },
    }
    fig, meta = _create_swimmer_timeline_figure(**kwargs, dpi=300)
    try:
        assert fig is not None
        assert meta["status"] == "rendered"
        _assert_zero_panel_text_collisions(fig)
    finally:
        plt.close(fig)

    out_png = tmp_path / "crowded.png"
    res = build_swimmer_timeline_figure(output_path=out_png, dpi=300, **kwargs)
    assert res == out_png
    _assert_valid_300dpi_png(out_png)
    assert plt.get_fignums() == []



# ---------------------------------------------------------------------------
# 3. CaseLedger + Wave 3A Schema Duck-Typing + build_all_figures
# ---------------------------------------------------------------------------


def test_case_ledger_and_wave3_fields_and_build_all_figures(tmp_path: Path) -> None:
    plt.close("all")
    ref = SentenceRef(
        doc_id="clin_note_01",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Serial CT demonstrated partial response (-41%) on targeted therapy.",
    )
    ledger = _make_sample_ledger(
        case_id="SYNTH-LEDGER-W3",
        medications=[
            MedicationTimelineEntry(
                canonical_name="Vorasidenib",
                dose_and_schedule="40 mg PO daily",
                start_date=date(2025, 2, 1),
                hold_dates=[date(2025, 5, 10)],
                restart_dates=[date(2025, 5, 24)],
                status="ACTIVE",
            ),
        ],
        findings=[
            ClinicalFindingRecord(
                finding_id="f_surg_1",
                category="PROCEDURE",
                event_date=date(2024, 11, 15),
                summary="Awake Craniotomy & Subtotal Resection",
                sentence_refs=[ref],
            ),
            ClinicalFindingRecord(
                finding_id="f_mri_1",
                category="IMAGING",
                event_date=date(2025, 1, 20),
                summary="Baseline brain MRI prior to systemic therapy.",
                measurements={"response": "BL", "modality": "MRI"},
                sentence_refs=[ref],
            ),
            ClinicalFindingRecord(
                finding_id="f_mri_2",
                category="IMAGING",
                event_date=date(2025, 7, 15),
                summary="Follow-up brain MRI showed stable disease without contrast enhancement.",
                measurements={"modality": "MRI"},
                sentence_refs=[ref],
            ),
        ],
        lab_audits=[
            _make_lab_audit(
                "ALT",
                "U/L",
                [
                    (date(2025, 1, 28), 22.0, "Lab A"),
                    (date(2025, 5, 8), 168.0, "Lab A"),
                    (date(2025, 5, 22), 41.0, "Lab B"),
                    (date(2025, 7, 14), 26.0, "Lab A"),
                ],
            ),
            _make_lab_audit(
                "PSA",
                "ng/mL",
                [
                    (date(2025, 1, 28), 18.4, "Lab A"),
                    (date(2025, 4, 20), 6.2, "Lab A"),
                    (date(2025, 7, 14), 1.9, "Lab A"),
                ],
            ),
        ],
    )

    # Direct CaseLedger positional call (matching build_lab_trajectory_figure signature)
    out_png = tmp_path / "ledger_swimmer.png"
    meta = build_swimmer_timeline_figure(ledger, out_png, dpi=300, return_metadata=True)
    assert isinstance(meta, dict)
    assert meta["status"] == "rendered"
    assert meta["panels"] == ["swimmer", "scan_response", "biomarker"]
    # Tumor marker PSA prioritized over general chemistry ALT
    assert meta["biomarker_name"] == "PSA"
    assert meta["counts"]["treatments"] == 1
    assert meta["counts"]["surgeries_or_biopsies"] == 1
    assert meta["counts"]["scan_responses"] == 2
    _assert_valid_300dpi_png(out_png)

    # Real Wave 3A Pydantic CaseLedger populated with typed RadiationCourseRecord,
    # PathologySpecimenRecord, SerialLesionRecord, and ResponseAssessmentRecord
    real_lesions = [
        SerialLesionRecord(
            scan_date=date(2025, 1, 20),
            modality="MRI",
            criteria_system="RANO_2_0",
            lesion_id="L1",
            longest_diameter_mm=40.0,
            perpendicular_diameter_mm=30.0,
            is_target=True,
            new_lesion=False,
        ),
        SerialLesionRecord(
            scan_date=date(2025, 6, 20),
            modality="MRI",
            criteria_system="RANO_2_0",
            lesion_id="L1",
            longest_diameter_mm=24.0,
            perpendicular_diameter_mm=20.0,
            is_target=True,
            new_lesion=False,
        ),
    ]
    w3a_ledger = CaseLedger(
        case_id="SYNTH-REAL-W3A",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        compute_backend=ComputeBackend.LOCAL,
        patient_question="Track longitudinal treatment, RT, RANO 2.0 response, and labs.",
        coverage_manifest=CoverageManifest(
            case_id="SYNTH-REAL-W3A",
            captured_at_utc=datetime(2026, 1, 15, tzinfo=timezone.utc),
            docs_total=2,
            docs_extracted=2,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        medications=ledger.medications,
        lab_audits=ledger.lab_audits,
        prior_radiation_courses=[
            RadiationCourseRecord(
                course_id="rt_1",
                target_site="Tumor Bed",
                start_date=date(2024, 12, 1),
                end_date=date(2025, 1, 10),
                modality="IMRT",
                total_dose_gy=54.0,
                fractions=30,
                intent="Adjuvant",
            )
        ],
        pathology_specimens=[
            PathologySpecimenRecord(
                specimen_id="spec_1",
                collection_date=date(2024, 11, 15),
                anatomical_site="Frontal Lobe",
                procedure_type="Resection",
                assay_type="DNA_PLUS_RNA",
            )
        ],
        lesion_measurements=real_lesions,
        response_assessments=compute_serial_response_assessments(real_lesions),
    )
    w3a_png = tmp_path / "real_w3a.png"
    w3a_meta = build_swimmer_timeline_figure(w3a_ledger, w3a_png, dpi=300, return_metadata=True)
    assert isinstance(w3a_meta, dict)
    assert w3a_meta["status"] == "rendered"
    assert w3a_meta["counts"]["radiation_courses"] == 1
    assert w3a_meta["counts"]["surgeries_or_biopsies"] == 1
    assert w3a_meta["counts"]["scan_responses"] == 2
    _assert_valid_300dpi_png(w3a_png)

    # Also confirm duck-typed SimpleNamespace ledger works identically
    duck_ledger = SimpleNamespace(
        case_id="SYNTH-DUCK-W3A",
        medications=ledger.medications,
        imaging_and_pathology_findings=[],
        lab_audits=ledger.lab_audits,
        prior_radiation_courses=w3a_ledger.prior_radiation_courses,
        pathology_specimens=w3a_ledger.pathology_specimens,
        lesion_measurements=real_lesions,
        response_assessments=[],
    )
    duck_png = tmp_path / "duck_w3a.png"
    duck_meta = build_swimmer_timeline_figure(duck_ledger, duck_png, dpi=300, return_metadata=True)  # type: ignore[arg-type]
    assert isinstance(duck_meta, dict)
    assert duck_meta["status"] == "rendered"
    assert duck_meta["counts"]["radiation_courses"] == 1
    assert duck_meta["counts"]["surgeries_or_biopsies"] == 1
    assert duck_meta["counts"]["scan_responses"] == 2
    _assert_valid_300dpi_png(duck_png)

    # build_all_figures emits lab_trajectory + faers_audit + swimmer_timeline (and honors include_swimmer=False)
    figs_all = build_all_figures(
        ledger,
        tmp_path / "figs_all",
        dpi=300,
        faers_rows=[{"preferred_term": "ALT increased", "ror": 3.5, "bh_fdr": 0.002, "a_drug_event": 30}],
        faers_drug_name="Vorasidenib",
    )
    assert set(figs_all.keys()) == {"lab_trajectory", "faers_audit", "swimmer_timeline"}
    for fpath in figs_all.values():
        _assert_valid_300dpi_png(fpath)

    figs_no_swim = build_all_figures(ledger, tmp_path / "figs_no_swim", dpi=150, include_swimmer=False)
    assert "swimmer_timeline" not in figs_no_swim
    assert "lab_trajectory" in figs_no_swim
    assert plt.get_fignums() == []



# ---------------------------------------------------------------------------
# 4. Raw Folder/Ingest Dates & Raw Lesion Assessment Criteria Aggregation
# ---------------------------------------------------------------------------


def test_raw_ingest_date_formats_and_recist_irecist_lugano_aggregation(tmp_path: Path) -> None:
    plt.close("all")
    assert _swimmer_parse_date("20250314") == date(2025, 3, 14)
    assert _swimmer_parse_date("2025-03-14T08:15:00Z") == date(2025, 3, 14)
    assert _swimmer_parse_date("03/14/2025") == date(2025, 3, 14)
    assert _swimmer_parse_date("2025-03") == date(2025, 3, 1)
    assert _swimmer_parse_date("Mar 2025") == date(2025, 3, 1)
    assert _swimmer_parse_date("not-a-date") is None

    # Raw per-lesion iRECIST measurements: BL (50mm) -> iUPD (65mm, +30% >=5mm) -> iCPD (75mm)
    irecist_lesions = [
        {"scan_date": "20250110", "criteria_system": "IRECIST", "lesion_id": "T1", "longest_diameter_mm": 30.0},
        {"scan_date": "20250110", "criteria_system": "IRECIST", "lesion_id": "T2", "longest_diameter_mm": 20.0},
        {"scan_date": "20250315", "criteria_system": "IRECIST", "lesion_id": "T1", "longest_diameter_mm": 40.0},
        {"scan_date": "20250315", "criteria_system": "IRECIST", "lesion_id": "T2", "longest_diameter_mm": 25.0},
        {"scan_date": "20250420", "criteria_system": "IRECIST", "lesion_id": "T1", "longest_diameter_mm": 45.0},
        {"scan_date": "20250420", "criteria_system": "IRECIST", "lesion_id": "T2", "longest_diameter_mm": 30.0},
    ]
    fig, meta = _create_swimmer_timeline_figure(
        treatments=[{"name": "Nivolumab", "start_date": "20250112", "ongoing": True}],
        lesion_assessments=irecist_lesions,
        biomarker_series=[(date(2025, 1, 10), 1.8), (date(2025, 3, 15), 2.4), (date(2025, 4, 20), 3.1)],
        biomarker_name="ANC",
        biomarker_unit="K/uL",
        biomarker_ref_low=1.5,
        biomarker_ref_high=7.5,
        case_label="SYNTH-IRECIST",
        dpi=300,
    )
    try:
        assert fig is not None
        assert meta["counts"]["scan_responses"] == 3
        scan_texts = [t.get_text() for t in fig.axes[1].texts]
        assert any("BL" in s for s in scan_texts)
        assert any("iUPD" in s for s in scan_texts)
        assert any("iCPD" in s for s in scan_texts)
        _assert_zero_panel_text_collisions(fig)
    finally:
        plt.close(fig)

    # Lugano PET Deauville aggregation -> BL (D5) -> CMR (D2)
    lugano_lesions = [
        {"scan_date": "01/05/2025", "criteria_system": "LUGANO", "lesion_id": "LN1", "longest_diameter_mm": 35.0, "perpendicular_diameter_mm": 25.0, "deauville_score": 5},
        {"scan_date": "04/05/2025", "criteria_system": "LUGANO", "lesion_id": "LN1", "longest_diameter_mm": 12.0, "perpendicular_diameter_mm": 10.0, "deauville_score": 2},
    ]
    out_lug = tmp_path / "lugano.png"
    res = build_swimmer_timeline_figure(
        output_path=out_lug,
        lesion_assessments=lugano_lesions,
        case_label="SYNTH-LUGANO",
        dpi=300,
    )
    assert res == out_lug
    _assert_valid_300dpi_png(out_lug)
    assert plt.get_fignums() == []



# ---------------------------------------------------------------------------
# 5. Sparse, Minimal, Single-Date, Empty, Dirty Data, and Figure-Leak Safety
# ---------------------------------------------------------------------------


def test_sparse_minimal_and_empty_modes_handled_gracefully(tmp_path: Path) -> None:
    plt.close("all")

    # 5a. Treatments + scans ONLY (no labs -> cleanly omits Panel 3)
    fig_2p, meta_2p = _create_swimmer_timeline_figure(
        treatments=[{"line": "1L", "regimen": "Osimertinib 80 mg", "start_date": "2025-01-15", "ongoing": True}],
        scan_responses=[
            {"scan_date": "2025-01-10", "response": "BL", "sld_mm": 48},
            {"scan_date": "2025-03-15", "response": "PR", "pct_change_from_baseline": -52},
        ],
        case_label="SYNTH-2P",
        dpi=300,
    )
    try:
        assert fig_2p is not None
        assert meta_2p["panels"] == ["swimmer", "scan_response"]
        assert fig_2p.axes[0].get_title(loc="left") == "Systemic Therapies"
        _assert_zero_panel_text_collisions(fig_2p)
    finally:
        plt.close(fig_2p)

    # 5b. Treatments ONLY -> 1-panel swimmer
    out_tx = tmp_path / "tx_only.png"
    m_tx = build_swimmer_timeline_figure(
        output_path=out_tx,
        treatments=[{"regimen": "Capecitabine", "start_date": "2025-02-01", "end_date": "2025-06-01"}],
        return_metadata=True,
    )
    assert isinstance(m_tx, dict) and m_tx["panels"] == ["swimmer"]
    _assert_valid_300dpi_png(out_tx)

    # 5c. Biomarker ONLY (explicitly passed) -> 1-panel trajectory
    out_bio = tmp_path / "bio_only.png"
    m_bio = build_swimmer_timeline_figure(
        output_path=out_bio,
        biomarker_series={
            "name": "M-protein",
            "unit": "g/dL",
            "ref_high": 0.0,
            "points": [
                {"date": "2025-01-10", "value": 3.4},
                {"date": "2025-03-10", "value": 1.1},
                {"date": "2025-05-10", "value": 0.0},
            ],
        },
        return_metadata=True,
    )
    assert isinstance(m_bio, dict) and m_bio["panels"] == ["biomarker"]
    _assert_valid_300dpi_png(out_bio)

    # 5d. Single-date timeline (all events on exact same date) -> no degenerate axis crash
    out_single = tmp_path / "single_day.png"
    res_single = build_swimmer_timeline_figure(
        output_path=out_single,
        treatments=[{"regimen": "Induction Chemo", "start_date": "2025-04-01", "ongoing": True}],
        surgeries_or_biopsies=[{"date": "2025-04-01", "type": "biopsy", "label": "Core Biopsy"}],
        scan_responses=[{"scan_date": "2025-04-01", "response": "BL"}],
        biomarker_series=[{"date": "2025-04-01", "value": 42.0, "name": "ALT", "unit": "U/L"}],
        dpi=300,
    )
    assert res_single == out_single
    _assert_valid_300dpi_png(out_single)

    # 5e. Empty inputs -> graceful None (default), explicit status dict, and optional placeholder PNG
    empty_path = tmp_path / "should_not_exist.png"
    assert build_swimmer_timeline_figure(output_path=empty_path) is None
    assert not empty_path.exists()

    empty_meta = build_swimmer_timeline_figure(output_path=empty_path, return_metadata=True)
    assert isinstance(empty_meta, dict)
    assert empty_meta["status"] == "skipped_empty"
    assert empty_meta["path"] is None
    assert empty_meta["panels"] == []

    # Empty CaseLedger with labs-only (no dated clinical timeline events) -> returns None gracefully
    labs_only_ledger = _make_sample_ledger(
        lab_audits=[_make_lab_audit("ALT", "U/L", [(date(2025, 1, 1), 25.0, "Lab A")])]
    )
    assert build_swimmer_timeline_figure(labs_only_ledger, tmp_path / "labs_only.png") is None

    # Placeholder mode on empty input -> clean valid 300-DPI PNG
    ph_path = tmp_path / "placeholder.png"
    ph_meta = build_swimmer_timeline_figure(
        output_path=ph_path,
        case_label="SYNTH-EMPTY",
        render_placeholder_on_empty=True,
        return_metadata=True,
        dpi=300,
    )
    assert isinstance(ph_meta, dict)
    assert ph_meta["status"] == "rendered_placeholder"
    assert ph_meta["path"] == ph_path
    _assert_valid_300dpi_png(ph_path)

    # 5f. Missing output_path raises explicit ValueError
    with pytest.raises(ValueError, match="output_path"):
        build_swimmer_timeline_figure(treatments=[{"regimen": "DrugA", "start_date": "2025-01-01"}])

    # 5g. Dirty data: NaN/Inf, booleans, reversed dates -> sanitized cleanly without crashing
    out_dirty = tmp_path / "dirty.png"
    res_dirty = build_swimmer_timeline_figure(
        output_path=out_dirty,
        treatments=[
            {"regimen": "Reversed Dates Drug", "start_date": "2025-06-01", "end_date": "2025-02-01"},
            {"regimen": "Missing Date Drug"},
        ],
        biomarker_series={
            "name": "PSA",
            "unit": "ng/mL",
            "points": [
                {"date": "2025-02-01", "value": float("nan")},
                {"date": "2025-03-01", "value": float("inf")},
                {"date": "2025-04-01", "value": True},
                {"date": "2025-05-01", "value": 0.0},
                {"date": "2025-06-01", "value": 2.5},
            ],
        },
        dpi=300,
    )
    assert res_dirty == out_dirty
    _assert_valid_300dpi_png(out_dirty)

    # 5h. Exception during save closes figure cleanly (zero figure leak)
    with patch("patient_harness.builders.figure_builder._save_figure_atomic", side_effect=RuntimeError("disk full")):
        with pytest.raises(RuntimeError, match="disk full"):
            build_swimmer_timeline_figure(
                output_path=tmp_path / "fail.png",
                treatments=[{"regimen": "DrugX", "start_date": "2025-01-01", "end_date": "2025-03-01"}],
                dpi=100,
            )
    assert plt.get_fignums() == []



# ---------------------------------------------------------------------------
# 6. Determinism (PYTHONHASHSEED=0), High-Count Agg Cap, Backwards Compat & Zero-Leak
# ---------------------------------------------------------------------------


def test_deterministic_png_bytes_across_subprocesses_with_pythonhashseed_0(tmp_path: Path) -> None:
    png_a = tmp_path / "det_a.png"
    png_b = tmp_path / "det_b.png"
    script = (
        "import sys; from pathlib import Path; "
        "from patient_harness.builders.figure_builder import build_swimmer_timeline_figure; "
        "build_swimmer_timeline_figure("
        "output_path=Path(sys.argv[1]), case_label='SYNTH-DET-01', "
        "treatments=[{'line':'1L','regimen':'Regimen A','start_date':'2025-01-01','end_date':'2025-05-01','discontinuation_reason':'PD'},"
        "{'line':'2L','regimen':'Regimen B','start_date':'2025-05-15','ongoing':True}],"
        "radiation_courses=[{'target_site':'Spine T6','modality':'SBRT','start_date':'2025-05-05','total_dose_gy':24,'fractions':2}],"
        "surgeries_or_biopsies=[{'date':'2024-12-20','type':'biopsy','label':'Core Bx'},{'date':'2024-12-28','type':'molecular','label':'NGS'}],"
        "scan_responses=[{'scan_date':'2024-12-22','response':'BL','sld_mm':50},{'scan_date':'2025-03-10','response':'PR','pct_change_from_baseline':-38},{'scan_date':'2025-05-01','response':'PD','pct_change_from_nadir':28}],"
        "biomarker_series={'name':'CEA','unit':'ng/mL','ref_high':5.0,'points':[{'date':'2024-12-22','value':32.0},{'date':'2025-03-10','value':7.5},{'date':'2025-05-01','value':24.0}]},"
        "dpi=300)"
    )
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["NO_NETWORK"] = "1"
    for target in (png_a, png_b):
        proc = subprocess.run(
            [sys.executable, "-c", script, str(target)],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0

    sha_a = hashlib.sha256(png_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(png_b.read_bytes()).hexdigest()
    assert sha_a == sha_b, "Swimmer PNG bytes were not deterministic under PYTHONHASHSEED=0"
    _assert_valid_300dpi_png(png_a)


def test_many_regimens_agg_height_cap_backwards_compat_and_zero_leak(tmp_path: Path) -> None:
    plt.close("all")

    # 45 systemic lines at 300 DPI must stay strictly below Agg's 2^16 px height cap
    many_tx = [
        {
            "line": f"{i + 1}L",
            "regimen": f"Protocol Regimen {i + 1}",
            "start_date": date(2020, 1, 1).fromordinal(date(2020, 1, 1).toordinal() + i * 35),
            "end_date": date(2020, 1, 1).fromordinal(date(2020, 1, 1).toordinal() + i * 35 + 28),
        }
        for i in range(45)
    ]
    out_tall = tmp_path / "tall_45_lines.png"
    res = build_swimmer_timeline_figure(output_path=out_tall, treatments=many_tx, dpi=300)
    assert res == out_tall
    w, h = _assert_valid_300dpi_png(out_tall)
    assert h < 65_536 and w < 65_536

    # Path & secret sanitization removes accidental local home paths from labels/titles
    synthetic_local_path = "/".join(["", "Users", "example", "private", "chart.pdf"])
    scrubbed = _swimmer_sanitize_text(f"Case from {synthetic_local_path} summary")
    assert synthetic_local_path not in scrubbed
    assert "REDACTED" in scrubbed.upper()

    # Zero-leak scan on BOTH figure_builder.py AND this test module
    fb_src = (REPO_ROOT / "src" / "patient_harness" / "builders" / "figure_builder.py").read_text(encoding="utf-8")
    test_src = Path(__file__).read_text(encoding="utf-8")
    assert scan_text_for_leaks(fb_src) == []
    assert scan_text_for_leaks(test_src) == []

    # Backwards compatibility check: existing lab trajectory & FAERS volcano builders still work unchanged
    ledger = _make_sample_ledger(
        lab_audits=[
            _make_lab_audit("ALT", "U/L", [(date(2025, 1, 1), 22.0, "Lab A"), (date(2025, 3, 1), 45.0, "Lab A")])
        ]
    )
    lab_p = build_lab_trajectory_figure(ledger, tmp_path / "compat_lab.png", dpi=300)
    faers_p = build_faers_volcano_figure(
        ledger,
        tmp_path / "compat_faers.png",
        dpi=300,
        faers_rows=[{"preferred_term": "Fatigue", "ror": 2.4, "bh_fdr": 0.01, "a_drug_event": 40}],
    )
    assert lab_p is not None and faers_p is not None
    _assert_valid_300dpi_png(lab_p)
    _assert_valid_300dpi_png(faers_p)
    assert plt.get_fignums() == []


def test_swimmer_debug_regressions_fallback_irecist_bool_rano_series_and_tiny_log_scale(tmp_path: Path) -> None:
    from patient_harness.builders.figure_builder import (
        _extract_faers_rows,
        _swimmer_aggregate_raw_lesions,
        _swimmer_extract_biomarker,
    )

    # 1. Raw-lesion fallback: string "false" new_lesion must NOT trigger PD, "RANO 2.0" uses SPD,
    # and stable post-iUPD iRECIST scan stays iUPD rather than prematurely becoming iCPD.
    with patch(
        "patient_harness.forensics.response_criteria.compute_serial_response_assessments",
        side_effect=RuntimeError("force fallback"),
    ):
        irecist_res = _swimmer_aggregate_raw_lesions(
            [
                {"scan_date": "2025-01-01", "criteria_system": "iRECIST", "lesion_id": "L1", "longest_diameter_mm": 20.0, "new_lesion": "false"},
                {"scan_date": "2025-02-01", "criteria_system": "iRECIST", "lesion_id": "L1", "longest_diameter_mm": 30.0, "new_lesion": "false"},
                {"scan_date": "2025-03-01", "criteria_system": "iRECIST", "lesion_id": "L1", "longest_diameter_mm": 30.0, "new_lesion": "false"},
                {"scan_date": "2025-04-01", "criteria_system": "iRECIST", "lesion_id": "L1", "longest_diameter_mm": 36.0, "new_lesion": "false"},
            ]
        )
        assert [r["response"] for r in irecist_res] == ["BL", "IUPD", "IUPD", "ICPD"]

        rano_res = _swimmer_aggregate_raw_lesions(
            [
                {"scan_date": "2025-01-01", "criteria_system": "RANO 2.0", "lesion_id": "L1", "longest_diameter_mm": 20.0, "perpendicular_diameter_mm": 20.0, "new_lesion": "false"},
                {"scan_date": "2025-03-01", "criteria_system": "RANO 2.0", "lesion_id": "L1", "longest_diameter_mm": 10.0, "perpendicular_diameter_mm": 10.0, "new_lesion": "false"},
            ]
        )
        assert rano_res[0]["spd_mm2"] == pytest.approx(400.0)
        assert rano_res[1]["response"] == "PR"

    # 2. Multi-series biomarker input using `"series"` key is recognized properly
    bio = _swimmer_extract_biomarker(
        None,
        [
            {"name": "ALT", "unit": "U/L", "series": [{"date": "2025-01-01", "value": 20.0}, {"date": "2025-02-01", "value": 30.0}]},
            {"name": "CEA", "unit": "ng/mL", "series": [{"date": "2025-01-01", "value": 5.0}, {"date": "2025-02-01", "value": 2.0}]},
        ],
    )
    assert bio is not None and bio["name"] == "CEA"

    # 3. Very small positive auto-log biomarker values (< 1e-3, e.g. ctDNA VAF 0.0002 -> 0.05) are NOT clipped/inverted
    fig, meta = _create_swimmer_timeline_figure(
        biomarker_series={
            "name": "ctDNA",
            "unit": "VAF",
            "points": [
                {"date": "2025-01-01", "value": 0.0002},
                {"date": "2025-03-01", "value": 0.0005},
                {"date": "2025-05-01", "value": 0.05},
            ],
        },
        dpi=150,
    )
    try:
        assert fig is not None and meta["panels"] == ["biomarker"]
        y_lo, y_hi = fig.axes[0].get_ylim()
        assert 0.0 < y_lo < 0.0002 < 0.05 < y_hi
    finally:
        plt.close(fig)

    # 4. FAERS count=inf does not crash _extract_faers_rows
    ledger = _make_sample_ledger()
    rows = _extract_faers_rows(
        ledger,
        faers_rows=[{"preferred_term": "Nausea", "ror": 2.0, "bh_fdr": 0.01, "a_drug_event": float("inf")}],
    )
    assert len(rows) == 1 and rows[0]["count"] == 0

