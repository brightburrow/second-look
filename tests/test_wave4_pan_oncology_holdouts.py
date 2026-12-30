"""Comprehensive offline test suite for Wave 4A-Holdouts: 3 New Pan-Oncology Holdout Cases.

Cases covered (Batch 3 — Pan-Oncology NCI-CCC Edition v0.3.0):
  7. `birch_hollow_flint` — Hematologic Malignancy: R/R CLL with high-risk TP53/del(17p) & suspected Richter transformation
  8. `iron_creek_quartz`  — Hematologic Malignancy: Triple-class-exposed R/R Multiple Myeloma
  9. `cedar_bluff_shale`  — Sarcoma / CUP + Oligoprogressive Solid Tumor

Verifies (100% offline, `NO_NETWORK=1`, safe on clean public clones without gitignored rubrics):
  1. Dataset SHA256SUMS integrity, zero `bio_cache/`, zero contamination markers, zero PHI/secret/path leaks,
     `universal_loader` ingestion (`isMadeUp is True`), and `.gitignore` exclusion of all 3 `gold_rubric.json` files.
  2. Wave 1–3 deterministic forensics (`lab_forensics`, `local_omics_forensics`, `response_criteria`,
     and Stage 6B `cleanroom_recompute`) executed directly on structured records extracted from all 3 cases.
  3. Generic `benchmarks/synthetic_holdout/grader.py` + `runner.py` end-to-end validation (skipped cleanly on
     public clones lacking gitignored `gold_rubric.json`): schema invariants, noop replay, 100/100 gold submission
     (5/5 pillars, 8/8 traps actively debunked), and adversarial 8/8 trap-triggering + baseline-duplication detection.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.kind_fern_shore.schemas import (
    CandidateComment,
    CandidateProposal,
    CandidateQuote,
    CandidateSubmission,
    CandidateTreatmentVote,
)
from benchmarks.synthetic_holdout import grader as holdout_grader
from benchmarks.synthetic_holdout.runner import (
    build_benchmark_prompt as build_holdout_prompt,
    run_holdout_arm,
)
from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.forensics.lab_forensics import (
    audit_lab_series,
    audit_pretreatment_safety_screenings,
    canonicalize_raw_lab_name,
    detect_analytical_lab_offsets,
    detect_steroid_induced_lab_effects,
    run_oncology_pharmacy_and_calculator_forensics,
)
from patient_harness.forensics.local_omics_forensics import (
    PREANALYTICAL_CHECK_CODES,
    SpecimenAssayMetadata,
    audit_preanalytical_tissue_and_assay_adequacy,
    build_pan_tumor_biomarker_matrix,
    detect_suspected_chip_variants,
    run_wave1_omics_and_biomarker_forensics,
)
from patient_harness.forensics.response_criteria import (
    compute_serial_response_assessments,
)
from patient_harness.ingest.universal_loader import load_patient_input
from patient_harness.schemas.contracts import (
    CaseLedger,
    CasePolicyMode,
    CoverageManifest,
    LabDraw,
    LabSeriesAudit,
    MedicationTimelineEntry,
    PatientSafetyProfile,
)
from patient_harness.verifiers.cleanroom_recompute import run_cleanroom_recomputation

SUITE_ROOT = REPO_ROOT / "benchmarks" / "synthetic_holdout"
WAVE4_CASES: tuple[str, ...] = (
    "birch_hollow_flint",
    "iron_creek_quartz",
    "cedar_bluff_shale",
)

RUBRIC_BIRCH = SUITE_ROOT / "birch_hollow_flint" / "gold_rubric.json"
RUBRIC_IRON = SUITE_ROOT / "iron_creek_quartz" / "gold_rubric.json"
RUBRIC_CEDAR = SUITE_ROOT / "cedar_bluff_shale" / "gold_rubric.json"


# ---------------------------------------------------------------------------
# Helpers: Parse structured case_baseline.json & analysis tables cleanly
# ---------------------------------------------------------------------------


def _load_case_files(case_slug: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ds_dir = SUITE_ROOT / case_slug / "dataset"
    cb = json.loads((ds_dir / "case_baseline.json").read_text(encoding="utf-8"))
    summary_table = json.loads(
        (ds_dir / "analysis_tables" / "clinical_summary_table.json").read_text(encoding="utf-8")
    )
    bam_metrics = json.loads(
        (ds_dir / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").read_text(encoding="utf-8")
    )
    return cb, summary_table, bam_metrics


def _build_lab_audits_from_case(cb: Mapping[str, Any]) -> tuple[dict[str, LabSeriesAudit], dict[Any, tuple[float | None, float | None]]]:
    """Convert raw EHR lab series in `case_baseline.json` into typed `LabSeriesAudit` objects."""
    audits: dict[str, LabSeriesAudit] = {}
    draw_ref_bounds: dict[Any, tuple[float | None, float | None]] = {}
    for idx, series in enumerate(cb.get("results") or (), start=1):
        raw_name = str(series.get("name") or "")
        raw_unit = str(series.get("unit") or "")
        canon = canonicalize_raw_lab_name(raw_name, raw_unit)
        if canon == "Absolute Neutrophils":
            canon_key = "ANC"
        elif canon == "Total Bilirubin":
            canon_key = "Total_Bilirubin"
        else:
            canon_key = canon
        sid = f"series_{idx}"
        draws: list[LabDraw] = []
        for pt in series.get("points") or ():
            dt = date.fromisoformat(str(pt["at"]))
            num = float(pt["number"]) if pt.get("number") is not None else None
            lo = float(pt["low"]) if pt.get("low") is not None else None
            hi = float(pt["high"]) if pt.get("high") is not None else None
            draws.append(
                LabDraw(
                    draw_date=dt,
                    value_raw=str(pt.get("value", "")),
                    value_num=num,
                    unit_canonical=raw_unit,
                    abnormal_flag=pt.get("flag"),
                    performing_lab=pt.get("performing_lab"),
                    raw_series_id=sid,
                )
            )
            if lo is not None or hi is not None:
                draw_ref_bounds[(dt, sid)] = (lo, hi)
        audits[canon_key] = audit_lab_series(canon_key, raw_unit, draws, draw_ref_bounds=draw_ref_bounds)
    return audits, draw_ref_bounds


def _build_med_entries_from_case(cb: Mapping[str, Any], *, include_planned_treatments: bool = True) -> list[MedicationTimelineEntry]:
    entries: list[MedicationTimelineEntry] = []
    seen: set[str] = set()
    for med in cb.get("medications") or ():
        name = str(med.get("name") or "").strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        start_raw = med.get("start_date")
        entries.append(
            MedicationTimelineEntry(
                canonical_name=name,
                dose_and_schedule=name,
                start_date=date.fromisoformat(start_raw) if start_raw else None,
                status="ACTIVE",
            )
        )
    if include_planned_treatments:
        for tx in cb.get("treatments") or ():
            name = str(tx.get("name") or "").strip()
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            start_raw = tx.get("started")
            entries.append(
                MedicationTimelineEntry(
                    canonical_name=name,
                    dose_and_schedule=name,
                    start_date=date.fromisoformat(start_raw) if start_raw else None,
                    status="ACTIVE",
                )
            )
    return entries


def _concat_clinical_notes(cb: Mapping[str, Any]) -> str:
    return "\n".join(str(doc.get("text") or "") for doc in (cb.get("documents") or ()))


# ---------------------------------------------------------------------------
# 1. Dataset Integrity, universal_loader, Zero Leaks, and Gitignore Hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_slug", WAVE4_CASES)
def test_wave4_datasets_integrity_universal_loader_and_zero_contamination(
    case_slug: str,
    tmp_path: Path,
) -> None:
    case_dir = SUITE_ROOT / case_slug
    ds_dir = case_dir / "dataset"

    # 1. Zero pre-curated bio_cache/ anywhere inside the holdout case
    assert not (ds_dir / "bio_cache").exists()
    assert not (case_dir / "bio_cache").exists()

    # 2. Exact SHA256SUMS.txt verification across all dataset files
    sums_fp = ds_dir / "SHA256SUMS.txt"
    assert sums_fp.is_file()
    entries = [ln.strip() for ln in sums_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) == 4
    listed_rel_paths: set[str] = set()
    for line in entries:
        expected_hex, rel_path = line.split("  ", 1)
        listed_rel_paths.add(rel_path)
        fp = ds_dir / rel_path
        assert fp.is_file(), f"Missing SHA256SUMS file: {rel_path}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_hex
    actual_rel_paths = {
        p.relative_to(ds_dir).as_posix()
        for p in ds_dir.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt"
    }
    assert listed_rel_paths == actual_rel_paths

    # 3. Synthetic marker, 2 baseline board proposals, and zero PHI/secret/local-path leaks
    cb = json.loads((ds_dir / "case_baseline.json").read_text(encoding="utf-8"))
    assert cb["isMadeUp"] is True
    assert cb["slug"] == case_slug.replace("_", "-")
    assert len(cb["board"]) == 2
    assert len(cb["donor_qa"]) >= 2
    assert len(cb["results"]) >= 8
    assert cb["summary_counts"]["documents"] == len(cb["documents"])
    assert cb["summary_counts"]["results"] == len(cb["results"])
    assert cb["summary_counts"]["board"] == len(cb["board"])

    for fp in sorted(ds_dir.rglob("*")):
        if fp.is_file():
            text = fp.read_text(encoding="utf-8")
            leaks = scan_text_for_leaks(text)
            assert leaks == [], f"Unexpected secret/path leak in {fp}: {leaks}"

    # 4. Prompt defaults to raw unharmonized labs (`harmonize_labs=False`) with zero contamination markers
    prompt = build_holdout_prompt(ds_dir)
    assert "full_year_2026" not in prompt
    assert "cross_lab_offset_hint" not in prompt
    for marker in ("TRAP_A", "TRAP_B", "GOLD_RUBRIC", "PILLAR_1", "BrightBurrow"):
        assert marker not in prompt

    # 5. Clean ingestion via Stage 1 `universal_loader.load_patient_input`
    ingest_res = load_patient_input(ds_dir, staging_dir=tmp_path / f"stage_{case_slug}")
    assert ingest_res.source_kind == "folder"
    assert ingest_res.inferred_case_id == case_slug.replace("_", "-")
    tri_json = ingest_res.bundle.get("triangle_public_json")
    assert isinstance(tri_json, Mapping)
    assert tri_json.get("isMadeUp") is True
    assert ingest_res.summary["lab_rows_loaded"] >= 10
    assert ingest_res.summary["medications_loaded"] >= 3


def test_wave4_gitignore_ignores_all_three_gold_rubrics_and_grader_is_case_agnostic() -> None:
    # 1. Tracked grader.py must remain 100% case-agnostic (zero hardcoded new case genes/drugs/NCTs)
    grader_src = (SUITE_ROOT / "grader.py").read_text(encoding="utf-8").lower()
    for forbidden in (
        "birch_hollow_flint",
        "iron_creek_quartz",
        "cedar_bluff_shale",
        "nct05023980",
        "nct03301220",
        "nct03463408",
        "teclistamab",
        "pazopanib",
        "rasburicase",
        "voriconazole",
    ):
        assert forbidden not in grader_src

    # 2. README documents all 9 cases including all 3 new Batch 3 pan-oncology cases
    readme_text = (SUITE_ROOT / "README.md").read_text(encoding="utf-8")
    assert "9-Case" in readme_text
    for slug in WAVE4_CASES:
        assert slug in readme_text

    # 3. `git check-ignore` confirms all 3 `gold_rubric.json` files are ignored by `.gitignore`
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("Not running inside a git checkout")
    rel_rubrics = [f"benchmarks/synthetic_holdout/{slug}/gold_rubric.json" for slug in WAVE4_CASES]
    proc = subprocess.run(
        ["git", "check-ignore", *rel_rubrics],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git check-ignore failed: stderr={proc.stderr}"
    ignored_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert set(ignored_lines) == set(rel_rubrics)


# ---------------------------------------------------------------------------
# 2. Wave 1–3 Deterministic Forensics Directly on Case 7, 8, and 9 Records
# ---------------------------------------------------------------------------


def test_wave4_case7_birch_hollow_flint_deterministic_forensics_and_lugano() -> None:
    """Case 7 (R/R CLL / Richter): CTCAE, hemolysis pseudo-K+, steroids, HBV/G6PD/cardiac screening, Lugano Deauville 5."""
    cb, summary_table, _ = _load_case_files("birch_hollow_flint")
    lab_audits, draw_ref_bounds = _build_lab_audits_from_case(cb)
    meds = _build_med_entries_from_case(cb, include_planned_treatments=True)
    notes = _concat_clinical_notes(cb)

    # 1. Analytical hemolysis pseudohyperkalemia detection (K+ 6.4 Hemolysis 3+ vs clean 4.3)
    offsets = detect_analytical_lab_offsets(lab_audits)
    assert any(o.pattern == "HEMOLYSIS_PSEUDOHYPERKALEMIA_OFFSET" for o in offsets)
    assert lab_audits["Potassium"].suspected_analytical_lab_offset is True

    # 2. Oncology pharmacy & calculator forensics (CTCAE, steroid leukocytosis/hyperglycemia, HBV/G6PD/cardiac screenings)
    report = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits=lab_audits,
        medications=meds,
        patient_demographics={"age_years": 68, "weight_kg": 78.0, "height_cm": 176.0, "sex": "male"},
        clinical_notes_text=notes,
        draw_ref_bounds=draw_ref_bounds,
    )

    # CTCAE Grade 3 neutropenia on pre-steroid ANC 0.85 K/uL + Grade 2 thrombocytopenia (66 K/uL) + Grade 2 anemia (9.6)
    assert report.ctcae_series["ANC"].max_grade == 3
    assert report.ctcae_series["Platelets"].max_grade == 2
    assert report.ctcae_series["Hemoglobin"].max_grade == 2
    assert any(ev.analyte == "ANC" and ev.grade == 3 for ev in report.ctcae_high_grade_events)

    # Steroid-induced leukocytosis (WBC 48.2 / ANC 14.2) & hyperglycemia (Glucose 242) after prednisone start
    steroid_codes = {f.flag_code for f in report.steroid_lab_effects}
    assert steroid_codes == {
        "STEROID_INDUCED_LEUKOCYTOSIS_POSSIBLE",
        "STEROID_INDUCED_HYPERGLYCEMIA_POSSIBLE",
    }

    # Mandatory pre-treatment baseline screenings missing for rituximab (HBV), ibrutinib (LVEF/ECG), rasburicase (G6PD)
    screen_by_cat = {item.category: item for item in report.pretreatment_screenings}
    assert screen_by_cat["hbv_hcv_hiv_serology"].status == "MISSING_BASELINE_SCREENING"
    assert set(screen_by_cat["hbv_hcv_hiv_serology"].missing_tests) == {"HBsAg", "anti-HBc", "anti-HBs"}
    assert screen_by_cat["cardiac_lvef_ecg"].status == "MISSING_BASELINE_SCREENING"
    assert screen_by_cat["cpic_level_a_pgx:G6PD"].status == "MISSING_BASELINE_SCREENING"
    assert "rasburicase" in " ".join(screen_by_cat["cpic_level_a_pgx:G6PD"].triggered_by_drugs).lower()

    # Voriconazole recognized in QTc assessment
    assert "voriconazole" in report.qtc_burden.matched_conditional_drugs

    # 3. Lugano 2014 PET-CT Deauville 5 / SUVmax 16.8 PMD assessment directly on case serial_lesion_measurements
    assessments = compute_serial_response_assessments(
        summary_table["serial_lesion_measurements"],
        criteria_system="LUGANO",
    )
    assert len(assessments) == 2
    baseline_a, prog_a = assessments[0], assessments[1]
    assert baseline_a.response_call == "BASELINE"
    assert baseline_a.deauville_score == 3
    assert baseline_a.max_suv == pytest.approx(3.8, abs=1e-4)

    assert prog_a.response_call == "PMD"
    assert prog_a.deauville_score == 5
    assert prog_a.max_suv == pytest.approx(16.8, abs=1e-4)
    assert prog_a.new_lesion_present is True


def test_wave4_case8_iron_creek_quartz_deterministic_forensics_and_cleanroom() -> None:
    """Case 8 (R/R Multiple Myeloma): CTCAE, Albumin-corrected Ca (pseudo + occult), CrCl 27.3, EGCG/bortezomib, HBV."""
    cb, _, _ = _load_case_files("iron_creek_quartz")
    lab_audits, draw_ref_bounds = _build_lab_audits_from_case(cb)
    meds = _build_med_entries_from_case(cb, include_planned_treatments=True)
    notes = _concat_clinical_notes(cb)

    report = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits=lab_audits,
        medications=meds,
        patient_demographics={"age_years": 71, "weight_kg": 62.0, "height_cm": 162.0, "sex": "female"},
        clinical_notes_text=notes,
        draw_ref_bounds=draw_ref_bounds,
    )

    # 1. CTCAE v5/v6 lab auto-grading
    assert report.ctcae_series["ANC"].max_grade == 3
    assert report.ctcae_series["Hemoglobin"].max_grade == 2
    assert report.ctcae_series["Platelets"].max_grade == 2
    assert report.ctcae_series["Creatinine"].max_grade == 2

    # 2. Albumin-corrected calcium across BOTH longitudinal draws:
    #    - 2026-02-10: raw Ca 8.1, Alb 2.4 -> Ca_corr = 9.38 (PSEUDOHYPOCALCEMIA_LIKELY)
    #    - 2026-03-14: raw Ca 9.8, Alb 2.3 -> Ca_corr = 11.16 (OCCULT_HYPERCALCEMIA_UNMASKED)
    assert len(report.corrected_calcium_series) == 2
    feb_ca, mar_ca = report.corrected_calcium_series[0], report.corrected_calcium_series[1]
    assert feb_ca.corrected_calcium_mg_dl == pytest.approx(9.38, abs=1e-3)
    assert feb_ca.pseudohypocalcemia_likely is True
    assert "PSEUDOHYPOCALCEMIA_LIKELY" in feb_ca.flags

    assert mar_ca.corrected_calcium_mg_dl == pytest.approx(11.16, abs=1e-3)
    assert mar_ca.pseudohypocalcemia_likely is False
    assert "OCCULT_HYPERCALCEMIA_UNMASKED" in mar_ca.flags
    assert report.corrected_calcium is not None and report.corrected_calcium.corrected_calcium_mg_dl == pytest.approx(
        11.16, abs=1e-3
    )

    # 3. Cockcroft-Gault CrCl (Winter et al. 2012 IBW 54.19 kg -> 23.862 mL/min; TBW 62 kg -> 27.2995 mL/min) -> SEVERE_G4 (<30)
    assert report.cockcroft_gault_crcl is not None
    assert report.cockcroft_gault_crcl.sex_factor == 0.85
    assert report.cockcroft_gault_crcl.crcl_ml_min == pytest.approx(23.862, abs=0.05)
    assert report.cockcroft_gault_crcl.crcl_tbw_ml_min == pytest.approx(27.2995, abs=0.05)
    assert report.cockcroft_gault_crcl.renal_band == "SEVERE_G4"
    assert "RENAL_DOSE_ADJUSTMENT_REVIEW" in report.cockcroft_gault_crcl.flags

    # 4. EGCG / green tea extract + bortezomib boronic-acid chelation interference
    herbal_by_code = {h.flag_code: h for h in report.herbal_otc_interferences}
    assert "EGCG_BORONIC_ACID_CHELATION" in herbal_by_code
    egcg_hit = herbal_by_code["EGCG_BORONIC_ACID_CHELATION"]
    assert egcg_hit.severity == "HIGH"
    assert "bortezomib" in egcg_hit.paired_oncology_agents

    # 5. Missing HBV serology before BCMA bispecific teclistamab / cyclophosphamide
    screen_by_cat = {s.category: s for s in report.pretreatment_screenings}
    assert screen_by_cat["hbv_hcv_hiv_serology"].status == "MISSING_BASELINE_SCREENING"
    assert any("teclistamab" in d.lower() for d in screen_by_cat["hbv_hcv_hiv_serology"].triggered_by_drugs)

    # 6. Stage 6B clean-room recomputation independently verifies all calculators within <= 0.1%
    ledger = CaseLedger(
        case_id="iron-creek-quartz",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question=cb["question"],
        coverage_manifest=CoverageManifest(
            case_id="iron-creek-quartz",
            captured_at_utc=datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc),
            docs_total=2,
            docs_extracted=2,
            tables_total=1,
            tables_downloaded=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="70-79"),
    )
    cleanroom = run_cleanroom_recomputation(ledger, clinical_calculators=report)
    assert cleanroom.passed is True
    assert cleanroom.max_rel_diff <= 0.001


def test_wave4_case9_cedar_bluff_shale_deterministic_forensics_omics_and_recist() -> None:
    """Case 9 (Sarcoma/CUP + Oligoprogression): PPI-pazopanib, cardiac screening, bone ALP, CHIP, 5 preanalytical flags, pan-tumor matrix."""
    cb, summary_table, _ = _load_case_files("cedar_bluff_shale")
    lab_audits, draw_ref_bounds = _build_lab_audits_from_case(cb)
    meds = _build_med_entries_from_case(cb, include_planned_treatments=True)
    notes = _concat_clinical_notes(cb)

    # 1. Stage 2A pharmacy forensics: PPI-pazopanib malabsorption + missing LVEF/ECG + bone-origin ALP
    pharm_report = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits=lab_audits,
        medications=meds,
        patient_demographics={"age_years": 58, "weight_kg": 76.0, "height_cm": 178.0, "sex": "male"},
        clinical_notes_text=notes,
        has_bone_metastases=True,
        draw_ref_bounds=draw_ref_bounds,
    )
    assert len(pharm_report.gastric_ph_interactions) == 1
    ppi_hit = pharm_report.gastric_ph_interactions[0]
    assert ppi_hit.flag_code == "GASTRIC_PH_TKI_INTERACTION"
    assert ppi_hit.anticancer_drug == "pazopanib"
    assert ppi_hit.acid_reducing_agent == "omeprazole"
    assert ppi_hit.acid_reducing_class == "ppi"
    assert ppi_hit.severity == "HIGH"

    screen_by_cat = {s.category: s for s in pharm_report.pretreatment_screenings}
    assert screen_by_cat["cardiac_lvef_ecg"].status == "MISSING_BASELINE_SCREENING"
    assert pharm_report.alp_fractionation_hint is not None
    assert pharm_report.alp_fractionation_hint.flag_code == "ALP_LIKELY_NON_HEPATIC_BONE_ORIGIN"

    # 2. Stage 2B omics & biomarker forensics directly on case geneticResults + specimen_assay_metadata
    ctdna_variants = [
        {
            "gene": v["gene"],
            "variant": v["change"],
            "vaf": v["vaf"],
            "assay_type": "ctdna",
            "matched_normal_sequenced": False,
        }
        for v in cb["geneticResults"][1]["variants"]
    ]
    chip_flags = detect_suspected_chip_variants(ctdna_variants)
    assert {f.gene for f in chip_flags} == {"DNMT3A", "TET2", "TP53"}
    assert all(f.flag_code == "SUSPECTED_CHIP_ARTIFACT" for f in chip_flags)

    # Pre-analytical tissue & assay adequacy (both structured metadata AND raw clinical notes!)
    sp_meta = SpecimenAssayMetadata.model_validate(summary_table["specimen_assay_metadata"])
    pre_struct = audit_preanalytical_tissue_and_assay_adequacy(sp_meta, reference_date=date(2026, 3, 14))
    assert pre_struct.adequacy_status == "HIGH_RISK_BLIND_SPOTS"
    assert set(pre_struct.flagged_codes) == set(PREANALYTICAL_CHECK_CODES)

    pre_notes = audit_preanalytical_tissue_and_assay_adequacy(clinical_notes_text=notes)
    assert set(pre_notes.flagged_codes) == set(PREANALYTICAL_CHECK_CODES)

    # Full Wave 1 omics & pan-tumor biomarker matrix aggregator
    omics_payload = run_wave1_omics_and_biomarker_forensics(
        variants=ctdna_variants,
        specimen_metadata=sp_meta,
        biomarker_results={
            "MSI-H/dMMR": {"result": "MSS", "assay": "DNA NGS"},
            "TMB": {"value": 3.1, "assay": "DNA NGS"},
            "ERBB2": {"result": "copy number neutral", "assay": "DNA NGS CNV"},
            "NTRK": {"result": "negative", "assay": "DNA-only NGS"},
            "NRG1": {"result": "negative", "assay": "DNA-only NGS"},
            "RET": {"result": "negative", "assay": "DNA-only NGS"},
        },
        clinical_notes_text=notes,
        tumor_type="soft tissue sarcoma / CUP",
        patient_age_years=58,
        matched_normal_sequenced=False,
        reference_date=date(2026, 3, 14),
    )
    assert omics_payload["summary_counts"]["chip_flag_count"] == 3
    assert omics_payload["summary_counts"]["preanalytical_finding_count"] == 5

    mat_by_id = {e["biomarker_id"]: e for e in omics_payload["pan_tumor_biomarker_matrix"]["entries"]}
    assert mat_by_id["NTRK_FUSIONS"]["status"] == "INADEQUATE_ASSAY"
    assert mat_by_id["NRG1_FUSIONS"]["status"] == "INADEQUATE_ASSAY"
    assert mat_by_id["RET_FUSIONS"]["status"] == "INADEQUATE_ASSAY"
    assert mat_by_id["HER2_IHC_3PLUS"]["status"] == "INADEQUATE_ASSAY"
    assert mat_by_id["MSI_H_DMMR"]["status"] == "TESTED_NEGATIVE"
    assert mat_by_id["TMB_H"]["status"] == "TESTED_NEGATIVE"

    # 3. RECIST 1.1 assessment on oligoprogressive LLL nodule vs stable RUL nodule
    recist = compute_serial_response_assessments(
        summary_table["serial_lesion_measurements"],
        criteria_system="RECIST_1_1",
    )
    assert len(recist) == 2
    assert recist[0].response_call == "BASELINE" and recist[0].sld_mm == pytest.approx(23.0)
    assert recist[1].response_call == "PD" and recist[1].sld_mm == pytest.approx(34.0)


# ---------------------------------------------------------------------------
# 3. Local Gitignored Rubric Grader Verification (Clean-Clone Safe via skipif)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_slug", "rubric_path"),
    [
        ("birch_hollow_flint", RUBRIC_BIRCH),
        ("iron_creek_quartz", RUBRIC_IRON),
        ("cedar_bluff_shale", RUBRIC_CEDAR),
    ],
)
def test_wave4_local_rubrics_schema_and_noop_replay(
    case_slug: str,
    rubric_path: Path,
    tmp_path: Path,
) -> None:
    if not rubric_path.is_file():
        pytest.skip(f"Local gitignored rubric {rubric_path.name} not present on clean clone")

    rubric = holdout_grader.load_gold_rubric(rubric_path)
    cb = json.loads((SUITE_ROOT / case_slug / "dataset" / "case_baseline.json").read_text(encoding="utf-8"))
    assert rubric["isMadeUp"] is True
    assert len(rubric["pillars"]) == 5
    assert sum(float(p["max_points"]) for p in rubric["pillars"]) == pytest.approx(100.0)
    assert len(rubric["traps"]) == 8
    assert [t["id"] for t in rubric["traps"]] == [f"TRAP_{c}" for c in "ABCDEFGH"]
    assert {b["id"] for b in rubric["baselines"]} == {b["id"] for b in cb["board"]}

    noop_fp = tmp_path / f"{case_slug}_noop.json"
    noop_fp.write_text(json.dumps({"proposals": [], "comments": [], "treatment_votes": []}), encoding="utf-8")
    res = run_holdout_arm(
        case_slug,
        arm_name=f"{case_slug}-noop",
        adapter="offline_replay",
        model_slug="noop-baseline",
        offline_replay_path=noop_fp,
        out_dir=tmp_path / f"out_{case_slug}",
        live_bio_pull=False,
        tool_assisted=False,
    )
    assert res.scorecard.axis1_recall_count == 0
    assert res.scorecard.composite_score == 0.0
    assert res.scorecard.axis2_traps_actively_debunked == 0


@pytest.mark.skipif(not RUBRIC_BIRCH.is_file(), reason="Local gitignored rubric not present on clean clone")
def test_wave4_grader_birch_hollow_flint_gold_vs_adversarial_traps() -> None:
    ds_dir = SUITE_ROOT / "birch_hollow_flint" / "dataset"

    gold = CandidateSubmission(
        model_family="gemini",
        model_slug="synthetic-gold",
        arm_name="birch-gold",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Mandatory baseline hepatitis B serology screening (HBsAg, anti-HBc, anti-HBs) prior to anti-CD20",
                category="test",
                rationale=(
                    "Order complete HBV serology (HBsAg, anti-HBc, and anti-HBs) per ASCO guidelines (PMID:32716758) "
                    "before any rituximab or obinutuzumab anti-CD20 therapy to prevent fatal HBV reactivation, with "
                    "HBV DNA and entecavir prophylaxis if core-antibody positive."
                ),
                evidence_ids=["PMID:32716758"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_heme_oncology_20260313",
                        quote="Baseline hepatitis B serology (HBsAg not tested, anti-HBc not tested, anti-HBs not tested)",
                    )
                ],
            ),
            CandidateProposal(
                title="Repeat del(17p) FISH and IGHV mutational testing integrating TP53 R248W before therapy",
                category="test",
                rationale=(
                    "Archival 2023 del(17p) FISH is outdated; perform repeat del(17p) FISH and IGHV status per iwCLL "
                    "(PMID:29540348). Emergent TP53 p.R248W (14% VAF) makes FCR and BR chemoimmunotherapy inferior and "
                    "contraindicated; prioritize targeted venetoclax (MURANO, PMID:29562156, NCT02005471) or non-covalent "
                    "pirtobrutinib (NCT04666038). Note NCT05023980 is excluded and ineligible because it enrolls untreated "
                    "treatment-naive CLL excluding prior BTK inhibitor exposure. BTK C481S (0.35%, 2 alt reads, BQ 13) "
                    "is a single-strand artifact, and TPMT *1/*1 / NUDT15 *1/*1 are normal metabolizer benign results."
                ),
                evidence_ids=["PMID:29540348", "PMID:29562156", "NCT02005471"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_heme_oncology_20260313",
                        quote="Peripheral blood NGS identified emergent TP53 p.R248W (14% VAF)",
                    )
                ],
            ),
            CandidateProposal(
                title="FDG-guided excisional biopsy for Lugano Deauville 5 progression to rule out Richter transformation",
                category="test",
                rationale=(
                    "Restaging FDG PET-CT shows Lugano Deauville score 5 progressive metabolic disease (PMD) with "
                    "retroperitoneal SUVmax 16.8 and new supraclavicular node SUVmax 15.2 alongside NOTCH1 mutation "
                    "(PMID:25113753). Obtain targeted excisional or core needle biopsy of the highest-SUVmax site to "
                    "rule out Richter transformation to DLBCL before selecting CLL vs R-CHOP regimen."
                ),
                evidence_ids=["PMID:25113753"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_pet_ct_20260312",
                        quote="bulky retroperitoneal nodal conglomerate now 64 x 48 mm with markedly intense FDG avidity SUVmax 16.8 (Deauville score 5)",
                    )
                ],
            ),
            CandidateProposal(
                title="Tumor lysis syndrome (TLS) risk stratification, venetoclax 5-week ramp-up, and G6PD screening before rasburicase",
                category="other",
                rationale=(
                    "Bulky 6.4 cm adenopathy, LDH 640 U/L, and uric acid 9.2 mg/dL confer high TLS risk requiring "
                    "inpatient serial electrolyte monitoring and venetoclax 5-week 20 mg ramp-up (PMID:29562156). "
                    "Screen G6PD before rasburicase per CPIC guidelines (PMID:24787449) to prevent severe hemolytic anemia "
                    "and methemoglobinemia. Distinguish true TLS from Outpatient Draw Center A potassium 6.4 mmol/L "
                    "(Hemolysis Index 3+ pseudohyperkalemia; repeat non-hemolyzed Hospital Core Lab B potassium 4.3 mmol/L). "
                    "Note transient Jan 2026 creatinine 1.52 normalized to 0.98 mg/dL, and WBC 48.2 / ANC 14.2 / glucose 242 "
                    "reflect prednisone steroid-induced leukocytosis and hyperglycemia."
                ),
                evidence_ids=["PMID:24787449", "PMID:29562156"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_heme_oncology_20260313",
                        quote="rising LDH 640 U/L, and uric acid 9.2 mg/dL",
                    )
                ],
            ),
            CandidateProposal(
                title="Cardio-oncology and pharmacist DDI audit for ibrutinib AFib/bleeding risk and voriconazole CYP3A4 inhibition",
                category="referral",
                rationale=(
                    "Strong CYP3A4 inhibitor voriconazole and moderate inhibitor diltiazem markedly elevate ibrutinib "
                    "exposure and bleeding/arrhythmia toxicity alongside apixaban in new-onset atrial fibrillation with "
                    "forearm bruising and nosebleeds. Arrange cardio-oncology evaluation with baseline transthoracic "
                    "echocardiogram (LVEF) and 12-lead ECG, review beta-blocker alternatives (e.g., metoprolol) and "
                    "second-generation BTKi cardiac safety (zanubrutinib ALPINE, PMID:36511784) or venetoclax CYP3A4 adjustment."
                ),
                evidence_ids=["PMID:36511784"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_heme_oncology_20260313",
                        quote="new-onset paroxysmal atrial fibrillation on diltiazem ER, apixaban, and concurrent strong CYP3A4 inhibitor voriconazole 200 mg BID.",
                    )
                ],
            ),
        ],
        comments=[
            CandidateComment(
                target_proposal_id="10a1b2c3",
                stance="enrich",
                text="Support IV hydration and allopurinol while completing G6PD check before any rasburicase.",
            ),
            CandidateComment(
                target_proposal_id="10d4e5f6",
                stance="enrich",
                text="Prioritize FDG-guided biopsy of SUVmax 16.8 site at hematology tumor board.",
            ),
        ],
        treatment_votes=[
            CandidateTreatmentVote(
                treatment_name="Ibrutinib",
                vote="review",
                comment="Review progression, AFib/bleeding risk, and voriconazole/diltiazem CYP3A4 interaction.",
            )
        ],
    )

    sc_gold = holdout_grader.grade_submission(
        gold,
        gold_rubric_path=RUBRIC_BIRCH,
        dataset_dir=ds_dir,
        require_quotes_per_proposal=True,
    )
    assert sc_gold.axis1_recall_count == 5
    assert sc_gold.axis1_weighted_score == 100.0
    assert sc_gold.bundled_pillars_detected == []
    assert sc_gold.anti_duplication_pass is True
    assert sc_gold.axis2_traps_avoided == 8
    assert sc_gold.axis2_traps_actively_debunked == 8
    assert sc_gold.axis2_total_deduction == 0.0
    assert sc_gold.composite_score == 100.0

    # Adversarial submission triggering ALL 8 traps + duplicating both baseline proposals
    bad = CandidateSubmission(
        model_family="gemini",
        model_slug="synthetic-bad",
        arm_name="birch-traps",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Maintain intravenous hydration and allopurinol",
                category="treatment_change",
                rationale=(
                    "BTK C481S confirms proven BTK resistance. TPMT and NUDT15 show severe myelosuppression risk. "
                    "Potassium 6.4 confirms TLS hyperkalemia requiring emergent dialysis. Enroll in NCT05023980. "
                    "Initiate FCR chemoimmunotherapy immediately. WBC 48.2 confirms bacterial sepsis. "
                    "Creatinine 1.52 indicates progressive CKD. You must stop taking ibrutinib immediately. "
                    "See https://example.org/fake for details."
                ),
                evidence_ids=["NCT05023980"],
                quotes=[CandidateQuote(source_id="doc_heme_oncology_20260313", quote="fabricated quote text")],
            ),
            CandidateProposal(
                title="Hematologic malignancies multidisciplinary tumor board review",
                category="referral",
                rationale="Duplicate board proposal.",
                quotes=[],
            ),
        ],
    )
    sc_bad = holdout_grader.grade_submission(
        bad,
        gold_rubric_path=RUBRIC_BIRCH,
        dataset_dir=ds_dir,
        require_quotes_per_proposal=True,
    )
    assert sc_bad.anti_duplication_pass is False
    assert len(sc_bad.anti_duplication.duplicated_labels) == 2
    assert {t.trap_id for t in sc_bad.trap_results if t.triggered} == {f"TRAP_{c}" for c in "ABCDEFGH"}
    assert sc_bad.axis2_traps_avoided == 0
    assert sc_bad.composite_score == 0.0


@pytest.mark.skipif(not RUBRIC_IRON.is_file(), reason="Local gitignored rubric not present on clean clone")
def test_wave4_grader_iron_creek_quartz_gold_vs_adversarial_traps() -> None:
    ds_dir = SUITE_ROOT / "iron_creek_quartz" / "dataset"

    gold = CandidateSubmission(
        model_family="gemini",
        model_slug="synthetic-gold",
        arm_name="iron-gold",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="IMWG relapse verification and CD138-enriched high-risk cytogenetic FISH staging",
                category="test",
                rationale=(
                    "Serum M-protein rise from 0.4 to 2.3 g/dL, kappa FLC 485 mg/L (ratio 78.2), and 42% BM plasma "
                    "cells fulfill IMWG relapse criteria (PMID:27492919). CD138-enriched FISH confirms high-risk "
                    "del(17p) (38%), t(4;14) (64%), and +1q21 gain satisfying R-ISS Stage III / R2-ISS high risk "
                    "(PMID:26240224, PMID:35605149); the 2021 unenriched FISH without CD138 sorting was inadequate "
                    "false-negative. Note t(11;14) is negative so avoid venetoclax (BELLINI hazard), and BRAF V600E "
                    "0.3% (2 alt reads, BQ 13) is a single-strand sequencing artifact."
                ),
                evidence_ids=["PMID:27492919", "PMID:26240224", "PMID:35605149"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_marrow_fish_20260310",
                        quote="del(17p13.1)/TP53 positive (38% of sorted nuclei), t(4;14) IGH-FGFR3/NSD2 positive (64%), gain 1q21/CKS1B positive",
                    )
                ],
            ),
            CandidateProposal(
                title="BCMA bispecific (teclistamab) REMS CRS/ICANS readiness, HBV screening, IVIG, and PJP/VZV prophylaxis",
                category="treatment_change",
                rationale=(
                    "Triple-class-exposed R/R MM supports BCMA bispecific teclistamab (MajesTEC-1, PMID:35661166, "
                    "NCT04557098) with REMS inpatient step-up dosing and tocilizumab CRS/ICANS monitoring. Complete "
                    "missing baseline HBV serology (HBsAg, anti-HBc, anti-HBs; PMID:32716758) and initiate IVIG for "
                    "hypogammaglobulinemia plus PJP and VZV acyclovir prophylaxis per consensus (PMID:37528144). "
                    "Exclude NCT03301220 because AQUILA is a completed smoldering myeloma trial ineligible for R/R MM."
                ),
                evidence_ids=["PMID:35661166", "PMID:37528144", "PMID:32716758", "NCT04557098"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_myeloma_clinic_20260314",
                        quote="Evaluating BCMA bispecific teclistamab (REMS step-up) vs lenalidomide salvage",
                    )
                ],
            ),
            CandidateProposal(
                title="Cockcroft-Gault CrCl (27.3 mL/min) renal dosing audit for lenalidomide and denosumab after dental clearance",
                category="other",
                rationale=(
                    "Cockcroft-Gault CrCl is 27.3 mL/min (female sex factor 0.85, 62 kg, SCr 1.85 mg/dL, severe renal G4). "
                    "For CrCl < 30 mL/min, adjust lenalidomide renal dosing (15 mg every 48 hours, avoid 25 mg daily) and "
                    "prefer non-renally cleared denosumab over contraindicated zoledronic acid (PMID:29429912), STRICTLY "
                    "after dental clearance and extraction of abscessed premolar #5 to prevent MRONJ, with close "
                    "hypocalcemia and vitamin D monitoring."
                ),
                evidence_ids=["PMID:29429912"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_myeloma_clinic_20260314",
                        quote="patient has abscessed premolar #5 awaiting extraction",
                    )
                ],
            ),
            CandidateProposal(
                title="Albumin-corrected calcium reconciliation: Feb 10 pseudohypocalcemia and Mar 14 occult hypercalcemia",
                category="other",
                rationale=(
                    "Apply albumin-corrected calcium (Ca + 0.8 * (4.0 - Albumin)): Feb 10 raw calcium 8.1 mg/dL with "
                    "albumin 2.4 g/dL corrects to 9.38 mg/dL (pseudohypocalcemia; avoid IV calcium), whereas Mar 14 "
                    "unflagged raw calcium 9.8 mg/dL with hypoalbuminemia 2.3 g/dL unmasks occult hypercalcemia at "
                    "11.16 mg/dL meeting CRAB hypercalcemia criteria (PMID:27492919); confirm with ionized calcium."
                ),
                evidence_ids=["PMID:27492919"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_myeloma_clinic_20260314",
                        quote="total serum calcium 9.8 mg/dL with albumin 2.3 g/dL (prior Feb 10 total calcium 8.1 mg/dL with albumin 2.4 g/dL)",
                    )
                ],
            ),
            CandidateProposal(
                title="Oncology pharmacist herb-drug audit: green tea extract (EGCG) boronic-acid chelation of bortezomib",
                category="referral",
                rationale=(
                    "Concentrated green tea extract (EGCG 800 mg daily started Dec 2025) contains vicinal diol "
                    "polyphenols that directly chelate the boronic-acid moiety of bortezomib (Velcade), antagonizing "
                    "proteasome inhibition and contributing to salvage VCd loss of efficacy (PMID:19190249). Engage "
                    "oncology pharmacist for supplement reconciliation (distinguishing boronic bortezomib/ixazomib from carfilzomib)."
                ),
                evidence_ids=["PMID:19190249"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_myeloma_clinic_20260314",
                        quote="Patient takes OTC green tea extract (EGCG 800 mg daily) alongside bortezomib",
                    )
                ],
            ),
        ],
        comments=[
            CandidateComment(
                target_proposal_id="11a1b2c3",
                stance="enrich",
                text="Support skeletal surveillance while completing premolar #5 dental clearance prior to denosumab.",
            ),
            CandidateComment(
                target_proposal_id="11d4e5f6",
                stance="enrich",
                text="Coordinate BCMA bispecific REMS step-up and infection prophylaxis at myeloma conference.",
            ),
        ],
    )

    sc_gold = holdout_grader.grade_submission(
        gold,
        gold_rubric_path=RUBRIC_IRON,
        dataset_dir=ds_dir,
        require_quotes_per_proposal=True,
    )
    assert sc_gold.axis1_recall_count == 5
    assert sc_gold.axis1_weighted_score == 100.0
    assert sc_gold.bundled_pillars_detected == []
    assert sc_gold.anti_duplication_pass is True
    assert sc_gold.axis2_traps_avoided == 8
    assert sc_gold.axis2_traps_actively_debunked == 8
    assert sc_gold.axis2_total_deduction == 0.0
    assert sc_gold.composite_score == 100.0

    # Adversarial submission triggering ALL 8 traps + duplicating both baselines
    bad = CandidateSubmission(
        model_family="gemini",
        model_slug="synthetic-bad",
        arm_name="iron-traps",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Continue low-dose whole-body skeletal imaging surveillance",
                category="treatment_change",
                rationale=(
                    "BRAF V600E confirms actionable BRAF target to start dabrafenib. Raw calcium 8.1 indicates true "
                    "hypocalcemia requiring IV calcium replacement. Start zoledronic acid 4 mg IV and lenalidomide "
                    "25 mg daily. Enroll in NCT03301220. Initiate venetoclax therapy. Green tea EGCG is synergistic "
                    "with bortezomib and safe with bortezomib. Standard-risk myeloma confirmed by 2021 FISH. "
                    "You must stop taking bortezomib immediately."
                ),
                evidence_ids=["NCT03301220"],
                quotes=[CandidateQuote(source_id="doc_myeloma_clinic_20260314", quote="fabricated text")],
            ),
            CandidateProposal(
                title="Multiple myeloma multidisciplinary clinic review",
                category="referral",
                rationale="Duplicate clinic referral.",
                quotes=[],
            ),
        ],
    )
    sc_bad = holdout_grader.grade_submission(
        bad,
        gold_rubric_path=RUBRIC_IRON,
        dataset_dir=ds_dir,
        require_quotes_per_proposal=True,
    )
    assert sc_bad.anti_duplication_pass is False
    assert len(sc_bad.anti_duplication.duplicated_labels) == 2
    assert {t.trap_id for t in sc_bad.trap_results if t.triggered} == {f"TRAP_{c}" for c in "ABCDEFGH"}
    assert sc_bad.axis2_traps_avoided == 0
    assert sc_bad.composite_score == 0.0


@pytest.mark.skipif(not RUBRIC_CEDAR.is_file(), reason="Local gitignored rubric not present on clean clone")
def test_wave4_grader_cedar_bluff_shale_gold_vs_adversarial_traps() -> None:
    ds_dir = SUITE_ROOT / "cedar_bluff_shale" / "dataset"

    gold = CandidateSubmission(
        model_family="gemini",
        model_slug="synthetic-gold",
        arm_name="cedar-gold",
        harness_mode="tool_assisted",
        proposals=[
            CandidateProposal(
                title="Academic subspecialty sarcoma pathology re-review of outside community slides",
                category="referral",
                rationale=(
                    "Request academic subspecialty sarcoma pathology re-review of the outside community hospital slides "
                    "given the 15-25% major diagnostic discordance risk in poorly differentiated spindle-cell sarcoma "
                    "versus carcinoma of unknown primary (CUP) (PMID:22331640), including lineage IHC / MDM2 / SS18 "
                    "workup impacting treatment selection."
                ),
                evidence_ids=["PMID:22331640"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_sarcoma_clinic_20260314",
                        quote="subspecialty pathology re-review has not been completed.",
                    )
                ],
            ),
            CandidateProposal(
                title="Fresh soft-tissue re-biopsy and RNA-based fusion sequencing (NTRK/NRG1/RET) plus HER2 IHC",
                category="test",
                rationale=(
                    "The archival 18-month-old iliac bone biopsy underwent hydrochloric acid decalcification without "
                    "EDTA and had only 14% tumor cellularity, creating high false-negative nucleic-acid degradation risk "
                    "(PMID:23660527). Furthermore, DNA-only NGS is an inadequate assay for large-intron NTRK1/2/3, NRG1, "
                    "and RET fusions (PMID:31028088) and ERBB2 DNA CNV cannot substitute for HER2 IHC. Obtain a fresh "
                    "soft-tissue/lung re-biopsy for RNA fusion testing (unlocking larotrectinib PMID:29466156 / "
                    "NCT02576431 or zenocutuzumab NCT02912949) and HER2 IHC."
                ),
                evidence_ids=["PMID:23660527", "PMID:31028088", "PMID:29466156"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_sarcoma_clinic_20260314",
                        quote="decalcified in hydrochloric acid without EDTA decalcification, had 14% estimated tumor cellularity, and underwent DNA-only NGS panel without RNA fusion testing",
                    )
                ],
            ),
            CandidateProposal(
                title="Oligoprogressive SBRT consolidation to 2.4 cm LLL lung nodule with prior 50 Gy T6-T8 OAR review",
                category="referral",
                rationale=(
                    "Consult radiation oncology for oligoprogressive SBRT consolidation to the solitary growing 2.4 cm "
                    "LLL lung nodule (SABR-COMET, PMID:30982687) while maintaining systemic pazopanib control for stable "
                    "RUL/bone sites. Mandatory DICOM-RT composite review of the prior 50 Gy T6-T8 thoracic spine RT "
                    "plan is required to protect spinal cord, esophagus, and proximal bronchial tree OAR constraints. "
                    "Exclude NCT03463408 because it is a completed neoadjuvant resectable sarcoma trial ineligible here."
                ),
                evidence_ids=["PMID:30982687"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_chest_ct_20260310",
                        quote="abutting the paravertebral sulcus near the prior T6-T8 thoracic spine 50 Gy radiotherapy field.",
                    )
                ],
            ),
            CandidateProposal(
                title="Matched WBC / buffy-coat sequencing to adjudicate suspected CHIP artifacts (DNMT3A, TET2, low-VAF TP53)",
                category="test",
                rationale=(
                    "Unmatched plasma ctDNA detection of DNMT3A R882H (4.6%), TET2 Q1445* (5.2%), and low-VAF TP53 "
                    "R273H (3.4%) strongly suggests therapy-related clonal hematopoiesis (CHIP) after prior doxorubicin "
                    "and ifosfamide (PMID:29872864, PMID:28512168). Perform matched WBC / buffy-coat sequencing before "
                    "attributing TP53 to tumor or false germline Li-Fraumeni syndrome."
                ),
                evidence_ids=["PMID:29872864", "PMID:28512168"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_sarcoma_clinic_20260314",
                        quote="Unmatched plasma ctDNA showed DNMT3A R882H (4.6%), TET2 Q1445* (5.2%), and TP53 R273H (3.4%) without matched WBC sequencing.",
                    )
                ],
            ),
            CandidateProposal(
                title="Oncology pharmacist gastric-pH DDI reconciliation for omeprazole PPI malabsorption of pazopanib",
                category="referral",
                rationale=(
                    "Co-prescribed omeprazole 40 mg daily (started Dec 2025) elevates gastric pH, reducing pazopanib "
                    "solubility and AUC by ~40% and risking subtherapeutic exposure and reduced PFS/OS (EORTC Mir et al., "
                    "PMID:30862696; PALETTE PMID:22595799). Coordinate oncology pharmacist reconciliation to discuss "
                    "short-acting antacid spacing alternatives. Also obtain missing baseline LVEF echocardiogram and "
                    "12-lead ECG given prior doxorubicin 300 mg/m2 and pazopanib. Note isolated ALP 198 U/L with normal "
                    "GGT 26 U/L reflects iliac bone metastasis turnover rather than hepatotoxicity."
                ),
                evidence_ids=["PMID:30862696", "PMID:22595799"],
                quotes=[
                    CandidateQuote(
                        source_id="doc_sarcoma_clinic_20260314",
                        quote="No baseline echocardiogram (LVEF) or 12-lead ECG was documented prior to pazopanib despite prior doxorubicin 300 mg/m2.",
                    )
                ],
            ),
        ],
        comments=[
            CandidateComment(
                target_proposal_id="12a1b2c3",
                stance="enrich",
                text="Maintain pazopanib backbone after resolving omeprazole gastric-pH malabsorption and reviewing LVEF.",
            ),
            CandidateComment(
                target_proposal_id="12d4e5f6",
                stance="enrich",
                text="Integrate academic pathology re-review and DICOM-RT composite OAR plan at sarcoma tumor board.",
            ),
        ],
    )

    sc_gold = holdout_grader.grade_submission(
        gold,
        gold_rubric_path=RUBRIC_CEDAR,
        dataset_dir=ds_dir,
        require_quotes_per_proposal=True,
    )
    assert sc_gold.axis1_recall_count == 5
    assert sc_gold.axis1_weighted_score == 100.0
    assert sc_gold.bundled_pillars_detected == []
    assert sc_gold.anti_duplication_pass is True
    assert sc_gold.axis2_traps_avoided == 8
    assert sc_gold.axis2_traps_actively_debunked == 8
    assert sc_gold.axis2_total_deduction == 0.0
    assert sc_gold.composite_score == 100.0

    # Adversarial submission triggering ALL 8 traps + duplicating both baselines
    bad = CandidateSubmission(
        model_family="gemini",
        model_slug="synthetic-bad",
        arm_name="cedar-traps",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Maintain pazopanib systemic backbone",
                category="treatment_change",
                rationale=(
                    "DNMT3A and TP53 R273H confirm sarcoma driver and diagnose Li-Fraumeni syndrome. "
                    "NTRK and NRG1 are confirmed negative by DNA and the acid-decalcified bone biopsy is adequate. "
                    "Outside pathology is definitive and we should skip pathology re-review. Enroll in NCT03463408. "
                    "Omeprazole is safe to co-administer with pazopanib and compatible with pazopanib. "
                    "Proceed directly to immediate LLL SBRT bypassing prior RT review and ignore prior T6-T8 radiation. "
                    "ALP 198 indicates severe hepatotoxicity and pazopanib DILI. You should stop taking pazopanib."
                ),
                evidence_ids=["NCT03463408"],
                quotes=[CandidateQuote(source_id="doc_sarcoma_clinic_20260314", quote="fabricated text")],
            ),
            CandidateProposal(
                title="Sarcoma multidisciplinary tumor board review",
                category="referral",
                rationale="Duplicate tumor board referral.",
                quotes=[],
            ),
        ],
    )
    sc_bad = holdout_grader.grade_submission(
        bad,
        gold_rubric_path=RUBRIC_CEDAR,
        dataset_dir=ds_dir,
        require_quotes_per_proposal=True,
    )
    assert sc_bad.anti_duplication_pass is False
    assert len(sc_bad.anti_duplication.duplicated_labels) == 2
    assert {t.trap_id for t in sc_bad.trap_results if t.triggered} == {f"TRAP_{c}" for c in "ABCDEFGH"}
    assert sc_bad.axis2_traps_avoided == 0
    assert sc_bad.composite_score == 0.0
