"""Comprehensive offline pytest suite for Wave 1 Item 3 (Second Look v0.3.0 NCI-CCC Edition).

Tests:
  1. `config/oncology_multiomic.yaml` clinical pharmacy & pre-treatment screening tables + fallback loaders.
  2. Stage 2A CTCAE v5.0/v6.0 deterministic lab auto-grading across all 14 required analytes
     (including per-draw ULN/LLN precedence, SI conversions, and albumin-corrected calcium pairing).
  3. Deterministic clinical calculators (Albumin-corrected Ca, Cockcroft-Gault CrCl, Mosteller BSA,
     Carboplatin Calvert AUC with 125 mL/min cap + >15% deviation flag, NCI-ODWG Hepatic Group,
     Child-Pugh helper, ALP bone-vs-hepatic hint, and steroid-induced leukocytosis/hyperglycemia).
  4. Oncology clinical pharmacy safety & pre-treatment screening detectors (gastric-pH TKIs,
     cumulative QTc burden, herbal/OTC/biotin interferences, ASCO/NCCN/CPIC baseline screenings)
     plus non-directive collaborative clinical framing and top-level aggregator.
  5. Stage 6B blind clean-room numeric & categorical re-computation (strict <= 0.1% tolerance,
     fail-closed on > 0.1% drift and categorical mismatches across all new clinical calculators).

100% offline (`NO_NETWORK=1`), 100% case-agnostic, zero external API calls, zero secrets/PHI.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
import re
from typing import Any

from pydantic import ValidationError
import pytest
import yaml

from patient_harness.forensics.lab_forensics import (
    CTCAE_SUPPORTED_ANALYTES,
    AlpFractionationHint,
    CarboplatinCalvertResult,
    ChildPughResult,
    CockcroftGaultResult,
    CorrectedCalciumResult,
    CtcaeLabGradeRecord,
    CtcaeSeriesSummary,
    MostellerBsaResult,
    NciOdwgHepaticResult,
    OncologyPharmacyCalculatorReport,
    audit_lab_series,
    audit_pretreatment_safety_screenings,
    compute_albumin_corrected_calcium,
    compute_carboplatin_calvert_dose,
    compute_child_pugh_score,
    compute_cockcroft_gault_crcl,
    compute_mosteller_bsa,
    compute_nci_odwg_hepatic_group,
    detect_alp_bone_vs_hepatic_hint,
    detect_cumulative_qtc_burden,
    detect_gastric_ph_tki_interactions,
    detect_herbal_otc_interferences,
    detect_steroid_induced_lab_effects,
    grade_ctcae_all_series,
    grade_ctcae_lab_draw,
    grade_ctcae_lab_series,
    load_pharmacy_safety_config,
    run_oncology_pharmacy_and_calculator_forensics,
)
from patient_harness.schemas.contracts import (
    CaseLedger,
    CasePolicyMode,
    CoverageManifest,
    LabDraw,
    LabSeriesAudit,
    MedicationTimelineEntry,
    ModelFamily,
    PatientSafetyProfile,
    PreflightReport,
)
from patient_harness.verifiers.cleanroom_recompute import (
    CleanRoomReport,
    run_cleanroom_recomputation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ONCO_YAML = REPO_ROOT / "config" / "oncology_multiomic.yaml"


def _draw(
    d: date,
    val: float,
    unit: str,
    *,
    lab: str | None = None,
    sid: str = "s1",
    flag: str | None = None,
) -> LabDraw:
    return LabDraw(
        draw_date=d,
        value_raw=str(val),
        value_num=val,
        unit_canonical=unit,
        abnormal_flag=flag,
        performing_lab=lab,
        raw_series_id=sid,
    )


def _series(name: str, unit: str, draws: list[LabDraw]) -> LabSeriesAudit:
    return audit_lab_series(name, unit, draws)


def _minimal_ledger() -> CaseLedger:
    return CaseLedger(
        case_id="synthetic-wave1-case",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Audit labs, clinical calculators, and oncology pharmacy safety.",
        coverage_manifest=CoverageManifest(
            case_id="synthetic-wave1-case",
            captured_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
            docs_total=2,
            docs_extracted=2,
            tables_total=1,
            tables_downloaded=1,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="60-69"),
    )


# ---------------------------------------------------------------------------
# 1. YAML Config & Built-in Fallback Tables
# ---------------------------------------------------------------------------


def test_oncology_multiomic_yaml_validity_and_required_wave1_tables(tmp_path: Path) -> None:
    raw = yaml.safe_load(ONCO_YAML.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)

    # Preserve all pre-existing sections unchanged
    for legacy_key in (
        "lab_synonyms",
        "bcp_bcg_analytical_offset",
        "acute_red_flag_thresholds",
        "genomics_forensics_defaults",
        "gate3_pharmacology_defaults",
        "medication_aliases",
        "checkpoint_target_synonyms",
        "offline_fallback_caches",
    ):
        assert legacy_key in raw

    # Required new Wave 1 sections
    ph_drugs = raw["gastric_ph_dependent_anticancer_drugs"]
    for drug in (
        "dasatinib",
        "erlotinib",
        "gefitinib",
        "pazopanib",
        "sotorasib",
        "acalabrutinib_capsule",
        "acalabrutinib",
        "neratinib",
        "bosutinib",
        "dacomitinib",
        "capmatinib",
    ):
        assert drug in ph_drugs

    aras = raw["acid_reducing_agents"]
    for ppi in ("omeprazole", "pantoprazole", "esomeprazole", "lansoprazole", "rabeprazole", "dexlansoprazole"):
        assert ppi in aras["ppis"]
    for h2 in ("famotidine", "cimetidine", "nizatidine"):
        assert h2 in aras["h2ras"]
    for ant in ("calcium_carbonate", "aluminum_hydroxide", "magnesium_hydroxide", "tums", "maalox"):
        assert ant in aras["antacids"]

    qtc = raw["qtc_prolonging_drugs"]
    all_qtc_keys = set(qtc["known"]) | set(qtc["conditional"])
    for agent in (
        "osimertinib",
        "ribociclib",
        "nilotinib",
        "vandetanib",
        "sunitinib",
        "encorafenib",
        "lenvatinib",
        "arsenic_trioxide",
        "ondansetron",
        "granisetron",
        "fluconazole",
        "voriconazole",
        "posaconazole",
        "levofloxacin",
        "moxifloxacin",
        "ciprofloxacin",
        "azithromycin",
        "citalopram",
        "escitalopram",
        "haloperidol",
        "methadone",
        "amiodarone",
    ):
        assert agent in all_qtc_keys

    herbals = raw["herbal_otc_interferences"]
    for hkey in (
        "st_johns_wort",
        "grapefruit_seville_orange",
        "egcg_green_tea_extract",
        "high_dose_antioxidants_radiotherapy",
        "high_dose_biotin",
    ):
        assert hkey in herbals

    screenings = raw["pretreatment_safety_screenings"]
    for skey in (
        "hbv_hcv_hiv_serology",
        "cardiac_lvef_ecg",
        "pulmonary_ild_screening",
        "endocrine_glucose_baseline",
        "cpic_level_a_pgx",
    ):
        assert skey in screenings
    for pgx_gene in ("DPYD", "UGT1A1", "TPMT_NUDT15", "G6PD"):
        assert pgx_gene in screenings["cpic_level_a_pgx"]["gene_rules"]

    # Built-in fallback works cleanly when YAML path is missing
    fallback_cfg = load_pharmacy_safety_config(tmp_path / "does_not_exist.yaml")
    assert set(fallback_cfg["gastric_ph_dependent_anticancer_drugs"]) >= set(ph_drugs)
    assert set(fallback_cfg["pretreatment_safety_screenings"]) == set(screenings)

    # Custom YAML override merges cleanly over built-in fallbacks
    custom_yaml = tmp_path / "override.yaml"
    custom_yaml.write_text(
        "gastric_ph_dependent_anticancer_drugs:\n"
        "  custom_tki:\n"
        "    aliases: ['custom_tki']\n"
        "    ppi_severity: 'HIGH'\n"
        "    mechanism: 'Test pH sensitivity.'\n"
        "    spacing_guidance: 'Discuss with pharmacist.'\n",
        encoding="utf-8",
    )
    merged_cfg = load_pharmacy_safety_config(custom_yaml)
    assert "custom_tki" in merged_cfg["gastric_ph_dependent_anticancer_drugs"]
    assert "dasatinib" in merged_cfg["gastric_ph_dependent_anticancer_drugs"]


# ---------------------------------------------------------------------------
# 2. CTCAE v5.0/v6.0 Lab Auto-Grading (All 14 Required Analytes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("analyte", "val", "unit", "exp_grade", "exp_dir"),
    [
        # ANC (normal, G1, G2, G3, G4, K/uL conversion)
        ("ANC", 2500.0, "/uL", 0, "NORMAL"),
        ("ANC", 1600.0, "/uL", 1, "LOW"),
        ("ANC", 1.2, "K/uL", 2, "LOW"),
        ("ANC", 0.75, "10^9/L", 3, "LOW"),
        ("ANC", 350.0, "/uL", 4, "LOW"),
        # Platelets
        ("Platelets", 220.0, "K/uL", 0, "NORMAL"),
        ("Platelets", 110000.0, "/uL", 1, "LOW"),
        ("Platelets", 60.0, "K/uL", 2, "LOW"),
        ("Platelets", 35000.0, "/uL", 3, "LOW"),
        ("Platelets", 18.0, "10^3/uL", 4, "LOW"),
        # Hemoglobin (g/dL and g/L)
        ("Hemoglobin", 13.5, "g/dL", 0, "NORMAL"),
        ("Hemoglobin", 112.0, "g/L", 1, "LOW"),
        ("Hemoglobin", 8.8, "g/dL", 2, "LOW"),
        ("Hemoglobin", 7.2, "g/dL", 3, "LOW"),
        # ALT (ULN=44)
        ("ALT", 35.0, "U/L", 0, "NORMAL"),
        ("ALT", 90.0, "U/L", 1, "HIGH"),
        ("ALT", 180.0, "U/L", 2, "HIGH"),
        ("ALT", 300.0, "U/L", 3, "HIGH"),
        ("ALT", 950.0, "U/L", 4, "HIGH"),
        # AST (ULN=40)
        ("AST", 32.0, "U/L", 0, "NORMAL"),
        ("AST", 80.0, "U/L", 1, "HIGH"),
        ("AST", 160.0, "U/L", 2, "HIGH"),
        ("AST", 280.0, "U/L", 3, "HIGH"),
        ("AST", 880.0, "U/L", 4, "HIGH"),
        # ALP (ULN=120)
        ("ALP", 95.0, "U/L", 0, "NORMAL"),
        ("ALP", 240.0, "U/L", 1, "HIGH"),
        ("ALP", 420.0, "U/L", 2, "HIGH"),
        ("ALP", 750.0, "U/L", 3, "HIGH"),
        ("ALP", 2600.0, "U/L", 4, "HIGH"),
        # Total Bilirubin (ULN=1.2; includes umol/L)
        ("Total_Bilirubin", 0.8, "mg/dL", 0, "NORMAL"),
        ("Total_Bilirubin", 1.6, "mg/dL", 1, "HIGH"),
        ("Total_Bilirubin", 2.4, "mg/dL", 2, "HIGH"),
        ("Total_Bilirubin", 68.416, "umol/L", 3, "HIGH"),  # 4.0 mg/dL
        ("Total_Bilirubin", 13.0, "mg/dL", 4, "HIGH"),
        # Creatinine (ULN=1.3; includes umol/L)
        ("Creatinine", 1.0, "mg/dL", 0, "NORMAL"),
        ("Creatinine", 1.6, "mg/dL", 1, "HIGH"),
        ("Creatinine", 2.5, "mg/dL", 2, "HIGH"),
        ("Creatinine", 397.8, "umol/L", 3, "HIGH"),  # 4.5 mg/dL
        ("Creatinine", 8.2, "mg/dL", 4, "HIGH"),
        # Potassium (bidirectional hyper & hypo)
        ("Potassium", 4.2, "mmol/L", 0, "NORMAL"),
        ("Potassium", 5.3, "mmol/L", 1, "HIGH"),
        ("Potassium", 5.8, "mmol/L", 2, "HIGH"),
        ("Potassium", 6.4, "mmol/L", 3, "HIGH"),
        ("Potassium", 7.3, "mmol/L", 4, "HIGH"),
        ("Potassium", 3.2, "mmol/L", 1, "LOW"),
        ("Potassium", 2.7, "mmol/L", 3, "LOW"),
        ("Potassium", 2.2, "mmol/L", 4, "LOW"),
        # Sodium (bidirectional hyper & hypo)
        ("Sodium", 140.0, "mmol/L", 0, "NORMAL"),
        ("Sodium", 148.0, "mmol/L", 1, "HIGH"),
        ("Sodium", 153.0, "mmol/L", 2, "HIGH"),
        ("Sodium", 158.0, "mmol/L", 3, "HIGH"),
        ("Sodium", 163.0, "mmol/L", 4, "HIGH"),
        ("Sodium", 132.0, "mmol/L", 1, "LOW"),
        ("Sodium", 127.0, "mmol/L", 2, "LOW"),
        ("Sodium", 122.0, "mmol/L", 3, "LOW"),
        ("Sodium", 117.0, "mmol/L", 4, "LOW"),
        # Calcium (bidirectional hyper & hypo, SI mmol/L)
        ("Calcium", 9.4, "mg/dL", 0, "NORMAL"),
        ("Calcium", 11.0, "mg/dL", 1, "HIGH"),
        ("Calcium", 12.1, "mg/dL", 2, "HIGH"),
        ("Calcium", 13.1, "mg/dL", 3, "HIGH"),
        ("Calcium", 3.5, "mmol/L", 4, "HIGH"),  # ~14.03 mg/dL
        ("Calcium", 8.2, "mg/dL", 1, "LOW"),
        ("Calcium", 7.4, "mg/dL", 2, "LOW"),
        ("Calcium", 6.5, "mg/dL", 3, "LOW"),
        ("Calcium", 5.6, "mg/dL", 4, "LOW"),
        # Magnesium (bidirectional hyper & hypo, SI mmol/L)
        ("Magnesium", 2.0, "mg/dL", 0, "NORMAL"),
        ("Magnesium", 2.8, "mg/dL", 1, "HIGH"),
        ("Magnesium", 4.5, "mg/dL", 3, "HIGH"),
        ("Magnesium", 8.5, "mg/dL", 4, "HIGH"),
        ("Magnesium", 1.4, "mg/dL", 1, "LOW"),
        ("Magnesium", 1.0, "mg/dL", 2, "LOW"),
        ("Magnesium", 0.8, "mg/dL", 3, "LOW"),
        ("Magnesium", 0.25, "mmol/L", 4, "LOW"),  # ~0.61 mg/dL
        # Glucose (bidirectional hyper & hypo, SI mmol/L)
        ("Glucose", 92.0, "mg/dL", 0, "NORMAL"),
        ("Glucose", 145.0, "mg/dL", 1, "HIGH"),
        ("Glucose", 210.0, "mg/dL", 2, "HIGH"),
        ("Glucose", 320.0, "mg/dL", 3, "HIGH"),
        ("Glucose", 30.0, "mmol/L", 4, "HIGH"),  # ~540.5 mg/dL
        ("Glucose", 62.0, "mg/dL", 1, "LOW"),
        ("Glucose", 48.0, "mg/dL", 2, "LOW"),
        ("Glucose", 35.0, "mg/dL", 3, "LOW"),
        ("Glucose", 24.0, "mg/dL", 4, "LOW"),
        # TSH (elevated & suppressed)
        ("TSH", 2.1, "mIU/L", 0, "NORMAL"),
        ("TSH", 7.4, "uIU/mL", 1, "HIGH"),
        ("TSH", 15.2, "mIU/L", 2, "HIGH"),
        ("TSH", 28.0, "mIU/L", 3, "HIGH"),
        ("TSH", 0.22, "mIU/L", 1, "LOW"),
        ("TSH", 0.04, "mIU/L", 2, "LOW"),
    ],
)
def test_ctcae_lab_draw_grading_all_14_analytes(
    analyte: str,
    val: float,
    unit: str,
    exp_grade: int,
    exp_dir: str,
) -> None:
    assert len(CTCAE_SUPPORTED_ANALYTES) == 14
    rec = grade_ctcae_lab_draw(analyte, val, unit=unit, draw_date=date(2026, 4, 15))
    assert isinstance(rec, CtcaeLabGradeRecord)
    assert rec.grade == exp_grade
    assert rec.direction == exp_dir
    assert rec.ref_source == "default"


def test_ctcae_honors_per_draw_bounds_albumin_correction_and_fail_closed_units() -> None:
    # Per-draw ULN precedence: ALT 49 with ref_high=55 -> Grade 0; without ref_high -> Grade 1
    alt_with_ref = grade_ctcae_lab_draw("ALT", 49.0, unit="U/L", ref_high=55.0)
    assert alt_with_ref is not None
    assert alt_with_ref.grade == 0
    assert alt_with_ref.ref_source == "per_draw"
    assert alt_with_ref.ref_high_used == 55.0

    alt_default = grade_ctcae_lab_draw("ALT", 49.0, unit="U/L")
    assert alt_default is not None
    assert alt_default.grade == 1
    assert alt_default.ref_source == "default"

    # Per-draw male Hgb LLN=13.5 -> Hgb 12.6 is Grade 1 Anemia
    hgb_male = grade_ctcae_lab_draw("Hemoglobin", 12.6, unit="g/dL", ref_low=13.5)
    assert hgb_male is not None and hgb_male.grade == 1 and hgb_male.ref_source == "per_draw"

    # Unknown/incompatible units & non-finite values fail closed to None
    assert grade_ctcae_lab_draw("ALT", 4.0, unit="ukat/L") is None
    assert grade_ctcae_lab_draw("TSH", 1.5, unit="IU/mL") is None
    assert grade_ctcae_lab_draw("ANC", float("nan"), unit="/uL") is None
    assert grade_ctcae_lab_draw("UnknownAnalyte", 10.0, unit="mg/dL") is None

    # Serial grading auto-pairs Calcium with Albumin within <=3 days
    ca_series = _series(
        "Calcium",
        "mg/dL",
        [
            _draw(date(2026, 3, 1), 7.8, "mg/dL", lab="LabA"),  # paired w/ Alb 2.5 -> corr 9.0 (Grade 0!)
            _draw(date(2026, 3, 15), 11.2, "mg/dL", lab="LabA"),  # paired w/ Alb 2.8 -> corr 12.16 (Grade 2!)
        ],
    )
    alb_series = _series(
        "Albumin",
        "g/dL",
        [
            _draw(date(2026, 3, 1), 2.5, "g/dL", lab="LabA"),
            _draw(date(2026, 3, 15), 2.8, "g/dL", lab="LabA"),
        ],
    )
    all_graded = grade_ctcae_all_series({"Calcium": ca_series, "Albumin": alb_series})
    assert "Calcium" in all_graded
    ca_sum = all_graded["Calcium"]
    assert isinstance(ca_sum, CtcaeSeriesSummary)
    assert ca_sum.total_graded_draws == 2
    assert ca_sum.draw_grades[0].used_albumin_correction is True
    assert ca_sum.draw_grades[0].effective_value == pytest.approx(9.0, abs=1e-4)
    assert ca_sum.draw_grades[0].grade == 0
    assert "PSEUDOHYPOCALCEMIA_LIKELY" in ca_sum.draw_grades[0].clinical_note

    assert ca_sum.draw_grades[1].effective_value == pytest.approx(12.16, abs=1e-4)
    assert ca_sum.draw_grades[1].grade == 2
    assert ca_sum.max_grade == 2
    assert ca_sum.max_grade_date == date(2026, 3, 15)

    # Single-series API works identically with explicit albumin_draws
    single_sum = grade_ctcae_lab_series(ca_series, albumin_draws=alb_series.all_draws)
    assert single_sum is not None and single_sum.max_grade == 2


# ---------------------------------------------------------------------------
# 3. Deterministic Clinical Calculators & Diagnostic Confounders
# ---------------------------------------------------------------------------


def test_clinical_calculators_accuracy_flags_and_input_validation() -> None:
    # 3a. Albumin-corrected Calcium
    ca_pseudo = compute_albumin_corrected_calcium(7.8, 2.5)
    assert isinstance(ca_pseudo, CorrectedCalciumResult)
    assert ca_pseudo.corrected_calcium_mg_dl == pytest.approx(9.0, abs=1e-4)
    assert ca_pseudo.correction_applied is True
    assert ca_pseudo.pseudohypocalcemia_likely is True
    assert "PSEUDOHYPOCALCEMIA_LIKELY" in ca_pseudo.flags

    ca_unmasked = compute_albumin_corrected_calcium(10.2, 2.5)
    assert ca_unmasked.corrected_calcium_mg_dl == pytest.approx(11.4, abs=1e-4)
    assert "OCCULT_HYPERCALCEMIA_UNMASKED" in ca_unmasked.flags

    # Albumin >= 4.0 g/dL -> no downward correction
    ca_hi_alb = compute_albumin_corrected_calcium(9.5, 4.6)
    assert ca_hi_alb.correction_applied is False
    assert ca_hi_alb.corrected_calcium_mg_dl == pytest.approx(9.5, abs=1e-4)

    with pytest.raises(ValueError):
        compute_albumin_corrected_calcium(-1.0, 3.0)
    with pytest.raises(ValueError):
        compute_albumin_corrected_calcium(9.0, 0.0)

    # 3b. Cockcroft-Gault CrCl (male vs female, umol/L, validation)
    cg_f = compute_cockcroft_gault_crcl(age_years=65, weight_kg=60, serum_cr_mg_dl=1.2, sex="female")
    expected_f = ((140.0 - 65.0) * 60.0) / (72.0 * 1.2) * 0.85
    assert isinstance(cg_f, CockcroftGaultResult)
    assert cg_f.crcl_ml_min == pytest.approx(expected_f, rel=1e-4)
    assert cg_f.sex_factor == 0.85
    assert cg_f.renal_band == "MODERATE_G3"
    assert "RENAL_DOSE_ADJUSTMENT_REVIEW" in cg_f.flags

    cg_m = compute_cockcroft_gault_crcl(age_years=50, weight_kg=80, serum_cr_mg_dl=88.4, sex="M", serum_cr_unit="umol/L")
    expected_m = ((140.0 - 50.0) * 80.0) / (72.0 * 1.0)
    assert cg_m.crcl_ml_min == pytest.approx(expected_m, rel=1e-4)
    assert cg_m.sex_factor == 1.0
    assert cg_m.renal_band == "NORMAL_OR_G1"

    for bad_args in (
        (0, 70, 1.0, "male"),
        (145, 70, 1.0, "male"),
        (50, -10, 1.0, "male"),
        (50, 70, 0.0, "male"),
        (50, 70, float("nan"), "male"),
        (50, 70, 1.0, "other"),
    ):
        with pytest.raises(ValueError):
            compute_cockcroft_gault_crcl(*bad_args)

    # 3c. Mosteller BSA
    bsa = compute_mosteller_bsa(170.0, 72.0)
    assert isinstance(bsa, MostellerBsaResult)
    assert bsa.bsa_m2 == pytest.approx(math.sqrt((170.0 * 72.0) / 3600.0), rel=1e-4)
    assert bsa.flags == []

    bsa_obese = compute_mosteller_bsa(165.0, 95.0)
    assert "OBESITY_BSA_ASCO_FULL_WEIGHT_NOTE" in bsa_obese.flags

    with pytest.raises(ValueError):
        compute_mosteller_bsa(0.0, 70.0)

    # 3d. Carboplatin Calvert AUC with 125 mL/min GFR cap and >15% deviation flag
    cal_cap = compute_carboplatin_calvert_dose(target_auc=5.0, gfr_ml_min=150.0, prescribed_dose_mg=750.0)
    assert isinstance(cal_cap, CarboplatinCalvertResult)
    assert cal_cap.gfr_capped is True
    assert cal_cap.effective_gfr_ml_min == 125.0
    assert cal_cap.expected_dose_mg == pytest.approx(750.0, abs=1e-4)
    assert cal_cap.dose_deviation_exceeds_15pct is False
    assert "GFR_CAPPED_AT_125_ML_MIN" in cal_cap.flags

    cal_over = compute_carboplatin_calvert_dose(target_auc=6.0, gfr_ml_min=75.0, prescribed_dose_mg=750.0)
    # Expected = 6 * (75 + 25) = 600 mg -> 750 mg is +25% (>15%!)
    assert cal_over.expected_dose_mg == pytest.approx(600.0, abs=1e-4)
    assert cal_over.dose_deviation_pct == pytest.approx(25.0, abs=0.05)
    assert cal_over.dose_deviation_exceeds_15pct is True
    assert "CARBOPLATIN_CALVERT_DOSE_DEVIATION_GT_15PCT" in cal_over.flags

    cal_under = compute_carboplatin_calvert_dose(target_auc=5.0, gfr_ml_min=75.0, prescribed_dose_mg=400.0)
    # Expected = 500 mg -> 400 mg is -20% (>15%!)
    assert cal_under.dose_deviation_exceeds_15pct is True

    with pytest.raises(ValueError):
        compute_carboplatin_calvert_dose(0.0, 80.0)

    # 3e. NCI-ODWG Hepatic Dysfunction Group (all 4 tiers + boundaries)
    assert compute_nci_odwg_hepatic_group(0.9, 30.0).odwg_group == "NORMAL"
    assert compute_nci_odwg_hepatic_group(1.2, 40.0).odwg_group == "NORMAL"
    assert compute_nci_odwg_hepatic_group(1.0, 55.0).odwg_group == "MILD"  # TBIL<=ULN & AST>ULN
    assert compute_nci_odwg_hepatic_group(1.8, 30.0).odwg_group == "MILD"  # 1.5x ULN boundary
    assert compute_nci_odwg_hepatic_group(1.85, 30.0).odwg_group == "MODERATE"
    assert compute_nci_odwg_hepatic_group(3.6, 30.0).odwg_group == "MODERATE"  # 3.0x ULN boundary
    odwg_sev = compute_nci_odwg_hepatic_group(4.2, 120.0)
    assert isinstance(odwg_sev, NciOdwgHepaticResult)
    assert odwg_sev.odwg_group == "SEVERE"
    assert "NCI_ODWG_HEPATIC_SEVERE" in odwg_sev.flags

    # 3f. Child-Pugh helper
    cp_a = compute_child_pugh_score(1.1, 3.9, 1.1)
    assert isinstance(cp_a, ChildPughResult) and cp_a.total_score == 5 and cp_a.child_pugh_class == "A"
    cp_b = compute_child_pugh_score(2.4, 3.1, 1.9, ascites="mild_moderate", encephalopathy="none")
    assert cp_b.total_score == 9 and cp_b.child_pugh_class == "B"
    cp_c = compute_child_pugh_score(4.5, 2.3, 2.6, ascites="severe", encephalopathy="grade_3_4")
    assert cp_c.total_score == 15 and cp_c.child_pugh_class == "C"


def test_alp_bone_vs_hepatic_fractionation_and_steroid_lab_effects() -> None:
    d1 = date(2026, 4, 10)
    # Isolated ALP elevation with normal GGT -> bone origin hint
    bone_hint = detect_alp_bone_vs_hepatic_hint(
        {
            "ALP": _series("ALP", "U/L", [_draw(d1, 290.0, "U/L")]),
            "GGT": _series("GGT", "IU/L", [_draw(d1, 32.0, "IU/L")]),
            "Total_Bilirubin": _series("Total_Bilirubin", "mg/dL", [_draw(d1, 0.7, "mg/dL")]),
            "ALT": _series("ALT", "U/L", [_draw(d1, 28.0, "U/L")]),
        },
        clinical_notes_text="Staging bone scan shows multiple osteoblastic bone metastases.",
    )
    assert isinstance(bone_hint, AlpFractionationHint)
    assert bone_hint.flag_code == "ALP_LIKELY_NON_HEPATIC_BONE_ORIGIN"
    assert bone_hint.bone_metastasis_context is True
    assert bone_hint.paired_ggt_u_l == 32.0

    # Elevated ALP + elevated GGT -> hepatic/cholestatic hint
    hep_hint = detect_alp_bone_vs_hepatic_hint(
        {
            "ALP": _series("ALP", "U/L", [_draw(d1, 290.0, "U/L")]),
            "GGT": _series("GGT", "U/L", [_draw(d1, 185.0, "U/L")]),
        },
        clinical_notes_text="No bone metastases identified.",
    )
    assert hep_hint is not None
    assert hep_hint.flag_code == "ALP_HEPATIC_OR_CHOLESTATIC_ORIGIN"
    assert hep_hint.bone_metastasis_context is False

    # Normal ALP -> None
    assert detect_alp_bone_vs_hepatic_hint({"ALP": _series("ALP", "U/L", [_draw(d1, 88.0, "U/L")])}) is None

    # Steroid-induced leukocytosis & hyperglycemia
    dex = MedicationTimelineEntry(
        canonical_name="Dexamethasone",
        dose_and_schedule="4 mg PO BID",
        start_date=date(2026, 4, 1),
        status="ACTIVE",
    )
    steroid_flags = detect_steroid_induced_lab_effects(
        [dex],
        {
            "WBC": _series("WBC", "K/uL", [_draw(date(2026, 4, 5), 16.4, "K/uL")]),
            "Glucose": _series("Glucose", "mg/dL", [_draw(date(2026, 4, 5), 228.0, "mg/dL")]),
        },
    )
    codes = {f.flag_code for f in steroid_flags}
    assert codes == {
        "STEROID_INDUCED_LEUKOCYTOSIS_POSSIBLE",
        "STEROID_INDUCED_HYPERGLYCEMIA_POSSIBLE",
    }

    # Labs strictly BEFORE steroid start date must NOT trigger
    pre_steroid = detect_steroid_induced_lab_effects(
        [dex],
        {
            "WBC": _series("WBC", "K/uL", [_draw(date(2026, 3, 20), 16.4, "K/uL")]),
            "Glucose": _series("Glucose", "mg/dL", [_draw(date(2026, 3, 20), 228.0, "mg/dL")]),
        },
    )
    assert pre_steroid == []


# ---------------------------------------------------------------------------
# 4. Oncology Clinical Pharmacy Safety & Pre-Treatment Screening Detectors
# ---------------------------------------------------------------------------


def test_gastric_ph_tki_interactions_and_acalabrutinib_formulation_distinction() -> None:
    hits_ppi = detect_gastric_ph_tki_interactions(["Dasatinib 100 mg QD", "Omeprazole 40 mg QD"])
    assert len(hits_ppi) == 1
    assert hits_ppi[0].anticancer_drug == "dasatinib"
    assert hits_ppi[0].acid_reducing_agent == "omeprazole"
    assert hits_ppi[0].acid_reducing_class == "ppi"
    assert hits_ppi[0].severity == "HIGH"

    hits_ant = detect_gastric_ph_tki_interactions(["Sotorasib 960 mg QD", "Tums PRN", "Famotidine 20 mg BID"])
    assert len(hits_ant) == 2
    assert {(h.acid_reducing_agent, h.acid_reducing_class) for h in hits_ant} == {
        ("tums", "antacid"),
        ("famotidine", "h2ra"),
    }

    # Acalabrutinib capsule -> HIGH + formulation caveat
    acal_cap = detect_gastric_ph_tki_interactions(["Acalabrutinib capsule 100 mg BID", "Pantoprazole 40 mg QD"])
    assert len(acal_cap) == 1
    assert acal_cap[0].severity == "HIGH"
    assert acal_cap[0].formulation_specific_caveat is True

    # Acalabrutinib maleate tablet -> pH-independent, zero false positive!
    acal_tab = detect_gastric_ph_tki_interactions(["Acalabrutinib maleate tablet 100 mg BID", "Pantoprazole 40 mg QD"])
    assert acal_tab == []

    # Non-pH-dependent agent -> zero findings
    assert detect_gastric_ph_tki_interactions(["Temozolomide 200 mg", "Omeprazole 20 mg"]) == []


def test_cumulative_qtc_burden_with_electrolyte_amplifiers_and_ecg() -> None:
    # Two known-risk drugs + hypokalemia + hypomagnesemia -> CRITICAL
    qtc_crit = detect_cumulative_qtc_burden(
        ["Ribociclib 600 mg QD", "Ondansetron 8 mg PRN", "Fluconazole 200 mg QD"],
        potassium_meq_l=3.1,
        magnesium_mg_dl=1.4,
        qtc_ms=485.0,
    )
    assert qtc_crit.risk_level == "CRITICAL"
    assert qtc_crit.total_qtc_agents == 3
    assert "ribociclib" in qtc_crit.matched_known_drugs
    assert "ondansetron" in qtc_crit.matched_known_drugs
    assert "fluconazole" in qtc_crit.matched_known_drugs
    assert "QTC_AMPLIFIER_HYPOKALEMIA" in qtc_crit.flags
    assert "QTC_AMPLIFIER_HYPOMAGNESEMIA" in qtc_crit.flags
    assert "CUMULATIVE_QTC_POLYPHARMACY" in qtc_crit.flags

    # Conditional + known drug without electrolyte issues -> HIGH
    qtc_hi = detect_cumulative_qtc_burden(
        ["Osimertinib 80 mg QD", "Granisetron 1 mg", "Lenvatinib 20 mg QD"],
        potassium_meq_l=4.2,
        magnesium_mg_dl=2.1,
        qtc_ms=430.0,
    )
    assert qtc_hi.risk_level == "HIGH"
    assert "osimertinib" in qtc_hi.matched_known_drugs
    assert set(qtc_hi.matched_conditional_drugs) == {"granisetron", "lenvatinib"}

    # Clean regimen -> LOW
    qtc_low = detect_cumulative_qtc_burden(["Metformin 500 mg", "Acetaminophen 500 mg"])
    assert qtc_low.risk_level == "LOW"
    assert qtc_low.total_qtc_agents == 0


def test_herbal_otc_interferences_including_biotin_threshold_and_rt_gate() -> None:
    # St. John's Wort + Grapefruit + EGCG/Bortezomib + High-dose Biotin 10 mg + Antioxidant during RT
    findings = detect_herbal_otc_interferences(
        [
            "Osimertinib 80 mg QD",
            "Bortezomib 1.3 mg/m2",
            "St. John's Wort 300 mg TID",
            "Grapefruit juice daily",
            "Green tea extract (EGCG) 500 mg",
            "High-dose Vitamin C 10 g IV",
            "Biotin 10 mg daily",
        ],
        active_radiotherapy=True,
        lab_analytes_present=["TSH", "Free T4", "Troponin I", "PSA", "CEA", "CA-125", "Ca"],
    )
    by_code = {f.flag_code: f for f in findings}
    assert set(by_code) == {
        "HERBAL_CYP3A4_PGP_INDUCTION",
        "DIETARY_CYP3A4_INHIBITION",
        "EGCG_BORONIC_ACID_CHELATION",
        "ANTIOXIDANT_RADIOTHERAPY_INTERFERENCE",
        "BIOTIN_IMMUNOASSAY_INTERFERENCE",
    }
    assert "bortezomib" in by_code["EGCG_BORONIC_ACID_CHELATION"].paired_oncology_agents
    assert by_code["EGCG_BORONIC_ACID_CHELATION"].severity == "HIGH"

    biotin_f = by_code["BIOTIN_IMMUNOASSAY_INTERFERENCE"]
    assert biotin_f.parsed_dose_mg == pytest.approx(10.0)
    assert set(biotin_f.affected_lab_analytes) == {"TSH", "Free T4", "Troponin I", "PSA", "CEA", "CA-125"}
    # Ensure Calcium ("Ca") did NOT false-match CA-125!
    assert "Ca" not in biotin_f.affected_lab_analytes

    # 5000 mcg == 5.0 mg triggers biotin interference; 30 mcg multivitamin does NOT!
    biotin_5000mcg = detect_herbal_otc_interferences(["Biotin 5,000 mcg daily"])
    assert len(biotin_5000mcg) == 1 and biotin_5000mcg[0].parsed_dose_mg == pytest.approx(5.0)
    assert detect_herbal_otc_interferences(["Multivitamin with Biotin 30 mcg"]) == []

    # Antioxidant without active radiotherapy must NOT trigger RT interference
    assert detect_herbal_otc_interferences(["CoQ10 200 mg"], active_radiotherapy=False) == []


def test_pretreatment_safety_screenings_all_classes_and_negation_awareness() -> None:
    # Full multi-class trigger with NO documented screenings -> all missing
    meds = [
        "Rituximab",
        "Doxorubicin",
        "Trastuzumab deruxtecan (T-DXd)",
        "Pembrolizumab",
        "Capecitabine",
        "Irinotecan",
        "Mercaptopurine",
        "Rasburicase",
    ]
    missing_audit = audit_pretreatment_safety_screenings(meds)
    by_cat = {item.category: item for item in missing_audit}
    assert set(by_cat) == {
        "hbv_hcv_hiv_serology",
        "cardiac_lvef_ecg",
        "pulmonary_ild_screening",
        "endocrine_glucose_baseline",
        "cpic_level_a_pgx:DPYD",
        "cpic_level_a_pgx:UGT1A1",
        "cpic_level_a_pgx:TPMT_NUDT15",
        "cpic_level_a_pgx:G6PD",
    }
    assert all(item.status == "MISSING_BASELINE_SCREENING" for item in by_cat.values())

    # Negated / pending notes must NOT count as documented!
    negated_notes = (
        "HBsAg pending; anti-HBc not tested; no baseline ECHO performed; "
        "DPYD genotyping not done; UGT1A1 missing."
    )
    neg_audit = audit_pretreatment_safety_screenings(meds, clinical_notes_text=negated_notes)
    neg_by_cat = {item.category: item for item in neg_audit}
    assert neg_by_cat["hbv_hcv_hiv_serology"].status == "MISSING_BASELINE_SCREENING"
    assert neg_by_cat["cardiac_lvef_ecg"].status == "MISSING_BASELINE_SCREENING"
    assert neg_by_cat["cpic_level_a_pgx:DPYD"].status == "MISSING_BASELINE_SCREENING"
    assert neg_by_cat["cpic_level_a_pgx:UGT1A1"].status == "MISSING_BASELINE_SCREENING"

    # Negative HBV serology IS a documented result! Partial documentation also works cleanly.
    pos_notes = (
        "Baseline HBV panel: HBsAg negative, anti-HBc negative, anti-HBs positive. "
        "No prior ECHO. 12-lead ECG performed today (QTc 418 ms). "
        "DPYD genotyping: normal metabolizer (*1/*1)."
    )
    doc_audit = audit_pretreatment_safety_screenings(
        ["Rituximab", "Trastuzumab", "5-FU"],
        clinical_notes_text=pos_notes,
    )
    doc_by_cat = {item.category: item for item in doc_audit}
    assert doc_by_cat["hbv_hcv_hiv_serology"].status == "DOCUMENTED"
    assert doc_by_cat["cardiac_lvef_ecg"].status == "PARTIALLY_DOCUMENTED"
    assert doc_by_cat["cardiac_lvef_ecg"].documented_tests == ["12-lead ECG"]
    assert doc_by_cat["cardiac_lvef_ecg"].missing_tests == ["LVEF (ECHO/MUGA)"]
    assert doc_by_cat["cpic_level_a_pgx:DPYD"].status == "DOCUMENTED"


def test_top_level_aggregator_json_serializable_and_non_directive() -> None:
    d1 = date(2026, 4, 12)
    audits = {
        "Calcium": _series("Calcium", "mg/dL", [_draw(d1, 7.9, "mg/dL")]),
        "Albumin": _series("Albumin", "g/dL", [_draw(d1, 2.6, "g/dL")]),
        "Creatinine": _series("Creatinine", "mg/dL", [_draw(d1, 1.1, "mg/dL")]),
        "Total_Bilirubin": _series("Total_Bilirubin", "mg/dL", [_draw(d1, 2.1, "mg/dL")]),
        "AST": _series("AST", "U/L", [_draw(d1, 52.0, "U/L")]),
        "ALT": _series("ALT", "U/L", [_draw(d1, 38.0, "U/L")]),
        "ALP": _series("ALP", "U/L", [_draw(d1, 240.0, "U/L")]),
        "GGT": _series("GGT", "U/L", [_draw(d1, 35.0, "U/L")]),
        "Potassium": _series("Potassium", "mmol/L", [_draw(d1, 3.2, "mmol/L")]),
        "Magnesium": _series("Magnesium", "mg/dL", [_draw(d1, 1.5, "mg/dL")]),
        "WBC": _series("WBC", "K/uL", [_draw(d1, 15.2, "K/uL")]),
        "Glucose": _series("Glucose", "mg/dL", [_draw(d1, 215.0, "mg/dL")]),
        "TSH": _series("TSH", "mIU/L", [_draw(d1, 0.05, "mIU/L")]),
    }
    report = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits=audits,
        medications=[
            MedicationTimelineEntry(
                canonical_name="Dasatinib",
                dose_and_schedule="100 mg PO QD",
                start_date=date(2026, 4, 1),
                status="ACTIVE",
            ),
            MedicationTimelineEntry(
                canonical_name="Omeprazole",
                dose_and_schedule="40 mg PO QD",
                start_date=date(2026, 4, 1),
                status="ACTIVE",
            ),
            MedicationTimelineEntry(
                canonical_name="Osimertinib",
                dose_and_schedule="80 mg PO QD",
                start_date=date(2026, 4, 1),
                status="ACTIVE",
            ),
            MedicationTimelineEntry(
                canonical_name="Ondansetron",
                dose_and_schedule="8 mg PRN",
                start_date=date(2026, 4, 1),
                status="ACTIVE",
            ),
            MedicationTimelineEntry(
                canonical_name="Dexamethasone",
                dose_and_schedule="4 mg BID",
                start_date=date(2026, 4, 1),
                status="ACTIVE",
            ),
            MedicationTimelineEntry(
                canonical_name="Capecitabine",
                dose_and_schedule="1000 mg/m2 BID",
                start_date=date(2026, 4, 1),
                status="ACTIVE",
            ),
        ],
        supplements=["Biotin 10 mg daily"],
        patient_demographics={
            "age_years": 64,
            "weight_kg": 68.0,
            "height_cm": 168.0,
            "sex": "female",
            "inr": 1.2,
        },
        carboplatin_orders=[{"target_auc": 5.0, "prescribed_dose_mg": 550.0}],
        has_bone_metastases=True,
    )
    assert isinstance(report, OncologyPharmacyCalculatorReport)
    # Must round-trip cleanly as strict JSON
    payload = report.model_dump(mode="json")
    serialized = json.dumps(payload, allow_nan=False)
    assert len(serialized) > 500

    assert report.corrected_calcium is not None and report.corrected_calcium.pseudohypocalcemia_likely is True
    assert report.cockcroft_gault_crcl is not None
    assert report.mosteller_bsa is not None
    assert len(report.carboplatin_calvert_checks) == 1
    assert report.nci_odwg_hepatic is not None and report.nci_odwg_hepatic.odwg_group == "MODERATE"
    assert report.child_pugh is not None and report.child_pugh.child_pugh_class == "B"
    assert report.alp_fractionation_hint is not None
    assert report.alp_fractionation_hint.flag_code == "ALP_LIKELY_NON_HEPATIC_BONE_ORIGIN"
    assert len(report.steroid_lab_effects) == 2
    assert len(report.gastric_ph_interactions) == 1
    assert report.qtc_burden.risk_level == "CRITICAL"
    assert any(h.flag_code == "BIOTIN_IMMUNOASSAY_INTERFERENCE" for h in report.herbal_otc_interferences)
    assert any(s.category == "cpic_level_a_pgx:DPYD" for s in report.pretreatment_screenings)

    # Non-directive clinical framing check: zero imperative start/stop/discontinue/hold directives
    imperative_re = re.compile(
        r"(?:^|[.;]\s+)(?:stop|discontinue|start|initiate|hold|switch|prescribe|cease)\s+",
        re.IGNORECASE,
    )
    for cue in report.discussion_cues:
        assert not imperative_re.search(cue), f"Directive phrasing detected in discussion_cue: {cue!r}"


# ---------------------------------------------------------------------------
# 5. Stage 6B Clean-Room Independent Re-Computation (Strict <= 0.1% Tolerance)
# ---------------------------------------------------------------------------


def _build_all_calculators() -> dict[str, Any]:
    return {
        "albumin_corrected_calcium": compute_albumin_corrected_calcium(7.8, 2.5),
        "cockcroft_gault_crcl": compute_cockcroft_gault_crcl(64, 68.0, 1.1, "female"),
        "mosteller_bsa": compute_mosteller_bsa(168.0, 68.0),
        "carboplatin_calvert_auc": compute_carboplatin_calvert_dose(5.0, 140.0, prescribed_dose_mg=750.0),
        "nci_odwg_hepatic": compute_nci_odwg_hepatic_group(2.4, 52.0),
        "child_pugh": compute_child_pugh_score(2.4, 3.1, 1.9, ascites="mild_moderate"),
    }


def test_stage6b_cleanroom_passes_all_wave1_clinical_calculators() -> None:
    ledger = _minimal_ledger()
    calcs = _build_all_calculators()

    report = run_cleanroom_recomputation(ledger, clinical_calculators=calcs)
    assert isinstance(report, CleanRoomReport)
    assert report.passed is True
    assert report.failed_checks == []
    assert report.max_rel_diff <= 0.001
    # 5 CoverageManifest checks + calculator checks (>= 9 metrics across all 6 calculators)
    assert report.checks_run >= 14

    # Also passes when handed an entire OncologyPharmacyCalculatorReport directly
    full_rep = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits={
            "Calcium": _series("Calcium", "mg/dL", [_draw(date(2026, 4, 1), 8.0, "mg/dL")]),
            "Albumin": _series("Albumin", "g/dL", [_draw(date(2026, 4, 1), 2.8, "g/dL")]),
            "Creatinine": _series("Creatinine", "mg/dL", [_draw(date(2026, 4, 1), 1.0, "mg/dL")]),
            "Total_Bilirubin": _series("Total_Bilirubin", "mg/dL", [_draw(date(2026, 4, 1), 0.9, "mg/dL")]),
            "AST": _series("AST", "U/L", [_draw(date(2026, 4, 1), 30.0, "U/L")]),
        },
        patient_demographics={"age_years": 55, "weight_kg": 75.0, "height_cm": 175.0, "sex": "male", "inr": 1.1},
        carboplatin_orders=[{"target_auc": 5.0, "gfr_ml_min": 95.0, "prescribed_dose_mg": 600.0}],
    )
    cr_from_report = run_cleanroom_recomputation(ledger, clinical_calculators=full_rep)
    assert cr_from_report.passed is True
    assert cr_from_report.max_rel_diff <= 0.001


@pytest.mark.parametrize(
    ("calc_key", "field_to_drift", "expected_metric"),
    [
        ("albumin_corrected_calcium", "corrected_calcium_mg_dl", "albumin_corrected_calcium_mg_dl"),
        ("cockcroft_gault_crcl", "crcl_ml_min", "cockcroft_gault_crcl_ml_min"),
        ("mosteller_bsa", "bsa_m2", "mosteller_bsa_m2"),
        ("carboplatin_calvert_auc", "expected_dose_mg", "carboplatin_calvert_dose_mg"),
        ("nci_odwg_hepatic", "tbil_uln_ratio", "nci_odwg_tbil_uln_ratio"),
    ],
)
def test_stage6b_cleanroom_fails_closed_on_gt_0_1_pct_drift_for_every_calculator(
    calc_key: str,
    field_to_drift: str,
    expected_metric: str,
) -> None:
    """Inject 0.5% drift (0.005 > 0.001) into each calculator -> Stage 6B MUST fail closed."""
    ledger = _minimal_ledger()
    calcs = {k: v.model_dump(mode="python") for k, v in _build_all_calculators().items()}
    calcs[calc_key][field_to_drift] = float(calcs[calc_key][field_to_drift]) * 1.005

    report = run_cleanroom_recomputation(ledger, clinical_calculators=calcs)
    assert report.passed is False
    assert report.max_rel_diff == pytest.approx(0.005, rel=1e-2)
    assert any(
        fc.category == "clinical_calculator" and fc.metric == expected_metric
        for fc in report.failed_checks
    )

    # PreflightReport validator must reject passed=True with this cleanroom drift!
    with pytest.raises(ValidationError, match="cleanroom drift exceeds 0.1%"):
        PreflightReport(
            run_id="run_calc_drift",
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


def test_stage6b_cleanroom_fails_closed_on_odwg_categorical_mismatch_uncapped_calvert_and_bad_sex_factor() -> None:
    ledger = _minimal_ledger()

    # 1. NCI-ODWG categorical mismatch (TBIL 2.4/1.2 = 2.0x -> MODERATE, falsely reported as MILD)
    odwg_bad = compute_nci_odwg_hepatic_group(2.4, 52.0).model_dump(mode="python")
    odwg_bad["odwg_group"] = "MILD"
    rep_odwg = run_cleanroom_recomputation(ledger, clinical_calculators=[odwg_bad])
    assert rep_odwg.passed is False
    assert any(fc.metric == "nci_odwg_hepatic_group" for fc in rep_odwg.failed_checks)

    # 2. Carboplatin Calvert uncapped GFR overdose (GFR=150 uncapped -> 875 mg instead of capped 750 mg)
    cal_uncapped = {
        "calculator_type": "carboplatin_calvert_auc",
        "target_auc": 5.0,
        "gfr_ml_min": 150.0,
        "expected_dose_mg": 5.0 * (150.0 + 25.0),
    }
    rep_cal = run_cleanroom_recomputation(ledger, clinical_calculators=[cal_uncapped])
    assert rep_cal.passed is False
    assert any(fc.metric == "carboplatin_calvert_dose_mg" for fc in rep_cal.failed_checks)

    # 3. Cockcroft-Gault wrong sex_factor (female given 1.0 instead of 0.85)
    cg_bad = compute_cockcroft_gault_crcl(64, 68.0, 1.1, "female").model_dump(mode="python")
    cg_bad["sex_factor"] = 1.0
    rep_cg = run_cleanroom_recomputation(ledger, clinical_calculators=[cg_bad])
    assert rep_cg.passed is False
    assert any(fc.metric == "cockcroft_gault_crcl_ml_min" for fc in rep_cg.failed_checks)

    # 4. Child-Pugh class mismatch
    cp_bad = compute_child_pugh_score(2.4, 3.1, 1.9, ascites="mild_moderate").model_dump(mode="python")
    cp_bad["child_pugh_class"] = "A"
    rep_cp = run_cleanroom_recomputation(ledger, clinical_calculators=[cp_bad])
    assert rep_cp.passed is False
    assert any(fc.metric == "child_pugh_class" for fc in rep_cp.failed_checks)
