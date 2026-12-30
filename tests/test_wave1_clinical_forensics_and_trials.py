"""Wave 1B end-to-end offline pipeline integration tests (NCI-CCC Edition v0.3.0).

Verifies full `run_pipeline(...)` wiring strictly offline (`NO_NETWORK=1`):
  1. Stage 2A `run_oncology_pharmacy_and_calculator_forensics` + `packets/stage2a_pharmacy_calculators.json`
     + Stage 6B clean-room re-verification (`<= 0.1%` tolerance) of all computed calculators.
  2. Stage 2B `run_wave1_omics_and_biomarker_forensics` + `packets/stage2b_omics_biomarkers.json`
     (CHIP, ESMO germline conversion triage, 5-point pre-analytical adequacy, 9-biomarker pan-tumor matrix)
     without falsely hard-vetoing valid clinical hypotheses in Stage 4.
  3. Stage 3B enriched `PatientTrialContext` (quantitative labs, demographics, ECOG/lines/washout,
     verified actionable biomarkers) + per-site recruiting + `attach_non_trial_access_cues_to_cards`
     (including negative control verifying suppression when >= 1 eligible local recruiting trial exists).
  4. Stage 6B fail-closed enforcement on drifted clinical calculators (`> 0.1%` drift).
  5. Backwards compatibility when optional fields are absent and `resume=True` checkpoint fidelity.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any

import pytest

from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.pipeline import (
    _PipelineRuntimeContext,
    _build_patient_trial_context,
    _checkpoint_runtime_context,
    _resolve_stage6b_clinical_calculators,
    _restore_runtime_context,
    _run_default_stage3b_trials_and_bib,
    run_pipeline,
)
from patient_harness.schemas.contracts import (
    CaseLedger,
    CasePolicyMode,
    CoverageManifest,
    EpistemicTier,
    PatientSafetyProfile,
    VerifiedVariant,
)
from patient_harness.verifiers.cleanroom_recompute import run_cleanroom_recomputation

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_case_yaml(path: Path, case_id: str) -> Path:
    cfg_text = (
        f"case_id: {case_id}\n"
        f"policy_mode: PRIVATE_CASE\n"
        f"compute_backend: local\n"
        f"models_config: {REPO_ROOT / 'config' / 'models.yaml'}\n"
        f"oncology_config: {REPO_ROOT / 'config' / 'oncology_multiomic.yaml'}\n"
        f"patient_context:\n"
        f"  diagnosis_summary: Metastatic non-small cell lung cancer\n"
    )
    path.write_text(cfg_text, encoding="utf-8")
    return path


def _build_wave1_e2e_bundle(
    *,
    case_id: str,
    include_local_eligible_braf_trial: bool = False,
    injected_drifted_calculators: Any = None,
) -> dict[str, Any]:
    s_path = (
        "Outside community pathology report from a bone biopsy (decalcification method not specified) "
        "documented metastatic non-small cell lung cancer with 12% tumor cellularity and DNA-only NGS "
        "without RNA fusion testing. Patient ECOG 1 after 2 prior lines of systemic therapy."
    )
    s_ecg = "Baseline ECG documented QTcF 482 ms during concurrent dasatinib, omeprazole, and ondansetron."

    raw_trials: list[dict[str, Any]] = [
        {
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT09111111",
                    "briefTitle": "BRAF V600E Solid Tumor Targeted Study (Ex-US Only)",
                },
                "statusModule": {"overallStatus": "RECRUITING"},
                "armsInterventionsModule": {
                    "interventions": [{"name": "Investigational BRAF Inhibitor", "type": "DRUG"}]
                },
                "contactsLocationsModule": {
                    "locations": [
                        {"country": "United States", "facility": "US Academic Center", "status": "COMPLETED"},
                        {"country": "Germany", "facility": "Munich Cancer Center", "status": "RECRUITING"},
                    ]
                },
                "eligibilityModule": {
                    "sex": "ALL",
                    "minimumAge": "18 Years",
                    "eligibilityCriteria": (
                        "Inclusion Criteria:\n"
                        "- Histologically confirmed BRAF V600E solid tumor\n"
                        "- ANC >= 1.5 x 10^9/L\n"
                        "- Platelets >= 100 x 10^9/L\n"
                        "- Total bilirubin <= 1.5 x ULN\n"
                        "- QTcF <= 470 ms\n"
                        "Exclusion Criteria:\n"
                        "- Prior systemic anti-cancer therapy within 21 days\n"
                    ),
                },
            }
        },
        {
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT09222222",
                    "briefTitle": "BRAF V600E Male Young-Adult Cohort Study",
                },
                "statusModule": {"overallStatus": "RECRUITING"},
                "armsInterventionsModule": {
                    "interventions": [{"name": "BRAF/MEK Combination", "type": "DRUG"}]
                },
                "contactsLocationsModule": {
                    "locations": [
                        {"country": "United States", "facility": "Boston Oncology Center", "status": "RECRUITING"},
                    ]
                },
                "eligibilityModule": {
                    "sex": "MALE",
                    "minimumAge": "18 Years",
                    "maximumAge": "60 Years",
                    "eligibilityCriteria": (
                        "Inclusion Criteria:\n"
                        "- BRAF V600E solid tumor\n"
                        "Exclusion Criteria:\n"
                        "- Active leptomeningeal disease\n"
                    ),
                },
            }
        },
    ]

    if include_local_eligible_braf_trial:
        raw_trials.append(
            {
                "protocolSection": {
                    "identificationModule": {
                        "nctId": "NCT09333333",
                        "briefTitle": "US Recruiting BRAF V600E Open-Eligibility Study",
                    },
                    "statusModule": {"overallStatus": "RECRUITING"},
                    "armsInterventionsModule": {
                        "interventions": [{"name": "Next-Gen RAF Inhibitor", "type": "DRUG"}]
                    },
                    "contactsLocationsModule": {
                        "locations": [
                            {"country": "United States", "facility": "NCI-CCC Site", "status": "RECRUITING"},
                        ]
                    },
                    "eligibilityModule": {
                        "sex": "ALL",
                        "minimumAge": "18 Years",
                        "eligibilityCriteria": (
                            "Inclusion Criteria:\n"
                            "- BRAF V600E solid tumor\n"
                            "- ECOG 0-2\n"
                            "Exclusion Criteria:\n"
                            "- Prior investigational RAF dimer inhibitor\n"
                        ),
                    },
                }
            }
        )

    bundle: dict[str, Any] = {
        "patient_question": "What verified oncology pharmacy, omics, and trial contingency considerations apply?",
        "reference_date": "2026-06-15",
        "clinical_docs": [
            {"doc_id": "path_2026_05", "text": s_path, "provenance": "CLINICAL_RECORD"},
            {"doc_id": "ecg_2026_06", "text": s_ecg, "provenance": "CLINICAL_RECORD"},
        ],
        "raw_labs": [
            {"date": "2026-06-10", "name": "ANC", "value": "0.9", "unit": "K/uL", "ref_low": "1.5", "ref_high": "7.5"},
            {"date": "2026-06-10", "name": "Platelets", "value": "85", "unit": "K/uL", "ref_low": "150", "ref_high": "400"},
            {"date": "2026-06-10", "name": "Hemoglobin", "value": "10.2", "unit": "g/dL", "ref_low": "12.0", "ref_high": "16.0"},
            {"date": "2026-06-10", "name": "Total Bilirubin", "value": "2.4", "unit": "mg/dL", "ref_low": "0.2", "ref_high": "1.2"},
            {"date": "2026-06-10", "name": "AST", "value": "90", "unit": "U/L", "ref_low": "10", "ref_high": "40"},
            {"date": "2026-06-10", "name": "ALT", "value": "100", "unit": "U/L", "ref_low": "10", "ref_high": "40"},
            {"date": "2026-06-10", "name": "Creatinine", "value": "1.2", "unit": "mg/dL", "ref_low": "0.6", "ref_high": "1.1"},
            {"date": "2026-06-10", "name": "eGFR", "value": "62", "unit": "mL/min/1.73m2"},
            {"date": "2026-06-10", "name": "Calcium", "value": "7.9", "unit": "mg/dL", "ref_low": "8.5", "ref_high": "10.5"},
            {"date": "2026-06-10", "name": "Albumin", "value": "2.8", "unit": "g/dL", "ref_low": "3.5", "ref_high": "5.0"},
            {"date": "2026-06-10", "name": "Potassium", "value": "3.3", "unit": "mmol/L", "ref_low": "3.5", "ref_high": "5.1"},
            {"date": "2026-06-10", "name": "Magnesium", "value": "1.6", "unit": "mg/dL", "ref_low": "1.7", "ref_high": "2.4"},
        ],
        "raw_medications": [
            {"name": "dasatinib", "dose_and_schedule": "100 mg PO daily", "status": "ACTIVE"},
            {"name": "omeprazole", "dose_and_schedule": "20 mg PO daily", "status": "ACTIVE"},
            {"name": "ondansetron", "dose_and_schedule": "8 mg PO PRN", "status": "ACTIVE"},
            {"name": "rituximab", "dose_and_schedule": "375 mg/m2 IV", "status": "ACTIVE"},
        ],
        "supplements": ["St. John's wort 300 mg daily", "biotin 10 mg daily"],
        "patient_demographics": {
            "age_years": 64,
            "sex": "female",
            "weight_kg": 65.0,
            "height_cm": 165.0,
            "inr": 1.4,
            "ascites": "none",
            "encephalopathy": "none",
            "baseline_qtc_ms": 482.0,
            "ecog_ps": 1,
            "prior_systemic_lines_count": 2,
            "days_since_last_systemic_tx": 10,
            "has_active_cns_mets": False,
            "has_leptomeningeal_disease": False,
            "patient_country": "United States",
        },
        "carboplatin_orders": [
            {"target_auc": 5.0, "gfr_ml_min": 140.0, "prescribed_dose_mg": 950.0},
        ],
        "variants": [
            {
                "gene": "BRAF",
                "hgvs_c": "c.1799T>A",
                "hgvs_p": "p.Val600Glu",
                "grch38_coord": "chr7:140753336:A>T",
                "ref_base_verified": True,
                "origin": "somatic",
                "caller_filter": "PASS",
                "clinvar_sig": "Pathogenic",
                "vaf": 0.36,
                "assay_type": "tumor_only",
            },
            {
                "gene": "BRCA2",
                "hgvs_c": "c.5946delT",
                "hgvs_p": "p.Ser1982Argfs*22",
                "grch38_coord": "chr13:32340300:GT>G",
                "ref_base_verified": True,
                "origin": "somatic",
                "caller_filter": "PASS",
                "clinvar_sig": "Pathogenic",
                "vaf": 0.48,
                "assay_type": "tumor_only",
                "is_truncating": True,
            },
        ],
        "chip_variants": [
            {
                "gene": "DNMT3A",
                "hgvs_c": "c.2645G>A",
                "hgvs_p": "p.Arg882His",
                "vaf": 0.04,
                "assay_type": "ctdna",
                "matched_normal_sequenced": False,
            },
        ],
        "specimen_metadata": {
            "specimen_id": "bone_bx_2026",
            "tumor_type": "Non-small cell lung cancer",
            "specimen_site": "iliac bone biopsy",
            "is_bone_specimen": True,
            "edta_decalcification_documented": False,
            "tumor_cellularity_pct": 12.0,
            "dna_ngs_performed": True,
            "rna_fusion_testing_performed": False,
            "erbb2_dna_cnv_checked": True,
            "her2_ihc_performed": False,
            "is_outside_community_pathology": True,
            "academic_or_subspecialty_rereview_documented": False,
        },
        "biomarker_results": {
            "MSI_H_DMMR": {"status": "TESTED_NEGATIVE", "assay": "IHC"},
            "ERBB2_CNV": {"result": "non-amplified", "assay": "DNA NGS"},
        },
        "raw_trial_studies": raw_trials,
        "ideation_responses": {
            "LANE1_SOC_AUDIT": {
                "gemini": {
                    "stay_the_course_rationale": "Coordinate oncology pharmacy reconciliation and molecular review.",
                    "proposals": [
                        {
                            "proposal_id": "gem_brca2_braf_1",
                            "entity_name": "BRCA2 germline confirmation and BRAF review",
                            "title": "Confirm BRCA2 germline status and review BRAF V600E targeted options",
                            "summary": (
                                "Consider asking the oncology team about formal germline confirmation for BRCA2 "
                                "and academic pathology re-review alongside ECG QTc monitoring."
                            ),
                            "stance": "confirmatory_test",
                            "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                            "access_tier": "T1_ON_LABEL_SOC",
                            "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                            "target_channel": "CHANNEL_A_CLINICAL",
                            "caveat_number_one": "Requires oncology pharmacist reconciliation of concurrent acid suppression and QTc burden.",
                            "sentence_refs": [{"doc_id": "path_2026_05", "sentence_ids": [1]}],
                        }
                    ],
                    "ruled_out": [],
                },
                "kimi": {
                    "stay_the_course_rationale": "Review baseline QTc and tissue adequacy.",
                    "proposals": [
                        {
                            "proposal_id": "kimi_brca2_braf_1",
                            "entity_name": "BRCA2 germline confirmation and BRAF review",
                            "title": "Confirm BRCA2 germline status and review BRAF V600E targeted options",
                            "summary": (
                                "Consider discussing dedicated germline testing for BRCA2, RNA fusion coverage, "
                                "and baseline ECG QTc monitoring with the care team."
                            ),
                            "stance": "confirmatory_test",
                            "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                            "access_tier": "T1_ON_LABEL_SOC",
                            "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                            "target_channel": "CHANNEL_A_CLINICAL",
                            "caveat_number_one": "DNA-only bone biopsy lacks RNA fusion coverage.",
                            "sentence_refs": [{"doc_id": "ecg_2026_06", "sentence_ids": [1]}],
                        }
                    ],
                    "ruled_out": [],
                },
            }
        },
        "blind_critic_response": {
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
            "visual_audit_notes": "All figures and tables rendered cleanly.",
            "defects": [],
            "coverage_gaps": [],
            "summary": f"Clean offline PASS for {case_id}.",
        },
    }
    if injected_drifted_calculators is not None:
        bundle["clinical_calculators"] = injected_drifted_calculators
    return bundle


def test_wave1_pipeline_end_to_end_pharmacy_calculators_omics_trials_and_stage6b_cleanroom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    case_id = "wave1-nci-ccc-e2e"
    cfg_path = _write_case_yaml(tmp_path / "case.yaml", case_id)
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(_build_wave1_e2e_bundle(case_id=case_id)), encoding="utf-8")

    res = run_pipeline(
        cfg_path,
        offline_bundle_path=bundle_path,
        runs_dir=tmp_path / "runs",
        single_model=False,
    )

    assert res.status == "COMPLETED", res.error_message
    assert res.preflight_passed is True
    assert res.stages_summary["stage2a_lab_forensics"] == "PASSED"
    assert res.stages_summary["stage2b_vcf_forensics"] == "PASSED"
    assert res.stages_summary["stage3b_literature_trials"] == "PASSED"
    assert res.stages_summary["stage6b_cleanroom"] == "PASSED"
    assert res.cleanroom_max_rel_diff is not None and res.cleanroom_max_rel_diff <= 0.001

    run_dir = Path(res.run_dir)

    # 1. Stage 2A persisted packet: CTCAE + all 6 calculators + pharmacy safety
    s2a_path = run_dir / "packets" / "stage2a_pharmacy_calculators.json"
    assert s2a_path.is_file()
    s2a_text = s2a_path.read_text(encoding="utf-8")
    assert scan_text_for_leaks(s2a_text) == []
    s2a = json.loads(s2a_text)
    assert s2a["corrected_calcium"]["pseudohypocalcemia_likely"] is True
    assert s2a["cockcroft_gault_crcl"]["sex"] == "female"
    assert s2a["mosteller_bsa"]["bsa_m2"] > 1.5
    assert len(s2a["carboplatin_calvert_checks"]) == 1
    assert s2a["carboplatin_calvert_checks"][0]["gfr_capped"] is True
    assert s2a["carboplatin_calvert_checks"][0]["dose_deviation_exceeds_15pct"] is True
    assert s2a["nci_odwg_hepatic"]["odwg_group"] == "MODERATE"
    assert s2a["child_pugh"]["child_pugh_class"] == "B"
    s2a_flags = set(s2a["summary_flags"])
    assert "GASTRIC_PH_TKI_INTERACTION" in s2a_flags
    assert "PSEUDOHYPOCALCEMIA_LIKELY" in s2a_flags
    assert "CARBOPLATIN_CALVERT_DOSE_DEVIATION_GT_15PCT" in s2a_flags
    assert "CTCAE_GRADE_3_ANC" in s2a_flags
    assert any("SCREENING_MISSING_BASELINE_SCREENING" in f for f in s2a_flags)
    assert len(s2a["herbal_otc_interferences"]) >= 2

    # 2. Stage 2B persisted packet: CHIP + ESMO germline triage + pre-analytical + 9-entry matrix
    s2b_path = run_dir / "packets" / "stage2b_omics_biomarkers.json"
    assert s2b_path.is_file()
    s2b_text = s2b_path.read_text(encoding="utf-8")
    assert scan_text_for_leaks(s2b_text) == []
    s2b = json.loads(s2b_text)
    s2b_flag_codes = {f["flag_code"] for f in s2b["all_deterministic_flags"]}
    assert "SUSPECTED_CHIP_ARTIFACT" in s2b_flag_codes
    assert "GERMLINE_CONFIRMATION_INDICATED" in s2b_flag_codes
    assert "LOW_TUMOR_CELLULARITY_PURITY" in s2b_flag_codes
    assert "BONE_BIOPSY_ACID_DECALCIFICATION_RISK" in s2b_flag_codes
    assert "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT" in s2b_flag_codes
    assert "UNREVIEWED_OUTSIDE_PATHOLOGY" in s2b_flag_codes
    matrix_entries = {e["biomarker_id"]: e for e in s2b["pan_tumor_biomarker_matrix"]["entries"]}
    assert len(matrix_entries) == 9
    assert matrix_entries["BRAF_V600E"]["status"] == "TESTED_POSITIVE"
    assert matrix_entries["HER2_IHC_3PLUS"]["status"] == "INADEQUATE_ASSAY"
    assert matrix_entries["NTRK_FUSIONS"]["status"] == "INADEQUATE_ASSAY"
    assert matrix_entries["RET_FUSIONS"]["status"] == "INADEQUATE_ASSAY"

    # 3. Stage 3B enriched PatientTrialContext -> quantitative checks, age/sex, per-site, non-trial access cues
    sealed_ledger = CaseLedger.model_validate_json(
        (Path(res.final_dir or "") / "case_ledger.json").read_text(encoding="utf-8")
    )
    # Advisory GERMLINE_CONFIRMATION_INDICATED must NOT falsely hard-veto the BRCA2/BRAF clinical hypothesis
    assert len(sealed_ledger.actionable_hypotheses) >= 1

    cards_by_nct = {tc.nct_id: tc for tc in sealed_ledger.trial_cards}
    c_exus = cards_by_nct["NCT09111111"]
    assert c_exus.verdict == "LIKELY_INELIGIBLE"
    assert c_exus.global_recruiting_zero_us_sites is True
    assert c_exus.us_recruiting_sites_count == 0
    assert c_exus.total_recruiting_sites_count == 1
    assert any("GEOGRAPHIC_AVAILABILITY_CONFLICT[ZERO_US_RECRUITING_SITES]" in c for c in c_exus.exclusion_conflicts_with_patient)
    failed_quant = {chk["criterion"] for chk in c_exus.quantitative_eligibility_checks if chk["status"] == "FAIL"}
    sched_caveats = {
        chk["criterion"] for chk in c_exus.quantitative_eligibility_checks if chk["status"] == "SCHEDULING_CAVEAT"
    }
    assert {
        "anc_per_ul",
        "platelets_per_ul",
        "total_bilirubin_uln_ratio",
        "qtc_ms",
    } <= failed_quant
    assert "days_since_last_systemic_tx" in sched_caveats
    assert any("FDA_EXPANDED_ACCESS_DISCUSSION" in cue and "21 CFR 312.310" in cue for cue in c_exus.non_trial_access_cues)
    assert any("NCI_COOPERATIVE_BASKET_DISCUSSION" in cue and "ComboMATCH" in cue for cue in c_exus.non_trial_access_cues)

    c_age_sex = cards_by_nct["NCT09222222"]
    assert c_age_sex.verdict == "LIKELY_INELIGIBLE"
    assert any("INCLUSION_MISMATCH[AGE:" in c for c in c_age_sex.exclusion_conflicts_with_patient)
    assert any("INCLUSION_MISMATCH[SEX:RESTRICTED_TO_MALE]" in c for c in c_age_sex.exclusion_conflicts_with_patient)
    assert len(c_age_sex.non_trial_access_cues) >= 2

    # 4. Stage 6B clean-room verified ALL 6 clinical calculators within <= 0.1%
    cr_report = json.loads((run_dir / "state" / "stage6b_cleanroom_cycle_1.json").read_text(encoding="utf-8"))
    assert cr_report["passed"] is True
    assert cr_report["failed_checks"] == []
    assert cr_report["max_rel_diff"] <= 0.001
    # Verify Stage 6B ran the clinical calculator checks (strictly more checks than without calculators)
    cr_without_calcs = run_cleanroom_recomputation(sealed_ledger)
    cr_with_calcs = run_cleanroom_recomputation(sealed_ledger, clinical_calculators=s2a)
    assert cr_with_calcs.passed is True
    assert cr_with_calcs.max_rel_diff <= 0.001
    assert cr_with_calcs.checks_run - cr_without_calcs.checks_run >= 10
    assert cr_report["checks_run"] >= cr_with_calcs.checks_run

    # 5. Fact sheet surfaces compact Stage 2A & 2B summaries with zero leaks
    fact_sheet_text = (Path(res.draft_dir or "") / "patient_fact_sheet.json").read_text(encoding="utf-8")
    assert scan_text_for_leaks(fact_sheet_text) == []
    fact_sheet = json.loads(fact_sheet_text)
    assert "stage2a_pharmacy_calculators" in fact_sheet
    assert "stage2b_omics_biomarkers" in fact_sheet
    assert "non_trial_access_cues" in fact_sheet


def test_wave1_pipeline_stage6b_fails_closed_on_drifted_clinical_calculator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    case_id = "wave1-stage6b-calc-drift"
    cfg_path = _write_case_yaml(tmp_path / "case.yaml", case_id)
    drifted_bsa = {
        "calculator_type": "mosteller_bsa",
        "height_cm": 165.0,
        "weight_kg": 65.0,
        "bsa_m2": 1.95,  # True Mosteller BSA = sqrt(165*65/3600) = 1.7260 -> > 12% drift!
    }
    bundle_path = tmp_path / "bundle_drift.json"
    bundle_path.write_text(
        json.dumps(
            _build_wave1_e2e_bundle(
                case_id=case_id,
                injected_drifted_calculators=drifted_bsa,
            )
        ),
        encoding="utf-8",
    )

    res = run_pipeline(
        cfg_path,
        offline_bundle_path=bundle_path,
        runs_dir=tmp_path / "runs",
        single_model=False,
    )

    assert res.stages_summary["stage6b_cleanroom"] == "FAILED"
    assert res.preflight_passed is False
    assert res.final_dir is None
    assert res.cleanroom_max_rel_diff is not None and res.cleanroom_max_rel_diff > 0.001
    cr_report = json.loads(
        (Path(res.run_dir) / "state" / "stage6b_cleanroom_cycle_1.json").read_text(encoding="utf-8")
    )
    assert cr_report["passed"] is False
    assert any(
        fc["category"] == "clinical_calculator" and fc["metric"] == "mosteller_bsa_m2"
        for fc in cr_report["failed_checks"]
    )


def test_wave1_cohort_non_trial_access_suppressed_when_local_eligible_trial_exists(
    tmp_path: Path,
) -> None:
    ledger = CaseLedger(
        case_id="wave1-local-eligible-neg",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Are local recruiting BRAF V600E trials available?",
        coverage_manifest=CoverageManifest(
            case_id="wave1-local-eligible-neg",
            captured_at_utc=datetime(2026, 6, 15, tzinfo=timezone.utc),
            docs_total=0,
            docs_extracted=0,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="55"),
        verified_variants=[
            VerifiedVariant(
                gene="BRAF",
                hgvs_c="c.1799T>A",
                hgvs_p="p.Val600Glu",
                grch38_coord="chr7:140753336:A>T",
                ref_base_verified=True,
                origin="somatic",
                caller_filter="PASS",
                clinvar_sig="Pathogenic",
                evidence_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
                verdict="VERIFIED_ACTIONABLE",
            )
        ],
    )
    bundle = {
        "raw_trial_studies": _build_wave1_e2e_bundle(
            case_id="wave1-local-eligible-neg",
            include_local_eligible_braf_trial=True,
        )["raw_trial_studies"],
        "patient_demographics": {"age_years": 55, "sex": "female", "ecog_ps": 1, "patient_country": "United States"},
    }
    ctx = _PipelineRuntimeContext(primary_condition="Non-small cell lung cancer")
    out_ledger = _run_default_stage3b_trials_and_bib(ledger, bundle, ctx, run_dir=tmp_path)

    cards = {tc.nct_id: tc for tc in out_ledger.trial_cards}
    assert cards["NCT09333333"].verdict == "ELIGIBLE_DISCUSSION"
    assert cards["NCT09333333"].us_recruiting_sites_count == 1
    assert cards["NCT09333333"].global_recruiting_zero_us_sites is False
    # Because an eligible US recruiting trial exists for BRAF V600E, NO card should carry false 0-trial access cues
    assert ctx.non_trial_access_cues == {}
    for tc in out_ledger.trial_cards:
        assert tc.non_trial_access_cues == []


def test_wave1_patient_trial_context_backwards_compatible_when_fields_absent() -> None:
    ledger = CaseLedger(
        case_id="wave1-minimal-compat",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Minimal compatibility test",
        coverage_manifest=CoverageManifest(
            case_id="wave1-minimal-compat",
            captured_at_utc=datetime(2026, 6, 15, tzinfo=timezone.utc),
            docs_total=0,
            docs_extracted=0,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="50-59"),
    )
    ctx = _PipelineRuntimeContext(primary_condition="Solid tumor")
    pt_ctx = _build_patient_trial_context(ledger, {}, None, ctx)

    assert pt_ctx.diagnosis == "Solid tumor"
    # Age bracket must NOT be fabricated into numeric age_years
    assert pt_ctx.age_years is None
    assert pt_ctx.sex is None
    assert pt_ctx.anc_per_ul is None
    assert pt_ctx.platelets_per_ul is None
    assert pt_ctx.hemoglobin_g_dl is None
    assert pt_ctx.total_bilirubin_mg_dl is None
    assert pt_ctx.total_bilirubin_uln_ratio is None
    assert pt_ctx.ast_uln_ratio is None
    assert pt_ctx.alt_uln_ratio is None
    assert pt_ctx.crcl_ml_min is None
    assert pt_ctx.egfr_ml_min is None
    assert pt_ctx.qtc_ms is None
    assert pt_ctx.ecog_ps is None
    assert pt_ctx.prior_systemic_lines_count is None
    assert pt_ctx.days_since_last_systemic_tx is None
    assert pt_ctx.has_active_cns_mets is None
    assert pt_ctx.has_leptomeningeal_disease is None
    assert pt_ctx.actionable_biomarkers == []


def test_wave1_resume_preserves_stage2a_calculators_and_stage2b_omics_state(tmp_path: Path) -> None:
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "packets").mkdir(parents=True, exist_ok=True)

    ctx_orig = _PipelineRuntimeContext(
        stage2a_pharmacy_calculators={
            "mosteller_bsa": {
                "calculator_type": "mosteller_bsa",
                "height_cm": 170.0,
                "weight_kg": 70.0,
                "bsa_m2": 1.8181,
            },
            "summary_flags": ["GASTRIC_PH_TKI_INTERACTION"],
        },
        stage2b_omics_biomarkers={
            "summary_counts": {"total_flag_count": 2},
            "pan_tumor_biomarker_matrix": {"entries": [], "missing_or_inadequate_biomarkers": ["NTRK1/2/3 fusions"]},
        },
        non_trial_access_cues={"RET fusion": ["FDA_EXPANDED_ACCESS_DISCUSSION [RET fusion]: ..."]},
    )
    _checkpoint_runtime_context(tmp_path, ctx_orig)

    ctx_restored = _PipelineRuntimeContext()
    _restore_runtime_context(tmp_path, ctx_restored)

    assert ctx_restored.stage2a_pharmacy_calculators == ctx_orig.stage2a_pharmacy_calculators
    assert ctx_restored.stage2b_omics_biomarkers == ctx_orig.stage2b_omics_biomarkers
    assert ctx_restored.non_trial_access_cues == ctx_orig.non_trial_access_cues
    resolved = _resolve_stage6b_clinical_calculators(ctx_restored, {}, run_dir=tmp_path)
    assert isinstance(resolved, dict)
    assert resolved["mosteller_bsa"]["bsa_m2"] == pytest.approx(1.8181)
