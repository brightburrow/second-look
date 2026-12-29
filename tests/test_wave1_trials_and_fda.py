"""Comprehensive offline pytest suite for Wave 1 Items 1 & 2 (Second Look v0.3.0).

Covers 100% offline (`NO_NETWORK=1`, zero live network calls):
  - Part A.1: ClinicalTrials.gov v2 per-site recruiting status parsing & `global_recruiting_zero_us_sites`
  - Part A.2: Structured age (`minimumAge`/`maximumAge` in Years/Months) & sex enforcement
  - Part A.3: Deterministic quantitative eligibility matching (ANC, platelets, hemoglobin,
              total bilirubin ULN & mg/dL, AST/ALT ULN, CrCl/eGFR, QTcF general & sex-specific,
              ECOG PS, prior systemic lines, washout windows, active CNS mets, leptomeningeal disease)
  - Part A.4: Non-trial access pathway cues (FDA Expanded Access / 21 CFR 312.310 &
              NCI ComboMATCH / MyeloMATCH / ASCO TAPUR) with non-directive framing verification
  - Part B.1: Expanded `openfda_label` extraction (`boxed_warning`, Section 1 Indications,
              Section 4 Contraindications, Section 8 Specific Populations) within `max_bytes`
  - Part B.2: Gastric-pH / acid-reducing agent (PPI/H2RA/antacid) DDI separation from CYP/UGT DDIs
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any

import pytest

from patient_harness.bio_apis.clinical_trials import (
    PatientTrialContext,
    attach_non_trial_access_cues_to_cards,
    build_non_trial_access_cues,
    build_trial_eligibility_card,
    evaluate_cohort_non_trial_access,
    evaluate_quantitative_eligibility,
)
from patient_harness.bio_apis.literature_and_fda import (
    FdaDdiSeparationResult,
    OpenFdaClient,
    parse_fda_label_ddi,
)
from patient_harness.bio_apis.live_fetcher import (
    DEFAULT_COMPACT_MAX_BYTES,
    LiveBioEvidenceFetcher,
    compact_response_payload,
    summarize_ctgov_study,
    summarize_openfda_label,
)
from patient_harness.bio_apis.rate_limiter import BioApiClient
from patient_harness.core.credentials import CredentialStore
from patient_harness.schemas.contracts import SentenceRef, TrialEligibilityCard
from patient_harness.verifiers.preflight_gate import _DIRECTIVE_PATTERNS


def _make_study(
    nct_id: str = "NCT09000001",
    *,
    title: str = "Phase 2 Targeted Solid Tumor Study",
    overall_status: str = "RECRUITING",
    locations: list[dict[str, Any]] | None = None,
    include_locations_module: bool = True,
    minimum_age: str | None = "18 Years",
    maximum_age: str | None = None,
    sex: str | None = "ALL",
    criteria: str = "Inclusion Criteria:\n- Adult patients with advanced solid tumor.\nExclusion Criteria:\n- Active uncontrolled infection.",
    interventions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    elig: dict[str, Any] = {"eligibilityCriteria": criteria}
    if minimum_age is not None:
        elig["minimumAge"] = minimum_age
    if maximum_age is not None:
        elig["maximumAge"] = maximum_age
    if sex is not None:
        elig["sex"] = sex

    protocol: dict[str, Any] = {
        "identificationModule": {"nctId": nct_id, "briefTitle": title},
        "statusModule": {"overallStatus": overall_status},
        "armsInterventionsModule": {
            "interventions": interventions or [{"name": "Targeted Agent Z", "type": "DRUG"}]
        },
        "eligibilityModule": elig,
    }
    if include_locations_module:
        protocol["contactsLocationsModule"] = {
            "locations": locations
            if locations is not None
            else [{"country": "United States", "status": "RECRUITING", "facility": "US Center 1"}]
        }
    return {"protocolSection": protocol}


# ---------------------------------------------------------------------------
# Part A.1 — Per-Site Recruiting Status & Backwards Compatibility
# ---------------------------------------------------------------------------


def test_per_site_recruiting_flags_global_recruiting_with_zero_us_recruiting_sites() -> None:
    study = _make_study(
        "NCT09001001",
        overall_status="RECRUITING",
        locations=[
            {"country": "United States", "status": "ACTIVE_NOT_RECRUITING", "facility": "US Site A"},
            {"country": "United States", "status": "COMPLETED", "facility": "US Site B"},
            {"country": "United States", "status": "SUSPENDED", "facility": "US Site C"},
            {"country": "Germany", "status": "RECRUITING", "facility": "Berlin Center"},
            {"country": "Japan", "status": "RECRUITING", "facility": "Tokyo Center"},
        ],
    )
    card = build_trial_eligibility_card(study, PatientTrialContext(disease_status="STABLE"), verified_date=date(2026, 12, 29))

    assert card.us_sites_count == 3  # Existing total US sites count preserved
    assert card.us_recruiting_sites_count == 0
    assert card.total_recruiting_sites_count == 2
    assert card.global_recruiting_zero_us_sites is True
    assert card.countries == ["Germany", "Japan", "United States"]
    assert card.verdict == "LIKELY_INELIGIBLE"
    assert any("ZERO_US_RECRUITING_SITES" in c for c in card.exclusion_conflicts_with_patient)

    # Also verify live_fetcher summary surfaces per-site recruiting counts cleanly & idempotently
    summ = summarize_ctgov_study(study)
    assert summ["us_sites"] == 3
    assert summ["us_recruiting_sites_count"] == 0
    assert summ["total_recruiting_sites_count"] == 2
    assert summ["global_recruiting_zero_us_sites"] is True
    comp = compact_response_payload({"source": "ctgov", "mode": "study", "query": "NCT09001001", "study": study})
    assert comp["us_recruiting_sites_count"] == 0
    assert comp["global_recruiting_zero_us_sites"] is True
    assert compact_response_payload(comp) == comp


def test_per_site_recruiting_mixed_us_sites_and_ex_us_country_context() -> None:
    # 1 US site recruiting among 5 US sites -> eligible locally
    mixed_study = _make_study(
        "NCT09001002",
        overall_status="RECRUITING",
        locations=[
            {"country": "United States", "status": "RECRUITING"},
            {"country": "United States", "status": "NOT_YET_RECRUITING"},
            {"country": "United States", "status": "ACTIVE_NOT_RECRUITING"},
            {"country": "United States", "status": "TERMINATED"},
            {"country": "United States", "status": "WITHDRAWN"},
            {"country": "Canada", "status": "RECRUITING"},
        ],
    )
    card_mixed = build_trial_eligibility_card(mixed_study, PatientTrialContext(disease_status="STABLE"))
    assert card_mixed.us_sites_count == 5
    assert card_mixed.us_recruiting_sites_count == 1
    assert card_mixed.total_recruiting_sites_count == 2
    assert card_mixed.global_recruiting_zero_us_sites is False
    assert card_mixed.verdict == "ELIGIBLE_DISCUSSION"
    assert card_mixed.exclusion_conflicts_with_patient == []

    # Ex-US only study: US context flags geographic conflict; German context keeps factual flag without US conflict
    ex_us_study = _make_study(
        "NCT09001003",
        overall_status="RECRUITING",
        locations=[
            {"country": "Germany", "status": "RECRUITING"},
            {"country": "France", "status": "RECRUITING"},
        ],
    )
    card_us = build_trial_eligibility_card(ex_us_study, PatientTrialContext(disease_status="STABLE"))
    assert card_us.us_sites_count == 0
    assert card_us.us_recruiting_sites_count == 0
    assert card_us.total_recruiting_sites_count == 2
    assert card_us.global_recruiting_zero_us_sites is True
    assert card_us.verdict == "LIKELY_INELIGIBLE"
    assert any("ZERO_US_RECRUITING_SITES" in c for c in card_us.exclusion_conflicts_with_patient)

    card_de = build_trial_eligibility_card(
        ex_us_study, PatientTrialContext(disease_status="STABLE", patient_country="Germany")
    )
    assert card_de.global_recruiting_zero_us_sites is True
    assert card_de.verdict == "ELIGIBLE_DISCUSSION"
    assert card_de.exclusion_conflicts_with_patient == []


def test_trial_card_backwards_compatibility_defaults_and_minimal_payloads() -> None:
    # Existing TrialEligibilityCard fixtures without new optional fields validate with safe defaults
    legacy_card = TrialEligibilityCard(
        nct_id="NCT01234567",
        title="Legacy Trial",
        overall_status="RECRUITING",
        verified_date=date(2026, 12, 29),
        interventions=["Drug A"],
        countries=["United States"],
        us_sites_count=2,
        inclusion_gates={},
        all_exclusion_bullets=[],
        exclusion_conflicts_with_patient=[],
        sentence_refs=[SentenceRef(doc_id="ctgov:NCT01234567", sentence_ids=[1])],
        verdict="ELIGIBLE_DISCUSSION",
    )
    assert legacy_card.us_recruiting_sites_count == 0
    assert legacy_card.total_recruiting_sites_count == 0
    assert legacy_card.global_recruiting_zero_us_sites is False
    assert legacy_card.quantitative_eligibility_checks == []
    assert legacy_card.non_trial_access_cues == []

    # Minimal CT.gov payload with no per-site `status` field inherits overallStatus=RECRUITING
    no_status_study = _make_study(
        "NCT09001004",
        locations=[{"country": "United States"}],
    )
    card_ns = build_trial_eligibility_card(no_status_study, PatientTrialContext(disease_status="STABLE"))
    assert card_ns.us_recruiting_sites_count == 1
    assert card_ns.total_recruiting_sites_count == 1
    assert card_ns.global_recruiting_zero_us_sites is False
    assert card_ns.verdict == "ELIGIBLE_DISCUSSION"

    # Minimal CT.gov payload omitting contactsLocationsModule stays backwards compatible
    no_loc_study = _make_study("NCT09001005", include_locations_module=False)
    card_nl = build_trial_eligibility_card(no_loc_study, PatientTrialContext(disease_status="STABLE"))
    assert card_nl.global_recruiting_zero_us_sites is False
    assert card_nl.verdict == "ELIGIBLE_DISCUSSION"


# ---------------------------------------------------------------------------
# Part A.2 — Age & Sex Enforcement
# ---------------------------------------------------------------------------


def test_age_and_sex_enforcement_emits_structured_inclusion_mismatches() -> None:
    adult_female_study = _make_study(
        "NCT09002001",
        minimum_age="18 Years",
        maximum_age="75 Years",
        sex="FEMALE",
    )

    # Below minimumAge + sex mismatch
    card_young_male = build_trial_eligibility_card(
        adult_female_study,
        PatientTrialContext(age_years=16, sex="MALE", disease_status="STABLE"),
    )
    assert card_young_male.verdict == "LIKELY_INELIGIBLE"
    assert any("INCLUSION_MISMATCH" in c and "16y" in c and "18 Years" in c for c in card_young_male.exclusion_conflicts_with_patient)
    assert any("INCLUSION_MISMATCH" in c and "FEMALE" in c and "MALE" in c for c in card_young_male.exclusion_conflicts_with_patient)

    # Above maximumAge with shorthand sex="F" (sex passes, age fails)
    card_older_female = build_trial_eligibility_card(
        adult_female_study,
        PatientTrialContext(age_years=79, sex="F", disease_status="STABLE"),
    )
    assert card_older_female.verdict == "LIKELY_INELIGIBLE"
    assert any("ABOVE_MAX_AGE" in c and "79y" in c for c in card_older_female.exclusion_conflicts_with_patient)
    assert not any("SEX:" in c for c in card_older_female.exclusion_conflicts_with_patient)

    # Matching age & sex passes cleanly
    card_match = build_trial_eligibility_card(
        adult_female_study,
        PatientTrialContext(age_years=52, sex="female", disease_status="STABLE"),
    )
    assert card_match.verdict == "ELIGIBLE_DISCUSSION"
    assert card_match.exclusion_conflicts_with_patient == []

    # Pediatric months parsing ("6 Months") & male-restricted trial
    ped_male_study = _make_study(
        "NCT09002002",
        minimum_age="6 Months",
        maximum_age="17 Years",
        sex="MALE",
    )
    card_infant = build_trial_eligibility_card(
        ped_male_study,
        PatientTrialContext(age_years=0.25, sex="M", disease_status="STABLE"),
    )
    assert card_infant.verdict == "LIKELY_INELIGIBLE"
    assert any("BELOW_MIN_AGE" in c and "6 Months" in c for c in card_infant.exclusion_conflicts_with_patient)

    card_girl = build_trial_eligibility_card(
        ped_male_study,
        PatientTrialContext(age_years=10, sex="FEMALE", disease_status="STABLE"),
    )
    assert card_girl.verdict == "LIKELY_INELIGIBLE"
    assert any("RESTRICTED_TO_MALE" in c for c in card_girl.exclusion_conflicts_with_patient)

    card_boy = build_trial_eligibility_card(
        ped_male_study,
        PatientTrialContext(age_years=1.0, sex="M", disease_status="STABLE"),
    )
    assert card_boy.verdict == "ELIGIBLE_DISCUSSION"


# ---------------------------------------------------------------------------
# Part A.3 — Quantitative Eligibility Matching (All 12 Criteria + Conversions)
# ---------------------------------------------------------------------------


def test_quantitative_eligibility_all_lab_organ_cardiac_ecog_lines_washout_cns_checks() -> None:
    rich_criteria = (
        "Inclusion Criteria:\n"
        "- ECOG performance status 0-1.\n"
        "- Received no more than 2 prior lines of systemic therapy.\n"
        "- At least 4 weeks since last systemic anticancer therapy.\n"
        "- Absolute neutrophil count (ANC) >= 1.5 x 10^9/L.\n"
        "- Platelets >= 100 x 10^9/L.\n"
        "- Hemoglobin >= 9.0 g/dL.\n"
        "- Total bilirubin <= 1.5 x ULN (or <= 3.0 x ULN for patients with Gilbert's syndrome).\n"
        "- AST and ALT <= 2.5 x ULN (<= 5.0 x ULN if liver metastases are present).\n"
        "- Creatinine clearance (CrCl) >= 50 mL/min.\n"
        "- QTcF <= 470 ms.\n"
        "Exclusion Criteria:\n"
        "- Active or untreated CNS metastases (patients with treated stable brain metastases are allowed).\n"
        "- History of leptomeningeal disease or carcinomatous meningitis.\n"
    )
    study = _make_study("NCT09003001", criteria=rich_criteria)

    # 1. All-PASS patient profile
    passing_ctx = PatientTrialContext(
        disease_status="STABLE",
        anc_per_ul=1800.0,
        platelets_per_ul=145_000.0,
        hemoglobin_g_dl=11.4,
        total_bilirubin_uln_ratio=0.9,
        ast_uln_ratio=1.2,
        alt_uln_ratio=1.5,
        crcl_ml_min=72.0,
        qtc_ms=438.0,
        ecog_ps=1,
        prior_systemic_lines_count=2,
        days_since_last_systemic_tx=35,
        has_active_cns_mets=False,
        has_leptomeningeal_disease=False,
    )
    card_pass = build_trial_eligibility_card(study, passing_ctx)
    assert card_pass.verdict == "ELIGIBLE_DISCUSSION"
    assert card_pass.exclusion_conflicts_with_patient == []
    by_crit_pass = {chk["criterion"]: chk for chk in card_pass.quantitative_eligibility_checks}
    expected_criteria = {
        "anc_per_ul",
        "platelets_per_ul",
        "hemoglobin_g_dl",
        "total_bilirubin_uln_ratio",
        "ast_uln_ratio",
        "alt_uln_ratio",
        "crcl_ml_min",
        "qtc_ms",
        "ecog_ps",
        "prior_systemic_lines_max",
        "days_since_last_systemic_tx",
        "active_cns_mets",
        "leptomeningeal_disease",
    }
    assert expected_criteria.issubset(set(by_crit_pass.keys()))
    for chk in card_pass.quantitative_eligibility_checks:
        assert set(chk.keys()) == {"criterion", "threshold", "patient_value", "status", "detail"}
        assert chk["status"] == "PASS"
    # Verify SI -> /uL unit conversions accurately normalized 1.5 x 10^9/L -> 1500 /uL and 100 x 10^9/L -> 100000 /uL
    assert "1500 /uL" in by_crit_pass["anc_per_ul"]["threshold"]
    assert "100000 /uL" in by_crit_pass["platelets_per_ul"]["threshold"]
    assert "28 days" in by_crit_pass["days_since_last_systemic_tx"]["threshold"]

    # 2. All-FAIL patient profile (every criterion violated)
    failing_ctx = PatientTrialContext(
        disease_status="STABLE",
        anc_per_ul=1100.0,
        platelets_per_ul=82_000.0,
        hemoglobin_g_dl=8.1,
        total_bilirubin_uln_ratio=2.2,
        ast_uln_ratio=3.1,
        alt_uln_ratio=4.0,
        crcl_ml_min=38.0,
        qtc_ms=486.0,
        ecog_ps=2,
        prior_systemic_lines_count=3,
        days_since_last_systemic_tx=14,
        has_active_cns_mets=True,
        has_leptomeningeal_disease=True,
    )
    card_fail = build_trial_eligibility_card(study, failing_ctx)
    assert card_fail.verdict == "LIKELY_INELIGIBLE"
    by_crit_fail = {chk["criterion"]: chk for chk in card_fail.quantitative_eligibility_checks}
    for crit in expected_criteria:
        assert by_crit_fail[crit]["status"] == "FAIL", f"Expected FAIL for {crit}"
    assert len(card_fail.exclusion_conflicts_with_patient) >= len(expected_criteria)


def test_quantitative_eligibility_exclusion_polarity_comma_isolation_and_sex_specific_qtc() -> None:
    # Comma-separated inclusion labs (mg/dL bilirubin next to AST ULN must not leak!) + exclusion washout & sex-specific QTc
    inclusions = [
        "ANC >= 1,500/uL, platelets >= 100,000/uL, hemoglobin >= 90 g/L.",
        "Total bilirubin <= 1.5 mg/dL, AST <= 2.5 x ULN, ALT <= 5.0 x ULN.",
        "eGFR >= 60 mL/min/1.73 m2.",
        "Received 1-2 prior lines of systemic therapy.",
    ]
    exclusions = [
        "Baseline QTcF > 450 ms for males or > 470 ms for females.",
        "ECOG >= 2.",
        "Systemic anticancer therapy within 21 days prior to first dose.",
        "Major surgery within 28 days prior to enrollment.",
    ]

    # Male with QTc 460 ms -> FAILS male QTc <= 450; ALT 4.0x passes <= 5.0x while AST 3.0x fails <= 2.5x;
    # bilirubin 1.2 mg/dL passes <= 1.5 mg/dL; total_bilirubin_uln_ratio=None (and must NOT mistakenly read AST's 2.5x ULN!)
    male_ctx = PatientTrialContext(
        sex="MALE",
        anc_per_ul=1500.0,
        platelets_per_ul=100_000.0,
        hemoglobin_g_dl=9.2,
        total_bilirubin_mg_dl=1.2,
        total_bilirubin_uln_ratio=2.0,  # No bilirubin ULN cutoff exists; AST's 2.5x ULN must NOT leak here!
        ast_uln_ratio=3.0,
        alt_uln_ratio=4.0,
        egfr_ml_min=55.0,
        qtc_ms=460.0,
        ecog_ps=2,
        prior_systemic_lines_count=0,
        days_since_last_systemic_tx=18,
    )
    checks_m, conflicts_m = evaluate_quantitative_eligibility(inclusions, exclusions, male_ctx)
    by_m = {c["criterion"]: c for c in checks_m}

    assert by_m["anc_per_ul"]["status"] == "PASS"
    assert by_m["platelets_per_ul"]["status"] == "PASS"
    assert by_m["hemoglobin_g_dl"]["status"] == "PASS"
    assert by_m["total_bilirubin_mg_dl"]["status"] == "PASS"
    assert "total_bilirubin_uln_ratio" not in by_m  # Zero comma cross-contamination from AST!
    assert by_m["ast_uln_ratio"]["status"] == "FAIL"
    assert by_m["alt_uln_ratio"]["status"] == "PASS"
    assert by_m["egfr_ml_min"]["status"] == "FAIL"
    assert by_m["qtc_ms"]["status"] == "FAIL"
    assert "450 ms" in by_m["qtc_ms"]["threshold"]
    assert by_m["ecog_ps"]["status"] == "FAIL"
    assert by_m["prior_systemic_lines_min"]["status"] == "FAIL"
    assert by_m["prior_systemic_lines_max"]["status"] == "PASS"
    assert by_m["days_since_last_systemic_tx"]["status"] == "FAIL"
    assert "21 days" in by_m["days_since_last_systemic_tx"]["threshold"]  # Surgery 28d ignored!
    assert len(conflicts_m) == 6

    # Same QTc 460 ms for FEMALE -> PASSES female QTc <= 470 ms!
    female_ctx = PatientTrialContext(sex="FEMALE", qtc_ms=460.0)
    checks_f, conflicts_f = evaluate_quantitative_eligibility(inclusions, exclusions, female_ctx)
    assert len(checks_f) == 1
    assert checks_f[0]["criterion"] == "qtc_ms"
    assert checks_f[0]["status"] == "PASS"
    assert "470 ms" in checks_f[0]["threshold"]
    assert conflicts_f == []

    # Surgery-only / live-vaccine-only washout bullets must NOT trigger systemic therapy washout
    checks_non_sys, _ = evaluate_quantitative_eligibility(
        [],
        ["Major surgery within 28 days.", "Live attenuated vaccine within 30 days."],
        PatientTrialContext(days_since_last_systemic_tx=10),
    )
    assert checks_non_sys == []


# ---------------------------------------------------------------------------
# Part A.4 — Non-Trial Access Pathway Cues & Non-Directive Framing
# ---------------------------------------------------------------------------


def test_non_trial_access_cues_helper_cohort_wiring_and_non_directive_safety() -> None:
    # 0 eligible local recruiting trials -> emits FDA Expanded Access (21 CFR 312.310) & NCI/ASCO basket cues
    cues = build_non_trial_access_cues(
        "KRAS G12C",
        eligible_local_trials_count=0,
        disease_context="metastatic pancreatic adenocarcinoma",
        drug_or_class="KRAS G12C inhibitor",
    )
    assert len(cues) == 2
    joined = " ".join(cues)
    assert "21 CFR 312.310" in joined
    assert "Expanded Access" in joined or "Single-Patient IND" in joined
    assert "ComboMATCH" in joined
    assert "MyeloMATCH" in joined
    assert "ASCO TAPUR" in joined

    # Non-directive framing audit: zero DIRECTIVE_LEAK pattern hits!
    for cue in cues:
        for rule_name, pat in _DIRECTIVE_PATTERNS:
            assert pat.search(cue) is None, f"Directive leak '{rule_name}' matched cue: {cue}"

    # >= 1 eligible local recruiting trial -> empty cues
    assert build_non_trial_access_cues("KRAS G12C", eligible_local_trials_count=1) == []
    assert build_non_trial_access_cues("", eligible_local_trials_count=0) == []

    # Card-level & cohort-level wiring
    ineligible_study = _make_study(
        "NCT09004001",
        title="KRAS G12C Ex-US Trial",
        locations=[{"country": "Germany", "status": "RECRUITING"}],
    )
    eligible_brca_study = _make_study(
        "NCT09004002",
        title="BRCA2 PARP Maintenance US Trial",
        locations=[{"country": "United States", "status": "RECRUITING"}],
    )
    ctx_kras = PatientTrialContext(
        diagnosis="metastatic PDAC",
        disease_status="STABLE",
        actionable_biomarkers=["KRAS G12C"],
    )
    card_kras = build_trial_eligibility_card(ineligible_study, ctx_kras)
    assert card_kras.global_recruiting_zero_us_sites is True
    assert len(card_kras.non_trial_access_cues) == 2
    assert any("21 CFR 312.310" in c for c in card_kras.non_trial_access_cues)

    card_brca = build_trial_eligibility_card(eligible_brca_study, PatientTrialContext(disease_status="STABLE"))
    assert card_brca.verdict == "ELIGIBLE_DISCUSSION"
    assert card_brca.non_trial_access_cues == []

    cohort_map = evaluate_cohort_non_trial_access(
        [card_kras, card_brca],
        actionable_biomarkers=["KRAS G12C", "BRCA2"],
        disease_context="metastatic PDAC",
    )
    assert "KRAS G12C" in cohort_map
    assert "BRCA2" not in cohort_map  # BRCA2 already has an eligible US recruiting trial!

    attached = attach_non_trial_access_cues_to_cards(
        [card_kras.model_copy(update={"non_trial_access_cues": []}), card_brca],
        actionable_biomarkers=["KRAS G12C", "BRCA2"],
    )
    assert len(attached[0].non_trial_access_cues) == 2
    assert attached[1].non_trial_access_cues == []


# ---------------------------------------------------------------------------
# Part B — Expanded openFDA Label Extraction & Gastric-pH DDI Separation
# ---------------------------------------------------------------------------


def test_parse_fda_label_ddi_separates_gastric_ph_from_cyp_and_in_vitro_and_preserves_negatives() -> None:
    # 1. Kinase inhibitor with true PPI/H2RA/antacid gastric-pH solubility interaction + CYP3A4 + in vitro + Section 2 staggering
    dasatinib_like_label = {
        "results": [
            {
                "openfda": {"generic_name": ["DASATINIB"], "brand_name": ["SPRYCEL"]},
                "dosage_and_administration": [
                    "Take 100 mg orally once daily with or without a meal. "
                    "If an antacid is needed, administer at least 2 hours before or 2 hours after dasatinib."
                ],
                "drug_interactions": [
                    (
                        "Gastric Acid Reducing Agents: Avoid concomitant use with proton pump inhibitors (PPIs) "
                        "such as omeprazole or H2-receptor antagonists (e.g., famotidine) because elevated gastric pH "
                        "reduces pH-dependent solubility and decreases dasatinib AUC by 43%. "
                        "Strong CYP3A4 inhibitors increased dasatinib AUC 5-fold in clinical PK studies; "
                        "avoid concomitant use with pantoprazole due to gastric pH solubility loss. "
                        "In vitro studies in cultured human hepatocytes indicated CYP2C8 inhibition."
                    )
                ],
            }
        ]
    }
    ddi = parse_fda_label_ddi(dasatinib_like_label)
    assert isinstance(ddi, FdaDdiSeparationResult)
    assert ddi.drug_name == "DASATINIB"
    assert ddi.has_gastric_ph_interaction is True
    assert len(ddi.gastric_ph_acid_reducing_interactions) >= 3
    assert any("proton pump inhibitors" in s.lower() for s in ddi.gastric_ph_acid_reducing_interactions)
    assert any("pantoprazole" in s.lower() for s in ddi.gastric_ph_acid_reducing_interactions)
    assert any("antacid" in s.lower() and "2 hours" in s.lower() for s in ddi.gastric_ph_acid_reducing_interactions)
    # CYP3A4 clinical PK and in-vitro CYP2C8 remain cleanly separated
    assert any("cyp3a4" in s.lower() for s in ddi.clinical_pk_and_tested_negative_ddis)
    assert "CYP2C8" in ddi.in_vitro_enzymes_flagged
    assert all("proton pump" not in s.lower() for s in ddi.in_vitro_enzyme_induction)
    # Unrelated Section 2 dosing text did NOT pollute CYP/other notes
    assert all("100 mg orally" not in s.lower() for s in ddi.clinical_pk_and_tested_negative_ddis)

    # 2. Negative control A: Vorasidenib omeprazole CYP2C19 probe substrate (NOT gastric pH!)
    vorasidenib_label = {
        "results": [
            {
                "openfda": {"generic_name": ["VORASIDENIB"]},
                "drug_interactions": [
                    "In clinical pharmacokinetic studies in healthy subjects, no clinically significant "
                    "differences in the pharmacokinetics of omeprazole (CYP2C19 substrate) or lamotrigine "
                    "(UGT1A4 substrate) were observed following co-administration with vorasidenib. "
                    "In vitro studies in cultured human hepatocytes indicated vorasidenib induces UGT1A4."
                ],
            }
        ]
    }
    ddi_vora = parse_fda_label_ddi(vorasidenib_label)
    assert ddi_vora.has_gastric_ph_interaction is False
    assert ddi_vora.gastric_ph_acid_reducing_interactions == []
    assert set(ddi_vora.tested_negative_substrates) == {"lamotrigine", "omeprazole"}
    assert "UGT1A4" in ddi_vora.in_vitro_enzymes_flagged

    # 3. Negative control B: Tested-negative PPI/H2RA clinical study -> has_gastric_ph_interaction=False
    tested_neg_ppi_label = {
        "results": [
            {
                "openfda": {"generic_name": ["OSIMERTINIB"]},
                "clinical_pharmacology": [
                    "In healthy volunteers, co-administration with omeprazole (a proton pump inhibitor) "
                    "or famotidine (an H2-receptor antagonist) did not significantly reduce osimertinib AUC."
                ],
            }
        ]
    }
    ddi_osi = parse_fda_label_ddi(tested_neg_ppi_label)
    assert ddi_osi.has_gastric_ph_interaction is False
    assert ddi_osi.gastric_ph_acid_reducing_interactions == []
    assert len(ddi_osi.clinical_pk_and_tested_negative_ddis) == 1

    # 4. Backwards compatibility: legacy precomputed dict without new gastric-pH fields validates cleanly
    legacy_ddi = FdaDdiSeparationResult.model_validate(
        {
            "drug_name": "legacy_drug",
            "clinical_pk_and_tested_negative_ddis": ["No effect on midazolam."],
            "tested_negative_substrates": ["midazolam"],
            "in_vitro_enzyme_induction": [],
            "in_vitro_enzymes_flagged": [],
            "other_ddi_notes": [],
        }
    )
    assert legacy_ddi.has_gastric_ph_interaction is False
    assert legacy_ddi.gastric_ph_acid_reducing_interactions == []


def test_summarize_openfda_label_and_fetcher_extract_expanded_sections_within_budget(tmp_path: Path) -> None:
    huge_pad = " Detailed clinical pharmacology pharmacokinetic table text. " * 250
    raw_fda_payload = {
        "results": [
            {
                "openfda": {"generic_name": ["ERLOTINIB"], "brand_name": ["TARCEVA"]},
                "boxed_warning": ["WARNING: SEVERE INTERSTITIAL LUNG DISEASE AND HEPATIC FAILURE. " + huge_pad],
                "indications_and_usage": ["1 INDICATIONS: Metastatic NSCLC with EGFR exon 19 deletions or L858R. " + huge_pad],
                "dosage_and_administration": ["2 DOSAGE: 150 mg orally once daily on an empty stomach. " + huge_pad],
                "contraindications": ["4 CONTRAINDICATIONS: Known severe hypersensitivity to erlotinib. " + huge_pad],
                "warnings_and_precautions": ["5 WARNINGS: Monitor for ILD, hepatotoxicity, and GI perforation. " + huge_pad],
                "drug_interactions": [
                    "7 DRUG INTERACTIONS: Avoid concomitant use with proton pump inhibitors (PPIs) such as omeprazole "
                    "because elevated gastric pH decreases erlotinib AUC by 46%. "
                    "In vitro studies indicate CYP3A4 inhibition. " + huge_pad
                ],
                "use_in_specific_populations": ["8 SPECIFIC POPULATIONS: Embryo-fetal toxicity; renal and hepatic impairment. " + huge_pad],
                "clinical_pharmacology": ["12 CLINICAL PHARMACOLOGY: Bioavailability ~59%, protein binding 93%. " + huge_pad],
            }
        ]
    }

    store = CredentialStore(
        vault_path=tmp_path / "missing.enc",
        project_env_path=tmp_path / "missing.env",
        home_env_path=tmp_path / "missing_home.env",
        environ={},
    )
    bio = BioApiClient(cache_dir=tmp_path / "http_cache", credential_store=store, offline_only=True)
    bio.register_fixture(
        "https://api.fda.gov/drug/label.json",
        raw_fda_payload,
        params={"search": 'openfda.generic_name:"erlotinib"', "limit": 1},
    )

    # 1. OpenFdaClient.fetch_openfda_label returns new raw sections + gastric-pH DDI separation
    fda_client = OpenFdaClient(bio)
    full_label = fda_client.fetch_openfda_label("erlotinib", limit=1)
    assert full_label["boxed_warning"]
    assert full_label["contraindications"]
    assert full_label["use_in_specific_populations"]
    assert full_label["indications_and_usage"]
    assert full_label["ddi_separation"]["has_gastric_ph_interaction"] is True
    assert full_label["ddi_separation"]["gastric_ph_acid_reducing_interactions"]

    # 2. LiveBioEvidenceFetcher.query(..., compact=True) stays strictly <= 4096 bytes with all 8 sections!
    fetcher = LiveBioEvidenceFetcher(cache_dir=tmp_path / "bio_cache", client=bio, credential_store=store)
    compact = fetcher.query("openfda_label", "erlotinib", limit=1, compact=True)
    compact_bytes = len(json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert compact_bytes <= DEFAULT_COMPACT_MAX_BYTES

    expected_keys = (
        "boxed_warning",
        "section_1_indications",
        "section_2_dosage",
        "section_4_contraindications",
        "section_5_warnings",
        "section_7_drug_interactions",
        "section_8_specific_populations",
        "section_12_clinical_pharmacology",
        "ddi_separation",
    )
    for key in expected_keys:
        assert key in compact
    assert "INTERSTITIAL LUNG DISEASE" in compact["boxed_warning"]
    assert "EGFR exon 19" in compact["section_1_indications"]
    assert "150 mg orally" in compact["section_2_dosage"]
    assert "hypersensitivity" in compact["section_4_contraindications"]
    assert "hepatotoxicity" in compact["section_5_warnings"]
    assert "proton pump inhibitors" in compact["section_7_drug_interactions"]
    assert "Embryo-fetal" in compact["section_8_specific_populations"]
    assert "Bioavailability" in compact["section_12_clinical_pharmacology"]
    assert compact["ddi_separation"]["has_gastric_ph_interaction"] is True
    assert len(compact["ddi_separation"]["gastric_ph_acid_reducing_interactions"]) >= 1

    # Priority ordering check under truncation: boxed_warning >= contraindications >= section_12_clinical_pharmacology
    assert len(compact["boxed_warning"]) >= len(compact["section_4_contraindications"])
    assert len(compact["section_4_contraindications"]) >= len(compact["section_12_clinical_pharmacology"])

    # Idempotency check when re-compacting already-summarized payload
    recompact = summarize_openfda_label(compact, max_bytes=DEFAULT_COMPACT_MAX_BYTES)
    assert recompact["boxed_warning"] == compact["boxed_warning"]
    assert recompact["section_4_contraindications"] == compact["section_4_contraindications"]
    assert recompact["section_1_indications"] == compact["section_1_indications"]
    assert recompact["section_8_specific_populations"] == compact["section_8_specific_populations"]

    # Tight budget stress test across multiple budgets (1500, 600, 300 bytes)
    for budget in (1500, 600, 300):
        tight = summarize_openfda_label(full_label, max_bytes=budget)
        tight_len = len(json.dumps(tight, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        assert tight_len <= budget, f"Exceeded tight budget {budget}: got {tight_len}"
        for sec_key in (
            "boxed_warning",
            "section_1_indications",
            "section_2_dosage",
            "section_4_contraindications",
            "section_5_warnings",
            "section_7_drug_interactions",
            "section_8_specific_populations",
            "section_12_clinical_pharmacology",
        ):
            assert sec_key in tight
