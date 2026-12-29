"""Offline case-agnostic regression tests for generic pipeline & verifier bugs found in Phase 2 live E2E."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from patient_harness.ideation.divergent_engine import (
    ArtifactVetoEntry,
    RawModelProposal,
    _normalize_day1_falsification_dict,
)
from patient_harness.ideation.reconciler import reconcile_hypotheses
from patient_harness.pipeline import (
    _PipelineRuntimeContext,
    _ingest_analysis_tables_dir,
)
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ComputeBackend,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    ModelFamily,
    PatientSafetyProfile,
    SentenceRef,
    TrialEligibilityCard,
)
from patient_harness.verifiers.audit_prose_numbers import audit_prose_numbers
from patient_harness.verifiers.cleanroom_recompute import run_cleanroom_recomputation
from patient_harness.verifiers.preflight_gate import run_preflight_gate, stage6a_passed


def _make_minimal_ledger(
    *,
    lab_audits: list[LabSeriesAudit] | None = None,
    trial_cards: list[TrialEligibilityCard] | None = None,
    hypotheses: list[FrontierHypothesis] | None = None,
    coverage_manifest: CoverageManifest | None = None,
) -> CaseLedger:
    return CaseLedger(
        case_id="synthetic-regression-case",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        compute_backend=ComputeBackend.LOCAL,
        patient_question="Review tests, safety checks, and backup trial readiness.",
        coverage_manifest=coverage_manifest
        or CoverageManifest(
            case_id="synthetic-regression-case",
            captured_at_utc=datetime(2026, 12, 28, tzinfo=timezone.utc),
            docs_total=2,
            docs_extracted=2,
            tables_total=2,
            tables_downloaded=2,
            tables_413_capped=[],
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="50 to 59"),
        lab_audits=lab_audits or [],
        trial_cards=trial_cards or [],
        actionable_hypotheses=hypotheses or [],
    )


# ---------------------------------------------------------------------------
# 1. Stage 1 analysis_tables `filename` vs `key` matching -> Stage 6B cleanroom
# ---------------------------------------------------------------------------


def test_analysis_tables_matches_filename_and_key_for_cleanroom_manifest(tmp_path: Path) -> None:
    tables_dir = tmp_path / "analysis_tables"
    tables_dir.mkdir()
    (tables_dir / "analysis_index.json").write_text(
        json.dumps(
            [
                {
                    "filename": "alpha-table-json",
                    "key": "alpha-table",
                    "status": "ok",
                },
                {
                    "filename": "beta-table-json",
                    "key": "beta-table",
                    "status": "ok",
                },
                {
                    "filename": "oversized-gamma-json",
                    "key": "oversized-gamma",
                    "status": "413_capped",
                },
            ]
        ),
        encoding="utf-8",
    )
    (tables_dir / "alpha-table-json").write_text(json.dumps({"rows": 1}), encoding="utf-8")
    (tables_dir / "beta-table-json").write_text(json.dumps({"rows": 2}), encoding="utf-8")

    base_cm = CoverageManifest(
        case_id="synthetic-regression-case",
        captured_at_utc=datetime(2026, 12, 28, tzinfo=timezone.utc),
        docs_total=1,
        docs_extracted=1,
    )
    ctx = _PipelineRuntimeContext()
    merged_cm, _ = _ingest_analysis_tables_dir(tables_dir, base_cm, ctx, extract_targets=False)

    assert merged_cm.tables_downloaded == 2
    assert merged_cm.tables_413_capped == ["oversized-gamma-json"]
    assert merged_cm.tables_total == 3

    ledger = _make_minimal_ledger(coverage_manifest=merged_cm)
    cr = run_cleanroom_recomputation(ledger)
    assert cr.passed is True
    assert cr.max_rel_diff == 0.0


# ---------------------------------------------------------------------------
# 2. Day1FalsificationPlan sample_source normalization (clinical_evaluation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_source,expected",
    [
        ("clinical_skin_exam", "clinical_evaluation"),
        ("specialty_consult_review", "clinical_evaluation"),
        ("clinical_pharmacist_review", "clinical_evaluation"),
        ("heparinized_plasma_chemistry", "peripheral_blood_plasma"),
        ("plasma_ctdna_liquid_biopsy", "peripheral_blood_plasma"),
        ("csf_ctdna", "csf_liquid_biopsy"),
        ("liver_mri_mrcp", "clinical_imaging"),
        ("brain_2hg_mrs", "imaging_mrs"),
    ],
)
def test_day1_falsification_sample_source_normalization(raw_source: str, expected: str) -> None:
    norm = _normalize_day1_falsification_dict(
        {
            "assay_or_test": "Confirmatory check",
            "turnaround_days": "7 days",
            "sample_source": raw_source,
            "numeric_kill_switch": "Stop if negative (<1%).",
        }
    )
    plan = Day1FalsificationPlan.model_validate(norm)
    assert plan.sample_source == expected
    assert plan.turnaround_days == 7


def test_day1_falsification_still_rejects_bogus_sample_source() -> None:
    with pytest.raises(ValidationError):
        Day1FalsificationPlan.model_validate(
            _normalize_day1_falsification_dict(
                {
                    "assay_or_test": "Test",
                    "turnaround_days": 5,
                    "sample_source": "completely_unknown_xyz_source",
                    "numeric_kill_switch": "Stop if 0.",
                }
            )
        )


# ---------------------------------------------------------------------------
# 3. Reconciler: clinical DDI hazard veto must NOT kill pharmacy DDI referral
# ---------------------------------------------------------------------------


def test_clinical_ddi_hazard_veto_does_not_kill_pharmacy_reconciliation_referral() -> None:
    ref = SentenceRef(
        doc_id="openfda_drug_a",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="Avoid coadministration of moderate CYP3A inhibitors.",
    )
    referral_prop = RawModelProposal(
        proposal_id="p_ddi_ref",
        proposing_family=ModelFamily.GEMINI,
        model_slug="gemini-4-neon-xhigh",
        adapter="agy_cli",
        lane="LANE1_SOC_AUDIT",
        entity_name="Clinical Oncology Pharmacy DDI reconciliation (drugA + diltiazem)",
        title="Refer to Clinical Oncology Pharmacy for drugA-diltiazem CYP3A4 DDI reconciliation",
        summary="Coordinate antihypertensive substitution to resolve moderate CYP3A4 DDI.",
        proposal_action_type="referral",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        caveat_number_one="Coordinate with primary care before switching antihypertensive.",
        sentence_refs=[ref],
    )
    prescribe_bad_prop = RawModelProposal(
        proposal_id="p_bad_start",
        proposing_family=ModelFamily.GEMINI,
        model_slug="gemini-4-neon-xhigh",
        adapter="agy_cli",
        lane="LANE2_TRIAL_REPURPOSING",
        entity_name="diltiazem",
        title="Initiate diltiazem ER 180 mg daily",
        summary="Start diltiazem for blood pressure.",
        proposal_action_type="treatment_change",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        caveat_number_one="Monitor BP.",
        sentence_refs=[ref],
    )
    veto = ArtifactVetoEntry(
        source_family="gemini",
        target_entity="Diltiazem",
        trap_category="CLINICAL_CYP3A4_DDI_HAZARD",
        reason="Diltiazem is a moderate CYP3A4 inhibitor; FDA Section 7.2 advises avoiding coadministration.",
        severity="CRITICAL",
    )

    rec = reconcile_hypotheses(
        [referral_prop, prescribe_bad_prop],
        veto_list=[veto],
    )
    surviving_titles = [h.title for h in rec.hypotheses]
    assert any("Pharmacy" in t and "DDI reconciliation" in t for t in surviving_titles)
    assert not any(t == "Initiate diltiazem ER 180 mg daily" for t in surviving_titles)


# ---------------------------------------------------------------------------
# 4. Stage 6A preflight: inactive trial quotes/warnings pass; recommendations fail
# ---------------------------------------------------------------------------


def test_preflight_inactive_trial_exempts_quotes_and_ruled_out_but_blocks_recommendations() -> None:
    s_appendix = (
        "Printed 2024 Report Appendix:\n"
        "- NCT04683939 (printed as Recruiting on 2024 report)\n"
        "- NCT05525286 (printed as Recruiting on 2024 report)"
    )
    s_term = "ClinicalTrials.gov record NCT04975516 has overallStatus TERMINATED."
    ref_app = SentenceRef(
        doc_id="cgp_2024",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim=s_appendix,
    )
    ref_term = SentenceRef(
        doc_id="ctgov:NCT04975516",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim=s_term,
    )
    hyp = FrontierHypothesis(
        hypothesis_id="HYP_001_TEST",
        lane="LANE1_SOC_AUDIT",
        title="Order archival target IHC prior to backup trial search",
        summary=(
            "Use live ClinicalTrials.gov verification rather than stale 2024 appendix listings "
            "or verified inactive/ineligible trials (NCT04975516)."
        ),
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        caveat_number_one="Archival tissue may differ from progressing lesions.",
        sentence_refs=[ref_app, ref_term],
    )
    tcs = [
        TrialEligibilityCard(
            nct_id="NCT04975516",
            title="Terminated Study A",
            overall_status="TERMINATED",
            verified_date=date(2026, 12, 28),
            interventions=["Chemo"],
            countries=["United States"],
            us_sites_count=0,
            inclusion_gates={},
            all_exclusion_bullets=[],
            exclusion_conflicts_with_patient=[],
            sentence_refs=[ref_term],
            verdict="INACTIVE_TRIAL",
        ),
        TrialEligibilityCard(
            nct_id="NCT04683939",
            title="Terminated Study B",
            overall_status="TERMINATED",
            verified_date=date(2026, 12, 28),
            interventions=["Drug B"],
            countries=["United States"],
            us_sites_count=0,
            inclusion_gates={},
            all_exclusion_bullets=[],
            exclusion_conflicts_with_patient=[],
            sentence_refs=[ref_app],
            verdict="INACTIVE_TRIAL",
        ),
    ]
    ledger = _make_minimal_ledger(trial_cards=tcs, hypotheses=[hyp])

    clean_channels = {
        "A": (
            "# Brief\n\n"
            "- **Clinical Summary:** Use live verification rather than stale 2024 appendix listings "
            "or verified inactive/ineligible trials (NCT04975516).\n"
            f'- **Source `[S1]` (`cgp_2024`, `CLINICAL_RECORD`):** "{s_appendix}"\n'
            f'- **Source `[S1]` (`ctgov:NCT04975516`, `BIO_API_GROUNDED`):** "{s_term}"\n\n'
            "## Ruled Out — Clinical & Forensic Negative-Audit Ledger\n\n"
            "- **Stale trials:** NCT04683939 and NCT04975516 are terminated.\n"
        ),
        "B": (
            "# Frontier Dossier\n\n"
            "## Complete Ruled-Out Negative-Audit Ledger\n\n"
            "- **Appendix trials**: Ruled out for direct referral without live registry verification and biomarker "
            "confirmation: NCT04683939 comes from a stale 2024 printout.\n"
        ),
        "C": "# Patient Guide\n\nDiscuss archival biomarker testing with your care team.\n",
    }
    src_map = {
        "cgp_2024": {1: s_appendix},
        "ctgov:NCT04975516": {1: s_term},
    }
    rep_ok = run_preflight_gate(ledger, clean_channels, source_sentences=src_map)
    assert stage6a_passed(rep_ok), f"Unexpected Stage 6A hard fails: {rep_ok.hard_fails}"

    # Negative control: recommending an inactive trial in Channel A or Channel B MUST STILL FAIL!
    bad_a = dict(clean_channels)
    bad_a["A"] = bad_a["A"].replace(
        "## Ruled Out",
        "- Consider enrolling in NCT04975516 at next visit.\n\n## Ruled Out",
    )
    rep_bad_a = run_preflight_gate(ledger, bad_a, source_sentences=src_map)
    assert not stage6a_passed(rep_bad_a)
    assert any("CHANNEL_A_INACTIVE_TRIAL_LEAK" in hf for hf in rep_bad_a.hard_fails)

    bad_b = dict(clean_channels)
    bad_b["B"] = "# Frontier Dossier\n\n- Enroll in NCT04683939 as primary next-line option.\n"
    rep_bad_b = run_preflight_gate(ledger, bad_b, source_sentences=src_map)
    assert not stage6a_passed(rep_bad_b)
    assert any("INACTIVE_TRIAL_RECOMMENDED[Channel_B]" in hf for hf in rep_bad_b.hard_fails)


# ---------------------------------------------------------------------------
# 5. Stage 6A audit_prose_numbers: multi-year, chained ranges, bimodal K+, sibling HGB
# ---------------------------------------------------------------------------


def _build_multi_lab_ledger() -> CaseLedger:
    alp = LabSeriesAudit(
        canonical_name="ALP",
        unit_canonical="U/L",
        merged_series_count=1,
        all_draws=[
            LabDraw(draw_date=date(2025, 11, 1), value_raw="92", value_num=92.0, unit_canonical="U/L", raw_series_id="alp"),
            LabDraw(draw_date=date(2026, 2, 1), value_raw="98", value_num=98.0, unit_canonical="U/L", raw_series_id="alp"),
            LabDraw(draw_date=date(2026, 6, 1), value_raw="104", value_num=104.0, unit_canonical="U/L", raw_series_id="alp"),
            LabDraw(draw_date=date(2026, 9, 1), value_raw="118", value_num=118.0, unit_canonical="U/L", raw_series_id="alp"),
            LabDraw(draw_date=date(2026, 12, 9), value_raw="141", value_num=141.0, unit_canonical="U/L", raw_series_id="alp"),
        ],
        by_year={
            "2025": LabWindowStats(min_val=92.0, max_val=92.0, count=1, all_normal=True, dates=[date(2025, 11, 1)]),
            "2026": LabWindowStats(
                min_val=98.0,
                max_val=141.0,
                count=4,
                all_normal=False,
                dates=[date(2026, 2, 1), date(2026, 6, 1), date(2026, 9, 1), date(2026, 12, 9)],
            ),
        },
        sub_windows={
            "2026_jan_jul": LabWindowStats(min_val=98.0, max_val=104.0, count=2, all_normal=True, dates=[date(2026, 2, 1), date(2026, 6, 1)]),
            "2026_aug_dec": LabWindowStats(min_val=118.0, max_val=141.0, count=2, all_normal=False, dates=[date(2026, 9, 1), date(2026, 12, 9)]),
            "all_time": LabWindowStats(
                min_val=92.0,
                max_val=141.0,
                count=5,
                all_normal=False,
                dates=[date(2025, 11, 1), date(2026, 2, 1), date(2026, 6, 1), date(2026, 9, 1), date(2026, 12, 9)],
            ),
        },
    )
    potassium = LabSeriesAudit(
        canonical_name="Potassium",
        unit_canonical="mmol/L",
        merged_series_count=2,
        all_draws=[
            LabDraw(draw_date=date(2026, 2, 1), value_raw="4.1", value_num=4.1, unit_canonical="mmol/L", raw_series_id="k1"),
            LabDraw(draw_date=date(2026, 4, 1), value_raw="5.9", value_num=5.9, unit_canonical="mmol/L", raw_series_id="k2"),
            LabDraw(draw_date=date(2026, 9, 1), value_raw="4.2", value_num=4.2, unit_canonical="mmol/L", raw_series_id="k1"),
            LabDraw(draw_date=date(2026, 12, 1), value_raw="6.1", value_num=6.1, unit_canonical="mmol/L", raw_series_id="k2"),
        ],
        by_year={
            "2026": LabWindowStats(
                min_val=4.1,
                max_val=6.1,
                count=4,
                all_normal=False,
                dates=[date(2026, 2, 1), date(2026, 4, 1), date(2026, 9, 1), date(2026, 12, 1)],
            ),
        },
        sub_windows={
            "2026_jan_jul": LabWindowStats(min_val=4.1, max_val=5.9, count=2, all_normal=False, dates=[date(2026, 2, 1), date(2026, 4, 1)]),
            "2026_aug_dec": LabWindowStats(min_val=4.2, max_val=6.1, count=2, all_normal=False, dates=[date(2026, 9, 1), date(2026, 12, 1)]),
        },
    )
    hgb_main = LabSeriesAudit(
        canonical_name="Hemoglobin",
        unit_canonical="g/dL",
        merged_series_count=2,
        all_draws=[
            LabDraw(draw_date=date(2026, 1, 15), value_raw="9.4", value_num=9.4, unit_canonical="g/dL", raw_series_id="h1"),
            LabDraw(draw_date=date(2026, 2, 15), value_raw="10.6", value_num=10.6, unit_canonical="g/dL", raw_series_id="h1"),
            LabDraw(draw_date=date(2026, 12, 1), value_raw="12.1", value_num=12.1, unit_canonical="g/dL", raw_series_id="h2"),
        ],
        by_year={
            "2026": LabWindowStats(
                min_val=9.4,
                max_val=12.1,
                count=3,
                all_normal=False,
                dates=[date(2026, 1, 15), date(2026, 2, 15), date(2026, 12, 1)],
            ),
        },
    )
    hgb_dup = LabSeriesAudit(
        canonical_name="HGB (g/dL)",
        unit_canonical="g/dL",
        merged_series_count=1,
        all_draws=[
            LabDraw(draw_date=date(2026, 1, 15), value_raw="9.4", value_num=9.4, unit_canonical="g/dL", raw_series_id="h_raw"),
            LabDraw(draw_date=date(2026, 2, 15), value_raw="10.6", value_num=10.6, unit_canonical="g/dL", raw_series_id="h_raw"),
        ],
        by_year={
            "2026": LabWindowStats(min_val=9.4, max_val=10.6, count=2, all_normal=False, dates=[date(2026, 1, 15), date(2026, 2, 15)]),
        },
    )
    return _make_minimal_ledger(lab_audits=[alp, potassium, hgb_main, hgb_dup])


def test_audit_prose_numbers_handles_multiyear_chained_bimodal_and_sibling_labs() -> None:
    ledger = _build_multi_lab_ledger()

    valid_cases = [
        "Serial 2025-2026 labs reveal an upward drift in ALP 92 to 141 U/L.",
        "Latest Dec 1, 2026 CT showed stable disease alongside progressive liver enzyme rise (ALP 92 to 141 U/L).",
        "- **Clinical Summary:** Longitudinal labs rose across 2025, Jan-Jul 2026, and Aug-Dec 2026: ALP 92 to 98-104 to 118-141 U/L.",
        "New pruritus in Sep 2026 coincided with rising enzymes (ALP 98-104 to 118-141 U/L).",
        "Potassium oscillated repeatedly between normal (4.1-4.2 mmol/L) and critically high (5.9-6.1 mmol/L) in 2026.",
        "Early-2026 macrocytic anemia (HGB 9.4-10.6) improved to 12.1 g/dL by Dec 2026.",
        (
            "Liver enzymes transitioned from normal in 2025 and Jan-Jul 2026 (ALP 92-104 U/L) "
            "to rising values across draws in Aug-Dec 2026 (ALP 118-141 U/L, Potassium 4.2-6.1 mmol/L); "
            "trial acronym CLAUDIO-01 was terminated."
        ),
        (
            "ALP rose from 92 U/L (2025) and 98-104 U/L (Jan-Jul 2026) to 118-141 U/L, "
            "while Potassium rose from 4.1 to 4.2-6.1 mmol/L."
        ),
        (
            "- **Confirmatory Check:** stop rule: if ALP (40-120 U/L) is normal, rule out cholestasis.)\n"
            '- **Source `[S1]` (`doc-medrec-2026-11`, `CLINICAL_RECORD`):** "Follow-up visit."'
        ),
    ]
    for prose in valid_cases:
        res = audit_prose_numbers(ledger, prose, channel="A")
        dw_errs = [f for f in res.findings if f.category == "DATE_WINDOW_ERROR"]
        assert not dw_errs, f"Unexpected DATE_WINDOW_ERROR on valid prose {prose!r}: {dw_errs}"

    # Negative controls: partial-year masking as full-year MUST STILL FAIL!
    invalid_cases = [
        "Full-year 2026 ALP ranged 98-104 U/L.",
        "In 2026, ALP was 98-104 U/L.",
        "Full-year 2026 ALP ranged 92-141 U/L.",
        "In 2026, Potassium remained 4.1-4.2 mmol/L.",
    ]
    for bad in invalid_cases:
        res = audit_prose_numbers(ledger, bad, channel="A")
        assert any(
            f.category == "DATE_WINDOW_ERROR" for f in res.findings
        ), f"Expected DATE_WINDOW_ERROR on {bad!r}, got {res.findings}"


def test_preflight_allows_collaborative_decision_disclaimer_while_blocking_directives() -> None:
    ledger = _make_minimal_ledger()
    safe_channels = {
        "A": (
            "# Brief\n\n"
            "- **Key Caveat:** Any decision to hold, pause, or discontinue ongoing off-label "
            "immunotherapy should be made collaboratively by the treating oncology team.\n"
        ),
        "B": "# Frontier Dossier\n\nZero frontier hypotheses.\n",
        "C": (
            "# Patient Guide\n\n"
            "Any decision to hold, pause, or discontinue ongoing therapy should be made "
            "collaboratively by your treating oncology team.\n"
            "Do not abruptly discontinue diltiazem without prescriber coordination.\n"
        ),
    }
    rep_ok = run_preflight_gate(ledger, safe_channels)
    assert stage6a_passed(rep_ok), f"Unexpected Stage 6A fails: {rep_ok.hard_fails}"

    bad_channels = dict(safe_channels)
    bad_channels["C"] += "\nDiscontinue ongoing immunotherapy now.\n"
    rep_bad = run_preflight_gate(ledger, bad_channels)
    assert not stage6a_passed(rep_bad)
    assert any("DIRECTIVE_LEAK[C:imperative_discontinue_therapy]" in hf for hf in rep_bad.hard_fails)


# ---------------------------------------------------------------------------
# 6. Stage 6C-uncovered generic regressions: lab normalizer, hemolysis K+,
#    trial eligibility, in-vitro DDI veto scoping, action dedup & PDF unescape
# ---------------------------------------------------------------------------


def test_lab_normalizer_parses_semiquant_grades_strips_units_and_extracts_med_doses() -> None:
    from patient_harness.forensics.lab_forensics import run_lab_forensics
    from patient_harness.ingest.lab_normalizer import LabNormalizer, normalize_medications

    norm = LabNormalizer()
    bundle = norm.normalize_records(
        [
            {"test_name": "Hemoglobin", "draw_date": "2026-02-18", "value": "9.4", "unit": "g/dL", "flag": "low"},
            {"test_name": "HGB (g/dL)", "draw_date": "2026-02-18", "value": "9.4", "unit": "g/dL", "flag": "low"},
            {"test_name": "Total Bili", "draw_date": "2026-12-09", "value": "0.9", "unit": "mg/dL", "flag": "normal"},
            {
                "test_name": "Hemolysis Index",
                "draw_date": "2026-10-14",
                "value": "3+ (marked) [Outpatient Lab A Serum, courier]",
                "unit": "grade",
                "flag": "high",
            },
            {
                "test_name": "Hemolysis Index",
                "draw_date": "2026-10-15",
                "value": "0 (none) [Hospital Lab B Heparin Plasma, stat]",
                "unit": "grade",
                "flag": "normal",
            },
            {"test_name": "Potassium, Serum", "draw_date": "2026-10-14", "value": "6.1", "unit": "mmol/L", "flag": "high"},
            {"test_name": "Potassium", "draw_date": "2026-10-15", "value": "4.3", "unit": "mmol/L", "flag": "normal"},
        ]
    )
    # HGB (g/dL) merged cleanly into Hemoglobin without duplicates
    assert "HGB (g/dL)" not in bundle.series
    assert "Hemoglobin" in bundle.series and len(bundle.series["Hemoglobin"].draws) == 1
    assert "Total_Bilirubin" in bundle.series

    # Hemolysis Index 3+ parsed as 3.0 with performing_lab extracted
    hemo = bundle.series["Hemolysis Index"]
    assert len(hemo.draws) == 2
    assert hemo.draws[0].value_num == 3.0
    assert hemo.draws[0].performing_lab == "Outpatient Lab A"
    assert hemo.draws[1].value_num == 0.0
    assert hemo.draws[1].performing_lab == "Hospital Lab B"

    # Hemolysis-associated pseudohyperkalemia flagged AND false emergent panic suppressed
    report = run_lab_forensics(bundle)
    k_audit = next(a for a in report.lab_audits if a.canonical_name == "Potassium")
    assert k_audit.suspected_analytical_lab_offset is True
    assert any("pseudohyperkalemia" in f.lower() for f in k_audit.analytical_offset_flags)
    assert report.suppress_myeloma_workup is False
    assert not any(a.metric_or_keyword == "Potassium" for a in report.urgent_triage_alerts)

    # Free-text medications extract dose, start date, and clean canonical name
    meds = normalize_medications(
        [
            {"name": "Diltiazem ER (Cardizem CD) 180 mg PO once daily (started Oct 14, 2026 by primary care for BP 148/92 mmHg)"},
            {"name": "Omeprazole 20 mg PO daily since 2022"},
            {"name": "Vitamin B12 1,000 mcg PO daily & Folic acid 1 mg PO daily (started Mar 2026)"},
        ]
    )
    by_name = {m.canonical_name: m for m in meds}
    assert "diltiazem" in by_name
    assert "180 mg" in by_name["diltiazem"].dose_and_schedule
    assert by_name["diltiazem"].start_date == date(2026, 10, 14)
    assert "omeprazole" in by_name
    assert "20 mg" in by_name["omeprazole"].dose_and_schedule
    assert by_name["omeprazole"].start_date == date(2022, 1, 1)
    assert "Vitamin B12 & Folic acid" in by_name
    assert by_name["Vitamin B12 & Folic acid"].start_date == date(2026, 3, 1)


def test_clinical_trials_auditor_fixes_false_regex_flags_and_catches_neoadjuvant_disqualifiers() -> None:
    from patient_harness.bio_apis.clinical_trials import PatientTrialContext, build_trial_eligibility_card

    ctx = PatientTrialContext(
        diagnosis="Stage IV oligometastatic pancreatic ductal adenocarcinoma",
        disease_status="STABLE",
        prior_therapies=["mFOLFIRINOX"],
        active_medications=[
            "Diltiazem ER (Cardizem CD) 180 mg PO once daily (started Oct 14, 2026 by primary care for BP 148/92 mmHg)",
            "olaparib",
        ],
        allow_conditional_at_progression=True,
    )

    # 1. Trial with menopause radiation-induced oophorectomy + "other primary malignancy" must NOT falsely disqualify
    study_mdt = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT06593431", "briefTitle": "Oligometastatic PDAC MDT Study"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n"
                    "- Oligometastatic pancreatic cancer with 1-5 lesions\n"
                    "- Women \\&lt; 50 years old or have had radiation-induced oophorectomy with last menses \\&gt; 1 year ago\n"
                    "Exclusion Criteria:\n"
                    "- Concurrent other primary malignancy\n"
                    "- Positive \\[hBsAg\\] test\n"
                )
            },
            "armsInterventionsModule": {"interventions": [{"name": "MDT Radiation", "type": "RADIATION"}]},
            "contactsLocationsModule": {"locations": [{"country": "United States"}]},
        }
    }
    card_mdt = build_trial_eligibility_card(study_mdt, ctx, verified_date=date(2026, 12, 28))
    assert card_mdt.verdict == "ELIGIBLE_DISCUSSION"
    assert card_mdt.exclusion_conflicts_with_patient == []
    assert any("< 50" in b and "> 1 year" in b for b in card_mdt.inclusion_gates["all_inclusion_bullets"])
    assert any("[hBsAg]" in b for b in card_mdt.all_exclusion_bullets)

    # 2. Neoadjuvant upfront-resectable treatment-naive trial MUST be LIKELY_INELIGIBLE for pretreated Stage IV patient
    study_neoadj = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT07024615", "briefTitle": "Neoadjuvant Resectable PDAC Study"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n"
                    "- Participant has histologically confirmed localized pancreatic adenocarcinoma which is deemed upfront resectable. Participant cannot have received any prior therapy.\n"
                    "Exclusion Criteria:\n"
                    "- Active infection\n"
                )
            },
            "armsInterventionsModule": {"interventions": [{"name": "ASP2138", "type": "DRUG"}]},
            "contactsLocationsModule": {"locations": [{"country": "United States"}]},
        }
    }
    card_neoadj = build_trial_eligibility_card(study_neoadj, ctx, verified_date=date(2026, 12, 28))
    assert card_neoadj.verdict == "LIKELY_INELIGIBLE"
    assert any("REQUIRES_TREATMENT_NAIVE" in c for c in card_neoadj.exclusion_conflicts_with_patient)
    assert any("LOCALIZED_RESECTABLE_ONLY_VS_METASTATIC" in c for c in card_neoadj.exclusion_conflicts_with_patient)

    # 3. Permissive optional chemoradiation or "are eligible" in non-glioma trial must NOT emit bogus REQUIRES_PRIOR_TMZ / REQUIRES_PRIOR_RT
    study_opt = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT04858334", "briefTitle": "Resected PDAC Maintenance Study"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n"
                    "- Successfully undergone a curative intent surgical resection with no evidence of recurrent disease\n"
                    "- Patients may have had perioperative chemotherapy (patients can have received radiation or chemoradiation in addition)\n"
                    "- Patients who have received neoadjuvant and/or adjuvant radiotherapy are eligible\n"
                )
            },
            "armsInterventionsModule": {"interventions": [{"name": "Olaparib", "type": "DRUG"}]},
            "contactsLocationsModule": {"locations": [{"country": "United States"}]},
        }
    }
    card_opt = build_trial_eligibility_card(study_opt, ctx, verified_date=date(2026, 12, 28))
    assert card_opt.verdict == "LIKELY_INELIGIBLE"
    assert not any("REQUIRES_PRIOR_TMZ" in c for c in card_opt.exclusion_conflicts_with_patient)
    assert not any("REQUIRES_PRIOR_RT" in c for c in card_opt.exclusion_conflicts_with_patient)
    assert any("LOCALIZED_RESECTABLE_ONLY_VS_METASTATIC" in c for c in card_opt.exclusion_conflicts_with_patient)

    # 4. "without evidence of distant progression" must NOT falsely tag requires_progression=True
    study_noprog = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT07269626", "briefTitle": "Consolidative PDAC Study"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n"
                    "- Completion of 2-4 cycles of first-line systemic therapy without evidence of distant progression.\n"
                )
            },
            "armsInterventionsModule": {"interventions": [{"name": "SBRT", "type": "RADIATION"}]},
            "contactsLocationsModule": {"locations": [{"country": "South Korea"}]},
        }
    }
    card_noprog = build_trial_eligibility_card(study_noprog, ctx, verified_date=date(2026, 12, 28))
    assert card_noprog.inclusion_gates["requires_progression"] is False


def test_reconciler_in_vitro_cyp2b6_veto_preserves_cyp3a4_pharmacy_referral_and_dedups_actions() -> None:
    ref = SentenceRef(
        doc_id="openfda_olaparib",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="Avoid moderate CYP3A inhibitors; in vitro CYP2B6 induction observed.",
    )
    ddi_ref = RawModelProposal(
        proposal_id="p_cyp3a4",
        proposing_family=ModelFamily.GEMINI,
        model_slug="gemini-4-neon-xhigh",
        adapter="agy_cli",
        lane="LANE1_SOC_AUDIT",
        entity_name="Oncology clinical pharmacy DDI reconciliation (olaparib + diltiazem ER)",
        title="Discuss Oncology Clinical Pharmacy reconciliation for olaparib + diltiazem ER moderate CYP3A4 DDI",
        summary="Evaluate switching diltiazem ER to a non-CYP3A4 antihypertensive per FDA CYP3A label warning.",
        proposal_action_type="referral",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        caveat_number_one="Coordinate with primary care.",
        sentence_refs=[ref],
    )
    bogus_cyp2b6 = RawModelProposal(
        proposal_id="p_cyp2b6_bad",
        proposing_family=ModelFamily.GEMINI,
        model_slug="gemini-4-neon-xhigh",
        adapter="agy_cli",
        lane="LANE2_TRIAL_REPURPOSING",
        entity_name="Olaparib CYP2B6 clinical DDI",
        title="Adjust therapy for olaparib CYP2B6 clinical interaction",
        summary="Claims CYP2B6 is a clinical PK DDI.",
        proposal_action_type="treatment_change",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        caveat_number_one="Verify label.",
        sentence_refs=[ref],
    )
    derm_1 = ddi_ref.model_copy(
        update={
            "proposal_id": "p_derm1",
            "entity_name": "Onco-Dermatology",
            "title": "Discuss Onco-Dermatology referral for persistent Grade 2 rash",
            "summary": "Evaluate dermatology specialty co-management.",
        }
    )
    derm_2 = ddi_ref.model_copy(
        update={
            "proposal_id": "p_derm2",
            "entity_name": "Onco-Dermatology co-management",
            "title": "Discuss Onco-Dermatology evaluation for pruritus",
            "summary": "Second lane dermatology proposal.",
        }
    )
    hla_a = ddi_ref.model_copy(
        update={
            "proposal_id": "p_hla_a",
            "lane": "LANE2_TRIAL_REPURPOSING",
            "entity_name": "CLIA high-resolution HLA Class I typing",
            "title": "Discuss CLIA high-resolution HLA Class I typing for KRAS G12D TCR readiness",
            "summary": "HLA Class I typing for future TCR-T screening.",
            "access_tier": AccessTier.T3_RECRUITING_TRIAL,
        }
    )
    hla_b = hla_a.model_copy(
        update={
            "proposal_id": "p_hla_b",
            "lane": "LANE3_MECHANISTIC_N_OF_1",
            "epistemic_tier": EpistemicTier.TIER_3_RESEARCH_PIPELINE,
            "access_tier": AccessTier.T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER,
            "target_channel": "CHANNEL_B_FRONTIER_QUARANTINE",
            "day1_falsification": Day1FalsificationPlan(
                assay_or_test="CLIA HLA Class I genotyping",
                turnaround_days=14,
                sample_source="clia_pgx",
                numeric_kill_switch="Stop TCR-T pursuit if target HLA allele absent.",
            ),
        }
    )
    veto_cyp2b6 = ArtifactVetoEntry(
        source_family="gemini",
        target_entity="Olaparib CYP2B6 (in_vitro_only)",
        trap_category="IN_VITRO_AS_CLINICAL_DDI_CONFLATION",
        reason="FDA Lynparza label classifies CYP2B6 strictly under in_vitro_only, distinct from clinical CYP3A warning.",
        severity="MAJOR",
    )

    rec = reconcile_hypotheses([ddi_ref, bogus_cyp2b6, derm_1, derm_2, hla_a, hla_b], veto_list=[veto_cyp2b6])
    titles = [h.title for h in rec.hypotheses]
    # CYP3A4 pharmacy DDI referral survives; bogus CYP2B6 proposal is vetoed!
    assert any("CYP3A4 DDI" in t for t in titles)
    assert not any("CYP2B6" in t for t in titles)
    # Two dermatology referrals collapsed to 1 and NOT misnamed ALLERGY_IMMUNOLOG!
    derm_hyps = [h for h in rec.hypotheses if "Dermatology" in h.title]
    assert len(derm_hyps) == 1
    assert "ALLERGY" not in derm_hyps[0].hypothesis_id
    # Duplicate HLA Class I typing collapsed to 1 AND quarantined strictly in Channel B!
    hla_hyps = [h for h in rec.hypotheses if "HLA" in h.title]
    assert len(hla_hyps) == 1
    assert hla_hyps[0].target_channel == "CHANNEL_B_FRONTIER_QUARANTINE"


def test_pdf_safe_text_unescapes_ctgov_entities_and_clean_ruled_out() -> None:
    from patient_harness.builders.render_deliverables import _clean_ruled_out_reason, _pdf_safe_text

    assert _pdf_safe_text(r"Women \&lt; 50, menses \&gt; 1 yr, \[hBsAg\], \>= 21 and =\< 84") == (
        "Women < 50, menses > 1 yr, [hBsAg], >= 21 and =< 84"
    )
    assert _clean_ruled_out_reason(
        "HARD_VETO [veto:gemini | IN_VITRO_AS_CLINICAL | MAJOR]: CYP2B6 is in vitro only."
    ) == "CYP2B6 is in vitro only."
    assert _clean_ruled_out_reason("") == "Ruled out on clinical/forensic audit."


def test_reconciler_preserves_mtb_and_pharmacy_reviews_and_normalizes_rationale_ruled_out() -> None:
    ref = SentenceRef(
        doc_id="clinical_timeline",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Stable disease on olaparib; off-label pembrolizumab ongoing.",
    )
    mtb_prop = RawModelProposal(
        proposal_id="p_mtb",
        proposing_family=ModelFamily.GEMINI,
        model_slug="gemini-4-neon-xhigh",
        adapter="agy_cli",
        lane="LANE1_SOC_AUDIT",
        entity_name="Molecular Tumor Board Review (Off-Label Pembrolizumab Benefit-Risk Audit)",
        title="Discuss Molecular Tumor Board benefit-risk reassessment of off-label pembrolizumab",
        summary="Reassess ongoing off-label pembrolizumab amid intact pMMR/MSS and active irAEs.",
        proposal_action_type="referral",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        caveat_number_one="Any hold or discontinuation decision rests with the treating oncology team.",
        sentence_refs=[ref],
    )
    pharm_prop = mtb_prop.model_copy(
        update={
            "proposal_id": "p_pharm",
            "entity_name": "Oncology Clinical Pharmacy Reconciliation (Olaparib-Diltiazem CYP3A4 DDI)",
            "title": "Discuss Oncology Clinical Pharmacy reconciliation for olaparib + diltiazem CYP3A4 DDI",
            "summary": "Reconcile moderate CYP3A4 inhibitor diltiazem with maintenance olaparib.",
        }
    )
    vetoes = [
        ArtifactVetoEntry(
            source_family="gemini",
            target_entity="pembrolizumab",
            trap_category="BIOMARKER_UNSUPPORTED_OFF_LABEL_ICI",
            reason="Tumor is MSS/pMMR intact; off-label pembrolizumab lacks biomarker rationale.",
            severity="CRITICAL",
        ),
        ArtifactVetoEntry(
            source_family="gemini",
            target_entity="Discontinuing maintenance olaparib prematurely",
            trap_category="CONFOUNDED_TUMOR_MARKER_AND_INDETERMINATE_LESION",
            reason="Disease is RECIST 1.1 stable; do not abandon maintenance olaparib prematurely.",
            severity="CRITICAL",
        ),
    ]
    existing_ro = [
        {"entity": "HER2-targeted ADCs", "rationale": "ERBB2 CN=3 is transcriptionally silent (IHC 0)."},
        {"candidate": "HER2-targeted ADCs", "reason": "ERBB2 CN=3 is silent."},
        {"entity_name": "NCT05525286 (SOT102)", "reason": "Status is TERMINATED on ClinicalTrials.gov."},
        {"entity_name": "NCT05525286 (CLAUDIO-01)", "reason": "Absent from verified_trial_cards; unverified recruitment."},
    ]
    mri_prop = mtb_prop.model_copy(
        update={
            "proposal_id": "p_mri",
            "entity_name": "Gadoxetate liver MRI with MRCP",
            "title": "Discuss multiphasic gadoxetate liver MRI with DWI and MRCP for 9 mm focus",
            "summary": "Characterize indeterminate liver lesion.",
            "proposal_action_type": "test",
        }
    )
    radonc_prop = mtb_prop.model_copy(
        update={
            "proposal_id": "p_radonc",
            "entity_name": "Radiation Oncology MDT (NCT06593431)",
            "title": "Plan conditional Radiation Oncology MDT consult (NCT06593431) gated by liver MRI confirmation",
            "summary": "Conditional oligometastatic MDT consult if liver MRI confirms progression.",
        }
    )
    rec = reconcile_hypotheses([mtb_prop, pharm_prop, mri_prop, radonc_prop], veto_list=vetoes, existing_ruled_out=existing_ro)
    titles = [h.title for h in rec.hypotheses]
    assert any("Molecular Tumor Board" in t for t in titles)
    assert any("Pharmacy reconciliation" in t for t in titles)
    # Liver MRI and NCT06593431 RadOnc consult stay strictly distinct!
    assert any("liver MRI with DWI and MRCP" in t for t in titles)
    assert any("NCT06593431" in t for t in titles)
    # Deduplicated and normalized 'rationale' -> 'reason' and 'entity_name' -> 'candidate'
    her2_ro = [r for r in rec.ruled_out if "her2" in r.get("candidate", "").lower()]
    assert len(her2_ro) == 1
    assert "transcriptionally silent" in her2_ro[0]["reason"]
    nct_ro = [r for r in rec.ruled_out if "NCT05525286" in r.get("candidate", "")]
    assert len(nct_ro) == 1
    assert "TERMINATED" in nct_ro[0]["reason"]


def test_fda_med_priority_and_channel_c_questions_prioritize_oncology_therapies() -> None:
    from patient_harness.builders.render_deliverables import _build_default_channel_c_questions
    from patient_harness.pipeline import _collect_patient_medications_for_fda
    from patient_harness.schemas.contracts import MedicationTimelineEntry

    meds = [
        MedicationTimelineEntry(canonical_name="Vitamin B12 & Folic acid", dose_and_schedule="1,000 mcg PO daily", status="ACTIVE"),
        MedicationTimelineEntry(canonical_name="diltiazem", dose_and_schedule="180 mg PO once daily", status="ACTIVE"),
        MedicationTimelineEntry(canonical_name="hydroxyzine", dose_and_schedule="25 mg PO PRN", status="ACTIVE"),
        MedicationTimelineEntry(canonical_name="olaparib", dose_and_schedule="300 mg PO BID", status="ACTIVE"),
        MedicationTimelineEntry(canonical_name="omeprazole", dose_and_schedule="20 mg PO daily", status="ACTIVE"),
        MedicationTimelineEntry(canonical_name="pancrelipase", dose_and_schedule="36,000 units PO with meals", status="ACTIVE"),
        MedicationTimelineEntry(canonical_name="pembrolizumab", dose_and_schedule="200 mg IV q3w", status="ACTIVE"),
    ]
    ledger = _make_minimal_ledger().model_copy(update={"medications": meds})
    fda_meds = _collect_patient_medications_for_fda(ledger, {})
    assert fda_meds[:2] == ["olaparib", "pembrolizumab"]
    assert "Vitamin B12 & Folic acid" not in fda_meds
    assert "pancrelipase" not in fda_meds

    qs = _build_default_channel_c_questions(ledger)
    assert "olaparib" in qs[0].lower() and "pembrolizumab" in qs[0].lower()
    assert "vitamin b12" not in qs[0].lower()


def test_semantic_sample_source_cleanup_for_liver_mri_and_plasma_labs() -> None:
    mri_norm = _normalize_day1_falsification_dict(
        {
            "assay_or_test": "Contrast-enhanced hepatobiliary liver MRI with DWI and MRCP",
            "turnaround_days": 14,
            "sample_source": "imaging_mrs",
            "numeric_kill_switch": "Stop if benign.",
        }
    )
    assert mri_norm["sample_source"] == "clinical_imaging"
    lab_norm = _normalize_day1_falsification_dict(
        {
            "assay_or_test": "Plasma ctDNA NGS panel for KRAS kinetics",
            "turnaround_days": 10,
            "sample_source": "peripheral_blood_lcl",
            "numeric_kill_switch": "Stop if 0% VAF.",
        }
    )
    assert lab_norm["sample_source"] == "peripheral_blood_plasma"


def test_prose_date_window_keeps_parenthetical_semicolon_attached_to_colon_header() -> None:
    from patient_harness.schemas.contracts import LabDraw, LabSeriesAudit, LabWindowStats
    from patient_harness.verifiers.audit_prose_numbers import audit_prose_numbers

    draws = [
        LabDraw(draw_date=date(2026, 1, 15), value_raw="0.7", value_num=0.7, unit_canonical="mg/dL", raw_series_id="b1"),
        LabDraw(draw_date=date(2026, 7, 15), value_raw="0.7", value_num=0.7, unit_canonical="mg/dL", raw_series_id="b1"),
        LabDraw(draw_date=date(2026, 8, 15), value_raw="0.8", value_num=0.8, unit_canonical="mg/dL", raw_series_id="b1"),
        LabDraw(draw_date=date(2026, 12, 1), value_raw="0.9", value_num=0.9, unit_canonical="mg/dL", raw_series_id="b1"),
    ]
    bili = LabSeriesAudit(
        canonical_name="Total_Bilirubin",
        unit_canonical="mg/dL",
        merged_series_count=1,
        all_draws=draws,
        by_year={
            "2026": LabWindowStats(
                min_val=0.7, max_val=0.9, count=4, all_normal=True, dates=[d.draw_date for d in draws]
            )
        },
        sub_windows={
            "2026_jan_jul": LabWindowStats(
                min_val=0.7, max_val=0.7, count=2, all_normal=True, dates=[draws[0].draw_date, draws[1].draw_date]
            ),
            "2026_aug_dec": LabWindowStats(
                min_val=0.8, max_val=0.9, count=2, all_normal=True, dates=[draws[2].draw_date, draws[3].draw_date]
            ),
        },
    )
    ledger = _make_minimal_ledger().model_copy(update={"lab_audits": [bili]})
    prose_ok = (
        "Refer to Hepatology for cholestatic enzyme rise during Aug-Dec 2026 on active therapy "
        "(infusion 8; donor_qa_6 [S2]): normal total bilirubin (0.8-0.9 mg/dL)."
    )
    res_ok = audit_prose_numbers(ledger, prose_ok, channel="A")
    assert [f for f in res_ok.findings if f.category == "DATE_WINDOW_ERROR"] == []

    # Top-level semicolon still strictly splits clauses (so a genuine full-year 2026 misrepresentation is caught!)
    prose_bad = "In Aug-Dec 2026, ALP rose; full-year 2026 total bilirubin was 0.8-0.9 mg/dL."
    res_bad = audit_prose_numbers(ledger, prose_bad, channel="A")
    assert any(f.category == "DATE_WINDOW_ERROR" for f in res_bad.findings)


def test_surgical_repair_prompt_includes_mutable_schema_and_targeted_hypothesis_text() -> None:
    from patient_harness.ideation.surgical_patch import PatchDiagnostic, build_surgical_repair_prompt

    target = {
        "actionable_hypotheses": [
            {
                "hypothesis_id": "HYP_001_OTHER",
                "title": "Unrelated hypothesis",
                "summary": "Unrelated long text " * 20,
                "caveat_number_one": "Unrelated caveat",
                "target_channel": "CHANNEL_A_CLINICAL",
            },
            {
                "hypothesis_id": "HYP_010_DERM",
                "title": "Dermatology referral",
                "summary": "Omitted Grade 2 ~18% BSA rash detail.",
                "caveat_number_one": "Coordinate with oncology.",
                "target_channel": "CHANNEL_A_CLINICAL",
                "day1_falsification": {
                    "assay_or_test": "Dermatology exam",
                    "turnaround_days": 7,
                    "sample_source": "clinical_imaging",
                    "numeric_kill_switch": "Escalate if >10% BSA.",
                },
            },
        ]
    }
    prompt = build_surgical_repair_prompt(
        target,
        [
            PatchDiagnostic(
                field_path="/actionable_hypotheses",
                taxonomy_code="NUMERIC_DRIFT",
                reason="[HYP_010_DERM] Add documented ~18% BSA Grade 2 rash.",
            )
        ],
        prior_error="Previous attempt failed: Unknown field 'caveat'",
    )
    assert len(prompt.encode("utf-8")) <= 20_480
    assert "caveat_number_one" in prompt
    assert "NEVER add new/unknown keys" in prompt
    assert "Omitted Grade 2 ~18% BSA rash detail." in prompt
    assert "prior_attempt_error" in prompt


def test_deliverable_clinician_sanitizer_patient_gloss_and_ruled_out_dedup() -> None:
    from patient_harness.builders.render_deliverables import (
        _clean_clinician_text,
        _format_patient_takeaway,
        deduplicate_and_reconcile_ruled_out,
    )
    from patient_harness.schemas.contracts import TrialEligibilityCard

    cleaned = _clean_clinician_text(
        "Per openfda_olaparib, CYP2B6 is in_vitro_only; schedule after Liver MRI (L4-P1) "
        "(addressed via non-directive care-team review in P5); enriched via board_comments[] without duplication. "
        "INCLUSION_MISMATCH[I1:REQUIRES_TREATMENT_NAIVE]."
    )
    assert "openfda_olaparib" not in cleaned
    assert "FDA olaparib label" in cleaned
    assert "in_vitro_only" not in cleaned and "in vitro only" in cleaned
    assert "L4-P1" not in cleaned and "in P5" not in cleaned and "board_comments[]" not in cleaned
    assert "INCLUSION_MISMATCH" not in cleaned and "requires treatment naive" in cleaned

    bullet = _format_patient_takeaway(
        "Schedule Oncology Clinical Pharmacy review for CYP3A4 DDI",
        "DPYD variants were not included in the available raw BAM slice (clinical_timeline [S2]).",
    )
    assert bullet.startswith("Ask your care team about scheduling ")
    assert "raw BAM slice" not in bullet
    assert "CYP3A4 drug-drug interaction" in bullet

    tc_term = TrialEligibilityCard(
        nct_id="NCT05525286",
        title="CLAUDIO-01 (SOT102)",
        overall_status="TERMINATED",
        verdict="INACTIVE_TRIAL",
        verified_date=date(2026, 12, 28),
        interventions=["SOT102"],
        countries=["United States"],
        us_sites_count=0,
        inclusion_gates={},
        all_exclusion_bullets=[],
        exclusion_conflicts_with_patient=[],
        sentence_refs=[
            SentenceRef(
                doc_id="ctgov:NCT05525286",
                sentence_ids=[1],
                provenance="BIO_API_GROUNDED",
                hydrated_verbatim="NCT05525286 status TERMINATED.",
            )
        ],
    )
    deduped = deduplicate_and_reconcile_ruled_out(
        [
            {"candidate": "PMS2 chr7:5977629 G>A", "reason": "Paralog cross-mapping MQ<60."},
            {"candidate": "Lynch syndrome / dMMR from PMS2 chr7:5977629", "reason": "14 normal and 12 tumor alt reads have MQ<60 versus 0 MQ>=60."},
            {"candidate": "NCT05525286", "reason": "Unverified Sep 2024 CGP printout absent from 2026 verified trial cards."},
            {"candidate": "NCT05525286 (CLAUDIO-01)", "reason": "Unverified legacy listing."},
        ],
        [tc_term],
    )
    assert len(deduped) == 2
    nct_entry = next(r for r in deduped if "NCT05525286" in r["candidate"])
    assert "TERMINATED" in nct_entry["reason"]
    assert "unverified" not in nct_entry["reason"].lower()


def test_blind_critic_allows_pass_with_nonblocking_minor_note_but_blocks_major_and_critical(
    tmp_path: Path,
) -> None:
    from patient_harness.builders.render_deliverables import render_draft_deliverables
    from patient_harness.models.base import ModelRequest, ModelResponse, TokenUsage
    from patient_harness.models.router import ModelRouter
    from patient_harness.verifiers.blind_critic import REQUIRED_CRITIC_CHECKS, run_blind_critic
    from patient_harness.verifiers.mistake_ledger import MistakeLedger

    ledger = _make_minimal_ledger()
    draft = render_draft_deliverables(ledger, tmp_path / "run_minor")

    class _StubCriticAdapter:
        adapter_name = "agy_cli"
        supported_families = (ModelFamily.GEMINI, ModelFamily.CLAUDE)

        def __init__(self, payloads: list[dict[str, Any]]) -> None:
            self._payloads = list(payloads)

        def invoke(self, request: ModelRequest) -> ModelResponse:
            payload = self._payloads.pop(0)
            return ModelResponse(
                model_family=ModelFamily.GEMINI,
                model_slug=request.model_slug,
                adapter="agy_cli",
                text=json.dumps(payload),
                structured_output=payload,
                usage=TokenUsage(input_tokens=100, output_tokens=50),
            )

    pass_with_minor = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "visual_audit_notes": "Clean visuals.",
        "coverage_gaps": [],
        "defects": [
            {
                "check_point": "1_date_window_and_numeric_integrity",
                "taxonomy_code": "NUMERIC_DRIFT",
                "severity": "MINOR",
                "target_channel": "CHANNEL_A_CLINICAL",
                "description": "Minor non-blocking provenance wording note.",
                "bad_output_excerpt": "35.2% VAF",
            }
        ],
        "summary": "PASS across all 7 checks with 1 non-blocking MINOR note.",
    }
    pass_with_major = {
        **pass_with_minor,
        "defects": [
            {
                **pass_with_minor["defects"][0],
                "severity": "MAJOR",
                "description": "Major clinical contradiction.",
            }
        ],
    }

    adapter = _StubCriticAdapter([pass_with_minor, pass_with_major])
    router = ModelRouter.from_yaml(
        Path(__file__).resolve().parents[1] / "config" / "models.yaml",
        adapters={"agy_cli": adapter},
        repo_root=Path(__file__).resolve().parents[1],
    )
    ml = MistakeLedger(tmp_path / "ml", case_id=ledger.case_id)

    # Cycle 3 PASS with 7/7 PASS and only 1 non-blocking MINOR note MUST stay PASS (not ESCALATE_HUMAN)
    res_minor = run_blind_critic(
        ledger,
        draft.draft_dir,
        router,
        ledger_writer=ml,
        revision_cycle=3,
        max_revision_cycles=3,
        allow_same_family=True,
        requested_critic_family=ModelFamily.GEMINI,
    )
    assert res_minor.verdict == "PASS"
    assert len(res_minor.mistakes_logged) == 1
    assert res_minor.mistakes_logged[0].severity == "MINOR"

    # Contradictory PASS with a MAJOR defect on cycle 3 MUST still fail closed -> ESCALATE_HUMAN
    res_major = run_blind_critic(
        ledger,
        draft.draft_dir,
        router,
        ledger_writer=ml,
        revision_cycle=3,
        max_revision_cycles=3,
        allow_same_family=True,
        requested_critic_family=ModelFamily.GEMINI,
    )
    assert res_major.verdict == "ESCALATE_HUMAN"


def test_preflight_allows_discontinue_trial_prescreening_kill_switch_but_blocks_drug_stop() -> None:
    from patient_harness.verifiers.preflight_gate import run_preflight_gate

    ledger = _make_minimal_ledger()
    ok = run_preflight_gate(
        ledger,
        {
            "A": "Stop rule: Discontinue CLDN18.2 trial pre-screening if archival IHC is negative.",
            "B": "Research quarantine.",
            "C": "Do not stop taking your medication without consulting your care team.",
        },
        critic_mode="single_model_fresh_context",
    )
    assert [f for f in ok.hard_fails if "DIRECTIVE_LEAK" in f] == []

    bad = run_preflight_gate(
        ledger,
        {
            "A": "Discontinue olaparib before screening.",
            "B": "Research quarantine.",
            "C": "Do not stop taking your medication without consulting your care team.",
        },
        critic_mode="single_model_fresh_context",
    )
    assert any("DIRECTIVE_LEAK" in f for f in bad.hard_fails)


def test_pi_slice4_regressions_pipeline_and_ideation(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Regression coverage for Slice 4 audit fixes PI-01..PI-19."""
    import logging
    from pathlib import Path as _Path
    from patient_harness.ideation.divergent_engine import (
        DivergentIdeationEngine,
        _extract_proposal_evidence_ids,
    )
    from patient_harness.ideation.reconciler import canonicalize_entity_key
    from patient_harness.ideation.surgical_patch import PatchDiagnostic, SurgicalPatchEngine
    from patient_harness.models.base import ModelRequest, ModelResponse, TokenUsage
    from patient_harness.models.router import ModelRouter, RoleBinding
    from patient_harness.pipeline import (
        _INN_DRUG_STEM_RE,
        _OfflineReplayAdapter,
        _PipelineRuntimeContext,
        _apply_model_slug_override,
        _build_clinical_timeline_dates_for_sids,
        _checkpoint_runtime_context,
        _clinvar_record_matches_variant,
        _is_allowed_ag2_tissue_key,
        _partition_live_alphagenome_scores,
        _prepare_ledger_for_cleanroom,
        _restore_runtime_context,
        _run_default_stage1_ingest,
        _stage4_untrusted_comment_budget,
    )
    from patient_harness.schemas.contracts import (
        ComputeBackend,
        LabDraw,
        LabSeriesAudit,
        LabWindowStats,
        VerifiedVariant,
    )
    from patient_harness.submitter.transactional_poster import _URL_RE as _TRI_URL_RE
    from patient_harness.verifiers.cleanroom_recompute import run_cleanroom_recomputation
    from patient_harness.verifiers.mistake_ledger import MistakeLedger

    # PI-01: EFO:0000572 routed to lcl_scores (from calibration_thresholds.json) + strict prefix check
    t_scores, l_scores = _partition_live_alphagenome_scores(
        {"scores": {"EFO:0000572:RNA_SEQ": 0.65, "EFO:0002784:RNA_SEQ": 0.4, "UBERON:0000955:RNA_SEQ": 0.1}}
    )
    assert set(t_scores) == {"UBERON:0000955:RNA_SEQ"}
    assert set(l_scores) == {"EFO:0000572:RNA_SEQ", "EFO:0002784:RNA_SEQ"}
    assert _is_allowed_ag2_tissue_key("fake_uberon:999") is False
    assert _is_allowed_ag2_tissue_key("UBERON:0000955:RNA_SEQ") is True

    # PI-02: _prepare_ledger_for_cleanroom no longer synthesizes midpoint draws
    abbr_audit = LabSeriesAudit(
        canonical_name="ALT",
        unit_canonical="U/L",
        merged_series_count=1,
        all_draws=[
            LabDraw(draw_date=date(2026, 1, 1), value_raw="20", value_num=20.0, unit_canonical="U/L", raw_series_id="s1"),
            LabDraw(draw_date=date(2026, 12, 1), value_raw="40", value_num=40.0, unit_canonical="U/L", raw_series_id="s1"),
        ],
        by_year={
            "2026": LabWindowStats(
                min_val=20.0,
                max_val=40.0,
                count=3,
                all_normal=True,
                dates=[date(2026, 1, 1), date(2026, 6, 1), date(2026, 12, 1)],
            )
        },
    )
    abbr_ledger = _make_minimal_ledger().model_copy(update={"lab_audits": [abbr_audit]})
    prepared = _prepare_ledger_for_cleanroom(abbr_ledger, None)
    assert len(prepared.lab_audits[0].all_draws) == 2
    assert run_cleanroom_recomputation(prepared, normalized_labs=None).passed is False

    # PI-03: Triangle treatments[] preserves non-ACTIVE status
    ctx_tx = _PipelineRuntimeContext()
    l_tx = _run_default_stage1_ingest(
        {},
        {
            "triangle_public_json": {
                "slug": "tx-status-case",
                "question": "Check prior therapy",
                "treatments": [
                    {"name": "temozolomide", "status": "COMPLETED"},
                    {"name": "vorasidenib", "status": "HELD"},
                    {"name": "bevacizumab"},
                ],
            }
        },
        ctx_tx,
        case_id="tx-status-case",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        compute_backend=ComputeBackend.LOCAL,
        oncology_cfg_path=None,
    )
    med_statuses = {m.canonical_name.lower(): m.status for m in l_tx.medications}
    assert med_statuses["temozolomide"] == "COMPLETED"
    assert med_statuses["vorasidenib"] == "HELD"
    assert med_statuses["bevacizumab"] == "ACTIVE"

    # PI-04: _clinvar_record_matches_variant accepts both dict genes (raw esummary) and string genes
    vv = VerifiedVariant(
        gene="TP53",
        hgvs_c="c.685T>C",
        hgvs_p="p.Cys229Arg",
        grch38_coord="chr17:7674220:A>G",
        ref_base_verified=True,
        origin="germline",
        caller_filter="PASS",
        evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        verdict="VERIFIED_GERMLINE_HAZARD",
    )
    assert _clinvar_record_matches_variant(
        vv,
        {"variation_id": "12345", "title": "NM_000546.6(TP53):c.685T>C", "genes": [{"symbol": "TP53"}], "hgvs_c": "c.685T>C"},
    ) is True
    assert _clinvar_record_matches_variant(
        vv,
        {"variation_id": "12345", "title": "NM_000546.6(TP53):c.685T>C", "genes": ["TP53"], "hgvs_c": "c.685T>C"},
    ) is True

    # PI-05: Negated NCT IDs excluded from evidence_ids, merged citations, and hard-vetoes
    evs = _extract_proposal_evidence_ids([], [], "Trial NCT06776250", "Recruiting; distinct from terminated NCT05130255.")
    assert evs == ["NCT06776250"]
    ref = SentenceRef(doc_id="d1", sentence_ids=[1], provenance="CLINICAL_RECORD", hydrated_verbatim="Stable MRI.")
    p_valid = RawModelProposal(
        proposal_id="p_valid",
        proposing_family=ModelFamily.GEMINI,
        model_slug="gemini-4-neon-xhigh",
        adapter="agy_cli",
        lane="LANE2_TRIAL_REPURPOSING",
        entity_name="NCT06776250",
        title="Discuss recruiting trial NCT06776250",
        summary="Active option distinct from terminated NCT05130255.",
        evidence_ids=["NCT06776250", "NCT05130255"],
        epistemic_tier=EpistemicTier.TIER_3_RESEARCH_PIPELINE,
        access_tier=AccessTier.T3_RECRUITING_TRIAL,
        evidence_stratum=EvidenceStratum.E2_HUMAN_TRIAL_OR_CASE_SIGNAL,
        target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
        caveat_number_one="Verify eligibility.",
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="Archival IHC prescreen",
            turnaround_days=14,
            sample_source="archival_ffpe",
            numeric_kill_switch="<1% staining excludes study",
        ),
        sentence_refs=[ref],
    )
    rec_nct = reconcile_hypotheses(
        [p_valid],
        veto_list=[
            ArtifactVetoEntry(
                source_family="kimi",
                target_entity="NCT05130255",
                trap_category="TERMINATED_TRIAL",
                reason="Terminated study.",
                severity="CRITICAL",
            )
        ],
    )
    from patient_harness.ideation.reconciler import _merge_evidence_ids
    assert len(rec_nct.hypotheses) == 1
    assert _merge_evidence_ids([p_valid]) == ["NCT06776250"]
    assert "Grounded citations:" not in rec_nct.hypotheses[0].summary
    assert rec_nct.vetoed_proposals == []

    # PI-06: Non-list ruled_out does not crash DivergentIdeationEngine._parse_family_response
    from patient_harness.grounding.sentence_index import SentenceIndex
    sidx_pi06 = SentenceIndex()
    sidx_pi06.index_document("d1", "Stable MRI.", provenance="CLINICAL_RECORD")
    eng = DivergentIdeationEngine(ModelRouter(adapters={}), sentence_index=sidx_pi06)
    _, ro_pi06, *_ = eng._parse_family_response(
        case_id="c1",
        lane="LANE1_SOC_AUDIT",
        contract_lane="LANE1_SOC_AUDIT",
        family=ModelFamily.GEMINI,
        response=ModelResponse(
            model_family=ModelFamily.GEMINI,
            model_slug="gemini-4-neon-xhigh",
            adapter="agy_cli",
            text=json.dumps({"proposals": [], "ruled_out": 42}),
            structured_output={"proposals": [], "ruled_out": 42},
        ),
    )
    assert ro_pi06 == []

    # PI-07: Runtime context checkpoint/resume preserves live_bio_audit, queried_bio_keys, alphagenome_funnel_report, stage4_telemetry
    rt_dir = tmp_path / "rt_case"
    c1 = _PipelineRuntimeContext()
    c1.live_bio_pull = True
    c1.live_bio_audit = {"sources_invoked": ["ctgov"]}
    c1.queried_bio_keys = {("ctgov", "NCT06776250")}
    c1.alphagenome_funnel_report = {"variants_scored": 2}
    c1.stage4_telemetry = {"lanes_run": 4}
    _checkpoint_runtime_context(rt_dir, c1)
    c2 = _PipelineRuntimeContext()
    _restore_runtime_context(rt_dir, c2)
    assert c2.live_bio_pull is True
    assert c2.live_bio_audit == {"sources_invoked": ["ctgov"]}
    assert c2.queried_bio_keys == {("ctgov", "NCT06776250")}
    assert c2.alphagenome_funnel_report == {"variants_scored": 2}
    assert c2.stage4_telemetry == {"lanes_run": 4}

    # PI-10: stay_the_course vs switch_therapy on same entity emits CONFLICTING_INTERPRETATION
    p_stay = p_valid.model_copy(
        update={
            "proposal_id": "p_stay",
            "lane": "LANE1_SOC_AUDIT",
            "entity_name": "vorasidenib",
            "title": "Stay on vorasidenib",
            "summary": "Continue vorasidenib.",
            "stance": "stay_the_course",
            "proposal_action_type": "stay_the_course",
            "epistemic_tier": EpistemicTier.TIER_1_CLINICAL_RECORD,
            "access_tier": AccessTier.T1_ON_LABEL_SOC,
            "evidence_stratum": EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
            "target_channel": "CHANNEL_A_CLINICAL",
            "evidence_ids": [],
        }
    )
    p_switch = p_stay.model_copy(
        update={
            "proposal_id": "p_switch",
            "title": "Switch from vorasidenib",
            "summary": "Switch therapy away from vorasidenib.",
            "stance": "switch_therapy",
            "proposal_action_type": "discuss_therapy",
            "proposing_family": ModelFamily.KIMI,
        }
    )
    rec_conflict = reconcile_hypotheses([p_stay, p_switch])
    assert {h.consensus_status for h in rec_conflict.hypotheses} == {"CONFLICTING_INTERPRETATION"}

    # PI-11: Distinct drug-monitoring orders stay separate (while dose/alias variants collapse)
    assert canonicalize_entity_key("Vorasidenib 40 mg daily") == "vorasidenib"
    assert canonicalize_entity_key("Vorasidenib baseline lipid panel") != canonicalize_entity_key("Vorasidenib CBC monitoring")
    p_lip = p_stay.model_copy(
        update={"proposal_id": "p_lip", "entity_name": "Vorasidenib baseline lipid panel", "title": "Vorasidenib baseline lipid panel", "stance": "", "proposal_action_type": "test"}
    )
    p_cbc = p_stay.model_copy(
        update={"proposal_id": "p_cbc", "entity_name": "Vorasidenib CBC monitoring", "title": "Vorasidenib CBC monitoring", "stance": "", "proposal_action_type": "test"}
    )
    assert len(reconcile_hypotheses([p_lip, p_cbc]).hypotheses) == 2

    # PI-12 & PI-19 (surgical_patch null patches): direct-API adapter preserved + clean empty-patch error
    class _NullOpenAiAdapter:
        adapter_name = "openai_direct"
        supported_families = (ModelFamily.OPENAI,)
        def infer_family(self, slug: str) -> ModelFamily:
            return ModelFamily.OPENAI
        def invoke(self, req: ModelRequest) -> ModelResponse:
            return ModelResponse(
                model_family=ModelFamily.OPENAI,
                model_slug=req.model_slug,
                adapter="openai_direct",
                text='{"patches": null}',
                structured_output={"patches": None},
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            )

    sp_res = SurgicalPatchEngine(max_attempts=1).repair_payload(
        case_id="c1",
        stage="STAGE6A_PREFLIGHT",
        detector="STAGE6A_PREFLIGHT",
        initial_payload={"actionable_hypotheses": []},
        validator_fn=lambda _d: [PatchDiagnostic(field_path="/x", taxonomy_code="NUMERIC_DRIFT", reason="test")],
        router=ModelRouter(adapters={"openai_direct": _NullOpenAiAdapter()}),
        binding=RoleBinding(family=ModelFamily.OPENAI, model_slug="gpt-4o", adapter="openai_direct"),
    )
    assert all(ev.adapter == "openai_direct" for ev in sp_res.recorded_events)
    assert "zero patch operations" in sp_res.recorded_events[-1].verifier_reason

    # PI-12: reconciler preserves openai_direct in MistakeLedger
    ml = MistakeLedger(tmp_path / "ml_pi12", case_id="c1")
    reconcile_hypotheses(
        [p_valid.model_copy(update={"proposing_family": ModelFamily.OPENAI, "adapter": "openai_direct", "model_slug": "gpt-4o"})],
        case_id="c1",
        veto_list=[
            ArtifactVetoEntry(
                source_family="kimi",
                target_entity="NCT06776250",
                trap_category="TERMINATED_TRIAL",
                reason="Test veto.",
                severity="CRITICAL",
            )
        ],
        mistake_ledger=ml,
    )
    assert ml.load_case("c1")[0].adapter == "openai_direct"

    # PI-13: _OfflineReplayAdapter does NOT serve repair_patch_responses to Stage 6C
    replay = _OfflineReplayAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        {"repair_patch_responses": [{"patches": [{"op": "replace", "path": "/a", "value": 1}]}]},
    )
    with pytest.raises(Exception, match="offline_replay_missing|no replay response"):
        replay.invoke(
            ModelRequest(
                stage="stage6c_blind_critic",
                model_slug="claude-opus-5-5-high",
                prompt="Please inspect suggested_patch field in coverage_gaps.",
            )
        )

    # PI-14: _TRI_URL_RE strips uppercase HTTPS:// and www. links
    stripped = _TRI_URL_RE.sub("[ref]", "See HTTPS://example.org/a and www.example.org/b.")
    assert "example.org" not in stripped

    # PI-15: shared untrusted budget formula never exceeds tailor budget
    assert _stage4_untrusted_comment_budget(15_143) == 2_523

    # PI-17: _INN_DRUG_STEM_RE excludes common English words like "intercept" while matching real biologics
    assert _INN_DRUG_STEM_RE.search("intercept") is None
    assert _INN_DRUG_STEM_RE.search("concept") is None
    assert _INN_DRUG_STEM_RE.search("etanercept") is not None
    assert _INN_DRUG_STEM_RE.search("vorasidenib") is not None

    # PI-18: _apply_model_slug_override warns when OpenAI override has no matching multi-model role
    rm = ModelRouter.from_yaml(_Path("config/models.yaml"), repo_root=_Path("."))
    with caplog.at_level(logging.WARNING):
        _apply_model_slug_override(rm, "gpt-4o-mini")
    assert any("OpenAI" in r.message for r in caplog.records)

    # PI-19: ambiguous timeline substring match skipped instead of picking first date
    ctx_tl = _PipelineRuntimeContext()
    ctx_tl.sentence_index.index_document("clinical_timeline", "Stable MRI.", provenance="CLINICAL_RECORD")
    ctx_tl.timeline_entry_dates = [
        ("2025-01-01", "2025 scan: Stable MRI."),
        ("2026-01-01", "2026 scan: Stable MRI."),
    ]
    assert _build_clinical_timeline_dates_for_sids(ctx_tl, [1]) == {}





