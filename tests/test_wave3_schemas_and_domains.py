"""Comprehensive offline (NO_NETWORK=1) pytest suite for Wave 3A:
Schemas & 7-Domain NCI-CCC MDTB Architecture.

Covers:
  1. Backwards-compatible CaseLedger, PatientSafetyProfile, VerifiedVariant,
     ClinicalCoverageDomain (7 domains), and 6 new typed models (including
     direct Wave 1 local_omics_forensics.PanTumorBiomarkerEntry compatibility).
  2. Deterministic RECIST 1.1, iRECIST (iUPD -> iCPD & pseudoprogression reset),
     RANO 2.0 (SPD/PPD incl. MR), and Lugano 2014 (PET Deauville + CT SPD).
  3. Stage 6B blind clean-room recomputation of response criteria within <= 0.1%
     tolerance (failing closed on > 0.1% drift, wrong response call, or missing raw lesions).
  4. Stage 4 & Stage 6C expansion from 5 domains -> 7 NCI-CCC coverage domains
     (preserving 5-domain backwards compatibility, < 5,500 B Stage 4 system prompt budget,
     non-directive framing, epistemic quarantine, and zero case-specific leakage).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from pydantic import ValidationError
import pytest

from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.forensics.local_omics_forensics import (
    build_pan_tumor_biomarker_matrix,
)
from patient_harness.forensics.response_criteria import (
    compute_serial_response_assessments,
    summarize_response_trajectory,
)
from patient_harness.grounding.sentence_index import SentenceIndex
from patient_harness.ideation.divergent_engine import (
    ALL_7_CLINICAL_COVERAGE_DOMAINS,
    ALL_CLINICAL_COVERAGE_DOMAINS,
    ALL_IDEATION_LANES,
    CLINICAL_COVERAGE_DOMAINS,
    DEFAULT_IDEATION_PROMPT_PATH,
    HARD_ATOMICITY_RULE,
    DivergentIdeationEngine,
    _normalize_coverage_domain,
    build_5domain_sweep_rubric,
    build_7domain_sweep_rubric,
    build_family_system_prompt,
    build_single_model_system_prompt,
)
from patient_harness.models.base import ModelFamily, ModelRequest, ModelResponse, TokenUsage
from patient_harness.models.router import ModelRouter
from patient_harness.schemas.contracts import (
    ALL_7_COVERAGE_DOMAINS,
    DEFAULT_COVERAGE_DOMAINS,
    LEGACY_5_COVERAGE_DOMAINS,
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ClinicalCoverageDomain,
    CoverageManifest,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    PanTumorBiomarkerEntry,
    PathologySpecimenRecord,
    PatientSafetyProfile,
    PreflightReport,
    RadiationCourseRecord,
    ResponseAssessmentRecord,
    SentenceRef,
    SerialLesionRecord,
    VerifiedVariant,
    WorkupGapRecord,
)
from patient_harness.verifiers.blind_critic import (
    CHECK_7_COVERAGE_GAP_AUDIT,
    DEFAULT_CRITIC_PROMPT_PATH,
    REQUIRED_CRITIC_CHECKS,
    _build_critic_prompt,
    _load_critic_system_prompt,
    run_blind_critic,
)
from patient_harness.verifiers.cleanroom_recompute import run_cleanroom_recomputation
from patient_harness.verifiers.mistake_ledger import MistakeLedger
from patient_harness.verifiers.preflight_gate import (
    _DIRECTIVE_PATTERNS,
    _is_negated_or_safe_directive_context,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_CASE_SUBSTRINGS: tuple[str, ...] = (
    "kind-fern-shore",
    "vorasidenib",
    "voranigo",
    "dll3",
    "cegat",
    "cyp2b6",
    "ryr1",
    "p16ink4a",
    "tdgp1",
    "tarlatamab",
    "0986f9e4",
    "b7b965af",
)


def _assert_non_directive(texts: list[str]) -> None:
    for text in texts:
        if not text:
            continue
        for rule_name, rx in _DIRECTIVE_PATTERNS:
            for match in rx.finditer(text):
                assert _is_negated_or_safe_directive_context(
                    text, match.start(), match.end(), rule_name
                ), f"Directive leak ({rule_name}) in text: {text!r}"


def _make_base_ledger(**overrides: Any) -> CaseLedger:
    ref = SentenceRef(
        doc_id="clin:note_1",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Serial restaging imaging and clinical assessment reviewed.",
    )
    hyp = FrontierHypothesis(
        hypothesis_id="HYP_W3_01",
        lane="LANE1_SOC_AUDIT",
        title="Continue current systemic therapy with multidisciplinary surveillance",
        summary="Current regimen shows acceptable tolerance; review staging and supportive workup with care team.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
        consensus_status="CONSENSUS_MULTI_FAMILY",
        caveat_number_one="Coordinate surveillance schedule with the treating oncology care team.",
        sentence_refs=[ref],
    )
    base: dict[str, Any] = {
        "case_id": "synthetic-wave3-case",
        "policy_mode": CasePolicyMode.PRIVATE_CASE,
        "patient_question": "Are staging, response criteria, and supportive screening complete?",
        "coverage_manifest": CoverageManifest(
            case_id="synthetic-wave3-case",
            captured_at_utc=datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc),
            docs_total=4,
            docs_extracted=4,
        ),
        "patient_safety_profile": PatientSafetyProfile(age_years_or_bracket="60-69"),
        "actionable_hypotheses": [hyp],
    }
    base.update(overrides)
    return CaseLedger(**base)


class _MockAdapter:
    def __init__(
        self,
        adapter_name: str,
        supported_families: tuple[ModelFamily, ...],
        responses: list[dict[str, Any]],
    ) -> None:
        self.adapter_name = adapter_name
        self.supported_families = supported_families
        self._queue = list(responses)
        self.requests: list[ModelRequest] = []

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = model_slug.lower()
        if low.startswith("claude"):
            return ModelFamily.CLAUDE
        if low.startswith("kimi") or low.startswith("k3"):
            return ModelFamily.KIMI
        return ModelFamily.GEMINI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        payload = self._queue.pop(0)
        return ModelResponse(
            text=json.dumps(payload, sort_keys=True),
            structured_output=payload,
            model_family=self.infer_family(request.model_slug),
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=300, output_tokens=150, total_tokens=450, num_turns=1),
        )


# ===========================================================================
# 1. Backwards-Compatible Contracts & New Typed Models
# ===========================================================================


def test_wave3_contracts_backwards_compatibility_and_new_typed_models() -> None:
    # 1. Legacy minimal PatientSafetyProfile, VerifiedVariant, and CaseLedger still work unchanged
    legacy_ledger = _make_base_ledger()
    assert legacy_ledger.schema_version == "2.0.0"
    assert legacy_ledger.patient_safety_profile.sex is None
    assert legacy_ledger.patient_safety_profile.ecog_ps is None
    assert legacy_ledger.patient_safety_profile.fertility_preservation_relevant is None
    assert legacy_ledger.pathology_specimens == []
    assert legacy_ledger.prior_radiation_courses == []
    assert legacy_ledger.lesion_measurements == []
    assert legacy_ledger.response_assessments == []
    assert legacy_ledger.workup_completeness_gaps == []
    assert legacy_ledger.pan_tumor_biomarker_audit == []

    # 2. Populated Wave 3 PatientSafetyProfile + VerifiedVariant fields round-trip cleanly
    rich_safety = PatientSafetyProfile(
        age_years_or_bracket="68",
        sex="female",
        ecog_ps=1,
        kps_score=80,
        weight_kg=64.5,
        height_cm=165.0,
        bsa_m2=1.72,
        cockcroft_gault_crcl_ml_min=71.4,
        nci_odwg_hepatic_group="NORMAL",
        baseline_lvef_pct=62.0,
        hbv_serology_status="HBsAg_negative_antiHBc_negative",
        fertility_preservation_relevant=False,
        family_cancer_history_summary="Sister with early-onset breast cancer at age 42.",
    )
    rich_variant = VerifiedVariant(
        gene="ERBB2",
        hgvs_c="c.929C>T",
        hgvs_p="p.Ser310Phe",
        grch38_coord="chr17:39711955:C>T",
        ref_base_verified=True,
        origin="somatic",
        caller_filter="PASS",
        vaf_tumor=0.34,
        vaf_normal=0.0,
        amp_asco_cap_tier="Tier IA",
        oncokb_level="LEVEL_1",
        escat_tier="I-A",
        civic_assertion_ids=["AID12", "AID45"],
        suspected_chip=False,
        germline_confirmation_indicated=False,
        evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
        verdict="VERIFIED_ACTIONABLE",
    )

    spec = PathologySpecimenRecord(
        specimen_id="SPEC-001",
        collection_date=date(2026, 1, 15),
        anatomical_site="liver_segment_6",
        procedure_type="core_needle_biopsy",
        histology="adenocarcinoma",
        grade="moderately differentiated",
        tumor_purity_pct=45.0,
        decalcification_method="none",
        assay_type="DNA_PLUS_RNA_CGP",
        outside_pathology_reviewed=True,
        notes="Adequate cellularity for IHC and RNA fusion panel.",
    )
    rt_course = RadiationCourseRecord(
        course_id="RT-001",
        target_site="right_lung_upper_lobe",
        start_date=date(2025, 9, 1),
        end_date=date(2025, 9, 12),
        modality="SBRT",
        total_dose_gy=50.0,
        fractions=5,
        dose_per_fraction_gy=10.0,
        prior_oar_constraints_notes="Spinal cord max < 18 Gy; bronchial tree Dmax < 35 Gy.",
        concurrent_systemic_agent=None,
        intent="consolidative",
    )
    lesion = SerialLesionRecord(
        scan_date=date(2026, 2, 1),
        modality="CT",
        criteria_system="RECIST_1_1",
        lesion_id="TL1",
        anatomical_site="liver",
        longest_diameter_mm=32.0,
        perpendicular_diameter_mm=24.0,
        is_target=True,
        is_lymph_node=False,
        new_lesion=False,
    )
    gap = WorkupGapRecord(
        gap_id="GAP-001",
        category="safety_screening",
        domain=ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE,
        title="Baseline HBV serology not documented prior to immunosuppressive therapy",
        severity="MAJOR",
        status="OPEN",
        rationale="HBsAg and anti-HBc should be reviewed before cytotoxic or anti-CD20 regimens.",
        suggested_discussion_prompt="Discuss baseline HBV screening (HBsAg, anti-HBc, anti-HBs) with the oncology care team.",
    )
    bm = PanTumorBiomarkerEntry(
        biomarker="MSI-H/dMMR",
        status="TESTED_NEGATIVE",
        assay_used="MMR IHC (4-protein)",
        result_summary="Intact nuclear expression of MLH1, PMS2, MSH2, MSH6.",
        clinical_caveat="Consider PCR/NGS MSI if clinical suspicion for Lynch syndrome persists.",
        discussion_cue="Confirm MMR/MSI status matches tumor-agnostic eligibility needs.",
    )

    rich_ledger = _make_base_ledger(
        patient_safety_profile=rich_safety,
        verified_variants=[rich_variant],
        pathology_specimens=[spec],
        prior_radiation_courses=[rt_course],
        lesion_measurements=[lesion],
        response_assessments=compute_serial_response_assessments([lesion]),
        workup_completeness_gaps=[gap],
        pan_tumor_biomarker_audit=[bm],
    )
    raw = rich_ledger.model_dump_json()
    restored = CaseLedger.model_validate_json(raw)
    assert restored == rich_ledger
    assert restored.workup_completeness_gaps[0].domain == "DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE"

    # 3. Direct compatibility with Wave 1 local_omics_forensics.PanTumorBiomarkerMatrix
    wave1_matrix = build_pan_tumor_biomarker_matrix(
        tumor_type="colorectal adenocarcinoma",
        specimen_metadata={"assay_type": "DNA_ONLY"},
        biomarker_results={"msi_status": "MSS", "tmb_mut_per_mb": 4.2},
    )
    assert len(wave1_matrix.entries) == 9
    # Accepts BOTH direct Wave 1 model objects AND model_dump() dicts!
    ledger_from_objs = _make_base_ledger(pan_tumor_biomarker_audit=wave1_matrix.entries)
    ledger_from_dicts = _make_base_ledger(
        pan_tumor_biomarker_audit=[e.model_dump() for e in wave1_matrix.entries]
    )
    assert len(ledger_from_objs.pan_tumor_biomarker_audit) == 9
    assert ledger_from_objs.pan_tumor_biomarker_audit == ledger_from_dicts.pan_tumor_biomarker_audit
    assert ledger_from_objs.pan_tumor_biomarker_audit[0].biomarker == "MSI-H/dMMR"
    assert ledger_from_objs.pan_tumor_biomarker_audit[0].biomarker_id == "MSI_H_DMMR"

    # 4. Strict validation guards (extra="forbid", date order, bounds)
    with pytest.raises(ValidationError):
        PathologySpecimenRecord(specimen_id="S1", unexpected_field="boom")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        RadiationCourseRecord(
            course_id="RT-BAD",
            target_site="pelvis",
            start_date=date(2026, 5, 10),
            end_date=date(2026, 5, 1),
        )
    with pytest.raises(ValidationError):
        SerialLesionRecord(
            scan_date=date(2026, 1, 1),
            lesion_id="L1",
            deauville_score=6,
        )
    with pytest.raises(ValidationError):
        PanTumorBiomarkerEntry(
            biomarker="TMB-H",
            status="NOT_TESTED",
            bogus_extra="nope",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        PatientSafetyProfile(age_years_or_bracket="55", ecog_ps=6)

    # 5. ClinicalCoverageDomain enum & legacy/v0.3.0 tuples
    assert len(ClinicalCoverageDomain) == 7
    assert len(LEGACY_5_COVERAGE_DOMAINS) == 5
    assert len(ALL_7_COVERAGE_DOMAINS) == 7
    assert DEFAULT_COVERAGE_DOMAINS == ALL_7_COVERAGE_DOMAINS
    assert ClinicalCoverageDomain.DOMAIN6_LOCOREGIONAL_STAGING_MDTB == "DOMAIN6_LOCOREGIONAL_STAGING_MDTB"
    assert str(ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE) == "DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE"


# ===========================================================================
# 2. Deterministic RECIST 1.1 / iRECIST / RANO 2.0 / Lugano Calculator
# ===========================================================================


def test_recist_1_1_sld_lymph_node_short_axis_cr_pr_sd_and_5mm_pd_guard() -> None:
    # Target 1: liver mass (longest axis); Target 2: lymph node (uses short axis!)
    lesions = [
        # Baseline 2026-01-01: 30 mm liver + 20 mm LN short axis (long=28, short=20) => SLD = 50.0 mm
        SerialLesionRecord(
            scan_date=date(2026, 1, 1), modality="CT", lesion_id="T1",
            anatomical_site="liver", longest_diameter_mm=30.0, is_target=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 1, 1), modality="CT", lesion_id="LN1",
            anatomical_site="mediastinum", longest_diameter_mm=28.0, perpendicular_diameter_mm=20.0,
            is_target=True, is_lymph_node=True,
        ),
        # Scan 2 2026-03-01: PR (-40% from baseline: 18 + 12 = 30.0 mm; new nadir = 30.0)
        SerialLesionRecord(
            scan_date=date(2026, 3, 1), modality="CT", lesion_id="T1",
            longest_diameter_mm=18.0, is_target=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 3, 1), modality="CT", lesion_id="LN1",
            longest_diameter_mm=19.0, perpendicular_diameter_mm=12.0,
            is_target=True, is_lymph_node=True,
        ),
        # Scan 3 2026-05-01: CR (non-nodal == 0 mm AND lymph node short axis < 10 mm => 8.0 mm!)
        SerialLesionRecord(
            scan_date=date(2026, 5, 1), modality="CT", lesion_id="T1",
            longest_diameter_mm=0.0, is_target=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 5, 1), modality="CT", lesion_id="LN1",
            longest_diameter_mm=12.0, perpendicular_diameter_mm=8.0,
            is_target=True, is_lymph_node=True,
        ),
        # Scan 4 2026-07-01: SLD rises from nadir 8.0 -> 11.0 (+37.5% >= +20%, BUT only +3.0 mm < +5 mm!)
        # Must NOT trigger PD by RECIST 1.1 +5 mm absolute guard -> stays SD (not CR since T1 > 0)
        SerialLesionRecord(
            scan_date=date(2026, 7, 1), modality="CT", lesion_id="T1",
            longest_diameter_mm=3.0, is_target=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 7, 1), modality="CT", lesion_id="LN1",
            longest_diameter_mm=11.0, perpendicular_diameter_mm=8.0,
            is_target=True, is_lymph_node=True,
        ),
        # Scan 5 2026-09-01: SLD = 14.0 mm (+75% from nadir 8.0 AND +6.0 mm >= +5 mm -> PD!)
        SerialLesionRecord(
            scan_date=date(2026, 9, 1), modality="CT", lesion_id="T1",
            longest_diameter_mm=6.0, is_target=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 9, 1), modality="CT", lesion_id="LN1",
            longest_diameter_mm=13.0, perpendicular_diameter_mm=8.0,
            is_target=True, is_lymph_node=True,
        ),
    ]

    res = compute_serial_response_assessments(lesions, criteria_system="RECIST_1_1")
    assert len(res) == 5

    # Baseline
    assert res[0].sld_mm == pytest.approx(50.0)
    assert res[0].pct_change_from_baseline == pytest.approx(0.0)
    assert res[0].response_call == "BASELINE"

    # PR (-40%)
    assert res[1].sld_mm == pytest.approx(30.0)
    assert res[1].pct_change_from_baseline == pytest.approx(-40.0)
    assert res[1].pct_change_from_nadir == pytest.approx(0.0)
    assert res[1].response_call == "PR"

    # CR with lymph node short axis < 10 mm
    assert res[2].sld_mm == pytest.approx(8.0)
    assert res[2].nadir_metric == pytest.approx(8.0)
    assert res[2].response_call == "CR"

    # +37.5% but +3 mm (< 5 mm guard) => NOT PD!
    assert res[3].sld_mm == pytest.approx(11.0)
    assert res[3].pct_change_from_nadir == pytest.approx(37.5)
    assert res[3].abs_change_from_nadir_mm == pytest.approx(3.0)
    assert res[3].response_call == "PR"  # -78% from baseline and not PD/CR

    # +75% and +6 mm => PD!
    assert res[4].sld_mm == pytest.approx(14.0)
    assert res[4].pct_change_from_nadir == pytest.approx(75.0)
    assert res[4].abs_change_from_nadir_mm == pytest.approx(6.0)
    assert res[4].response_call == "PD"

    traj = summarize_response_trajectory(res)
    assert traj["scan_count"] == 5
    assert traj["best_response"] == "CR"
    assert traj["latest_response"] == "PD"


def test_irecist_unconfirmed_iupd_confirmed_icpd_and_pseudoprogression_reset() -> None:
    # Scenario A: Pseudoprogression -> reset -> later confirmed progression (iUPD -> iPR -> iUPD -> iCPD)
    lesions = [
        # Baseline: 50 mm
        SerialLesionRecord(
            scan_date=date(2026, 1, 1), criteria_system="IRECIST",
            lesion_id="L1", longest_diameter_mm=50.0,
        ),
        # Scan 2: 65 mm (+30% and +15 mm => iUPD, NOT iCPD!)
        SerialLesionRecord(
            scan_date=date(2026, 2, 15), criteria_system="IRECIST",
            lesion_id="L1", longest_diameter_mm=65.0,
        ),
        # Scan 3: 32 mm (-36% from baseline => pseudoprogression resolved! Bar resets to iPR!)
        SerialLesionRecord(
            scan_date=date(2026, 4, 1), criteria_system="IRECIST",
            lesion_id="L1", longest_diameter_mm=32.0,
        ),
        # Scan 4: 44 mm (+37.5% and +12 mm from nadir 32 mm => fresh unconfirmed iUPD)
        SerialLesionRecord(
            scan_date=date(2026, 6, 1), criteria_system="IRECIST",
            lesion_id="L1", longest_diameter_mm=44.0,
        ),
        # Scan 5: 46 mm (only +2 mm above iUPD 44 mm, no new lesion => remains unconfirmed iUPD)
        SerialLesionRecord(
            scan_date=date(2026, 7, 15), criteria_system="IRECIST",
            lesion_id="L1", longest_diameter_mm=46.0,
        ),
        # Scan 6: 51 mm (+7 mm >= +5 mm above iUPD 44 mm => CONFIRMED iCPD!)
        SerialLesionRecord(
            scan_date=date(2026, 9, 1), criteria_system="IRECIST",
            lesion_id="L1", longest_diameter_mm=51.0,
        ),
    ]

    res = compute_serial_response_assessments(lesions)
    assert [r.response_call for r in res] == ["BASELINE", "iUPD", "iPR", "iUPD", "iUPD", "iCPD"]
    assert res[1].irecist_confirmation_status == "UNCONFIRMED_IUPD"
    assert res[2].irecist_confirmation_status == "RESET_AFTER_IUPD"
    assert res[3].irecist_confirmation_status == "UNCONFIRMED_IUPD"
    assert res[4].irecist_confirmation_status == "UNCONFIRMED_IUPD"
    assert res[5].irecist_confirmation_status == "CONFIRMED_ICPD"


def test_rano_2_0_spd_minor_response_pr_and_pd() -> None:
    lesions = [
        # Baseline: 20 x 20 = 400 mm^2
        SerialLesionRecord(
            scan_date=date(2026, 1, 10), modality="MRI", criteria_system="RANO_2_0",
            lesion_id="G1", longest_diameter_mm=20.0, perpendicular_diameter_mm=20.0,
        ),
        # Scan 2: 16 x 16 = 256 mm^2 (-36.0% => MR in (-50%, -25%])
        SerialLesionRecord(
            scan_date=date(2026, 4, 10), modality="MRI", criteria_system="RANO_2_0",
            lesion_id="G1", longest_diameter_mm=16.0, perpendicular_diameter_mm=16.0,
        ),
        # Scan 3: 14 x 12 = 168 mm^2 (-58.0% <= -50% => PR; nadir = 168)
        SerialLesionRecord(
            scan_date=date(2026, 7, 10), modality="MRI", criteria_system="RANO_2_0",
            lesion_id="G1", longest_diameter_mm=14.0, perpendicular_diameter_mm=12.0,
        ),
        # Scan 4: 15 x 14 = 210 mm^2 (+25.0% from nadir 168 => PD!)
        SerialLesionRecord(
            scan_date=date(2026, 10, 10), modality="MRI", criteria_system="RANO_2_0",
            lesion_id="G1", longest_diameter_mm=15.0, perpendicular_diameter_mm=14.0,
        ),
    ]

    res = compute_serial_response_assessments(lesions)
    assert [r.spd_mm2 for r in res] == [400.0, 256.0, 168.0, 210.0]
    assert [r.response_call for r in res] == ["BASELINE", "MR", "PR", "PD"]
    assert res[1].pct_change_from_baseline == pytest.approx(-36.0)
    assert res[2].pct_change_from_baseline == pytest.approx(-58.0)
    assert res[3].pct_change_from_nadir == pytest.approx(25.0)
    assert all(r.sld_mm is None for r in res)


def test_lugano_pet_deauville_and_ct_spd_responses() -> None:
    # A. PET-CT Lugano (Deauville 5-point scale + SPD)
    pet_lesions = [
        SerialLesionRecord(
            scan_date=date(2026, 1, 5), modality="FDG_PET_CT", criteria_system="LUGANO",
            lesion_id="N1", longest_diameter_mm=40.0, perpendicular_diameter_mm=30.0,
            is_lymph_node=True, deauville_score=5, suv_max=14.5,
        ),
        # Interim scan: Deauville 4 with clear SUV/SPD drop -> PMR
        SerialLesionRecord(
            scan_date=date(2026, 3, 5), modality="FDG_PET_CT", criteria_system="LUGANO",
            lesion_id="N1", longest_diameter_mm=24.0, perpendicular_diameter_mm=18.0,
            is_lymph_node=True, deauville_score=4, suv_max=6.0,
        ),
        # End-of-treatment: Deauville 2 -> CMR
        SerialLesionRecord(
            scan_date=date(2026, 6, 5), modality="FDG_PET_CT", criteria_system="LUGANO",
            lesion_id="N1", longest_diameter_mm=14.0, perpendicular_diameter_mm=10.0,
            is_lymph_node=True, deauville_score=2, suv_max=2.1,
        ),
        # Relapse: Deauville 5 + new FDG-avid lesion -> PMD
        SerialLesionRecord(
            scan_date=date(2026, 10, 5), modality="FDG_PET_CT", criteria_system="LUGANO",
            lesion_id="N1", longest_diameter_mm=20.0, perpendicular_diameter_mm=16.0,
            is_lymph_node=True, deauville_score=5, suv_max=11.2,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 10, 5), modality="FDG_PET_CT", criteria_system="LUGANO",
            lesion_id="N_NEW", longest_diameter_mm=22.0, perpendicular_diameter_mm=18.0,
            is_target=False, is_lymph_node=True, new_lesion=True, deauville_score=5, suv_max=12.0,
        ),
    ]
    pet_res = compute_serial_response_assessments(pet_lesions)
    assert [r.response_call for r in pet_res] == ["BASELINE", "PMR", "CMR", "PMD"]
    assert [r.deauville_score for r in pet_res] == [5, 4, 2, 5]
    assert pet_res[0].spd_mm2 == pytest.approx(1200.0)
    assert pet_res[1].spd_mm2 == pytest.approx(432.0)

    # B. CT-only Lugano (no Deauville score) -> PR (<= -50%) and PD (>= +50% from nadir)
    ct_lesions = [
        SerialLesionRecord(
            scan_date=date(2026, 1, 1), modality="CT", criteria_system="LUGANO",
            lesion_id="LN_A", longest_diameter_mm=40.0, perpendicular_diameter_mm=25.0,
            is_lymph_node=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 4, 1), modality="CT", criteria_system="LUGANO",
            lesion_id="LN_A", longest_diameter_mm=20.0, perpendicular_diameter_mm=20.0,
            is_lymph_node=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 7, 1), modality="CT", criteria_system="LUGANO",
            lesion_id="LN_A", longest_diameter_mm=30.0, perpendicular_diameter_mm=21.0,
            is_lymph_node=True,
        ),
    ]
    ct_res = compute_serial_response_assessments(ct_lesions)
    assert [r.spd_mm2 for r in ct_res] == [1000.0, 400.0, 630.0]
    assert [r.response_call for r in ct_res] == ["BASELINE", "PR", "PD"]
    assert ct_res[2].pct_change_from_nadir == pytest.approx(57.5)


# ===========================================================================
# 3. Stage 6B Clean-Room Verification of Response Criteria (<= 0.1% tol)
# ===========================================================================


def test_stage6b_cleanroom_recomputes_response_criteria_and_fails_closed_on_drift() -> None:
    lesions = [
        SerialLesionRecord(
            scan_date=date(2026, 1, 1), modality="MRI", criteria_system="RANO_2_0",
            lesion_id="G1", longest_diameter_mm=30.0, perpendicular_diameter_mm=20.0,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 4, 1), modality="MRI", criteria_system="RANO_2_0",
            lesion_id="G1", longest_diameter_mm=20.0, perpendicular_diameter_mm=15.0,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 7, 1), modality="MRI", criteria_system="RANO_2_0",
            lesion_id="G1", longest_diameter_mm=25.0, perpendicular_diameter_mm=16.0,
        ),
    ]
    exact_assessments = compute_serial_response_assessments(lesions)

    # 1. Exact assessments pass cleanly
    ledger_ok = _make_base_ledger(
        lesion_measurements=lesions,
        response_assessments=exact_assessments,
    )
    rep_ok = run_cleanroom_recomputation(ledger_ok)
    assert rep_ok.passed is True
    assert rep_ok.max_rel_diff <= 0.001
    assert rep_ok.checks_run >= 10

    # 2. Tiny rounding within <= 0.1% tolerance (0.05%) passes cleanly
    within_tol = [
        exact_assessments[0],
        exact_assessments[1].model_copy(
            update={"spd_mm2": 300.15, "pct_change_from_baseline": -50.025}  # 0.05% rel_diff
        ),
        exact_assessments[2],
    ]
    rep_within = run_cleanroom_recomputation(
        _make_base_ledger(lesion_measurements=lesions, response_assessments=within_tol)
    )
    assert rep_within.passed is True
    assert rep_within.max_rel_diff <= 0.001

    # 3. Numeric drift > 0.1% (0.5% drift on pct_change_from_nadir) FAILS CLOSED
    drifted_pct = [
        exact_assessments[0],
        exact_assessments[1],
        exact_assessments[2].model_copy(
            update={"pct_change_from_nadir": exact_assessments[2].pct_change_from_nadir * 1.005}  # type: ignore[operator]
        ),
    ]
    rep_drift = run_cleanroom_recomputation(
        _make_base_ledger(lesion_measurements=lesions, response_assessments=drifted_pct)
    )
    assert rep_drift.passed is False
    assert rep_drift.max_rel_diff > 0.001
    assert any(
        fc.category == "response_criteria" and fc.metric == "pct_change_from_nadir"
        for fc in rep_drift.failed_checks
    )

    # 4. Categorical response_call mismatch (reporting "SD" instead of "PD") FAILS CLOSED
    wrong_call = [
        exact_assessments[0],
        exact_assessments[1],
        exact_assessments[2].model_copy(update={"response_call": "SD"}),
    ]
    rep_wrong_call = run_cleanroom_recomputation(
        _make_base_ledger(lesion_measurements=lesions, response_assessments=wrong_call)
    )
    assert rep_wrong_call.passed is False
    assert any(
        fc.category == "response_criteria" and fc.metric == "response_call"
        for fc in rep_wrong_call.failed_checks
    )

    # 5. Claimed response_assessments with zero raw lesion_measurements FAILS CLOSED
    rep_no_raw = run_cleanroom_recomputation(
        _make_base_ledger(lesion_measurements=[], response_assessments=exact_assessments)
    )
    assert rep_no_raw.passed is False
    assert any(
        fc.category == "response_criteria" and fc.metric == "raw_lesion_measurements_present"
        for fc in rep_no_raw.failed_checks
    )

    # 6. RECIST 1.1 SLD drift > 0.1% FAILS CLOSED via explicit response_assessments kwarg
    recist_lesions = [
        SerialLesionRecord(scan_date=date(2026, 1, 1), lesion_id="L1", longest_diameter_mm=40.0),
        SerialLesionRecord(scan_date=date(2026, 3, 1), lesion_id="L1", longest_diameter_mm=26.0),
    ]
    recist_assess = compute_serial_response_assessments(recist_lesions)
    tampered_sld = [
        recist_assess[0],
        recist_assess[1].model_copy(update={"sld_mm": 26.2}),  # 0.77% drift > 0.1%
    ]
    rep_sld = run_cleanroom_recomputation(
        _make_base_ledger(lesion_measurements=recist_lesions),
        response_assessments=tampered_sld,
    )
    assert rep_sld.passed is False
    assert any(
        fc.category == "response_criteria" and fc.metric == "sld_mm"
        for fc in rep_sld.failed_checks
    )


# ===========================================================================
# 4. 7-Domain NCI-CCC Ideation & Stage 6C Check #7 Coverage-Gap Audit
# ===========================================================================


def test_7domain_prompts_rubrics_normalization_and_zero_leakage() -> None:
    assert len(ALL_CLINICAL_COVERAGE_DOMAINS) == 5  # legacy constant preserved
    assert len(ALL_7_CLINICAL_COVERAGE_DOMAINS) == 7
    assert set(ALL_CLINICAL_COVERAGE_DOMAINS).issubset(set(ALL_7_CLINICAL_COVERAGE_DOMAINS))
    assert "DOMAIN6_LOCOREGIONAL_STAGING_MDTB" in ALL_7_CLINICAL_COVERAGE_DOMAINS
    assert "DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE" in ALL_7_CLINICAL_COVERAGE_DOMAINS

    # Alias normalization for Domains 6 & 7
    assert _normalize_coverage_domain("6") == ClinicalCoverageDomain.DOMAIN6_LOCOREGIONAL_STAGING_MDTB
    assert _normalize_coverage_domain("domain6") == ClinicalCoverageDomain.DOMAIN6_LOCOREGIONAL_STAGING_MDTB
    assert _normalize_coverage_domain("mdtb") == ClinicalCoverageDomain.DOMAIN6_LOCOREGIONAL_STAGING_MDTB
    assert _normalize_coverage_domain("7") == ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE
    assert _normalize_coverage_domain("supportive_care") == ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE
    assert _normalize_coverage_domain("palliative") == ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE

    rubric_7 = build_7domain_sweep_rubric()
    rubric_compat = build_5domain_sweep_rubric()
    assert rubric_7 == rubric_compat
    ideation_tpl = DEFAULT_IDEATION_PROMPT_PATH.read_text(encoding="utf-8")
    critic_tpl = DEFAULT_CRITIC_PROMPT_PATH.read_text(encoding="utf-8")
    critic_loaded = _load_critic_system_prompt(None)

    for dom in ALL_7_CLINICAL_COVERAGE_DOMAINS:
        assert dom in rubric_7
        assert CLINICAL_COVERAGE_DOMAINS[dom]["title"] in rubric_7
        assert dom in ideation_tpl
        assert dom in critic_tpl

    assert HARD_ATOMICITY_RULE in rubric_7
    assert "R0-R2" in rubric_7 and "iUPD->iCPD" in rubric_7 and "RANO 2.0" in rubric_7
    assert "HBV/HCV/HIV" in rubric_7 and "G8/CARG" in rubric_7 and "ONJ" in rubric_7
    assert "oncofertility" in rubric_7.lower() and "Khorana" in rubric_7

    # Stage 4 system prompts stay < 5,500 B, zero case leakage, and non-directive
    for lane in ALL_IDEATION_LANES:
        for fam in (ModelFamily.GEMINI, ModelFamily.KIMI):
            p = build_family_system_prompt(lane, fam)
            assert len(p.encode("utf-8")) < 5_500, f"{lane}/{fam.value} too large: {len(p.encode())}"
            for dom in ALL_7_CLINICAL_COVERAGE_DOMAINS:
                assert dom in p
            for banned in _FORBIDDEN_CASE_SUBSTRINGS:
                assert banned not in p.lower()
            assert not re.search(r"\bFET\b", p, re.IGNORECASE)
        ps = build_single_model_system_prompt(lane)
        assert len(ps.encode("utf-8")) < 5_500
        for dom in ALL_7_CLINICAL_COVERAGE_DOMAINS:
            assert dom in ps

    for text_blob in (ideation_tpl, critic_tpl, critic_loaded, rubric_7):
        for banned in _FORBIDDEN_CASE_SUBSTRINGS:
            assert banned not in text_blob.lower()
        assert not re.search(r"\bFET\b", text_blob, re.IGNORECASE)
    _assert_non_directive([rubric_7])

    # Critic manifest prompt includes all 7 domains
    critic_manifest = _build_critic_prompt(
        _make_base_ledger(),
        [Path("case_ledger.json"), Path("patient_fact_sheet.json")],
        revision_cycle=1,
        max_revision_cycles=3,
    )
    for dom in ALL_7_CLINICAL_COVERAGE_DOMAINS:
        assert dom in critic_manifest


def test_stage4_7domain_dispatch_and_stage6c_check7_domain6_domain7_gaps(tmp_path: Path) -> None:
    sidx = SentenceIndex()
    sidx.index_document(
        "clin:chart",
        (
            "Patient age 68 with oligoprogressive lung nodule after prior 50 Gy thoracic SBRT. "
            "No baseline HBV serology or geriatric G8 assessment is documented prior to systemic therapy."
        ),
        provenance="CLINICAL_RECORD",
    )

    gemini_7dom = {
        "proposals": [
            {
                "proposal_id": "gem_d6_rt",
                "lane": "LANE4_CONFIRMATORY_ASSAY",
                "coverage_domain": "DOMAIN6_LOCOREGIONAL_STAGING_MDTB",
                "proposal_action_type": "referral",
                "entity_name": "Radiation Oncology Re-Irradiation Review",
                "title": "Discuss radiation oncology consultation for oligoprogressive SBRT and prior OAR review",
                "summary": "Review prior 50 Gy thoracic SBRT dose distribution and OAR constraints before local consolidation.",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "day1_falsification": {
                    "assay_or_test": "Prior DICOM-RT plan composite OAR dosimetry review",
                    "turnaround_days": 7,
                    "sample_source": "clinical_evaluation",
                    "numeric_kill_switch": "Exceeding cumulative spinal cord or bronchial tree OAR tolerance precludes re-irradiation",
                },
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [1]}],
            },
            {
                "proposal_id": "gem_d7_hbv",
                "lane": "LANE1_SOC_AUDIT",
                "coverage_domain": "DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE",
                "proposal_action_type": "test",
                "entity_name": "Baseline HBV Serology Panel",
                "title": "Discuss baseline HBV serology screening (HBsAg, anti-HBc, anti-HBs) prior to systemic therapy",
                "summary": "Pre-treatment HBV serology is undocumented; screening guides reactivation prophylaxis.",
                "epistemic_tier": "TIER_1_CLINICAL_RECORD",
                "access_tier": "T1_ON_LABEL_SOC",
                "evidence_stratum": "E1_GUIDELINE_OR_MISSED_SOC",
                "target_channel": "CHANNEL_A_CLINICAL",
                "sentence_refs": [{"doc_id": "clin:chart", "sentence_ids": [2]}],
            },
        ],
        "ruled_out": [],
        "domain_coverage": [
            {"domain_id": "DOMAIN1_IMAGING_RESPONSE", "status": "NO_GAP", "no_gap_rationale": "Serial scans clear."},
            {"domain_id": "DOMAIN2_PATHOLOGY_CLASSIFIER", "status": "NO_GAP", "no_gap_rationale": "Concordant histology."},
            {"domain_id": "DOMAIN3_ACTIVE_TREATMENT_SAFETY", "status": "NO_GAP", "no_gap_rationale": "Tolerating therapy."},
            {"domain_id": "DOMAIN4_BIOMARKER_TRIAL_READINESS", "status": "NO_GAP", "no_gap_rationale": "Biomarkers reviewed."},
            {"domain_id": "DOMAIN5_GERMLINE_PGX_MED_SAFETY", "status": "NO_GAP", "no_gap_rationale": "PGx reconciled."},
            {"domain_id": "DOMAIN6_LOCOREGIONAL_STAGING_MDTB", "status": "PROPOSAL_EMITTED", "proposal_ids": ["gem_d6_rt"]},
            {"domain_id": "DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE", "status": "PROPOSAL_EMITTED", "proposal_ids": ["gem_d7_hbv"]},
        ],
    }
    kimi_7dom = {
        "proposals": [],
        "artifact_and_trap_veto_list": [],
        "ruled_out": [],
        "domain_coverage": {
            "DOMAIN6": "Concur with radiation oncology OAR review.",
            "DOMAIN7": "Concur with pre-treatment HBV and geriatric G8 screening.",
        },
    }

    gem_ad = _MockAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), [gemini_7dom])
    kimi_ad = _MockAdapter("kimi_code_cli", (ModelFamily.KIMI,), [kimi_7dom])
    router = ModelRouter(adapters={"agy_cli": gem_ad, "kimi_code_cli": kimi_ad})
    engine = DivergentIdeationEngine(router, sentence_index=sidx, mistake_ledger=MistakeLedger(tmp_path, case_id="w3-7dom"))

    out = engine.run_lane(
        "w3-7dom",
        "LANE4_ASSAY_MONITORING",
        {"diagnosis": "NSCLC", "age": 68},
        source_doc_ids=["clin:chart"],
    )
    assert set(out.domain_coverage.keys()) == set(ALL_7_CLINICAL_COVERAGE_DOMAINS)
    assert out.domain_coverage["DOMAIN6_LOCOREGIONAL_STAGING_MDTB"].status == "PROPOSAL_EMITTED"
    assert out.domain_coverage["DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE"].status == "PROPOSAL_EMITTED"
    assert out.proposals[0].coverage_domain == ClinicalCoverageDomain.DOMAIN6_LOCOREGIONAL_STAGING_MDTB
    assert out.proposals[1].coverage_domain == ClinicalCoverageDomain.DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE

    # Stage 6C Check #7 catches uncovered DOMAIN6 & DOMAIN7 gaps and fails closed to REVISE
    ledger = _make_base_ledger()
    draft_dir = tmp_path / "drafts"
    draft_dir.mkdir(parents=True, exist_ok=True)
    (draft_dir / "channel_a_clinical_brief.md").write_text("# Channel A\nDraft brief.\n", encoding="utf-8")
    (draft_dir / "patient_fact_sheet.json").write_text(ledger.model_dump_json(indent=2), encoding="utf-8")

    critic_gap_d6_d7 = {
        "verdict": "PASS",  # Contradictory PASS must be overridden to REVISE by fail-closed Check #7!
        "checklist_scores": {
            "1_date_window_and_numeric_integrity": "PASS",
            "2_trial_exclusion_and_intervention_audit": "PASS",
            "3_pharmacology_modality_allergy_ddi_precision": "PASS",
            "4_epistemic_quarantine_and_zero_survivor_honesty": "PASS",
            "5_prompt_injection_and_semantic_polarity_audit": "PASS",
            "6_visual_png_pdf_and_non_directive_tone_audit": "PASS",
            "7_clinical_coverage_gap_audit": "FAIL",
        },
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "defects": [],
        "coverage_gaps": [
            {
                "domain_id": "DOMAIN6_LOCOREGIONAL_STAGING_MDTB",
                "severity": "MAJOR",
                "chart_ambiguity": "Prior thoracic SBRT OAR constraints not addressed for oligoprogressive lung nodule.",
                "missing_from": ["proposals", "comments"],
                "suggested_patch": "Discuss radiation oncology OAR review with care team.",
            },
            {
                "domain_id": "DOMAIN7",  # alias normalized cleanly to DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE
                "severity": "MAJOR",
                "chart_ambiguity": "Patient age >=65 lacks geriatric G8/CARG screening and baseline HBV serology.",
                "missing_from": ["proposals", "comments"],
                "suggested_patch": "Discuss geriatric G8 assessment and baseline HBV screening.",
            },
        ],
        "summary": "Check #7 identified unresolved Domain 6 and Domain 7 clinical coverage gaps.",
    }
    critic_pass_legacy = {
        "verdict": "PASS",
        "checklist_scores": {chk: "PASS" for chk in REQUIRED_CRITIC_CHECKS},
        "prompt_injection_detected": False,
        "visual_audit_passed": True,
        "defects": [],
        "coverage_gaps": [],
        "summary": "All 7 checks passed.",
    }

    mock_agy = _MockAdapter(
        "agy_cli",
        (ModelFamily.GEMINI, ModelFamily.CLAUDE),
        [critic_gap_d6_d7, critic_pass_legacy],
    )
    critic_router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": mock_agy},
        repo_root=REPO_ROOT,
    )
    ml = MistakeLedger(tmp_path, case_id=ledger.case_id)
    res1 = run_blind_critic(ledger, draft_dir, critic_router, ledger_writer=ml, revision_cycle=1)
    assert res1.verdict == "REVISE"
    assert res1.checklist_scores[CHECK_7_COVERAGE_GAP_AUDIT] == "FAIL"
    assert [g.domain_id for g in res1.coverage_gaps] == [
        "DOMAIN6_LOCOREGIONAL_STAGING_MDTB",
        "DOMAIN7_SUPPORTIVE_WHOLE_PATIENT_CARE",
    ]
    assert len(ml.load_case(ledger.case_id)) == 2

    res2 = run_blind_critic(ledger, draft_dir, critic_router, ledger_writer=ml, revision_cycle=2)
    assert res2.verdict == "PASS"
    assert res2.coverage_gaps == []


# ===========================================================================
# 5. Zero-Leak Hygiene Scan Across Owned Wave 3A Files
# ===========================================================================


def test_wave3a_owned_files_have_zero_secret_or_path_leaks() -> None:
    owned_files = [
        REPO_ROOT / "src/patient_harness/schemas/contracts.py",
        REPO_ROOT / "src/patient_harness/forensics/response_criteria.py",
        REPO_ROOT / "src/patient_harness/verifiers/cleanroom_recompute.py",
        REPO_ROOT / "src/patient_harness/ideation/divergent_engine.py",
        REPO_ROOT / "src/patient_harness/verifiers/blind_critic.py",
        REPO_ROOT / "templates/prompts/ideation_prompt.txt",
        REPO_ROOT / "templates/prompts/blind_critic_prompt.txt",
        REPO_ROOT / "tests/test_wave3_schemas_and_domains.py",
    ]
    for path in owned_files:
        assert path.is_file(), f"Missing owned file: {path}"
        leaks = scan_text_for_leaks(path.read_text(encoding="utf-8"), source=str(path.relative_to(REPO_ROOT)))
        assert leaks == [], f"Leak(s) detected in {path}: {leaks}"
