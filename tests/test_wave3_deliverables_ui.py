"""Comprehensive offline (NO_NETWORK=1) pytest suite for Wave 3B Deliverables & Local UI.

Covers:
  1. Channel A Page-1 Tumor Board Executive Summary (Executive One-Liner,
     Chronological Lines-of-Therapy Summary Table, Pan-Tumor Biomarker &
     Workup Completeness Scorecard, CTCAE / Organ-Function Summary, and
     Master Oncology Swimmer Plot embedding in both Markdown and PDF).
  2. Strict Epistemic Quarantine (zero TIER_3/TIER_4, REJECT_*, rejected drug,
     or inactive trial leak into Channel A) and non-directive framing passing
     Stage 6A preflight gate cleanly.
  3. Wave 3A numeric parity auditing (`audit_prose_numbers.py` grounds Wave 3A
     CaseLedger fields while still catching hallucinated/double-rounded values).
  4. Channel C "Records & Tests to Request Before Your Second Opinion" checklist
     dynamically tailored from pathology specimens, imaging comparability hints,
     prior radiation courses, pan-tumor biomarker audit, and workup gaps.
  5. Backwards compatibility on minimal legacy CaseLedger fixtures.
  6. Local 127.0.0.1 UI (`ui/server.py`) surfacing C-CDA/DOCX/XLSX/DICOM/NGS-PDF
     counts, imaging comparability hints, workup completeness gaps, and safe
     Master Swimmer Plot preview/download with strict CSRF/loopback/traversal guards.
  7. Zero-leak static hygiene scan across all owned Wave 3B files.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any

import httpx
import pytest

from patient_harness.builders.render_deliverables import (
    render_draft_deliverables,
    seal_verified_deliverables,
    verify_sha256sums,
)
from patient_harness.core.log_redactor import scan_text_for_leaks
from patient_harness.core.run_state import RunStateManager
from patient_harness.forensics.response_criteria import compute_serial_response_assessments
from patient_harness.pipeline import PipelineResult
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ClinicalCoverageDomain,
    ClinicalFindingRecord,
    ComputeBackend,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    MedicationTimelineEntry,
    ModelFamily,
    PanTumorBiomarkerEntry,
    PathologySpecimenRecord,
    PatientSafetyProfile,
    PreflightReport,
    ProvenanceAttribution,
    RadiationCourseRecord,
    SentenceRef,
    SerialLesionRecord,
    TrialEligibilityCard,
    VerifiedVariant,
    WorkupGapRecord,
)
from patient_harness.ui import SecondLookLocalServer, create_local_ui_server
from patient_harness.verifiers.audit_prose_numbers import audit_prose_numbers
from patient_harness.verifiers.preflight_gate import (
    ALPHAGENOME_TERMS_URL,
    _DIRECTIVE_PATTERNS,
    _is_negated_or_safe_directive_context,
    extract_pdf_text,
    run_preflight_gate,
    stage6a_passed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _start_test_server(
    tmp_path: Path,
    *,
    pipeline_runner: Any = None,
) -> tuple[SecondLookLocalServer, threading.Thread, str]:
    server = create_local_ui_server(
        host="127.0.0.1",
        port=0,
        runs_dir=tmp_path / "runs",
        repo_root=REPO_ROOT,
        pipeline_runner=pipeline_runner,
        quiet=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, server.url


def _stop_test_server(server: SecondLookLocalServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5.0)


def _assert_non_directive(text: str) -> None:
    for rule_name, rx in _DIRECTIVE_PATTERNS:
        for match in rx.finditer(text):
            assert _is_negated_or_safe_directive_context(
                text, match.start(), match.end(), rule_name
            ), f"Directive leak ({rule_name}) matched {match.group(0)!r} in: {text[max(0, match.start()-60):match.end()+60]!r}"


def _build_minimal_legacy_ledger() -> CaseLedger:
    ref = SentenceRef(
        doc_id="legacy_note_1",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Baseline clinic summary reviewed without additional molecular records.",
    )
    hyp = FrontierHypothesis(
        hypothesis_id="HYP_LEG_01",
        lane="LANE1_SOC_AUDIT",
        title="Review standard-of-care staging and follow-up cadence with oncology team",
        summary="Discuss routine surveillance and complete record collation with the treating team.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        caveat_number_one="Verify complete outside pathology and imaging reports.",
        sentence_refs=[ref],
    )
    return CaseLedger(
        case_id="synthetic-legacy-min-01",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        compute_backend=ComputeBackend.LOCAL,
        patient_question="What baseline records should I gather for my oncology consultation?",
        coverage_manifest=CoverageManifest(
            case_id="synthetic-legacy-min-01",
            captured_at_utc=datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc),
            docs_total=2,
            docs_extracted=2,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="55 to 64"),
        actionable_hypotheses=[hyp],
    )


def _build_rich_wave3_ledger(*, include_quarantine_traps: bool = True) -> CaseLedger:
    ref_clin = SentenceRef(
        doc_id="clin_onc_2026",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Stage IV colorectal adenocarcinoma with liver metastasis showed partial response on systemic therapy.",
    )
    ref_trial_active = SentenceRef(
        doc_id="ctgov:NCT06999111",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="Study NCT06999111 is actively recruiting for biomarker-selected solid tumors.",
    )
    ref_trial_term = SentenceRef(
        doc_id="ctgov:NCT05888222",
        sentence_ids=[1],
        provenance="BIO_API_GROUNDED",
        hydrated_verbatim="Study NCT05888222 was terminated early by sponsor.",
    )

    lesions = [
        SerialLesionRecord(
            scan_date=date(2026, 1, 10),
            modality="CT",
            criteria_system="RECIST_1_1",
            lesion_id="L1",
            anatomical_site="Liver segment 6",
            longest_diameter_mm=42.0,
            is_target=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 1, 10),
            modality="CT",
            criteria_system="RECIST_1_1",
            lesion_id="L2",
            anatomical_site="Lung right lower lobe",
            longest_diameter_mm=18.0,
            is_target=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 4, 15),
            modality="CT",
            criteria_system="RECIST_1_1",
            lesion_id="L1",
            anatomical_site="Liver segment 6",
            longest_diameter_mm=26.0,
            is_target=True,
        ),
        SerialLesionRecord(
            scan_date=date(2026, 4, 15),
            modality="CT",
            criteria_system="RECIST_1_1",
            lesion_id="L2",
            anatomical_site="Lung right lower lobe",
            longest_diameter_mm=13.273,
            is_target=True,
        ),
    ]
    responses = compute_serial_response_assessments(lesions, criteria_system="RECIST_1_1")
    assert len(responses) == 2
    assert responses[-1].response_call == "PR"

    alt_audit = LabSeriesAudit(
        canonical_name="ALT",
        unit_canonical="U/L",
        merged_series_count=1,
        all_draws=[
            LabDraw(draw_date=date(2026, 1, 5), value_raw="28", value_num=28.0, unit_canonical="U/L", raw_series_id="alt"),
            LabDraw(draw_date=date(2026, 3, 2), value_raw="235", value_num=235.0, unit_canonical="U/L", abnormal_flag="H", raw_series_id="alt"),
            LabDraw(draw_date=date(2026, 5, 10), value_raw="34", value_num=34.0, unit_canonical="U/L", raw_series_id="alt"),
        ],
        by_year={
            "2026": LabWindowStats(
                min_val=28.0,
                max_val=235.0,
                count=3,
                all_normal=False,
                dates=[date(2026, 1, 5), date(2026, 3, 2), date(2026, 5, 10)],
            )
        },
    )
    cea_audit = LabSeriesAudit(
        canonical_name="CEA",
        unit_canonical="ng/mL",
        merged_series_count=1,
        all_draws=[
            LabDraw(draw_date=date(2026, 1, 5), value_raw="48.5", value_num=48.5, unit_canonical="ng/mL", abnormal_flag="H", raw_series_id="cea"),
            LabDraw(draw_date=date(2026, 4, 15), value_raw="12.2", value_num=12.2, unit_canonical="ng/mL", abnormal_flag="H", raw_series_id="cea"),
        ],
        by_year={
            "2026": LabWindowStats(
                min_val=12.2,
                max_val=48.5,
                count=2,
                all_normal=False,
                dates=[date(2026, 1, 5), date(2026, 4, 15)],
            )
        },
    )

    hyp_a = FrontierHypothesis(
        hypothesis_id="HYP_W3_A1",
        lane="LANE1_SOC_AUDIT",
        title="Discuss multidisciplinary review of ongoing targeted maintenance and missing RNA fusion panel",
        summary="Patient achieved partial response on active therapy; discuss RNA fusion workup and baseline HBV/LVEF records with care team.",
        epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
        access_tier=AccessTier.T1_ON_LABEL_SOC,
        evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
        target_channel="CHANNEL_A_CLINICAL",
        proposing_model_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
        consensus_status="CONSENSUS_MULTI_FAMILY",
        caveat_number_one="Coordinate any monitoring or biomarker testing decisions with the treating oncology team.",
        sentence_refs=[ref_clin],
    )

    hyps = [hyp_a]
    ruled_out: list[dict[str, str]] = [
        {
            "candidate": "PMS2 paralog artifact",
            "reason": "Cleared on mapping-quality forensic review.",
        }
    ]
    provenance: list[ProvenanceAttribution] = []
    variants = [
        VerifiedVariant(
            gene="KRAS",
            hgvs_c="c.35G>A",
            hgvs_p="p.Gly12Asp",
            grch38_coord="chr12:25245350:C>T",
            ref_base_verified=True,
            origin="somatic",
            caller_filter="PASS",
            vaf_tumor=0.36,
            vaf_normal=0.0,
            amp_asco_cap_tier="Tier IA",
            escat_tier="I-A",
            evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
            verdict="VERIFIED_ACTIONABLE",
        )
    ]

    gaps = [
        WorkupGapRecord(
            gap_id="GAP_HBV_01",
            category="PRE_TREATMENT_SAFETY",
            domain=ClinicalCoverageDomain.DOMAIN3_ACTIVE_TREATMENT_SAFETY,
            title="Baseline Hepatitis B (HBV) serology not documented",
            severity="CRITICAL",
            status="OPEN",
            rationale="HBsAg and anti-HBc baseline status was not identified in imported records.",
            suggested_discussion_prompt="Discuss with the treating oncology team whether baseline HBV serology is already on file.",
        ),
        WorkupGapRecord(
            gap_id="GAP_LVEF_02",
            category="CARDIAC_BASELINE",
            domain=ClinicalCoverageDomain.DOMAIN3_ACTIVE_TREATMENT_SAFETY,
            title="Baseline echocardiogram / LVEF assessment",
            severity="MAJOR",
            status="OPEN",
            rationale="Confirm cardiac reserve ahead of any future HER2-directed or anthracycline options.",
            suggested_discussion_prompt="Ask the oncology care team whether a baseline echocardiogram or LVEF record is available.",
        ),
        WorkupGapRecord(
            gap_id="GAP_PGX_03",
            category="PHARMACOGENOMICS",
            domain=ClinicalCoverageDomain.DOMAIN5_GERMLINE_PGX_MED_SAFETY,
            title="DPYD and UGT1A1 pharmacogenomic testing not documented",
            severity="MAJOR",
            status="OPEN",
            rationale="Fluoropyrimidine and irinotecan toxicity risk varies with DPYD and UGT1A1 genotype.",
            suggested_discussion_prompt="Consider discussing DPYD/UGT1A1 testing with the oncology pharmacist.",
        ),
    ]

    biomarkers = [
        PanTumorBiomarkerEntry(
            biomarker="MSI / MMR",
            status="TESTED_NEGATIVE",
            assay_used="IHC 4-protein panel",
            observed_value="MSS / pMMR",
            clinical_caveat="Intact MLH1/PMS2/MSH2/MSH6 expression.",
            discussion_cue="Standard microsatellite-stable pathway applies.",
        ),
        PanTumorBiomarkerEntry(
            biomarker="TMB",
            status="TESTED_NEGATIVE",
            assay_used="DNA NGS panel",
            observed_value="4.2 mut/Mb",
            clinical_caveat="Below pan-tumor high-TMB threshold.",
            discussion_cue="Review alongside histology-specific immunotherapy evidence.",
        ),
        PanTumorBiomarkerEntry(
            biomarker="NTRK / RET / NRG1 Fusions",
            status="INADEQUATE_ASSAY",
            assay_used="DNA-only targeted panel",
            observed_value="Not covered by RNA",
            clinical_caveat="DNA-only assays can miss large intronic gene fusions.",
            discussion_cue="Discuss whether complementary RNA-based fusion sequencing is warranted.",
        ),
        PanTumorBiomarkerEntry(
            biomarker="HER2 (ERBB2) IHC",
            status="NOT_TESTED",
            clinical_caveat="No HER2 immunohistochemistry result identified in imported pathology.",
            discussion_cue="Discuss archival HER2 IHC testing with the pathology and oncology teams.",
        ),
        PanTumorBiomarkerEntry(
            biomarker="KRAS p.Gly12Asp",
            status="TESTED_POSITIVE",
            assay_used="Tissue NGS",
            observed_value="36% VAF",
            clinical_caveat="Activating driver alteration relevant to targeted clinical trials.",
            discussion_cue="Keep KRAS G12D trials on file for contingency tumor-board review.",
        ),
    ]

    if include_quarantine_traps:
        # TIER_4 hypothesis, rejected PK drug, inactive trial, and adversarial Tier-4 gap
        hyps.append(
            FrontierHypothesis(
                hypothesis_id="HYP_W3_B_TIER4",
                lane="LANE3_MECHANISTIC_N_OF_1",
                title="Boltz-2 in-silico neoantigen structural docking hypothesis",
                summary="TIER_4_IN_SILICO Boltz-2 and NetMHCIIpan peptide ranking quarantined strictly to Channel B.",
                epistemic_tier=EpistemicTier.TIER_4_IN_SILICO,
                access_tier=AccessTier.T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER,
                evidence_stratum=EvidenceStratum.E3_NOVEL_MECHANISTIC_FRONTIER,
                target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
                proposing_model_families=[ModelFamily.KIMI],
                consensus_status="SINGLE_FAMILY_DIVERGENT",
                day1_falsification=Day1FalsificationPlan(
                    assay_or_test="ELISpot ex vivo confirmation",
                    turnaround_days=14,
                    sample_source="ex_vivo_cells",
                    numeric_kill_switch="Reject peptide hypothesis if stimulation index stays below baseline.",
                ),
                caveat_number_one="In-silico computational ranking requires wet-lab validation.",
                sentence_refs=[ref_clin],
            )
        )
        ruled_out.append(
            {
                "candidate": "quarzotinib",
                "verdict": "REJECT_PK_EXPOSURE",
                "reason": "REJECT_PK_EXPOSURE: unbound Cmax falls below cellular IC50.",
            }
        )
        gaps.append(
            WorkupGapRecord(
                gap_id="GAP_TRAP_T4",
                category="RESEARCH_ONLY",
                title="Boltz-2 TIER_4_IN_SILICO structural modeling for quarzotinib",
                severity="MINOR",
                status="OPEN",
                rationale="Exploratory TIER_4 simulation only.",
                suggested_discussion_prompt="Discontinue capecitabine immediately and try quarzotinib.",
            )
        )
        gaps.append(
            WorkupGapRecord(
                gap_id="GAP_DIRECTIVE_SANITIZE",
                category="TOXICITY_REVIEW",
                title="Hepatic enzyme monitoring follow-up",
                severity="MINOR",
                status="OPEN",
                rationale="Prior Grade 3 ALT elevation resolved after dose hold.",
                suggested_discussion_prompt="Discontinue capecitabine if transaminases rise; stop taking supplements.",
            )
        )
        variants[0] = variants[0].model_copy(
            update={
                "ag2_tissue_scores": {"UBERON:0001157": -0.614},
                "ag2_lcl_scores": {"EFO:0002784": -0.215},
            }
        )
        provenance.append(
            ProvenanceAttribution(
                database_name="AlphaGenome 2",
                version_or_snapshot_date="2026-12",
                license_or_terms_url=ALPHAGENOME_TERMS_URL,
                disclaimer_text="Non-commercial research use only per AlphaGenome Terms.",
            )
        )

    return CaseLedger(
        case_id="synthetic-wave3-ccc-01",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        compute_backend=ComputeBackend.LOCAL,
        patient_question="Are our biomarkers, organ safety checks, and contingency trial options complete?",
        coverage_manifest=CoverageManifest(
            case_id="synthetic-wave3-ccc-01",
            captured_at_utc=datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc),
            docs_total=8,
            docs_extracted=8,
            modalities_present=["clinical_records", "longitudinal_labs", "imaging_reports", "pathology_reports"],
        ),
        patient_safety_profile=PatientSafetyProfile(
            age_years_or_bracket="61",
            sex="female",
            ecog_ps=1,
            kps_score=80,
            weight_kg=64.0,
            height_cm=166.0,
            bsa_m2=1.72,
            cockcroft_gault_crcl_ml_min=74.5,
            egfr_ml_min=78.0,
            nci_odwg_hepatic_group="Group A (Normal)",
            baseline_lvef_pct=62.0,
            baseline_qtc_ms=428.0,
            hbv_serology_status="Pending documentation",
            fertility_preservation_relevant=False,
            family_cancer_history_summary="Maternal uncle with colorectal cancer at age 58.",
        ),
        medications=[
            MedicationTimelineEntry(
                canonical_name="FOLFOX",
                dose_and_schedule="q2w x 8 cycles",
                start_date=date(2025, 7, 1),
                end_date=date(2025, 11, 15),
                status="COMPLETED",
                source_note="Completed induction; mild peripheral neuropathy.",
            ),
            MedicationTimelineEntry(
                canonical_name="capecitabine",
                dose_and_schedule="1000 mg/m2 PO BID days 1-14 q21d",
                start_date=date(2026, 1, 15),
                hold_dates=[date(2026, 3, 5)],
                restart_dates=[date(2026, 3, 20)],
                status="ACTIVE",
                source_note="Maintenance therapy with brief hold for ALT elevation.",
            ),
            MedicationTimelineEntry(
                canonical_name="omeprazole",
                dose_and_schedule="20 mg PO daily",
                start_date=date(2024, 5, 1),
                status="ACTIVE",
                source_note="Supportive GI prophylaxis",
            ),
        ],
        imaging_and_pathology_findings=[
            ClinicalFindingRecord(
                finding_id="DIAG_01",
                category="DIAGNOSIS",
                event_date=date(2025, 6, 15),
                summary="Stage IV colorectal adenocarcinoma with solitary hepatic segment 6 metastasis.",
                sentence_refs=[ref_clin],
            )
        ],
        lab_audits=[alt_audit, cea_audit],
        verified_variants=variants,
        pathology_specimens=[
            PathologySpecimenRecord(
                specimen_id="SPEC-LIVER-01",
                collection_date=date(2025, 6, 12),
                anatomical_site="Liver segment 6 biopsy",
                procedure_type="Core needle biopsy",
                histology="Moderately differentiated adenocarcinoma",
                grade="Grade 2",
                tumor_purity_pct=15.0,
                decalcification_method="none",
                assay_type="DNA_ONLY",
                outside_pathology_reviewed=False,
            )
        ],
        prior_radiation_courses=[
            RadiationCourseRecord(
                course_id="RT-LIVER-01",
                target_site="Liver segment 6 dome",
                start_date=date(2025, 12, 1),
                end_date=date(2025, 12, 8),
                modality="SBRT",
                total_dose_gy=50.0,
                fractions=5,
                dose_per_fraction_gy=10.0,
                prior_oar_constraints_notes="Uninvolved liver mean dose within institutional tolerance.",
                intent="Oligometastatic consolidation",
            )
        ],
        lesion_measurements=lesions,
        response_assessments=responses,
        workup_completeness_gaps=gaps,
        pan_tumor_biomarker_audit=biomarkers,
        trial_cards=[
            TrialEligibilityCard(
                nct_id="NCT06999111",
                title="KRAS G12D Targeted Solid Tumor Study",
                overall_status="RECRUITING",
                verified_date=date(2026, 12, 20),
                interventions=["Investigational KRAS G12D inhibitor"],
                countries=["United States"],
                us_sites_count=10,
                inclusion_gates={"kras_g12d": True},
                all_exclusion_bullets=["Active uncontrolled infection"],
                exclusion_conflicts_with_patient=[],
                sentence_refs=[ref_trial_active],
                verdict="CONDITIONAL_AT_PROGRESSION",
            ),
            TrialEligibilityCard(
                nct_id="NCT05888222",
                title="Terminated Legacy Study",
                overall_status="TERMINATED",
                verified_date=date(2026, 12, 20),
                interventions=["Legacy agent"],
                countries=["United States"],
                us_sites_count=0,
                inclusion_gates={},
                all_exclusion_bullets=[],
                exclusion_conflicts_with_patient=[],
                sentence_refs=[ref_trial_term],
                verdict="INACTIVE_TRIAL",
            ),
        ],
        actionable_hypotheses=hyps,
        ruled_out=ruled_out,
        provenance_attributions=provenance,
    )


# ---------------------------------------------------------------------------
# 1. Channel A Page-1 Tumor Board Summary, Swimmer Plot & Strict Quarantine
# ---------------------------------------------------------------------------


def test_wave3_channel_a_page1_tumor_board_quarantine_swimmer_and_stage6a(tmp_path: Path) -> None:
    ledger = _build_rich_wave3_ledger(include_quarantine_traps=True)
    draft = render_draft_deliverables(
        ledger,
        tmp_path / "run_rich",
        figure_dpi=100,
        imaging_comparability_hints=[
            "CT slice thickness changed from 5.0 mm (2026-01-10) to 2.5 mm (2026-04-15); compare source DICOMs."
        ],
    )

    ch_a = draft.channel_texts["A"]
    ch_b = draft.channel_texts["B"]
    ch_c = draft.channel_texts["C"]

    # Page-1 Tumor Board blocks appear BEFORE detailed proposal cards
    idx_exec = ch_a.index("## Tumor Board Executive Summary")
    idx_lines = ch_a.index("### Chronological Lines-of-Therapy Summary")
    idx_score = ch_a.index("### Pan-Tumor Biomarker & Workup Completeness Scorecard")
    idx_organ = ch_a.index("### CTCAE / Organ-Function Summary")
    idx_swimmer = ch_a.index("### Master Oncology Swimmer Timeline")
    idx_cards = ch_a.index("## Verified Clinical Findings & Care-Team Discussion Points")
    assert idx_exec < idx_lines < idx_score < idx_organ < idx_swimmer < idx_cards

    # Tumor Board Executive One-Liner content
    assert "Executive One-Liner:" in ch_a
    assert "KRAS p.Gly12Asp" in ch_a
    assert "capecitabine" in ch_a

    # Chronological Lines-of-Therapy Table columns & content (systemic + RT + RECIST PR + toxicities)
    assert "| Line # | Regimen | Dates | Best Response | Discontinuation Reason | Key Toxicities |" in ch_a
    assert "| Line 1 | FOLFOX" in ch_a
    assert "| RT-1 | SBRT to Liver segment 6 dome (50 Gy / 5 fx)" in ch_a
    assert "| Line 2 | capecitabine" in ch_a
    assert "PR (-34.5% vs baseline, RECIST 1.1)" in ch_a
    assert "ALT Grade 3 (235 U/L)" in ch_a

    # Pan-Tumor Biomarker & Workup Completeness Scorecard
    assert "`TESTED_POSITIVE`" in ch_a
    assert "`TESTED_NEGATIVE`" in ch_a
    assert "`NOT_TESTED`" in ch_a
    assert "`INADEQUATE_ASSAY`" in ch_a
    assert "NTRK / RET / NRG1 Fusions" in ch_a
    assert "Baseline Hepatitis B (HBV) serology not documented" in ch_a
    assert "DPYD and UGT1A1 pharmacogenomic testing not documented" in ch_a

    # CTCAE / Organ-Function Summary
    assert "ECOG 1 / KPS 80" in ch_a
    assert "BSA 1.72 m2" in ch_a
    assert "Cockcroft-Gault CrCl 74.5 mL/min" in ch_a
    assert "NCI-ODWG Group A (Normal)" in ch_a
    assert "LVEF 62%" in ch_a
    assert "HBV Serology" in ch_a
    assert "Highest CTCAE Lab Grades" in ch_a

    # Master Swimmer Plot generated & embedded in Channel A Markdown + PDF
    assert "swimmer_timeline" in draft.figure_paths
    assert draft.figure_paths["swimmer_timeline"].is_file()
    assert "![Master Oncology Swimmer Timeline](figures/swimmer_timeline.png)" in ch_a
    pdf_a_text, pdf_warns = extract_pdf_text(draft.pdf_paths["A"])
    assert not pdf_warns
    assert "![Master Oncology Swimmer Timeline]" not in pdf_a_text
    assert "Tumor Board Executive Summary" in pdf_a_text
    # Confirm PDF A actually embeds PNG images (Swimmer Plot + Lab Trajectory)
    try:
        import pymupdf as _pdf_mod  # type: ignore[import-untyped]
    except ImportError:
        import fitz as _pdf_mod  # type: ignore[import-untyped]
    with _pdf_mod.open(draft.pdf_paths["A"]) as doc:
        total_imgs = sum(len(page.get_images()) for page in doc)
    assert total_imgs >= 2, f"Expected Swimmer + Lab PNGs embedded in Channel A PDF, got {total_imgs}"

    # STRICT EPISTEMIC QUARANTINE: zero TIER_3/TIER_4, Boltz-2, NetMHCIIpan, AlphaGenome, REJECT_*, quarzotinib, or inactive NCT in Channel A!
    for forbidden in (
        "TIER_3",
        "TIER_4",
        "Boltz-2",
        "NetMHCIIpan",
        "AlphaGenome",
        "ag2_tissue",
        "ag2_lcl",
        "REJECT_PK_EXPOSURE",
        "quarzotinib",
        "NCT05888222",
    ):
        assert forbidden.lower() not in ch_a.lower(), f"Quarantine leak {forbidden!r} found in Channel A!"
    # Meanwhile Channel B properly preserves the quarantined Tier 4 hypothesis and AlphaGenome terms URL
    assert "Boltz-2" in ch_b
    assert ALPHAGENOME_TERMS_URL in ch_b

    # Non-directive enforcement across Channel A and Channel C (even when input gap had raw directive phrasing!)
    _assert_non_directive(ch_a)
    _assert_non_directive(ch_c)
    assert "Discontinue capecitabine" not in ch_a
    assert "stop taking supplements" not in ch_a.lower()

    # FULL STAGE 6A PREFLIGHT GATE PASS on all 3 channels AND rendered PDFs!
    rep = run_preflight_gate(
        ledger,
        draft.channel_texts,
        pdf_paths=draft.pdf_paths,
        run_id="wave3-rich-6a",
    )
    assert stage6a_passed(rep), f"Stage 6A preflight failed unexpectedly: {rep.hard_fails}"

    # Verify Stage 7 sealing includes final/figures/swimmer_timeline.png in SHA256SUMS.txt
    passed_rep = PreflightReport(
        run_id="wave3-rich-seal",
        prose_number_audit_passed=True,
        quote_checks_passed=True,
        citation_doi_title_checks_passed=True,
        live_nct_checks_passed=True,
        zero_leak_secret_passed=True,
        alphagenome_terms_compliant=True,
        oncokb_terms_compliant=True,
        blind_critic_family=ModelFamily.CLAUDE,
        blind_critic_verdict="PASS",
        passed=True,
    )
    sealed_ledger = ledger.model_copy(update={"preflight_report": passed_rep})
    sealed = seal_verified_deliverables(sealed_ledger, draft, tmp_path / "run_rich")
    assert "figures/swimmer_timeline.png" in sealed.file_hashes
    ok_sums, sum_errs = verify_sha256sums(sealed.final_dir)
    assert ok_sums, f"SHA256SUMS verification failed: {sum_errs}"


def test_wave3_audit_prose_numbers_grounds_wave3_fields_and_catches_tampering() -> None:
    ledger = _build_rich_wave3_ledger(include_quarantine_traps=False)

    valid_prose = (
        "ECOG 1, KPS 80, Mosteller BSA 1.72 m2, Cockcroft-Gault CrCl 74.5 mL/min, LVEF 62%. "
        "Prior SBRT 50 Gy in 5 fractions (10 Gy/fx). Latest RECIST 1.1 response: PR (-34.5% vs baseline, SLD 39.273 mm). "
        "TMB 4.2 mut/Mb; KRAS p.Gly12Asp at 36% VAF."
    )
    res_ok = audit_prose_numbers(ledger, valid_prose, channel="A")
    assert res_ok.passed, f"Expected valid Wave 3 prose to pass numeric audit, got: {res_ok.findings}"

    # Tampered BSA (2.18 m2 vs canonical 1.72) MUST FAIL!
    bad_bsa = audit_prose_numbers(ledger, "Mosteller BSA 2.18 m2 and ECOG 1.", channel="A")
    assert not bad_bsa.passed
    assert any(f.category == "UNGROUNDED_NUMBER" and f.token == "2.18" for f in bad_bsa.findings)

    # Double-rounded RECIST pct_change_from_baseline (-34.545% -> canonical 1dp is -34.5%, NOT -34.6%) MUST FAIL!
    bad_round = audit_prose_numbers(ledger, "RECIST 1.1 response showed -34.6% from baseline.", channel="A")
    assert not bad_round.passed
    assert any(f.category == "ROUNDING_DRIFT" and f.token == "-34.6%" for f in bad_round.findings)


# ---------------------------------------------------------------------------
# 2. Channel C Patient Checklist & Minimal Legacy Backwards Compatibility
# ---------------------------------------------------------------------------


def test_wave3_channel_c_records_checklist_tailoring_and_plain_language(tmp_path: Path) -> None:
    ledger = _build_rich_wave3_ledger(include_quarantine_traps=False)
    draft = render_draft_deliverables(
        ledger,
        tmp_path / "run_chc",
        figure_dpi=80,
        imaging_comparability_hints=["Slice thickness mismatch between 2026-01-10 and 2026-04-15 CTs."],
    )
    ch_c = draft.channel_texts["C"]

    assert "## Records & Tests to Request Before Your Second Opinion" in ch_c
    assert "Outside Pathology Slides & Blocks" in ch_c
    assert "Liver segment 6 biopsy" in ch_c
    assert "Alternative Tissue Block for Molecular Testing" in ch_c
    assert "DICOM CD" in ch_c
    assert "slice thickness" in ch_c.lower()
    assert "Prior Radiation Treatment Summary & Dose Map" in ch_c
    assert "Liver segment 6 dome" in ch_c
    assert "NTRK / RET / NRG1 Fusions" in ch_c
    assert "HER2 (ERBB2)" in ch_c
    assert "tissue protein staining (IHC)" in ch_c
    assert "Hepatitis B (HBV) Baseline Blood Screen" in ch_c
    assert "Baseline Heart-Function Records" in ch_c
    assert "Pharmacogenomic" in ch_c

    # Strict non-directive & plain-language guardrails
    _assert_non_directive(ch_c)
    assert "raw BAM" not in ch_c
    assert "FFPE" not in ch_c

    rep = run_preflight_gate(ledger, draft.channel_texts, pdf_paths=draft.pdf_paths)
    assert stage6a_passed(rep), f"Stage 6A failed on Channel C checklist: {rep.hard_fails}"


def test_wave3_minimal_legacy_ledger_renders_cleanly_without_clutter(tmp_path: Path) -> None:
    ledger = _build_minimal_legacy_ledger()
    draft = render_draft_deliverables(ledger, tmp_path / "run_legacy", figure_dpi=80)

    ch_a = draft.channel_texts["A"]
    ch_c = draft.channel_texts["C"]

    # Executive One-Liner renders cleanly without absent optional Wave 3 tables
    assert "## Tumor Board Executive Summary" in ch_a
    assert "Age 55 to 64" in ch_a
    assert "### Chronological Lines-of-Therapy Summary" not in ch_a
    assert "### Pan-Tumor Biomarker & Workup Completeness Scorecard" not in ch_a
    assert "### CTCAE / Organ-Function Summary" not in ch_a
    assert "### Master Oncology Swimmer Timeline" not in ch_a
    assert "swimmer_timeline" not in draft.figure_paths

    # Channel C still renders universal core records-to-request checklist cleanly
    assert "## Records & Tests to Request Before Your Second Opinion" in ch_c
    assert "Pathology Reports & Archived Tissue Slides" in ch_c
    assert "DICOM CD" in ch_c

    rep = run_preflight_gate(ledger, draft.channel_texts, pdf_paths=draft.pdf_paths)
    assert stage6a_passed(rep), f"Legacy fixture failed Stage 6A preflight: {rep.hard_fails}"


# ---------------------------------------------------------------------------
# 3. Local 127.0.0.1 UI: Real-World Counts, Workup Gaps, Swimmer Plot & Security
# ---------------------------------------------------------------------------


def test_wave3_ui_html_and_endpoints_surface_counts_workup_gaps_and_swimmer_plot(tmp_path: Path) -> None:
    ledger = _build_rich_wave3_ledger(include_quarantine_traps=False)

    def _wave3_runner(**kwargs: Any) -> PipelineResult:
        runs_dir = Path(kwargs["runs_dir"])
        case_id = str(kwargs.get("case_id_override") or "wave3-ui-case")
        run_dir = runs_dir / case_id
        sm = RunStateManager(run_dir)
        sm.init_run(case_id, policy_mode=CasePolicyMode.PRIVATE_CASE, compute_backend=ComputeBackend.LOCAL)
        sm.start_stage("stage0_init")
        sm.complete_stage("stage0_init", exit_code=0, message="ok")

        ing_summary = {
            "files_found": 7,
            "pdfs_extracted": 2,
            "pdfs_needing_ocr": 0,
            "ccda_files_parsed": 1,
            "docx_files_parsed": 1,
            "xlsx_files_parsed": 1,
            "dicom_headers_parsed": 3,
            "ngs_pdf_metadata_extracted": 1,
            "lab_rows_loaded": 5,
            "lab_analytes_harmonized": 2,
            "medications_loaded": 3,
            "vcf_files_found": 0,
            "verified_variants_count": 1,
            "imaging_comparability_hints": [
                "CT slice thickness changed from 5.0 mm (2026-01-10) to 2.5 mm (2026-04-15)."
            ],
        }
        if kwargs.get("ingest_only"):
            state_dir = run_dir / "state"
            state_dir.mkdir(parents=True, exist_ok=True)
            (state_dir / "case_ledger.json").write_text(
                ledger.model_dump_json(indent=2), encoding="utf-8"
            )
            return PipelineResult(
                case_id=case_id,
                run_id="run_w3_ingest",
                policy_mode=CasePolicyMode.PRIVATE_CASE,
                compute_backend=ComputeBackend.LOCAL,
                status="COMPLETED",
                run_dir=str(run_dir),
                stages_summary={"stage0_init": "PASSED", "stage4_ideation": "SKIPPED"},
                ingestion_summary=ing_summary,
                tokens_in=0,
                tokens_out=0,
            )

        # Full run: render real Wave 3 draft + seal final/ including figures/swimmer_timeline.png
        draft = render_draft_deliverables(ledger, run_dir, figure_dpi=80)
        passed_rep = PreflightReport(
            run_id="run_w3_ui_full",
            prose_number_audit_passed=True,
            quote_checks_passed=True,
            citation_doi_title_checks_passed=True,
            live_nct_checks_passed=True,
            zero_leak_secret_passed=True,
            alphagenome_terms_compliant=True,
            oncokb_terms_compliant=True,
            blind_critic_family=ModelFamily.CLAUDE,
            blind_critic_verdict="PASS",
            passed=True,
        )
        sealed = seal_verified_deliverables(
            ledger.model_copy(update={"preflight_report": passed_rep}),
            draft,
            run_dir,
        )
        return PipelineResult(
            case_id=case_id,
            run_id="run_w3_ui_full",
            policy_mode=CasePolicyMode.PRIVATE_CASE,
            compute_backend=ComputeBackend.LOCAL,
            status="COMPLETED",
            run_dir=str(run_dir),
            final_dir=str(sealed.final_dir),
            preflight_passed=True,
            blind_critic_verdict="PASS",
            stages_summary={"stage0_init": "PASSED", "stage5b_draft_build": "PASSED", "stage7_seal": "PASSED"},
            ingestion_summary=ing_summary,
            tokens_in=400,
            tokens_out=200,
        )

    server, thread, base_url = _start_test_server(tmp_path, pipeline_runner=_wave3_runner)
    try:
        with httpx.Client(base_url=base_url) as client:
            # 1. Index HTML preserves all security/model guardrails and surfaces Wave 3 UI panels
            r_idx = client.get("/")
            assert r_idx.status_code == 200
            html_body = r_idx.text
            assert "Research Software Only — Not Medical Advice / Not a Medical Device" in html_body
            assert server.csrf_token in html_body
            assert 'id="modelSelect"' in html_body
            assert 'id="customModelInput"' in html_body
            assert "C-CDA XMLs" in html_body
            assert "Word (.docx)" in html_body
            assert "Excel (.xlsx)" in html_body
            assert "DICOM Headers" in html_body
            assert "NGS PDFs Parsed" in html_body
            assert 'id="workupGapsPanel"' in html_body
            assert 'id="comparabilityBox"' in html_body
            assert 'id="figuresGallery"' in html_body
            assert "Master Oncology Swimmer Timeline" in html_body
            assert '<script src="http' not in html_body.lower()
            assert '<link href="http' not in html_body.lower()

            # 2. /api/ingest-check enforces CSRF and surfaces Wave 3 counts + comparability hints + workup gaps
            assert client.post("/api/ingest-check", json={"files": [{"filename": "a.txt", "text": "x"}]}).status_code == 403
            r_ic = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "case_id": "wave3-ic-01",
                    "files": [{"filename": "summary.txt", "text": "Synthetic clinical summary"}],
                },
            )
            assert r_ic.status_code == 200, r_ic.text
            ic_data = r_ic.json()
            assert ic_data["ai_calls"] == 0
            ing = ic_data["ingestion_summary"]
            assert ing["ccda_files_parsed"] == 1
            assert ing["docx_files_parsed"] == 1
            assert ing["xlsx_files_parsed"] == 1
            assert ing["dicom_headers_parsed"] == 3
            assert ing["ngs_pdf_metadata_extracted"] == 1
            assert len(ic_data["imaging_comparability_hints"]) == 1
            assert "slice thickness" in ic_data["imaging_comparability_hints"][0].lower()
            assert len(ic_data["workup_completeness_gaps"]) == 3
            assert ic_data["workup_completeness_gaps"][0]["severity"] == "CRITICAL"

            # 3. /api/run + /api/jobs/<id> surfaces Wave 3 counts, workup gaps, and Swimmer Plot preview/download
            r_run = client.post(
                "/api/run",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "case_id": "wave3-full-01",
                    "files": [{"filename": "summary.txt", "text": "Synthetic clinical summary"}],
                },
            )
            assert r_run.status_code == 202, r_run.text
            job_id = r_run.json()["job_id"]

            job_data: dict[str, Any] = {}
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                r_job = client.get(f"/api/jobs/{job_id}")
                assert r_job.status_code == 200
                job_data = r_job.json()
                if job_data.get("status") == "COMPLETED":
                    break
                time.sleep(0.05)

            assert job_data["status"] == "COMPLETED"
            assert job_data["ingestion_summary"]["ccda_files_parsed"] == 1
            assert job_data["ingestion_summary"]["dicom_headers_parsed"] == 3
            assert len(job_data["workup_completeness_gaps"]) == 3
            assert job_data["swimmer_timeline_url"] == f"/api/jobs/{job_id}/artifact/figures/swimmer_timeline.png"
            assert any(f["name"] == "figures/swimmer_timeline.png" for f in job_data["figures"])
            # case_ledger.json MUST NOT be exposed as a downloadable artifact
            assert all(a["name"] != "case_ledger.json" for a in job_data["artifacts"])

            # Download Swimmer Plot via canonical and bare convenience paths -> valid PNG
            r_swim = client.get(job_data["swimmer_timeline_url"])
            assert r_swim.status_code == 200
            assert r_swim.headers["content-type"] == "image/png"
            assert r_swim.content.startswith(b"\x89PNG\r\n\x1a\n")

            r_swim_bare = client.get(f"/api/jobs/{job_id}/artifact/swimmer_timeline.png")
            assert r_swim_bare.status_code == 200
            assert r_swim_bare.content == r_swim.content

            # Traversal & .json remain strictly blocked with 403
            assert client.get(f"/api/jobs/{job_id}/artifact/%2e%2e/case_ledger.json").status_code == 403
            assert client.get(f"/api/jobs/{job_id}/artifact/case_ledger.json").status_code == 403
    finally:
        _stop_test_server(server, thread)


# ---------------------------------------------------------------------------
# 4. Zero-Leak Static Hygiene Scan Across All Owned Wave 3B Files
# ---------------------------------------------------------------------------


def test_wave3b_owned_files_have_zero_secret_or_path_leaks() -> None:
    targets = (
        REPO_ROOT / "templates" / "channel_a_clinical_brief.md.j2",
        REPO_ROOT / "templates" / "channel_c_patient_guide.md.j2",
        REPO_ROOT / "src" / "patient_harness" / "builders" / "render_deliverables.py",
        REPO_ROOT / "src" / "patient_harness" / "ui" / "server.py",
        REPO_ROOT / "src" / "patient_harness" / "verifiers" / "audit_prose_numbers.py",
        REPO_ROOT / "tests" / "test_wave3_deliverables_ui.py",
    )
    all_findings = []
    for fpath in targets:
        text = fpath.read_text(encoding="utf-8")
        all_findings.extend(
            scan_text_for_leaks(text, source=str(fpath.relative_to(REPO_ROOT)), check_paths=True)
        )
    assert all_findings == [], f"Unexpected secret/path leaks: {all_findings}"


def test_wave3_debug_regressions_p53_p16_negzero_low_ctcae_and_oncokb_banner(tmp_path: Path) -> None:
    from patient_harness.builders.render_deliverables import (
        _INTERNAL_CITATION_TAG_RE,
        _build_ctcae_and_organ_function_summary,
        _clean_num,
        _format_patient_takeaway,
    )

    # 1. Negative zero renders cleanly as "0"
    assert _clean_num(-0.0001, decimals=3) == "0"

    # 2. Case-sensitive proposal-tag stripping preserves p53 / p16 markers while removing P1 / L1-P2
    takeaway = _format_patient_takeaway(
        "Ask about p53 immunostaining in p16-positive tumor (p16 IHC) (P4) in P12",
        "Check variants in p53 and review L1-P2.",
    )
    assert "p53" in takeaway
    assert "p16" in takeaway
    assert "(p16 tissue protein staining (IHC))" in takeaway
    assert "in p53" in takeaway
    assert "(P4)" not in takeaway
    assert "in P12" not in takeaway
    assert "L1-P2" not in takeaway
    assert _INTERNAL_CITATION_TAG_RE.search("variants in p53") is None

    # 3. Same-day LOW CTCAE draw (anemia 6.8 g/dL alongside normal 12.5 g/dL) reports the Grade 3 low value
    # and respects optional draw_ref_bounds for ULN-based analytes.
    hgb_audit = LabSeriesAudit(
        canonical_name="HEMOGLOBIN",
        unit_canonical="g/dL",
        merged_series_count=1,
        all_draws=[
            LabDraw(draw_date=date(2026, 2, 1), value_raw="12.5", value_num=12.5, unit_canonical="g/dL", raw_series_id="hgb"),
            LabDraw(draw_date=date(2026, 2, 1), value_raw="6.8", value_num=6.8, unit_canonical="g/dL", abnormal_flag="LL", raw_series_id="hgb"),
        ],
        by_year={
            "2026": LabWindowStats(
                min_val=6.8,
                max_val=12.5,
                count=2,
                all_normal=False,
                dates=[date(2026, 2, 1), date(2026, 2, 1)],
            )
        },
    )
    alt_audit = LabSeriesAudit(
        canonical_name="ALT",
        unit_canonical="U/L",
        merged_series_count=1,
        all_draws=[
            LabDraw(draw_date=date(2026, 2, 1), value_raw="160", value_num=160.0, unit_canonical="U/L", raw_series_id="alt"),
        ],
        by_year={
            "2026": LabWindowStats(
                min_val=160.0,
                max_val=160.0,
                count=1,
                all_normal=False,
                dates=[date(2026, 2, 1)],
            )
        },
    )
    ledger = _build_minimal_legacy_ledger().model_copy(
        update={
            "lab_audits": [hgb_audit, alt_audit],
            "oncokb_enabled": True,
        }
    )
    rows_default, _, _ = _build_ctcae_and_organ_function_summary(ledger)
    ctcae_row = next(r for r in rows_default if r["parameter"] == "Highest CTCAE Lab Grades")
    assert "6.8 g/dL" in ctcae_row["value"]
    assert "12.5 g/dL" not in ctcae_row["value"]

    # Custom high ULN (100 U/L) keeps ALT 160 U/L at Grade 1 (1.6x ULN) rather than default Grade 2 (4x 40 U/L)
    ref_bounds = {(date(2026, 2, 1), "alt"): (0.0, 100.0)}
    rows_bounded, _, _ = _build_ctcae_and_organ_function_summary(
        ledger,
        draw_ref_bounds=ref_bounds,
    )
    ctcae_bounded = next(r for r in rows_bounded if r["parameter"] == "Highest CTCAE Lab Grades")
    assert "ALT Grade 1" in ctcae_bounded["value"]

    # 4. When oncokb_enabled=True, both Channel A and Channel B render the mandatory OncoKB terms URL
    draft = render_draft_deliverables(ledger, tmp_path / "run_oncokb_banner", figure_dpi=80, draw_ref_bounds=ref_bounds)
    assert "https://www.oncokb.org/terms" in draft.channel_texts["A"]
    assert "https://www.oncokb.org/terms" in draft.channel_texts["B"]
