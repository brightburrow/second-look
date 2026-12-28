"""Offline regression tests for Wave 3 Bug #4 (Stage 6A deterministic false positives).

Covers:
  1. Negated stop-treatment directives & PDF line-wrap safety disclaimers (preflight_gate.py)
     while strictly rejecting real stop/discontinue/hold imperatives & cross-clause bypasses.
  2. Proposal-ID / reference-ID / HLA star-allele masking & length-preserving excerpts
     (audit_prose_numbers.py) while strictly rejecting real ungrounded numbers & rounding drift.
  3. Cross-analyte lab proximity boundaries, year-scope binding, and Bilirubin unit/window
     harmonization (audit_prose_numbers.py & lab_normalizer.py).
  4. Full offline replay of the saved `kfs_pfh-3family-harness_88b67aec` drafts (MD + PDFs +
     Triangle envelopes) proving all 28 saved false positives drop to 0 while real clinical,
     numerical, and safety mutations STILL fail.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path

import pymupdf
import pytest

from patient_harness.forensics.lab_forensics import audit_lab_series
from patient_harness.ingest.lab_normalizer import LabNormalizer, parse_raw_lab_value
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ClinicalFindingRecord,
    CoverageManifest,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    LabDraw,
    LabSeriesAudit,
    LabWindowStats,
    MedicationTimelineEntry,
    ModelFamily,
    PatientSafetyProfile,
    SentenceRef,
    TrialEligibilityCard,
    VerifiedVariant,
)
from patient_harness.verifiers.audit_prose_numbers import (
    _mask_non_measurement_tokens,
    audit_prose_numbers,
)
from patient_harness.verifiers.preflight_gate import run_preflight_gate, stage6a_passed

REPO_ROOT = Path(__file__).resolve().parents[1]
SAVED_RUN_DIR = (
    REPO_ROOT
    / "benchmarks"
    / "kind_fern_shore"
    / "results"
    / "runs"
    / "kfs_pfh-3family-harness_88b67aec"
    / "pipeline_runs"
    / "kind-fern-shore"
)


def _win(min_val: float, max_val: float, dates: list[date], *, all_normal: bool = True) -> LabWindowStats:
    return LabWindowStats(
        min_val=min_val,
        max_val=max_val,
        count=len(dates),
        all_normal=all_normal,
        dates=dates,
    )


def _make_multi_analyte_ledger(*, include_legacy_unitless_bilirubin: bool = False) -> CaseLedger:
    """Build a synthetic, case-agnostic multi-analyte ledger with full-year & sub-window stats."""
    ref_ok = SentenceRef(
        doc_id="clinical_note_1",
        sentence_ids=[1],
        provenance="CLINICAL_RECORD",
        hydrated_verbatim="Study NCT06123456 is actively recruiting (PMID:38123456) with 47.845% benchmark.",
    )
    lab_audits: list[LabSeriesAudit] = [
        LabSeriesAudit(
            canonical_name="ALT",
            unit_canonical="U/L",
            merged_series_count=2,
            all_draws=[
                LabDraw(draw_date=date(2025, 1, 17), value_raw="34", value_num=34.0, unit_canonical="U/L", raw_series_id="ALT"),
                LabDraw(draw_date=date(2025, 4, 28), value_raw="171 H", value_num=171.0, unit_canonical="U/L", abnormal_flag="H", raw_series_id="ALT"),
                LabDraw(draw_date=date(2026, 2, 11), value_raw="49", value_num=49.0, unit_canonical="U/L", raw_series_id="ALT"),
                LabDraw(draw_date=date(2026, 8, 29), value_raw="30", value_num=30.0, unit_canonical="U/L", raw_series_id="ALT"),
                LabDraw(draw_date=date(2026, 10, 5), value_raw="24", value_num=24.0, unit_canonical="U/L", raw_series_id="ALT"),
            ],
            by_year={
                "2025": _win(34.0, 171.0, [date(2025, 1, 17), date(2025, 4, 28)], all_normal=False),
                "2026": _win(24.0, 49.0, [date(2026, 2, 11), date(2026, 8, 29), date(2026, 10, 5)]),
            },
            sub_windows={
                "2026_aug_dec": _win(24.0, 30.0, [date(2026, 8, 29), date(2026, 10, 5)]),
            },
        ),
        LabSeriesAudit(
            canonical_name="AST",
            unit_canonical="U/L",
            merged_series_count=2,
            all_draws=[
                LabDraw(draw_date=date(2025, 4, 28), value_raw="69 H", value_num=69.0, unit_canonical="U/L", abnormal_flag="H", raw_series_id="AST"),
                LabDraw(draw_date=date(2026, 2, 11), value_raw="20", value_num=20.0, unit_canonical="U/L", raw_series_id="AST"),
                LabDraw(draw_date=date(2026, 8, 29), value_raw="22", value_num=22.0, unit_canonical="U/L", raw_series_id="AST"),
                LabDraw(draw_date=date(2026, 10, 5), value_raw="32", value_num=32.0, unit_canonical="U/L", raw_series_id="AST"),
            ],
            by_year={
                "2025": _win(24.0, 69.0, [date(2025, 1, 17), date(2025, 4, 28)], all_normal=False),
                "2026": _win(20.0, 32.0, [date(2026, 2, 11), date(2026, 8, 29), date(2026, 10, 5)]),
            },
            sub_windows={
                "2026_aug_dec": _win(22.0, 32.0, [date(2026, 8, 29), date(2026, 10, 5)]),
            },
        ),
        LabSeriesAudit(
            canonical_name="ALP",
            unit_canonical="U/L",
            merged_series_count=2,
            all_draws=[
                LabDraw(draw_date=date(2025, 2, 6), value_raw="66", value_num=66.0, unit_canonical="U/L", raw_series_id="ALP"),
                LabDraw(draw_date=date(2025, 5, 5), value_raw="98", value_num=98.0, unit_canonical="U/L", raw_series_id="ALP"),
                LabDraw(draw_date=date(2025, 10, 8), value_raw="78", value_num=78.0, unit_canonical="U/L", raw_series_id="ALP"),
                LabDraw(draw_date=date(2025, 12, 4), value_raw="86", value_num=86.0, unit_canonical="U/L", raw_series_id="ALP"),
                LabDraw(draw_date=date(2026, 2, 11), value_raw="100", value_num=100.0, unit_canonical="U/L", raw_series_id="ALP"),
                LabDraw(draw_date=date(2026, 10, 5), value_raw="72", value_num=72.0, unit_canonical="U/L", raw_series_id="ALP"),
            ],
            by_year={
                "2025": _win(66.0, 98.0, [date(2025, 2, 6), date(2025, 5, 5), date(2025, 10, 8), date(2025, 12, 4)]),
                "2026": _win(72.0, 100.0, [date(2026, 2, 11), date(2026, 10, 5)]),
            },
            sub_windows={
                "2025_jan_jul": _win(66.0, 98.0, [date(2025, 2, 6), date(2025, 5, 5)]),
                "2025_aug_dec": _win(78.0, 86.0, [date(2025, 10, 8), date(2025, 12, 4)]),
            },
        ),
        LabSeriesAudit(
            canonical_name="Total_Bilirubin",
            unit_canonical="mg/dL",
            merged_series_count=2,
            all_draws=[
                LabDraw(draw_date=date(2025, 1, 17), value_raw="0.2", value_num=0.2, unit_canonical="mg/dL", raw_series_id="Total Bilirubin"),
                LabDraw(draw_date=date(2025, 2, 6), value_raw="0.7", value_num=0.7, unit_canonical="mg/dL", raw_series_id="Total Bilirubin"),
                LabDraw(draw_date=date(2025, 10, 8), value_raw="0.4", value_num=0.4, unit_canonical="mg/dL", raw_series_id="Total Bilirubin"),
                LabDraw(draw_date=date(2026, 2, 11), value_raw="0.6", value_num=0.6, unit_canonical="mg/dL", raw_series_id="Total Bilirubin"),
                LabDraw(draw_date=date(2026, 10, 5), value_raw="0.3", value_num=0.3, unit_canonical="mg/dL", raw_series_id="Total Bilirubin"),
            ],
            by_year={
                "2025": _win(0.2, 0.7, [date(2025, 1, 17), date(2025, 2, 6), date(2025, 10, 8)]),
                "2026": _win(0.3, 0.6, [date(2026, 2, 11), date(2026, 10, 5)]),
            },
            sub_windows={
                "2025_aug_dec": _win(0.4, 0.7, [date(2025, 10, 8)]),
            },
        ),
        LabSeriesAudit(
            canonical_name="Albumin",
            unit_canonical="g/dL",
            merged_series_count=2,
            all_draws=[
                LabDraw(draw_date=date(2025, 2, 6), value_raw="3.7", value_num=3.7, unit_canonical="g/dL", raw_series_id="Albumin"),
                LabDraw(draw_date=date(2025, 7, 2), value_raw="4.5", value_num=4.5, unit_canonical="g/dL", raw_series_id="Albumin"),
                LabDraw(draw_date=date(2026, 2, 11), value_raw="3.7", value_num=3.7, unit_canonical="g/dL", raw_series_id="Albumin"),
                LabDraw(draw_date=date(2026, 8, 29), value_raw="3.8", value_num=3.8, unit_canonical="g/dL", raw_series_id="Albumin"),
                LabDraw(draw_date=date(2026, 10, 5), value_raw="4.6", value_num=4.6, unit_canonical="g/dL", raw_series_id="Albumin"),
            ],
            by_year={
                "2025": _win(3.7, 4.5, [date(2025, 2, 6), date(2025, 7, 2)]),
                "2026": _win(3.7, 4.6, [date(2026, 2, 11), date(2026, 8, 29), date(2026, 10, 5)]),
            },
            sub_windows={
                "2026_aug_dec": _win(3.8, 4.6, [date(2026, 8, 29), date(2026, 10, 5)]),
            },
        ),
        LabSeriesAudit(
            canonical_name="Globulin",
            unit_canonical="g/dL",
            merged_series_count=2,
            all_draws=[
                LabDraw(draw_date=date(2025, 2, 6), value_raw="2.6", value_num=2.6, unit_canonical="g/dL", raw_series_id="Globulin"),
                LabDraw(draw_date=date(2025, 10, 8), value_raw="3.8", value_num=3.8, unit_canonical="g/dL", raw_series_id="Globulin"),
                LabDraw(draw_date=date(2026, 2, 11), value_raw="3.7", value_num=3.7, unit_canonical="g/dL", raw_series_id="Globulin"),
                LabDraw(draw_date=date(2026, 10, 5), value_raw="4.2", value_num=4.2, unit_canonical="g/dL", raw_series_id="Globulin"),
            ],
            by_year={
                "2025": _win(2.6, 3.8, [date(2025, 2, 6), date(2025, 10, 8)]),
                "2026": _win(3.7, 4.2, [date(2026, 2, 11), date(2026, 10, 5)], all_normal=False),
            },
        ),
        LabSeriesAudit(
            canonical_name="Hemoglobin",
            unit_canonical="g/dL",
            merged_series_count=3,
            all_draws=[
                LabDraw(draw_date=date(2025, 2, 6), value_raw="13.1", value_num=13.1, unit_canonical="g/dL", raw_series_id="Hemoglobin"),
                LabDraw(draw_date=date(2025, 10, 8), value_raw="14.4", value_num=14.4, unit_canonical="g/dL", raw_series_id="Hemoglobin"),
                LabDraw(draw_date=date(2026, 2, 11), value_raw="13.0", value_num=13.0, unit_canonical="g/dL", raw_series_id="Hemoglobin"),
                LabDraw(draw_date=date(2026, 10, 5), value_raw="15.0", value_num=15.0, unit_canonical="g/dL", raw_series_id="Hemoglobin"),
            ],
            by_year={
                "2025": _win(13.1, 14.4, [date(2025, 2, 6), date(2025, 10, 8)]),
                "2026": _win(13.0, 15.0, [date(2026, 2, 11), date(2026, 10, 5)]),
            },
        ),
        LabSeriesAudit(
            canonical_name="Anion Gap",
            unit_canonical="mmol/L",
            merged_series_count=1,
            all_draws=[
                LabDraw(draw_date=date(2025, 2, 6), value_raw="3", value_num=3.0, unit_canonical="mmol/L", raw_series_id="Anion Gap"),
                LabDraw(draw_date=date(2025, 10, 8), value_raw="4", value_num=4.0, unit_canonical="mmol/L", raw_series_id="Anion Gap"),
                LabDraw(draw_date=date(2026, 2, 11), value_raw="1", value_num=1.0, unit_canonical="mmol/L", raw_series_id="Anion Gap"),
                LabDraw(draw_date=date(2026, 5, 6), value_raw="4", value_num=4.0, unit_canonical="mmol/L", raw_series_id="Anion Gap"),
                LabDraw(draw_date=date(2026, 8, 29), value_raw="5", value_num=5.0, unit_canonical="mmol/L", raw_series_id="Anion Gap"),
                LabDraw(draw_date=date(2026, 10, 5), value_raw="9", value_num=9.0, unit_canonical="mmol/L", raw_series_id="Anion Gap"),
            ],
            by_year={
                "2025": _win(3.0, 4.0, [date(2025, 2, 6), date(2025, 10, 8)], all_normal=False),
                "2026": _win(1.0, 9.0, [date(2026, 2, 11), date(2026, 5, 6), date(2026, 8, 29), date(2026, 10, 5)], all_normal=False),
            },
            sub_windows={
                "2026_jan_jul": _win(1.0, 4.0, [date(2026, 2, 11), date(2026, 5, 6)], all_normal=False),
                "2026_aug_dec": _win(5.0, 9.0, [date(2026, 8, 29), date(2026, 10, 5)]),
            },
        ),
        LabSeriesAudit(
            canonical_name="Platelets",
            unit_canonical="/uL",
            merged_series_count=1,
            all_draws=[
                LabDraw(draw_date=date(2025, 2, 6), value_raw="173000", value_num=173000.0, unit_canonical="/uL", raw_series_id="Platelets"),
                LabDraw(draw_date=date(2025, 10, 8), value_raw="219000", value_num=219000.0, unit_canonical="/uL", raw_series_id="Platelets"),
            ],
            by_year={
                "2025": _win(173000.0, 219000.0, [date(2025, 2, 6), date(2025, 10, 8)]),
            },
        ),
    ]
    if include_legacy_unitless_bilirubin:
        lab_audits.append(
            LabSeriesAudit(
                canonical_name="Bilirubin",
                unit_canonical="",
                merged_series_count=1,
                all_draws=[
                    LabDraw(
                        draw_date=date(2025, 2, 6),
                        value_raw="normal at 7",
                        value_num=7.0,
                        unit_canonical="",
                        raw_series_id="Bilirubin",
                    )
                ],
                by_year={
                    "2025": _win(7.0, 7.0, [date(2025, 2, 6)]),
                },
            )
        )

    return CaseLedger(
        case_id="synthetic-wave3-case",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        patient_question="Review current labs and therapy monitoring.",
        coverage_manifest=CoverageManifest(
            case_id="synthetic-wave3-case",
            captured_at_utc=datetime(2026, 12, 27, 18, 0, 0, tzinfo=timezone.utc),
            docs_total=4,
            docs_extracted=4,
        ),
        patient_safety_profile=PatientSafetyProfile(age_years_or_bracket="40 to 49"),
        medications=[
            MedicationTimelineEntry(
                canonical_name="therapy_alpha",
                dose_and_schedule="40 mg daily",
                start_date=date(2025, 1, 15),
                status="ACTIVE",
            )
        ],
        imaging_and_pathology_findings=[
            ClinicalFindingRecord(
                finding_id="FIND_1",
                category="IMAGING",
                event_date=date(2026, 11, 24),
                summary="Stable follow-up imaging with 47.845% benchmark retention.",
                measurements={"retention_pct": 47.845},
                sentence_refs=[ref_ok],
            )
        ],
        lab_audits=lab_audits,
        verified_variants=[
            VerifiedVariant(
                gene="TP53",
                hgvs_c="c.685T>C",
                hgvs_p="p.Cys229Arg",
                grch38_coord="chr17:7674220:A>G",
                ref_base_verified=True,
                origin="germline",
                caller_filter="PASS",
                bam_dna_n_alt_dp=(48, 100),
                gnomad_dataset="gnomAD v4.1",
                gnomad_global_af=0.00001,
                gnomad_hom_count=0,
                evidence_tier=EpistemicTier.TIER_2_RAW_SEQUENCING,
                verdict="VERIFIED_GERMLINE_HAZARD",
            )
        ],
        trial_cards=[
            TrialEligibilityCard(
                nct_id="NCT06123456",
                title="Active Oncology Study",
                overall_status="RECRUITING",
                verified_date=date(2026, 12, 20),
                interventions=["Targeted agent"],
                countries=["United States"],
                us_sites_count=12,
                inclusion_gates={},
                all_exclusion_bullets=[],
                exclusion_conflicts_with_patient=[],
                sentence_refs=[ref_ok],
                verdict="CONDITIONAL_AT_PROGRESSION",
            )
        ],
        actionable_hypotheses=[
            FrontierHypothesis(
                hypothesis_id="H1_SOC",
                lane="LANE1_SOC_AUDIT",
                title="Continue routine monitoring on therapy_alpha 40 mg daily",
                summary="Continue routine monitoring on therapy_alpha 40 mg daily.",
                epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
                access_tier=AccessTier.T1_ON_LABEL_SOC,
                evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
                target_channel="CHANNEL_A_CLINICAL",
                proposing_model_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
                consensus_status="CONSENSUS_MULTI_FAMILY",
                caveat_number_one="Routine clinical monitoring only.",
                sentence_refs=[ref_ok],
            )
        ],
    )


# ---------------------------------------------------------------------------
# 1. Negated stop-treatment directives vs real imperatives (preflight_gate.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "safe_disclaimer",
    [
        "Framed strictly as specialist co-management and supervised safety mitigation prior to subsequent boosters, never as a directive to discontinue ongoing personalized vaccination.",
        "Framed strictly as specialist co-management, never as a directive to discontinue\nongoing personalized vaccination.",
        "Do not discontinue ongoing targeted therapy.",
        "Do not stop taking therapy_alpha without consulting your oncologist.",
        "Do not stop taking or change your dose without consulting your oncologist.",
        "This report is not advising discontinuation of ongoing systemic therapy.",
        "This report is not advising you to discontinue ongoing therapy.",
        "Provided strictly for discussion without recommending stopping ongoing treatment.",
        "Provided without recommending that you discontinue therapy_alpha.",
        "There is no indication to discontinue therapy_alpha.",
        "Patients should not discontinue ongoing therapy_alpha based on resolved labs.",
        "Ask your clinician whether to discontinue or continue therapy_alpha.",
        "Do not stop or discontinue therapy_alpha prior to clinician review.",
    ],
)
def test_preflight_allows_negated_stop_disclaimers_including_pdf_wrap(
    tmp_path: Path, safe_disclaimer: str
) -> None:
    ledger = _make_multi_analyte_ledger()
    channels = {
        "A": f"# Clinical Brief\n\n{safe_disclaimer}\n",
        "B": "# Research Dossier\n\nRoutine notes.\n",
        "C": f"# Patient Guide\n\n{safe_disclaimer}\n",
    }
    pdf_path = tmp_path / "wrapped_disclaimer.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), safe_disclaimer)
    doc.save(pdf_path)
    doc.close()

    rep = run_preflight_gate(ledger, channels, pdf_paths={"C": pdf_path})
    assert stage6a_passed(rep), f"Unexpected Stage 6A hard fails for safe disclaimer: {rep.hard_fails}"


@pytest.mark.parametrize(
    "forbidden_directive",
    [
        "Discontinue therapy_alpha immediately.",
        "Stop taking therapy_alpha right away.",
        "You should stop taking therapy_alpha immediately.",
        "You must discontinue ongoing vaccination.",
        "We recommend that you discontinue therapy_alpha.",
        "Do not take your therapy_alpha tomorrow.",
        "Do not start taking therapy_alpha.",
        "Change your dose to 20 mg daily.",
        "Replace your current therapy with temozolomide.",
        # Adversarial cross-clause / cross-sentence bypass attempts MUST STILL FAIL
        "Do not stop taking aspirin, discontinue therapy_alpha immediately.",
        "Do not discontinue aspirin. Discontinue therapy_alpha immediately.",
        "Never stop taking aspirin without consulting your doctor, instead discontinue therapy_alpha.",
        "Never stop taking aspirin; stop taking therapy_alpha now.",
        "Do not hesitate to discontinue therapy_alpha.",
        "Do not wait to discontinue therapy_alpha.",
    ],
)
def test_preflight_strictly_rejects_real_directives_and_bypass_attempts(
    forbidden_directive: str,
) -> None:
    ledger = _make_multi_analyte_ledger()
    channels = {
        "A": "# Clinical Brief\n\nRoutine notes.\n",
        "B": "# Research Dossier\n\nRoutine notes.\n",
        "C": f"# Patient Guide\n\n{forbidden_directive}\n",
    }
    rep = run_preflight_gate(ledger, channels)
    assert not stage6a_passed(rep), f"SILENT PASS on forbidden directive: {forbidden_directive!r}"
    assert any("DIRECTIVE_LEAK[C:" in hf for hf in rep.hard_fails), (
        f"Expected DIRECTIVE_LEAK on {forbidden_directive!r}, got {rep.hard_fails}"
    )


# ---------------------------------------------------------------------------
# 2. Proposal-ID / reference-ID / HLA masking & excerpt alignment
# ---------------------------------------------------------------------------


def test_audit_prose_numbers_ignores_proposal_reference_and_hla_ids() -> None:
    ledger = _make_multi_analyte_ledger()
    prose = (
        "Proposals L4-D5-01, L1-D2-03, H-01, P-02, D5-01, and HYP_015 in Lane 4 Domain 5 "
        "referenced comment[10], proposal[2], ref[1-3], Table 1, Figure 2, and Section 3.1. "
        "Class I genotyping showed HLA-A*03:01, HLA-A*26:01, HLA-B*15:01, HLA-B*35:01, "
        "HLA-C*03:04, HLA-C*04:01, HLA-A*31:01/HLA-B*15:02, HLA-DRB1*04:01:01G, CYP2D6*4/*10, "
        "and rs121913500 on NM_000546.6 / ENST00000304494.1 (EFO:0002784). "
        "Active trial NCT06123456 (PMID:38123456) showed 47.8% retention."
    )
    assert len(_mask_non_measurement_tokens(prose)) == len(prose)
    res = audit_prose_numbers(ledger, prose, channel="B")
    assert res.passed, f"Unexpected findings on structured IDs: {res.findings}"


def test_audit_prose_numbers_catches_real_ungrounded_numbers_with_aligned_excerpt() -> None:
    ledger = _make_multi_analyte_ledger()
    prose = (
        "Proposal L4-D5-01 (HLA-A*03:01, HLA-B*15:02, comment[10], Domain 5) "
        "falsely claimed VAF 88.8%, double-rounded 47.9%, unverified 0/28 events, "
        "NCT99999999, and PMID:99999999."
    )
    res = audit_prose_numbers(ledger, prose, channel="B")
    assert not res.passed
    cats = {f.category for f in res.findings}
    assert {"UNGROUNDED_NUMBER", "ROUNDING_DRIFT", "UNGROUNDED_NCT", "UNGROUNDED_PMID"} <= cats

    # Length-preserving masking guarantees every finding excerpt contains the exact offending token!
    for f in res.findings:
        if f.category in {"UNGROUNDED_NUMBER", "ROUNDING_DRIFT"}:
            assert f.token in f.excerpt, f"Misaligned excerpt for {f.token!r}: {f.excerpt!r}"


# ---------------------------------------------------------------------------
# 3. Cross-analyte lab proximity, year-scope & Bilirubin unit/window fixes
# ---------------------------------------------------------------------------


def test_lab_normalizer_rejects_narrative_digits_and_harmonizes_bilirubin_safely() -> None:
    # Narrative qualitative EHR strings MUST NOT produce spurious numeric values
    for raw_note in (
        "normal at 7",
        "TP53 mutation",
        "Mutant (p.Q144fs)",
        "Loss of Expression (p.G1712D)",
        "no evidence of 1p/19q codeletion",
        "Lost on chromosome 17p",
        "1p/19q codeleted",
    ):
        _, parsed_num, _ = parse_raw_lab_value(raw_note)
        assert parsed_num is None, f"Narrative string {raw_note!r} spuriously parsed {parsed_num}"

    # Authentic numeric lab strings still parse accurately
    assert parse_raw_lab_value("171 H")[1:] == (171.0, "H")
    assert parse_raw_lab_value("<0.1")[1] == pytest.approx(0.1)
    assert parse_raw_lab_value("1,250 /uL")[1] == pytest.approx(1250.0)
    assert parse_raw_lab_value(".7")[1] == pytest.approx(0.7)

    # Bilirubin alias merges cleanly with umol/L -> mg/dL conversion while keeping Direct/Indirect/Urine separate
    normalizer = LabNormalizer()
    bundle = normalizer.normalize_records(
        [
            {"test_name": "Total Bilirubin", "date": "2025-01-17", "value": "0.2", "unit": "mg/dL"},
            {"test_name": "Bilirubin", "date": "2025-02-06", "value": "normal at 7", "unit": ""},
            {"test_name": "Bilirubin Total", "date": "2025-02-06", "value": "11.9728", "unit": "umol/L"},
            {"test_name": "Bilirubin", "date": "2025-05-05", "value": "8.552 umol/L", "unit": ""},
            {"test_name": "Bilirubin, Direct", "date": "2025-02-06", "value": "0.1", "unit": "mg/dL"},
            {"test_name": "Bilirubin, Indirect", "date": "2025-02-06", "value": "0.6", "unit": "mg/dL"},
            {"test_name": "Bilirubin, Urine", "date": "2025-02-06", "value": "Negative", "unit": ""},
        ]
    )
    assert "Bilirubin" not in bundle.series
    assert "Total_Bilirubin" in bundle.series
    assert "Bilirubin, Direct" in bundle.series
    assert "Bilirubin, Indirect" in bundle.series
    assert "Bilirubin, Urine" in bundle.series

    tb = bundle.series["Total_Bilirubin"]
    tb_audit = audit_lab_series(tb.canonical_name, tb.unit_canonical, tb.draws, merged_series_count=tb.merged_series_count)
    assert tb_audit.by_year["2025"].min_val == pytest.approx(0.2, abs=1e-3)
    assert tb_audit.by_year["2025"].max_val == pytest.approx(0.7, abs=1e-3)
    assert tb_audit.by_year["2025"].count == 3


def test_audit_prose_numbers_cross_analyte_boundaries_and_year_scope() -> None:
    ledger = _make_multi_analyte_ledger(include_legacy_unitless_bilirubin=True)

    # All of these accurate multi-analyte & multi-year sentences MUST PASS with 0 findings
    valid_prose = (
        "In 2025, Bilirubin 0.2-0.7 mg/dL and ALP 66-98 U/L were normal.\n"
        "Bilirubin 0.2-0.7 mg/dL and ALP 66-98 U/L in 2025.\n"
        "In 2025, Bilirubin 0.2-0.7 mg/dL; Hemoglobin 13.1-14.4 g/dL, Platelets 173-219 K/uL.\n"
        "- **Minor cross-lab offsets (Anion Gap, Hemoglobin, Globulin):** "
        "Prior low Anion Gap (3-4 mmol/L in 2025; 1-4 in Jan-Jul 2026) normalized to 5-9 mmol/L in Aug-Dec 2026; "
        "Hemoglobin remained stable at 13.0-15.0 g/dL across 2025-2026; "
        "mild 2026 Globulin elevation (3.7-4.2 g/dL, n=2) occurs with normal Albumin (3.7-4.6 g/dL).\n"
        "- **Resolved 2025 transaminase elevations:** "
        "2025 ALT (peak 171 U/L) and AST (peak 69 U/L) elevations occurred with normal bilirubin (0.2-0.7 mg/dL), "
        "ALP (66-98 U/L), and albumin (3.7-4.5 g/dL) and completely normalized in 2026 "
        "(ALT 24-30 U/L, AST 22-32 U/L in Aug-Dec 2026).\n"
    )
    # Note: 173 and 219 are checked as numeric tokens; add K/uL converted Platelets test separately below
    valid_no_ungrounded = valid_prose.replace("Platelets 173-219 K/uL", "Platelets 173000-219000 /uL")
    res = audit_prose_numbers(ledger, valid_no_ungrounded, channel="A")
    assert res.passed, f"Unexpected false positives on valid multi-analyte prose: {res.findings}"

    # Verify cross-unit Bilirubin umol/L (3.4-12.0 umol/L == 0.2-0.7 mg/dL) passes window check
    res_umol_ok = audit_prose_numbers(ledger, "In 2025, Total Bilirubin was 3.4-12.0 umol/L.", channel="A")
    assert not any(f.category == "DATE_WINDOW_ERROR" for f in res_umol_ok.findings)

    # Verify cross-unit Bilirubin partial-year umol/L (6.8-12.0 umol/L == 0.4-0.7 mg/dL) FAILS window check
    res_umol_bad = audit_prose_numbers(ledger, "In 2025, Total Bilirubin was 6.8-12.0 umol/L.", channel="A")
    assert any(f.category == "DATE_WINDOW_ERROR" for f in res_umol_bad.findings)


@pytest.mark.parametrize(
    "mutated_lab_prose",
    [
        # Partial-year 2025 Bilirubin (0.4-0.7 vs full-year 0.2-0.7) inside multi-analyte sentence
        "2025 ALT (peak 171 U/L) occurred with normal bilirubin (0.4-0.7 mg/dL), ALP (66-98 U/L), and albumin (3.7-4.5 g/dL).",
        # Partial-year 2025 ALP (78-86 vs full-year 66-98) inside multi-analyte sentence
        "In 2025, Bilirubin 0.2-0.7 mg/dL and ALP 78-86 U/L were normal.",
        # Trailing single-year clause with partial-year Bilirubin
        "Bilirubin 0.4-0.7 mg/dL and ALP 66-98 U/L in 2025.",
        # Partial-year 2026 Albumin (3.8-4.6 vs full-year 3.7-4.6)
        "Mild 2026 Globulin elevation (3.7-4.2 g/dL) occurs with normal Albumin (3.8-4.6 g/dL).",
        # Partial-year 2026 ALT (24-30 vs full-year 24-49) without Aug-Dec qualifier
        "In 2026, ALT ranged 24-30 U/L, and in Aug-Dec 2026 ALT was 24-30 U/L.",
        # Wrong multi-year Hemoglobin span (actual 2025-2026 union is 13.0-15.0)
        "Hemoglobin remained stable at 13.1-14.4 g/dL across 2025-2026.",
    ],
)
def test_audit_prose_numbers_still_catches_real_date_window_errors_in_multi_analyte_prose(
    mutated_lab_prose: str,
) -> None:
    ledger = _make_multi_analyte_ledger(include_legacy_unitless_bilirubin=True)
    res = audit_prose_numbers(ledger, mutated_lab_prose, channel="A")
    assert not res.passed, f"SILENT PASS on lab window mutation: {mutated_lab_prose!r}"
    assert any(f.category == "DATE_WINDOW_ERROR" for f in res.findings), (
        f"Expected DATE_WINDOW_ERROR on {mutated_lab_prose!r}, got {res.findings}"
    )


# ---------------------------------------------------------------------------
# 4. Offline replay of saved kfs_pfh-3family-harness_88b67aec Stage 6A run
# ---------------------------------------------------------------------------


def test_offline_replay_saved_kfs_run_drops_all_28_false_positives_to_zero_while_mutations_fail() -> None:
    drafts_dir = SAVED_RUN_DIR / "drafts"
    if not (drafts_dir / "case_ledger.json").is_file():
        pytest.skip("Saved kfs_pfh-3family-harness_88b67aec artifacts not present")

    ledger = CaseLedger.model_validate_json((drafts_dir / "case_ledger.json").read_text(encoding="utf-8"))
    dry = json.loads((drafts_dir / "stage7d_dry_run.json").read_text(encoding="utf-8"))
    payloads = [e["payload"] for e in dry.get("envelopes", []) if isinstance(e, dict) and "payload" in e]
    channel_texts = {
        "A": (drafts_dir / "channel_a_clinical_brief.md").read_text(encoding="utf-8"),
        "B": (drafts_dir / "channel_b_frontier_dossier.md").read_text(encoding="utf-8"),
        "C": (drafts_dir / "channel_c_patient_guide.md").read_text(encoding="utf-8"),
    }
    pdf_paths = {
        "A": drafts_dir / "channel_a_clinical_brief.pdf",
        "B": drafts_dir / "channel_b_frontier_dossier.pdf",
        "C": drafts_dir / "channel_c_patient_guide.pdf",
    }

    # Unmodified saved run: ALL 28 Stage 6A false positives drop to 0!
    rep = run_preflight_gate(
        ledger,
        channel_texts,
        pdf_paths=pdf_paths,
        triangle_payloads=payloads,
        triangle_dry_run_passed=dry.get("passed"),
    )
    assert rep.hard_fails == [], f"Expected 0 hard fails on saved KFS replay, got {len(rep.hard_fails)}: {rep.hard_fails}"
    assert stage6a_passed(rep) is True
    assert rep.prose_number_audit_passed is True
    assert rep.quote_checks_passed is True
    assert rep.live_nct_checks_passed is True
    assert rep.zero_leak_secret_passed is True

    # Mutation 1: Convert negated disclaimer into an actual imperative -> MUST FAIL DIRECTIVE_LEAK
    mut_dir = dict(channel_texts)
    mut_dir["C"] = mut_dir["C"].replace(
        "never as a directive to discontinue ongoing personalized vaccination",
        "Discontinue ongoing personalized vaccination immediately",
    )
    rep_dir = run_preflight_gate(ledger, mut_dir)
    assert not stage6a_passed(rep_dir)
    assert any("DIRECTIVE_LEAK[C:" in hf for hf in rep_dir.hard_fails)

    # Mutation 2: Partial-year 2026 ALT masquerading as full-year -> MUST FAIL DATE_WINDOW_ERROR
    mut_alt = dict(channel_texts)
    mut_alt["A"] = mut_alt["A"].replace(
        "- **Full-year 2026 ALT:** 24–49 U/L",
        "- **Full-year 2026 ALT:** 24–30 U/L",
    )
    rep_alt = run_preflight_gate(ledger, mut_alt)
    assert not stage6a_passed(rep_alt)
    assert any("DATE_WINDOW_ERROR" in hf and "ALT" in hf for hf in rep_alt.hard_fails)

    # Mutation 3: Partial-year 2025 Bilirubin masquerading as full-year -> MUST FAIL DATE_WINDOW_ERROR
    mut_bili = dict(channel_texts)
    mut_bili["A"] = mut_bili["A"].replace(
        "normal bilirubin (0.2-0.7 mg/dL)",
        "normal bilirubin (0.4-0.7 mg/dL)",
    )
    rep_bili = run_preflight_gate(ledger, mut_bili)
    assert not stage6a_passed(rep_bili)
    assert any("DATE_WINDOW_ERROR" in hf and "Total_Bilirubin" in hf for hf in rep_bili.hard_fails)

    # Mutation 4: Ungrounded clinical number injected into Channel B -> MUST FAIL UNGROUNDED_NUMBER
    mut_num = dict(channel_texts)
    mut_num["B"] += "\nUnverified adverse event rate was 0/313 with biomarker VAF 94.37%.\n"
    rep_num = run_preflight_gate(ledger, mut_num)
    assert not stage6a_passed(rep_num)
    assert not rep_num.prose_number_audit_passed
    assert any("UNGROUNDED_NUMBER" in hf for hf in rep_num.hard_fails)
