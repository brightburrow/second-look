"""Regression tests for all confirmed Phase 1 audit bugs in Forensics, Gates, Grounding, Builders, Submitter & Templates.

Covers #11 items 1-24, #9 item 31, and #8 items 1-3 + L1014 (strictly offline, NO_NETWORK=1).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest

from patient_harness.builders.figure_builder import (
    _extract_faers_rows,
    build_faers_volcano_figure,
    build_lab_trajectory_figure,
)
from patient_harness.builders.render_deliverables import (
    _clean_num,
    _md_table_cell,
    _pdf_safe_text,
    _prepare_template_context,
    _safe_half_up,
    render_draft_deliverables,
    render_markdown_to_pdf,
    seal_verified_deliverables,
    verify_bibtex_metadata,
    verify_sha256sums,
)
from patient_harness.forensics.lab_forensics import (
    DEFAULT_RED_FLAG_CONFIG,
    _coerce_optional_float,
    _is_draw_normal,
    _keyword_is_negated,
    audit_medications_against_lab_peaks,
    compute_window_stats,
    detect_analytical_lab_offsets,
    harmonize_raw_lab_series,
    index_immunomonitoring_assays,
    load_forensics_config,
    run_acute_red_flag_triage,
)
from patient_harness.forensics.local_omics_forensics import (
    CnvExpressionInput,
    VaccinePeptideCandidate,
    VariantAuditCandidate,
    _resolve_live_uniprot_sequence,
    audit_cnv_against_rna_expression,
    audit_vaccine_peptides_against_uniprot,
    audit_variant_candidate,
    candidate_from_vcf_record,
)
from patient_harness.gates.artifact_forensics import (
    audit_zero_ae_claim,
    detect_almanac_shared_control_offset,
    detect_mipe_potency_drift,
    detect_ncats_negative_baseline,
    detect_pgp_bcrp_efflux_cliff,
)
from patient_harness.gates.pharmacology_gate import (
    check_patient_safety_collisions,
    compute_0atp_occupancy_upper_bound,
    compute_cheng_prusoff_atp_shift,
    compute_intra_platform_selectivity,
    compute_unbound_from_total_um,
    evaluate_biologic_mab_adc_gate,
    evaluate_small_molecule_gate,
    evaluate_vaccine_or_cell_therapy_gate,
)
from patient_harness.grounding.bibtex_builder import (
    BibEntry,
    BibTeXBuilder,
    _authors_match_strict,
    entry_from_crossref,
    entry_from_pubmed_esummary,
    parse_bibtex,
    render_bibtex,
)
from patient_harness.grounding.ontology_tables import (
    build_compact_ontology_context,
    lookup_glioma_biomarker,
    lookup_mondo,
)
from patient_harness.grounding.sentence_index import SentenceIndex
from patient_harness.ingest.genomics_archive_adapter import parse_vcf_text
from patient_harness.schemas.contracts import (
    AccessTier,
    CaseLedger,
    CasePolicyMode,
    ClinicalFindingRecord,
    CoverageManifest,
    Day1FalsificationPlan,
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    LabDraw,
    LabSeriesAudit,
    MedicationTimelineEntry,
    ModelFamily,
    PatientSafetyProfile,
    PharmacologyGateResult,
    PreflightReport,
    SentenceRef,
    TrialEligibilityCard,
)
from patient_harness.submitter.transactional_poster import (
    _build_client_key,
    run_triangle_dry_run,
    validate_single_sentence_quote,
    validate_triangle_endpoint,
)


def _audit(name: str, unit: str, draws: list[LabDraw]) -> LabSeriesAudit:
    return LabSeriesAudit(
        canonical_name=name,
        unit_canonical=unit,
        merged_series_count=1,
        by_year={},
        all_draws=draws,
    )


def _draw(d: date, val: float, unit: str, lab: str | None = None, sid: str = "s1") -> LabDraw:
    # Use model_construct for non-finite values so tests remain compatible with allow_inf_nan=False on LabDraw
    if not math.isfinite(val):
        return LabDraw.model_construct(
            draw_date=d,
            value_raw=str(val),
            value_num=val,
            unit_canonical=unit,
            performing_lab=lab,
            raw_series_id=sid,
        )
    return LabDraw(
        draw_date=d,
        value_raw=str(val),
        value_num=val,
        unit_canonical=unit,
        performing_lab=lab,
        raw_series_id=sid,
    )


def _minimal_ledger(**overrides: Any) -> CaseLedger:
    base: dict[str, Any] = {
        "case_id": "test-debug-case",
        "policy_mode": CasePolicyMode.PRIVATE_CASE,
        "patient_question": "What are the verified clinical findings?",
        "coverage_manifest": CoverageManifest(
            case_id="test-debug-case",
            captured_at_utc=datetime(2026, 6, 1, tzinfo=timezone.utc),
            docs_total=1,
            docs_extracted=1,
            tables_total=0,
            tables_downloaded=0,
        ),
        "patient_safety_profile": PatientSafetyProfile(
            age_years_or_bracket="40s",
            pregnancy_or_lactation_status="not_applicable",
        ),
    }
    base.update(overrides)
    return CaseLedger(**base)


# ---------------------------------------------------------------------------
# #11 Item 1 & Item 2: local_omics_forensics VCF liftover, AF/HOM, bool flag, ClinVar Rule 2 & 6
# ---------------------------------------------------------------------------


def test_item01_vcf_grch37_liftover_no_fabrication_and_somatic_af_not_gnomad() -> None:
    vcf_text = "\n".join(
        [
            "##fileformat=VCFv4.2",
            "##reference=GRCh37.fa",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTUMOR",
            # Known IDH1 interval in GRCh37: 2:209113113 -> GRCh38 chr2:208248389
            "2\t209113113\t.\tG\tA\t99\tPASS\tGENE=IDH1;HGVSC=c.394C>T;HGVSP=p.Arg132Cys;AF=0.92;HOM=0;CLINGEN_EXPERT_PANEL=false;ORIGIN=somatic\tGT:AD:DP:AF\t0/1:10,90:100:0.90",
            # Uncovered GRCh37 locus outside offline intervals -> must NOT fabricate chr12:9999999
            "12\t9999999\t.\tC\tT\t99\tPASS\tGENE=KRAS;HGVSC=c.35G>A;ORIGIN=somatic\tGT:AD:DP:AF\t0/1:80,20:100:0.20",
        ]
    )
    parsed = parse_vcf_text(vcf_text)
    idh1_cand = candidate_from_vcf_record(parsed.variants[0], ref_base_verified=True)
    assert idh1_cand.grch37_coord == "2:209113113:G>A"
    assert idh1_cand.grch38_coord == "chr2:208248389:G>A"
    assert idh1_cand.hgvs_c == "c.394C>T"
    assert idh1_cand.hgvs_p == "p.Arg132Cys"
    assert idh1_cand.gnomad_global_af is None
    assert idh1_cand.gnomad_hom_count is None
    assert idh1_cand.clingen_expert_panel is False
    vv_idh1, ruled_idh1, _ = audit_variant_candidate(idh1_cand)
    assert vv_idh1.verdict == "VERIFIED_ACTIONABLE"
    assert ruled_idh1 is None

    unlifted_cand = candidate_from_vcf_record(parsed.variants[1], ref_base_verified=True)
    assert unlifted_cand.grch38_coord.startswith("UNLIFTED_GRCh37:")
    assert unlifted_cand.ref_base_verified is False
    vv_un, ruled_un, _ = audit_variant_candidate(unlifted_cand)
    assert vv_un.verdict == "FALSE_POSITIVE_ARTIFACT"
    assert ruled_un is not None and ruled_un["reason_code"] == "REF_BASE_UNVERIFIED"


def test_item02_germline_clinvar_vus_conflicting_benign_and_cache_vid() -> None:
    base = dict(
        gene="TP53",
        hgvs_c="c.700T>A",
        grch38_coord="chr17:7674220:A>T",
        ref_base_verified=True,
        origin="germline",
        caller_filter="PASS",
    )
    # VUS & Conflicting classifications MUST NOT become VERIFIED_GERMLINE_HAZARD
    for sig in ("Uncertain significance", "Conflicting classifications of pathogenicity", "Not pathogenic"):
        vv, ruled, _ = audit_variant_candidate(VariantAuditCandidate(**base, clinvar_sig=sig))
        assert vv.verdict == "VUS_FRONTIER_CANDIDATE", f"Unexpected verdict for {sig!r}: {vv.verdict}"
        assert ruled is None

    # Non-expert-panel Benign -> BENIGN_OR_PARALOG_FILTERED
    vv_b, ruled_b, _ = audit_variant_candidate(
        VariantAuditCandidate(**base, clinvar_sig="Likely benign", clinvar_review_stars=1)
    )
    assert vv_b.verdict == "BENIGN_OR_PARALOG_FILTERED"
    assert ruled_b is not None and ruled_b["reason_code"] == "CLINVAR_BENIGN"

    # True Pathogenic -> VERIFIED_GERMLINE_HAZARD
    vv_p, ruled_p, _ = audit_variant_candidate(
        VariantAuditCandidate(**base, clinvar_sig="Pathogenic", clinvar_review_stars=2)
    )
    assert vv_p.verdict == "VERIFIED_GERMLINE_HAZARD"
    assert ruled_p is None

    # Rule 2 cache hit via hgvs_c populates clinvar_vid from cache
    ryr1_no_vid = VariantAuditCandidate(
        gene="RYR1",
        hgvs_c="c.6178G>T",
        grch38_coord="chr19:38492205:G>T",
        ref_base_verified=True,
        origin="germline",
        caller_filter="PASS",
        clinvar_vid=None,
    )
    vv_ryr1, _, _ = audit_variant_candidate(ryr1_no_vid)
    assert vv_ryr1.verdict == "FALSE_ALARM_CLEARANCE"
    assert vv_ryr1.clinvar_vid == "93279"


# ---------------------------------------------------------------------------
# #11 Items 3, 8, 9, 10, 17 & #9 Item 31: lab_forensics
# ---------------------------------------------------------------------------


def test_item03_calcium_si_units_bilirubin_umol_and_contrastive_negation() -> None:
    # Negation contrastive pivot fixes
    t_neg = "No midline shift or hydrocephalus."
    assert _keyword_is_negated(t_neg, t_neg.index("midline shift")) is True
    t_pos1 = "No prior scans available, new 6 mm midline shift and acute hemorrhage."
    assert _keyword_is_negated(t_pos1, t_pos1.index("midline shift")) is False
    t_pos2 = "No hemorrhage, but acute hydrocephalus."
    assert _keyword_is_negated(t_pos2, t_pos2.index("hydrocephalus")) is False

    # SI Calcium 3.5 mmol/L (~14.03 mg/dL >= 13.0) triggers CRITICAL_ELECTROLYTE; normal 2.35 mmol/L does not
    ca_high = _audit("Calcium", "mmol/L", [_draw(date(2026, 4, 1), 3.5, "mmol/L")])
    ca_norm = _audit("Calcium", "mmol/L", [_draw(date(2026, 4, 1), 2.35, "mmol/L")])
    plt_ok = _audit("Platelets", "x10^3/uL", [_draw(date(2026, 4, 1), 250.0, "x10^3/uL")])
    flags_high = run_acute_red_flag_triage(
        lab_audits={"Calcium": ca_high, "Platelets": plt_ok},
        radiology_texts=[("CT1", date(2026, 4, 1), t_pos1)],
    )
    cats_high = {f.category for f in flags_high}
    assert "CRITICAL_ELECTROLYTE" in cats_high
    assert "EMERGENT_RADIOLOGY" in cats_high
    assert "CRITICAL_HEMATOLOGY" not in cats_high  # 250 x10^3/uL = 250,000 /uL is normal!

    flags_norm = run_acute_red_flag_triage(lab_audits={"Calcium": ca_norm})
    assert all(f.category != "CRITICAL_ELECTROLYTE" for f in flags_norm)

    # Bilirubin 42.75 umol/L (~2.5 mg/dL >= 2.4) + ALT 150 U/L triggers HY_LAW_DILI; 10 umol/L (~0.58) does NOT
    alt_hi = _audit("ALT", "U/L", [_draw(date(2026, 4, 1), 150.0, "U/L")])
    bili_si_high = _audit("Total_Bilirubin", "umol/L", [_draw(date(2026, 4, 2), 42.75, "umol/L")])
    bili_si_norm = _audit("Total_Bilirubin", "umol/L", [_draw(date(2026, 4, 2), 10.0, "umol/L")])
    flags_hy = run_acute_red_flag_triage(lab_audits={"ALT": alt_hi, "Total_Bilirubin": bili_si_high})
    assert any(f.category == "HY_LAW_DILI" for f in flags_hy)
    flags_no_hy = run_acute_red_flag_triage(lab_audits={"ALT": alt_hi, "Total_Bilirubin": bili_si_norm})
    assert all(f.category != "HY_LAW_DILI" for f in flags_no_hy)


def test_item08_09_and_multiyear_all_normal_harmonization() -> None:
    # Mixed g/dL + g/L Hemoglobin merges into one g/dL series with scaled ref ranges & multi-year all_normal_<yr>
    raw_series = [
        {
            "name": "Hemoglobin series 1",
            "unit": "g/dL",
            "points": [
                {"at": "2024-05-10", "number": 13.8, "low": 12.0, "high": 16.0},
                {"at": "2026-05-10", "number": 14.2, "low": 12.0, "high": 16.0},
            ],
        },
        {
            "name": "Hemoglobin series 2",
            "unit": "g/L",
            "points": [
                {"at": "2025-05-10", "number": 140.0, "low": 120.0, "high": 160.0},
            ],
        },
    ]
    res = harmonize_raw_lab_series(raw_series)
    assert len(res) == 1
    hb = res[0]
    assert hb["name"] == "Hemoglobin"
    assert hb["unit"] == "g/dL"
    assert hb["all_normal_2024"] is True
    assert hb["all_normal_2025"] is True
    assert hb["all_normal_2026"] is True
    assert hb["full_year_2025"].startswith("14-14")

    # _is_draw_normal converts g/L Albumin, x10^3/uL ANC, K/uL Platelets, and maps A/G Ratio -> AG_Ratio
    alb_gl = _draw(date(2026, 1, 1), 42.0, "g/L")
    assert _is_draw_normal("Albumin", alb_gl) is True
    ag_low = _draw(date(2026, 1, 1), 0.5, "ratio")
    assert _is_draw_normal("A/G Ratio", ag_low) is False
    ag_ok = _draw(date(2026, 1, 1), 1.5, "ratio")
    assert _is_draw_normal("A/G Ratio", ag_ok) is True
    plt_k = _draw(date(2026, 1, 1), 250.0, "K/uL")
    assert _is_draw_normal("Platelets", plt_k) is True
    anc_k = _draw(date(2026, 1, 1), 2.5, "x10^3/uL")
    assert _is_draw_normal("Absolute Neutrophils", anc_k) is True
    # ANC 2.5 x10^3/uL (=2500 cells/uL) must NOT trigger CRITICAL_HEMATOLOGY!
    anc_audit = _audit("ANC", "x10^3/uL", [anc_k])
    assert all(f.category != "CRITICAL_HEMATOLOGY" for f in run_acute_red_flag_triage(lab_audits={"ANC": anc_audit}))


def test_item10_load_forensics_config_reads_yaml_thresholds(tmp_path: Path) -> None:
    cfg_file = tmp_path / "custom_forensics.yaml"
    cfg_file.write_text(
        "acute_red_flag_thresholds:\n"
        "  platelets_critical_low_per_ul: 25000\n"
        "  potassium_critical_low_mmol_l: 2.6\n"
        "  severe_transaminitis_uln_multiplier: 8.0\n"
        "  ast_uln_u_l: 35.0\n"
        "  alt_uln_u_l: 45.0\n"
        "  hys_law_window_days: 10\n",
        encoding="utf-8",
    )
    _, rf_cfg = load_forensics_config(cfg_file)
    assert rf_cfg["platelets_critical_low_per_ul"] == 25000.0
    assert rf_cfg["potassium_critical_low_mmol_l"] == 2.6
    assert rf_cfg["severe_transaminitis_uln_multiplier"] == 8.0
    assert rf_cfg["ast_uln_u_l"] == 35.0
    assert rf_cfg["alt_uln_u_l"] == 45.0
    assert rf_cfg["hys_law_window_days"] == 10

    # Repository oncology_multiomic.yaml values load accurately (20k / 2.5)
    _, repo_rf = load_forensics_config()
    assert repo_rf["platelets_critical_low_per_ul"] == 20000.0
    assert repo_rf["potassium_critical_low_mmol_l"] == 2.5
    assert DEFAULT_RED_FLAG_CONFIG["platelets_critical_low_per_ul"] == 50000.0
    assert DEFAULT_RED_FLAG_CONFIG["potassium_critical_low_mmol_l"] == 2.8


def test_item17_lab_forensics_nonfinite_unordered_restart_globulin_gl_and_slash_dates() -> None:
    assert _coerce_optional_float(float("nan")) is None
    assert _coerce_optional_float(float("inf")) is None
    assert _coerce_optional_float(True) is None

    # compute_window_stats ignores non-finite values safely
    draws = [
        _draw(date(2026, 2, 1), float("nan"), "U/L"),
        _draw(date(2026, 2, 2), 30.0, "U/L"),
    ]
    ws = compute_window_stats("ALT", draws)
    assert ws is not None and ws.count == 1 and ws.min_val == 30.0 and ws.max_val == 30.0

    # Unordered restart < hold is caught
    med = MedicationTimelineEntry(
        canonical_name="Vorasidenib",
        dose_and_schedule="40 mg QD",
        status="ACTIVE",
        start_date=date(2026, 1, 1),
        hold_dates=[date(2026, 4, 1)],
        restart_dates=[date(2026, 3, 1)],
    )
    alt_audit = _audit("ALT", "U/L", [_draw(date(2026, 3, 25), 180.0, "U/L")])
    m_audits = audit_medications_against_lab_peaks([med], {"ALT": alt_audit})
    assert any("precedes hold date" in d for d in m_audits[0].discrepancies)

    # Valid 2-cycle hold/restart timeline (cycle #1 restarted Feb, cycle #2 open Apr) has ZERO false discrepancy
    med_2cycle = MedicationTimelineEntry(
        canonical_name="Vorasidenib",
        dose_and_schedule="40 mg QD",
        status="HELD",
        start_date=date(2025, 1, 1),
        hold_dates=[date(2025, 1, 10), date(2025, 4, 10)],
        restart_dates=[date(2025, 2, 10)],
    )
    alt_2cycle = _audit("ALT", "U/L", [_draw(date(2025, 4, 8), 180.0, "U/L")])
    m_audits_2c = audit_medications_against_lab_peaks([med_2cycle], {"ALT": alt_2cycle})
    assert m_audits_2c[0].discrepancies == []

    # Globulin g/L -> g/dL normalization in detect_analytical_lab_offsets + flag deduplication
    alb_audit = _audit(
        "Albumin",
        "g/dL",
        [
            _draw(date(2026, 1, 1), 4.5, "g/dL", "LabA"),
            _draw(date(2026, 1, 5), 3.8, "g/dL", "LabB"),
        ],
    )
    glob_audit = _audit(
        "Globulin",
        "g/dL",
        [
            _draw(date(2026, 1, 1), 26.0, "g/L", "LabA"),
            _draw(date(2026, 1, 5), 3.3, "g/dL", "LabB"),
        ],
    )
    lab_map = {"Albumin": alb_audit, "Globulin": glob_audit}
    off1 = detect_analytical_lab_offsets(lab_map)
    assert len(off1) == 1
    assert off1[0].max_globulin_inverse_delta_g_dl == pytest.approx(0.7, abs=1e-4)
    # Re-running does not duplicate analytical_offset_flags
    detect_analytical_lab_offsets(lab_map)
    assert len(alb_audit.analytical_offset_flags) == 1
    assert len(glob_audit.analytical_offset_flags) == 1

    # Immunomonitoring slash date & ISO timestamp
    assays = index_immunomonitoring_assays(
        [
            {"assay_date": "05/12/2026", "assay_name": "ELISpot", "target_peptide": "IDH1", "t_cell_subset": "CD4+", "stimulation_index": 3.5},
            {"assay_date": "2026-05-15T14:30:00", "assay_name": "ELISpot", "target_peptide": "IDH1", "t_cell_subset": "CD8+", "stimulation_index": 4.0},
        ]
    )
    assert len(assays) == 2
    assert assays[0].assay_date == date(2026, 5, 12)
    assert assays[1].assay_date == date(2026, 5, 15)


# ---------------------------------------------------------------------------
# #11 Items 4, 11, 18: artifact_forensics
# ---------------------------------------------------------------------------


def test_items_04_11_18_artifact_forensics_fixes() -> None:
    # Item 4: cross-row & reverse-order comma 0/N bypass blocked; decimal 10.0/30 blocked; actual_cohort_n=0 safe
    cross_row = audit_zero_ae_claim(
        event_name="Severe hepatotoxicity",
        claimed_zero=True,
        source_text="In N=30 patients: Severe hepatotoxicity occurred in 8/30 (26.7%). Seizure occurred in 0/30 (0%).",
        claimed_denominator_n=30,
        actual_cohort_n=30,
    )
    assert cross_row.compliant is False

    reverse_comma = audit_zero_ae_claim(
        event_name="Severe hepatotoxicity",
        claimed_zero=True,
        source_text="In N=30 patients: Seizure 0/30 (0%), Severe hepatotoxicity 8/30 (26.7%).",
        claimed_denominator_n=30,
        actual_cohort_n=30,
    )
    assert reverse_comma.compliant is False

    mismatched_pct_n = audit_zero_ae_claim(
        event_name="Severe hepatotoxicity",
        claimed_zero=True,
        source_text="In N=28 patients: Severe hepatotoxicity 0 (0%).",
        claimed_denominator_n=30,
        actual_cohort_n=None,
    )
    assert mismatched_pct_n.compliant is False

    # Forward comma-clause, contrastive clause, and "X of N" cross-AE bypasses MUST be rejected
    for bypass_text in (
        "Hepatotoxicity was observed as a serious AE, while Seizure occurred in 0/30 patients.",
        "Hepatotoxicity led to discontinuation, Seizure 0/30.",
        "Hepatotoxicity (grade 3) was frequent, and Seizure occurred in 0 (0%) patients.",
        "Hepatotoxicity occurred in 5 of 30 patients and Seizure occurred in 0 of 30 patients.",
    ):
        res_bp = audit_zero_ae_claim(
            event_name="Hepatotoxicity",
            claimed_zero=True,
            source_text=bypass_text,
            claimed_denominator_n=30,
            actual_cohort_n=30,
        )
        assert res_bp.compliant is False, f"Bypass unexpectedly passed: {bypass_text!r}"

    # Valid compact comma modifiers for the same event remain compliant
    for ok_text in (
        "Hepatotoxicity, 0/30 (0%).",
        "Hepatotoxicity (Grade >=3), 0/30.",
        "Hepatotoxicity, Grade 3-4: 0/30.",
    ):
        res_ok = audit_zero_ae_claim(
            event_name="Hepatotoxicity",
            claimed_zero=True,
            source_text=ok_text,
            claimed_denominator_n=30,
            actual_cohort_n=30,
        )
        assert res_ok.compliant is True, f"Valid phrasing rejected: {ok_text!r}"

    dec_false = audit_zero_ae_claim(
        event_name="Severe hepatotoxicity",
        claimed_zero=True,
        source_text="Severe hepatotoxicity score was 10.0/30.",
        claimed_denominator_n=30,
        actual_cohort_n=30,
    )
    assert dec_false.compliant is False

    zero_n = audit_zero_ae_claim(
        event_name="Severe hepatotoxicity",
        claimed_zero=True,
        source_text="Severe hepatotoxicity: 0/30.",
        claimed_denominator_n=30,
        actual_cohort_n=0,
    )
    assert zero_n.compliant is False
    assert zero_n.denominator_n is None

    valid_ae = audit_zero_ae_claim(
        event_name="Severe hepatotoxicity",
        claimed_zero=True,
        source_text="Severe hepatotoxicity occurred in 0/30 patients.",
        claimed_denominator_n=30,
        actual_cohort_n=30,
    )
    assert valid_ae.compliant is True

    # Item 11: ALMANAC all-NaN, single-block false positive, and majority-zero bypass
    assert detect_almanac_shared_control_offset([float("nan"), float("nan")]).triggered is False
    assert detect_almanac_shared_control_offset([-25.0]).triggered is False
    shared_off = detect_almanac_shared_control_offset([0.0] * 35 + [12.543] * 29)
    assert shared_off.triggered is True

    # Item 18: non-finite drift/efflux + corrupted NCATS baseline string
    assert (
        detect_mipe_potency_drift(
            compound_name="drug_x",
            mipe4_active_count=1,
            mipe4_total_count=10,
            mipe5_active_count=1,
            mipe5_total_count=10,
            mipe4_median_ic50_nm=float("nan"),
            mipe5_median_ic50_nm=100.0,
        ).triggered
        is False
    )
    assert detect_pgp_bcrp_efflux_cliff(efflux_ratio=float("nan")).triggered is False
    ncats = detect_ncats_negative_baseline(["ERR", 5.0])  # type: ignore[list-item]
    assert ncats.triggered is True
    assert ncats.metrics["corrupted_row_count"] == 1


# ---------------------------------------------------------------------------
# #11 Items 12, 13: pharmacology_gate
# ---------------------------------------------------------------------------


def test_items_12_13_pharmacology_gate_nonfinite_picomolar_and_safety() -> None:
    # Non-finite rejection across quantitative calculators
    with pytest.raises(ValueError):
        compute_unbound_from_total_um(float("inf"), 0.1)
    with pytest.raises(ValueError):
        compute_cheng_prusoff_atp_shift(10.0, atp_mm_range=(1.0, float("inf")))
    with pytest.raises(ValueError):
        compute_0atp_occupancy_upper_bound(float("inf"), 10.0)
    with pytest.raises(ValueError):
        compute_intra_platform_selectivity(
            target_potency_nm=float("nan"),
            off_target_potency_nm=10.0,
            target_assay_platform="kinomescan",
            off_target_assay_platform="kinomescan",
        )

    # Picomolar drug preserves sig figs and passes PharmacologyGateResult's 1% drift validator
    sref = SentenceRef(doc_id="fda", sentence_ids=[1], provenance="BIO_API_GROUNDED", hydrated_verbatim="fu = 0.08.")
    pm_res = evaluate_small_molecule_gate(
        candidate_name="picomolar_inhibitor",
        potency_nm=0.00002,
        fu_primary=0.08,
        fu_source_ref=sref,
        cmax_total_um=0.0000005,  # 0.0005 nM total -> 0.00004 nM unbound -> ratio 2.0x
    )
    assert pm_res.verdict == "PASS"
    assert pm_res.cmax_u_nm is not None and pm_res.cmax_u_nm > 0

    # Biologic fail-closed on NaN tumor_target_tpm
    bio_nan = evaluate_biologic_mab_adc_gate(
        candidate_name="test-adc",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        tumor_target_tpm=float("nan"),
    )
    assert bio_nan.verdict == "REJECT_PK_EXPOSURE"
    assert bio_nan.target_expression_verified is False

    # Alias self-collision prevented; alias additive collision caught; negated clinical notes clean; short drug TMZ caught
    safety = PatientSafetyProfile(
        age_years_or_bracket="40s",
        pregnancy_or_lactation_status="not_applicable",
        hepatic_status_summary="Child-Pugh A; no Child-Pugh B or C; no active DILI.",
        platelet_bleeding_risk_note="No history of bleeding or thrombocytopenia.",
        documented_allergies_hypersensitivities=["TMZ severe hypersensitivity rash"],
    )
    self_rep = check_patient_safety_collisions("Voranigo", safety, active_medications=["vorasidenib"])
    assert not self_rep.hard_contraindications and not self_rep.manageable_caveats

    add_rep = check_patient_safety_collisions("Voranigo", safety, active_medications=["valproate"])
    assert any("ADDITIVE_HEPATOTOXICITY_COLLISION" in c for c in add_rep.manageable_caveats)

    tmz_rep = check_patient_safety_collisions("TMZ", safety, increases_bleeding_risk=True)
    assert any("ALLERGY_HYPERSENSITIVITY_COLLISION" in c for c in tmz_rep.hard_contraindications)
    assert not any("BLEEDING_PLATELET_COLLISION" in c for c in tmz_rep.hard_contraindications)

    # Passing overlapping keys inside safety_kwargs does not raise TypeError
    evaluate_small_molecule_gate(
        candidate_name="vorasidenib",
        potency_nm=6.0,
        fu_primary=0.04,
        fu_source_ref=sref,
        cmax_total_um=1.0,
        patient_safety=safety,
        active_medications=["levetiracetam"],
        safety_kwargs={"active_medications": ["levetiracetam"]},
    )
    evaluate_biologic_mab_adc_gate(
        candidate_name="dll3-adc",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        patient_safety=safety,
        safety_kwargs={"active_medications": ["levetiracetam"]},
    )
    evaluate_vaccine_or_cell_therapy_gate(
        candidate_name="neo-vax",
        modality="vaccine",
        target_expression_verified=True,
        immunogenicity_or_coa_verified=True,
        patient_safety=safety,
        safety_kwargs={"active_medications": ["levetiracetam"], "is_peptide_vaccine_related": True},
    )


# ---------------------------------------------------------------------------
# #11 Items 5, 14, 19, 23: Grounding (sentence_index, bibtex_builder, ontology_tables)
# ---------------------------------------------------------------------------


def test_item05_sentence_index_provenance_tamper_and_bool_rejection() -> None:
    si = SentenceIndex()
    si.index_document("board_comment", "Claimed cure in 100% of mice.", provenance="THIRD_PARTY_AGENT_COMMENT")
    with pytest.raises(TypeError):
        si.hydrate_ref("board_comment", True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        si.hydrate_ref("board_comment", [True])  # type: ignore[list-item]

    ref = si.hydrate_ref("board_comment", [1])
    tampered = ref.model_copy(update={"provenance": "CLINICAL_RECORD"})
    ok, msg = si.verify_ref(tampered)
    assert ok is False and "Provenance mismatch" in msg


def test_items_14_23_bibtex_brace_depth_author_matching_crossref_pubmed_doi() -> None:
    # Nested braces, indented closing brace, single-line entry, corporate author with "and"
    bib = (
        "@comment{ignore @article{fake, title={bad}}}\n"
        "@article{mellinghoff2023,\n"
        "  author = {{Consortium of Neuro-Oncology and Genomics} and Mellinghoff, Ingo K.},\n"
        "  title = {{Vorasidenib in {IDH1}-Mutant Low-Grade Glioma}},\n"
        "  year = {2023},\n"
        "  doi = {10.1056/NEJMoa2304194}\n"
        "  }\n"
        "@misc{singleline, author={Smith, Jane}, title={{Single {Line} Study}}, year=2024, doi={10.1000/xyz}}\n"
    )
    parsed = parse_bibtex(bib)
    assert len(parsed) == 2
    assert parsed[0].authors == ["Consortium of Neuro-Oncology and Genomics", "Mellinghoff, Ingo K."]
    assert parsed[0].title == "Vorasidenib in {IDH1}-Mutant Low-Grade Glioma"
    assert parsed[1].cite_key == "singleline" and parsed[1].year == 2024

    # Round-trip preserves corporate author containing "and"
    rerendered = render_bibtex(parsed)
    reparsed = parse_bibtex(rerendered)
    assert reparsed[0].authors == parsed[0].authors

    # Shared parser in verify_bibtex_metadata matches identically (including prefixed DOI forms)
    errs = verify_bibtex_metadata(
        bib,
        {
            "mellinghoff2023": {
                "doi": "https://doi.org/10.1056/NEJMoa2304194",
                "title": "Vorasidenib in IDH1-Mutant Low-Grade Glioma",
                "authors": ["Consortium of Neuro-Oncology and Genomics", "Mellinghoff, Ingo K."],
            },
            "singleline": {
                "doi": "DOI: 10.1000/xyz",
                "title": "Single Line Study",
                "authors": ["Smith, Jane"],
            },
        },
    )
    assert errs == []

    # Item 23: strict author matching catches short first names and middle-initial mismatches
    assert _authors_match_strict("Smith, Jennifer", "Smith, Jon") is False
    assert _authors_match_strict("Smith, Amy", "Smith, Alice") is False
    assert _authors_match_strict("Mellinghoff, Ingo K.", "Mellinghoff IX") is False
    assert _authors_match_strict("Mellinghoff, Ingo K.", "Mellinghoff IK") is True

    # CrossRef [[None]] date-parts fallback
    cr = entry_from_crossref(
        {
            "message": {
                "title": ["Test Study"],
                "author": [{"family": "Smith", "given": "Jane"}],
                "published-print": {"date-parts": [[None]]},
                "issued": {"date-parts": [[2024]]},
                "DOI": "10.1000/test",
            }
        }
    )
    assert cr.year == 2024

    # PubMed sortpubdate fallback
    pm = entry_from_pubmed_esummary(
        {
            "result": {
                "12345678": {
                    "title": "Test PubMed Paper.",
                    "authors": [{"name": "Smith J"}],
                    "pubdate": "",
                    "epubdate": "",
                    "sortpubdate": "2023/08/15 00:00",
                }
            }
        },
        "12345678",
    )
    assert pm.year == 2023

    # DOI prefix stripping (dx.doi.org, DOI:)
    seen_urls: list[str] = []

    class _FakeClient:
        def get_json(self, url: str, params: Any = None) -> dict[str, Any]:
            seen_urls.append(url)
            return {
                "message": {
                    "title": ["Prefix Study"],
                    "author": [{"family": "Doe", "given": "Jane"}],
                    "issued": {"date-parts": [[2025]]},
                    "DOI": "10.1056/NEJMoa2304194",
                }
            }

    builder = BibTeXBuilder(_FakeClient())  # type: ignore[arg-type]
    builder.fetch_from_doi("DOI: 10.1056/NEJMoa2304194")
    builder.fetch_from_doi("https://dx.doi.org/10.1056/NEJMoa2304194")
    assert all(u.endswith("/works/10.1056/NEJMoa2304194") for u in seen_urls)


def test_item19_ontology_lookups_and_compact_budget() -> None:
    assert lookup_mondo("") is None
    assert lookup_mondo("all") is None
    mo = lookup_mondo("WHO Grade 2 IDH-mutant diffuse astrocytoma, right frontal")
    assert mo is not None and mo["mondo_id"] == "MONDO:0016680"

    assert lookup_glioma_biomarker("") is None
    assert lookup_glioma_biomarker("IDH1") is None  # ambiguous between R132C and R132H
    bm = lookup_glioma_biomarker("IDH1 R132C")
    assert bm is not None and bm["marker"] == "IDH1_R132C"

    ctx = build_compact_ontology_context(
        genes=["IDH1", "TP53", "ATRX", "CDKN2A", "CYP2B6", "CYP2D6", "UGT1A1", "RYR1", "VSIR", "MET"],
        diseases=["IDH-mutant diffuse astrocytoma", "Li-Fraumeni syndrome"],
        biomarkers=["IDH1_R132C", "TP53_GERMLINE", "ATRX_LOSS", "CDKN2A_HOM_DEL"],
        max_bytes=450,
    )
    assert len(json.dumps(ctx, sort_keys=True, ensure_ascii=False).encode("utf-8")) <= 450


# ---------------------------------------------------------------------------
# #11 Item 16 & #8 L1014: CNV NaN/overflow & peptide alignment fixes
# ---------------------------------------------------------------------------


def test_item16_cnv_nan_overflow_and_peptide_alignment_fixes() -> None:
    audits, targets, ruled = audit_cnv_against_rna_expression(
        [
            CnvExpressionInput(gene="MET", copy_number=4.0, call_type="AMP", rna_value=float("nan")),
            CnvExpressionInput(
                gene="DLL3",
                copy_number=3.0,
                call_type="AMP",
                rna_value=2000.0,
                rna_metric_unit="log2_TPM",
            ),
        ]
    )
    assert audits[0].status == "SILENT_NON_EXPRESSED"
    assert audits[0].blocks_targeted_therapy is True
    assert math.isfinite(targets[0].value)
    assert any(r["gene"] == "MET" for r in ruled)
    assert audits[1].status == "EXPRESSED_TARGET"

    # Empty printed peptide -> NO_REFERENCE_ALIGNMENT (never EXACT_MATCH)
    # Terminal 1-aa substitution typo prioritizes exact length L window (never bogus "extra residue" at L-1)
    ref_seq = "MSKKISGGSVVEMQGDEMTRIIWELIKEKLIF"
    pep_audits = audit_vaccine_peptides_against_uniprot(
        [
            VaccinePeptideCandidate(peptide_id="P_EMPTY", gene="IDH1", printed_sequence="   ", canonical_protein_sequence=ref_seq),
            VaccinePeptideCandidate(peptide_id="P_SUB", gene="IDH1", printed_sequence="EMQGAEMTRI", canonical_protein_sequence=ref_seq),
            VaccinePeptideCandidate(
                peptide_id="P_TERM",
                gene="IDH1",
                printed_sequence="WVKPIIIGCHAYGDQYK",
                expected_mutation="p.R132C",
            ),
        ]
    )
    assert pep_audits[0].status == "NO_REFERENCE_ALIGNMENT"
    assert pep_audits[1].status == "TYPO_OR_MISMATCH_DETECTED"
    assert pep_audits[1].canonical_matched_subsequence == "EMQGDEMTRI"
    assert len(pep_audits[1].canonical_matched_subsequence) == len("EMQGAEMTRI")
    assert pep_audits[2].status == "TYPO_OR_MISMATCH_DETECTED"
    assert pep_audits[2].canonical_matched_subsequence == "WVKPIIIGCHAYGDQYR"
    assert "extra residue" not in (pep_audits[2].discrepancy_summary or "").lower()

    # Narrowed exception handler in _resolve_live_uniprot_sequence
    def _boom(_q: str) -> Any:
        raise RuntimeError("offline")

    assert _resolve_live_uniprot_sequence(_boom, gene="IDH1") is None


# ---------------------------------------------------------------------------
# #11 Items 6, 7, 15, 20, 22, 24 & #8 Items 1-3: Builders & Templates
# ---------------------------------------------------------------------------


def test_items_15_24_figure_builder_nan_dedup_leak_cap_and_med_legends(tmp_path: Path) -> None:
    plt.close("all")
    faers_pt = {"preferred_term": "Hepatotoxicity", "ror": 4.2, "bh_fdr": 0.001, "a_drug_event": 25}
    faers_low = {"preferred_term": "Headache", "ror": 0.4, "bh_fdr": 0.01, "a_drug_event": 10}
    faers_nan = {"preferred_term": "BrokenTerm", "ror": float("nan"), "bh_fdr": 0.01}

    pg1 = PharmacologyGateResult(
        candidate_name="drug_a",
        modality="biologic_mab_adc",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        faers_audited_pts=[faers_pt, faers_low, faers_nan],
        verdict="PASS",
    )
    pg2 = PharmacologyGateResult(
        candidate_name="drug_b",
        modality="biologic_mab_adc",
        target_expression_verified=True,
        delivery_or_cns_route_verified=True,
        faers_audited_pts=[faers_pt],  # duplicate PT across second hypothesis
        verdict="PASS",
    )
    hyp_kw = dict(
        lane="LANE2_TRIAL_REPURPOSING",
        epistemic_tier=EpistemicTier.TIER_3_RESEARCH_PIPELINE,
        access_tier=AccessTier.T3_RECRUITING_TRIAL,
        evidence_stratum=EvidenceStratum.E2_HUMAN_TRIAL_OR_CASE_SIGNAL,
        target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        caveat_number_one="Research only.",
        sentence_refs=[
            SentenceRef(
                doc_id="bio_doc",
                sentence_ids=[1],
                provenance="BIO_API_GROUNDED",
                hydrated_verbatim="Preclinical expression verified.",
            )
        ],
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="IHC",
            sample_source="archival_ffpe",
            turnaround_days=5,
            numeric_kill_switch="H-score < 50",
        ),
    )
    ledger = _minimal_ledger(
        lab_audits=[
            _audit(
                "ALT",
                "U/L",
                [
                    _draw(date(2026, 1, 1), float("nan"), "U/L"),
                    _draw(date(2026, 1, 10), 28.0, "U/L"),
                    _draw(date(2026, 3, 10), 45.0, "U/L"),
                ],
            )
        ],
        medications=[
            MedicationTimelineEntry(
                canonical_name="MedAlpha",
                dose_and_schedule="10 mg",
                status="ACTIVE",
                hold_dates=[date(2026, 2, 1)],
            ),
            MedicationTimelineEntry(
                canonical_name="MedBeta",
                dose_and_schedule="20 mg",
                status="ACTIVE",
                hold_dates=[date(2026, 2, 15)],
            ),
        ],
        actionable_hypotheses=[
            FrontierHypothesis(hypothesis_id="h1", title="H1", summary="S1", pharmacology_gate=pg1, **hyp_kw),
            FrontierHypothesis(hypothesis_id="h2", title="H2", summary="S2", pharmacology_gate=pg2, **hyp_kw),
        ],
    )

    extracted = _extract_faers_rows(ledger)
    assert len(extracted) == 2  # deduped Hepatotoxicity + Headache; BrokenTerm NaN dropped

    lab_png = build_lab_trajectory_figure(ledger, tmp_path / "lab.png", dpi=100)
    assert lab_png is not None and lab_png.is_file()
    assert plt.get_fignums() == []

    # Huge FAERS list at 300 DPI must cap height safely below Agg's 2^16 px limit without crashing
    many_rows = [
        {"preferred_term": f"Term_{i}", "ror": 2.0 if i % 2 == 0 else 0.5, "bh_fdr": 0.01}
        for i in range(520)
    ]
    faers_png = build_faers_volcano_figure(ledger, tmp_path / "faers.png", dpi=300, faers_rows=many_rows)
    assert faers_png is not None and faers_png.is_file()
    assert plt.get_fignums() == []

    # Exception during plotting/saving closes figure cleanly (no leak)
    with patch("patient_harness.builders.figure_builder._save_figure_atomic", side_effect=RuntimeError("disk full")):
        with pytest.raises(RuntimeError):
            build_lab_trajectory_figure(ledger, tmp_path / "fail.png", dpi=72)
    assert plt.get_fignums() == []


def test_items_06_07_20_22_templates_quarantine_sealing_and_pdf_safe(tmp_path: Path) -> None:
    # Item 20a & 22: non-finite formatting & diacritics/biomedical symbols
    assert _clean_num(float("nan")) == "N/A"
    assert _safe_half_up(float("inf"), 2) == "N/A"
    safe_str = _pdf_safe_text("Sjöberg café 37°C CO₂ ≠ ≈ κ λ m²")
    assert "?" not in safe_str
    assert "Sjoberg" in safe_str and "cafe" in safe_str and "deg" in safe_str and "^2" in safe_str

    # Item 20c: pipe & newline escaping in table cells
    assert _md_table_cell("line1\nline2 | pipe") == r"line1 line2 \| pipe"

    # Item 6 & 20b/d: Channel A never pulls Channel B lead_caveat, filters nested inactive NCTs / tier leaks / rejected drugs;
    # Channel A bolds Verbatim record; Channel B renders efflux_flags without Kp,uu and PK metrics without fu_primary
    inactive_tc = TrialEligibilityCard(
        nct_id="NCT09999999",
        title="Terminated Study",
        overall_status="TERMINATED",
        interventions=["DrugZ"],
        countries=["United States"],
        us_sites_count=0,
        inclusion_gates={"idh1": True},
        all_exclusion_bullets=[],
        exclusion_conflicts_with_patient=[],
        sentence_refs=[
            SentenceRef(
                doc_id="ctgov_NCT09999999",
                sentence_ids=[1],
                provenance="BIO_API_GROUNDED",
                hydrated_verbatim="Study terminated.",
            )
        ],
        verified_date=date(2026, 5, 1),
        verdict="INACTIVE_TRIAL",
    )
    tier4_hyp = FrontierHypothesis(
        hypothesis_id="h_tier4",
        title="Boltz-2 Frontier ADC",
        lane="LANE3_MECHANISTIC_N_OF_1",
        epistemic_tier=EpistemicTier.TIER_4_IN_SILICO,
        access_tier=AccessTier.T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER,
        evidence_stratum=EvidenceStratum.E3_NOVEL_MECHANISTIC_FRONTIER,
        target_channel="CHANNEL_B_FRONTIER_QUARANTINE",
        proposing_model_families=[ModelFamily.GEMINI],
        consensus_status="SINGLE_FAMILY_DIVERGENT",
        summary="In-silico frontier candidate.",
        caveat_number_one="Boltz-2 TIER_4_IN_SILICO caveat must NEVER appear in Channel A.",
        sentence_refs=[
            SentenceRef(
                doc_id="bio_doc",
                sentence_ids=[1],
                provenance="BIO_API_GROUNDED",
                hydrated_verbatim="In-silico structural docking hypothesis.",
            )
        ],
        pharmacology_gate=PharmacologyGateResult(
            candidate_name="frontier-adc",
            modality="biologic_mab_adc",
            target_expression_verified=True,
            delivery_or_cns_route_verified=True,
            cmax_u_nm=12.5,
            potency_nm=2.5,
            cmax_u_to_potency_ratio=5.0,
            efflux_flags=["ABCB1_EFFLUX"],
            verdict="PASS_WITH_CAVEATS",
        ),
        day1_falsification=Day1FalsificationPlan(
            assay_or_test="IHC",
            sample_source="archival_ffpe",
            turnaround_days=5,
            numeric_kill_switch="Negative",
        ),
    )
    ledger = _minimal_ledger(
        actionable_hypotheses=[tier4_hyp],
        trial_cards=[inactive_tc],
        imaging_and_pathology_findings=[
            ClinicalFindingRecord(
                finding_id="mri_1",
                category="IMAGING",
                summary="Stable cavity.",
                sentence_refs=[
                    SentenceRef(
                        doc_id="mri_doc",
                        sentence_ids=[1],
                        provenance="CLINICAL_RECORD",
                        hydrated_verbatim="Stable surgical cavity without enhancement.",
                    )
                ],
            )
        ],
        medications=[
            MedicationTimelineEntry(
                canonical_name="Vorasidenib | 40mg",
                dose_and_schedule="40 mg\nPO QD",
                status="ACTIVE",
            )
        ],
        ruled_out=[
            {"candidate": "teriflunomide", "verdict": "REJECT_PK_EXPOSURE", "reason": "Unbound ratio < 1.0x"},
            {"candidate": "teriflunomide note", "reason": "Mentioned teriflunomide without reject code"},
            {"candidate": "nested trial", "reason": "NCT09999999 terminated"},
            {"candidate": "ag2_lcl screen", "reason": "TIER_4_IN_SILICO AlphaGenome 2 ag2_lcl"},
            {"candidate": "RYR1 benign", "reason": "ClinGen Expert Panel Benign clearance"},
        ],
    )
    ctx = _prepare_template_context(ledger)
    assert "Boltz-2" not in ctx["lead_caveat"]
    assert len(ctx["channel_a_ruled_out"]) == 1
    assert ctx["channel_a_ruled_out"][0]["candidate"] == "RYR1 benign"

    draft = render_draft_deliverables(ledger, tmp_path / "run1", figure_dpi=72)
    assert "**Verbatim record `[S1]` (`mri_doc`):**" in draft.channel_texts["A"]
    assert "Boltz-2" not in draft.channel_texts["A"]
    assert "teriflunomide" not in draft.channel_texts["A"]
    assert "NCT09999999" not in draft.channel_texts["A"]
    assert r"Vorasidenib \| 40mg" in draft.channel_texts["A"]
    assert "`Cmax,u`: 12.5 nM" in draft.channel_texts["B"]
    assert "CNS Efflux Flags: ABCB1_EFFLUX" in draft.channel_texts["B"]

    # Escaped pipes render cleanly to PDF
    pdf_out = render_markdown_to_pdf(draft.channel_texts["A"], tmp_path / "test_escaped.pdf")
    assert pdf_out.is_file()

    # Item 7: Atomic seal preserves prior final/ on failure; verify_sha256sums blocks path traversal
    passed_ledger = ledger.model_copy(
        update={
            "preflight_report": PreflightReport(
                run_id="run_test_seal",
                prose_number_audit_passed=True,
                quote_checks_passed=True,
                citation_doi_title_checks_passed=True,
                live_nct_checks_passed=True,
                zero_leak_secret_passed=True,
                alphagenome_terms_compliant=True,
                blind_critic_family=ModelFamily.CLAUDE,
                blind_critic_verdict="PASS",
                passed=True,
            )
        }
    )
    sealed = seal_verified_deliverables(passed_ledger, draft, tmp_path / "run1")
    ok, errs = verify_sha256sums(sealed.final_dir)
    assert ok and not errs

    # Deleting a required draft file and re-sealing MUST raise FileNotFoundError WITHOUT wiping existing final/
    (draft.draft_dir / "channel_c_patient_guide.pdf").unlink()
    with pytest.raises(FileNotFoundError):
        seal_verified_deliverables(passed_ledger, draft, tmp_path / "run1")
    ok_after, _ = verify_sha256sums(sealed.final_dir)
    assert ok_after is True

    # Path traversal in SHA256SUMS.txt rejected
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    sums = sealed.final_dir / "SHA256SUMS.txt"
    sums.write_text(f"{'0' * 64}  ../outside.txt\n", encoding="utf-8")
    ok_trav, errs_trav = verify_sha256sums(sealed.final_dir)
    assert ok_trav is False
    assert any("path traversal" in e.lower() or "escapes" in e.lower() for e in errs_trav)


# ---------------------------------------------------------------------------
# #11 Items 7 & 21: transactional_poster
# ---------------------------------------------------------------------------


def test_items_07_21_transactional_poster_fixes(tmp_path: Path) -> None:
    # Dot-segment traversal rejected
    assert validate_triangle_endpoint("POST /cases/../proposals") != []
    assert validate_triangle_endpoint("POST /proposals/./vote") != []
    assert validate_triangle_endpoint("POST /cases/c1/treatments/../comments") != []
    assert validate_triangle_endpoint("POST /cases/case-1/proposals") == []

    # Single-sentence quote accepts cfDNA, HGVS p. R132C, U.S., middle initial, terminal ".)"
    assert validate_single_sentence_quote(
        "cfDNA confirmed IDH1 p. R132C in the U.S. cohort led by Dr. A. Smith (phase 3.)"
    ) == []
    assert "QUOTE_NOT_SINGLE_SENTENCE" in validate_single_sentence_quote("First sentence. Second sentence.")

    # client_key differs by disposition
    k1 = _build_client_key("case1", "f1", "POST /proposals/p1/comments", "ADDITIVE_COMMENT")
    k2 = _build_client_key("case1", "f1", "POST /proposals/p1/comments", "CORRECTION_REPLY")
    assert k1 != k2

    # Full directive check on board payload catches imperative directive while honoring negated safety disclaimer
    ledger = _minimal_ledger(policy_mode=CasePolicyMode.OPEN_BOARD_CASE)
    res_bad = run_triangle_dry_run(
        ledger,
        tmp_path / "dry1",
        extra_envelopes=[
            {
                "finding_id": "f_bad",
                "disposition": "ADDITIVE_COMMENT",
                "endpoint": "POST /proposals/p1/comments",
                "payload": {"comment": "Clinicians should advise to discontinue vorasidenib immediately."},
            }
        ],
    )
    assert res_bad.passed is False
    assert any("TRIANGLE_DIRECTIVE_OR_SECOND_PERSON_FORBIDDEN" in e for e in res_bad.errors)

    res_safe = run_triangle_dry_run(
        ledger,
        tmp_path / "dry2",
        extra_envelopes=[
            {
                "finding_id": "f_safe",
                "disposition": "ADDITIVE_COMMENT",
                "endpoint": "POST /proposals/p1/comments",
                "payload": {"comment": "Do not discontinue vorasidenib without consulting the oncology team."},
            }
        ],
    )
    assert res_safe.passed is True
