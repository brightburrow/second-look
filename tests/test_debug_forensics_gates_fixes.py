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


def test_fc_slice3_forensics_and_gates_regressions() -> None:
    """Regression coverage for FC-01..FC-04, FC-09..FC-11, FC-14..FC-20, FC-22, FC-23, FC-26, FC-28."""
    from patient_harness.bio_apis.openalex_and_alphagenome import AlphaGenomeVariantResult
    from patient_harness.forensics.alphagenome_runner import (
        AlphaGenomeTrackRecord,
        AlphaGenomeVusCandidate,
        _is_lcl_identifier,
        run_alphagenome_vus_funnel,
        validate_grch38_snv,
    )
    from patient_harness.forensics.lab_forensics import (
        _normalize_count_per_ul,
        _normalize_protein_g_dl,
        _normalize_value_to_unit,
    )
    from patient_harness.forensics.local_omics_forensics import (
        _is_clinvar_benign_sig,
        _looks_like_indel_or_frameshift,
        detect_paralog_mapq_drop,
    )
    from patient_harness.gates.artifact_forensics import detect_chembl_unit_mismap_pains
    from patient_harness.gates.pharmacology_gate import (
        _has_documented_elevated_alt,
        evaluate_aso_gate,
    )

    # FC-01: Unknown units must return None instead of silently reusing raw value
    plt_gl = _draw(date(2026, 5, 1), 200.0, "G/L")
    anc_gl = _draw(date(2026, 5, 1), 3.5, "G/L")
    hgb_mmol = _draw(date(2026, 5, 1), 6.8, "mmol/L")
    alt_ukat = _draw(date(2026, 5, 1), 4.0, "ukat/L")
    alb_umol = _draw(date(2026, 5, 1), 600.0, "umol/L")
    assert _normalize_count_per_ul(plt_gl, "Platelets") is None
    assert _normalize_count_per_ul(anc_gl, "ANC") is None
    assert _normalize_value_to_unit("Hemoglobin", 6.8, "mmol/L", "g/dL") is None
    assert _normalize_value_to_unit("ALT", 4.0, "ukat/L", "U/L") is None
    assert _normalize_protein_g_dl(alb_umol, "Albumin") is None
    assert run_acute_red_flag_triage(
        {
            "Platelets": _audit("Platelets", "G/L", [plt_gl]),
            "ANC": _audit("ANC", "G/L", [anc_gl]),
            "Hemoglobin": _audit("Hemoglobin", "mmol/L", [hgb_mmol]),
            "ALT": _audit("ALT", "ukat/L", [alt_ukat]),
        }
    ) == []

    # FC-02: ": no <other finding>" must NOT suppress hard contraindications
    p_cpb = PatientSafetyProfile(age_years_or_bracket="40s", hepatic_status_summary="Child-Pugh B: no ascites, bilirubin 2.5 mg/dL")
    assert any("CHILD_PUGH_B" in c for c in check_patient_safety_collisions("Vorasidenib", p_cpb).hard_contraindications)
    p_cpc = PatientSafetyProfile(age_years_or_bracket="40s", hepatic_status_summary="Child-Pugh C: no hepatic encephalopathy")
    assert any("CHILD_PUGH_C" in c for c in check_patient_safety_collisions("Vorasidenib", p_cpc).hard_contraindications)
    p_bld = PatientSafetyProfile(age_years_or_bracket="40s", platelet_bleeding_risk_note="Thrombocytopenia: no active bleeding")
    assert any("BLEEDING_PLATELET" in c for c in check_patient_safety_collisions("Aspirin", p_bld, increases_bleeding_risk=True).hard_contraindications)

    # FC-03: "No <other>, acute <emergency>." must NOT be negated
    for txt, kw in (
        ("No midline shift, acute hemorrhage.", "acute hemorrhage"),
        ("No hydrocephalus, acute mass effect.", "acute mass effect"),
        ("No mass effect, acute hydrocephalus.", "acute hydrocephalus"),
    ):
        assert _keyword_is_negated(txt, txt.lower().index(kw)) is False
    assert _keyword_is_negated("No midline shift, no acute hemorrhage.", len("No midline shift, no ")) is True
    assert run_acute_red_flag_triage({}, radiology_texts=[("CT1", date(2026, 5, 1), "No midline shift, acute hemorrhage.")])

    # FC-04 & FC-15 & FC-17 & FC-18: AlphaGenome runner fixes
    ag_res = AlphaGenomeVariantResult(
        variant_grch38="chr17:7674220:C>T",
        backend="offline_replay",
        ag2_tissue_scores={"UBERON:0000955:rna_seq": 0.05},
        ag2_lcl_scores={"EFO:0002784:splice_junctions": 0.65},
        splice_scores={"EFO:0002784:splice_junctions": 0.65},
    )
    rep_ag = run_alphagenome_vus_funnel(
        [AlphaGenomeVusCandidate(gene="TP53", variant_grch38="chr17:7674220:C>T")],
        scorer=lambda _c: ag_res,
    )
    assert "EFO:splice_junctions" not in rep_ag.results[0].ag2_tissue_scores
    assert rep_ag.results[0].status == "MONITOR_OR_LOW_EFFECT"

    rep_dj = run_alphagenome_vus_funnel(
        [
            AlphaGenomeVusCandidate(
                gene="GENE1",
                variant_grch38="chr1:100:A>G",
                tracks=[
                    AlphaGenomeTrackRecord(track_type="SPLICE_JUNCTIONS", ontology_id="UBERON:0000955", score=0.01, track_strand="+"),
                    AlphaGenomeTrackRecord(track_type="SPLICE_JUNCTIONS", ontology_id="EFO:0002784", score=0.55, track_strand="+"),
                ],
            )
        ]
    )
    assert rep_dj.results[0].status == "MONITOR_OR_LOW_EFFECT"
    assert rep_dj.results[0].pseudoexon_nmd_spec is not None
    assert rep_dj.results[0].pseudoexon_nmd_spec.max_abs_delta_junction == pytest.approx(0.01)

    for v in ("GRCh38:chr1:12345:A>G", "HG38:chr1:12345:A>G", "chrx:12345:A>G", "CHR1:12345:A>G"):
        validate_grch38_snv(v)
    assert _is_lcl_identifier("alcl_tumor:rna_seq", ("EFO:0002784", "EFO:0000572")) is False
    assert _is_lcl_identifier("DLCL_cell_line", ("EFO:0002784", "EFO:0000572")) is False
    assert _is_lcl_identifier("lcl_score", ("EFO:0002784", "EFO:0000572")) is True

    # FC-09: audit_zero_ae_claim cross-AE & modifier protections
    for s in (
        "Hepatotoxicity (unknown incidence) and seizure occurred in 0/30 patients.",
        "Seizure occurred in 0/30 patients and hepatotoxicity led to discontinuation.",
        "Seizure occurred in 0/30 patients while hepatotoxicity was common.",
    ):
        assert audit_zero_ae_claim(event_name="Hepatotoxicity", claimed_zero=True, source_text=s, claimed_denominator_n=30, actual_cohort_n=30).compliant is False
    assert audit_zero_ae_claim(event_name="edema", claimed_zero=True, source_text="Peripheral edema 0/30, cerebral edema 5/30.", claimed_denominator_n=30, actual_cohort_n=30).compliant is False
    assert audit_zero_ae_claim(event_name="Hepatotoxicity", claimed_zero=True, source_text="Hepatotoxicity (grade 3 and 4) occurred in 0/30 patients.", claimed_denominator_n=30, actual_cohort_n=30).compliant is True

    # FC-10, FC-16, FC-28: pharmacology_gate fixes
    assert _has_documented_elevated_alt("ALT in 2026 was 28 U/L") is False
    assert _has_documented_elevated_alt("ALT 2025-04-28: 35 U/L") is False
    assert _has_documented_elevated_alt("ALT 2025-04-28: 171 U/L") is True
    p_norm_liv = PatientSafetyProfile(age_years_or_bracket="40s", hepatic_status_summary="No prior ALT elevation, no transaminitis, no hepatotoxicity.")
    col_norm = check_patient_safety_collisions("Vorasidenib", p_norm_liv, active_medications=["valproate"])
    assert not col_norm.hard_contraindications and col_norm.manageable_caveats
    p_alg = PatientSafetyProfile(age_years_or_bracket="40s", documented_allergies_hypersensitivities=["Morphine hydrochloride severe rash"])
    assert not check_patient_safety_collisions("Erlotinib hydrochloride", p_alg).hard_contraindications
    p_neg_lfs = PatientSafetyProfile(age_years_or_bracket="40s", germline_predisposition_hazards=["No germline TP53 mutation detected"])
    assert not check_patient_safety_collisions("Temozolomide", p_neg_lfs).hard_contraindications
    sref = SentenceRef(doc_id="fda", sentence_ids=[1], provenance="BIO_API_GROUNDED", hydrated_verbatim="fu = 0.1.")
    with pytest.raises(ValueError, match="efflux_ratio"):
        evaluate_small_molecule_gate(
            candidate_name="DrugNegEr", potency_nm=10.0, fu_primary=0.1, fu_source_ref=sref, cmax_total_um=1.0, efflux_ratio=-2.0
        )
    assert evaluate_aso_gate(
        candidate_name="ASO-1", splice_or_aso_invariants_verified=True, delivery_or_cns_route_verified=True, active_medications=["valproate"]
    ).verdict == "PASS"

    # FC-11, FC-19, FC-26: lab_forensics fixes
    assert run_acute_red_flag_triage({"Absolute Neutrophils": _audit("Absolute Neutrophils", "/uL", [_draw(date(2026, 5, 1), 200.0, "/uL")])})
    med = MedicationTimelineEntry(canonical_name="DrugX", dose_and_schedule="10 mg", status="ACTIVE", start_date=date(2026, 1, 1))
    assert audit_medications_against_lab_peaks([med], {"Total_Bilirubin": _audit("Total_Bilirubin", "umol/L", [_draw(date(2026, 2, 1), 15.0, "umol/L")])}) == []
    k_sd = _audit("Potassium", "mmol/L", [_draw(date(2026, 5, 1), 6.5, "mmol/L", "LabA", "k1"), _draw(date(2026, 5, 1), 4.2, "mmol/L", "LabB", "k2")])
    h_sd = _audit("Hemolysis Index", "grade", [_draw(date(2026, 5, 1), 2.0, "grade", "LabA", "h1"), _draw(date(2026, 5, 1), 0.0, "grade", "LabB", "h2")])
    assert len(detect_analytical_lab_offsets({"Potassium": k_sd, "Hemolysis Index": h_sd})) == 1
    assert run_acute_red_flag_triage({"Potassium": k_sd, "Hemolysis Index": h_sd}) == []
    h_zero = harmonize_raw_lab_series([{"name": "ANC", "unit": "K/uL", "points": [{"at": "2026-05-01", "number": 0.0}]}])[0]
    assert h_zero["draws_2025_2026"] == ["2026-05-01:0.0"] and h_zero["range"] == "0-0"
    h_sp = harmonize_raw_lab_series([
        {"name": "Hemoglobin", "unit": "g/dL", "points": [{"at": "2026-05-01", "number": 14.0}]},
        {"name": "Hemoglobin", "unit": "g / L", "points": [{"at": "2026-05-02", "number": 140.0}]},
    ])
    assert h_sp[0]["range"] == "14-14" and h_sp[0]["unit"] == "g/dL"

    # FC-14, FC-22, FC-23: local_omics_forensics fixes
    assert _is_clinvar_benign_sig("Not benign") is False
    assert _is_clinvar_benign_sig("Non-benign") is False
    for name in ("GINS1_chr16_12345", "MODEL_1", "OFFSET_locus", "FSTL1_chr3_100"):
        assert _looks_like_indel_or_frameshift(name) is False
    assert _looks_like_indel_or_frameshift("TDG_I98fs_12_104373728_G_GA") is True
    assert detect_paralog_mapq_drop(gene="CYP2B6", by_mapq={"MQ>=60": {"A": 50}, "MQ0-19": {"G": 10}}) is not None
    vv_pop, ro_pop, _ = audit_variant_candidate(
        VariantAuditCandidate(
            gene="GENE_X", hgvs_c="c.100A>G", grch38_coord="chr1:100:A>G", origin="germline", caller_filter="PASS",
            gnomad_global_af=0.0005, gnomad_max_pop_af=0.06, gnomad_hom_count=0,
        )
    )
    assert vv_pop.verdict == "VUS_FRONTIER_CANDIDATE" and ro_pop is None

    # FC-20: ChEMBL non-finite guard
    f_inf = detect_chembl_unit_mismap_pains(compound_name="DrugX", chembl_standard_value_nm=10.0, published_value=float("inf"), published_unit="nM")[0]
    assert f_inf.triggered is False and f_inf.metrics["unit_ratio"] is None


def test_swarm_audit_forensics_gates_compute_grounding_ideation_regressions(tmp_path: Path) -> None:
    """Comprehensive regression coverage for Swarm audit fixes across our entire slice."""
    import subprocess
    from patient_harness.compute.backends import ColabComputeBackend, check_ssh_key_compatibility
    from patient_harness.compute.bam_forensics import (
        BamLocusQuery,
        generate_remote_stage2c_script,
        parse_mpileup_base_counts,
        stratify_locus_by_mapq,
    )
    from patient_harness.forensics.lab_forensics import (
        _is_hemolyzed_draw,
        _is_test_documented,
        _normalize_ctcae_value,
        detect_alp_bone_vs_hepatic_hint,
        detect_cumulative_qtc_burden,
        detect_herbal_otc_interferences,
        run_oncology_pharmacy_and_calculator_forensics,
    )
    from patient_harness.forensics.local_omics_forensics import (
        SpecimenAssayMetadata,
        _assay_has_rna_or_fish,
        _assay_is_dna_only,
        _is_clinvar_benign_sig,
        _is_clinvar_pathogenic_sig,
        _is_fusion_variant_record,
        _looks_like_indel_or_frameshift,
        _normalize_assay_type,
        _is_truncating_variant,
        audit_preanalytical_tissue_and_assay_adequacy,
        build_pan_tumor_biomarker_matrix,
        detect_clingen_expert_benign,
        detect_paralog_mapq_drop,
        triage_tumor_only_germline_conversion,
    )
    from patient_harness.forensics.response_criteria import (
        compute_serial_response_assessments,
        summarize_response_trajectory,
    )
    from patient_harness.gates.artifact_forensics import clopper_pearson_upper_bound
    from patient_harness.gates.pharmacology_gate import evaluate_combination_gate
    from patient_harness.ideation.divergent_engine import (
        RawModelProposal,
        _normalize_day1_falsification_dict,
        is_negated_nct_mention,
    )
    from patient_harness.ideation.reconciler import (
        _NormalizedVeto,
        _veto_matches_proposal,
        canonicalize_action_dedup_key,
        canonicalize_entity_key,
        is_defensive_non_action_memo,
    )
    from patient_harness.schemas.contracts import SerialLesionRecord

    # 1. response_criteria: Lugano CT-only CR with node <=15 mm + extranodal target at 0 mm; tie-broken trajectory
    lug_res = compute_serial_response_assessments(
        [
            SerialLesionRecord(scan_date=date(2026, 1, 1), modality="CT", criteria_system="LUGANO", lesion_id="LN1", longest_diameter_mm=30.0, perpendicular_diameter_mm=20.0, is_lymph_node=True),
            SerialLesionRecord(scan_date=date(2026, 1, 1), modality="CT", criteria_system="LUGANO", lesion_id="EX1", longest_diameter_mm=25.0, perpendicular_diameter_mm=20.0, is_lymph_node=False),
            SerialLesionRecord(scan_date=date(2026, 4, 1), modality="CT", criteria_system="LUGANO", lesion_id="LN1", longest_diameter_mm=12.0, perpendicular_diameter_mm=8.0, is_lymph_node=True),
            SerialLesionRecord(scan_date=date(2026, 4, 1), modality="CT", criteria_system="LUGANO", lesion_id="EX1", longest_diameter_mm=0.0, perpendicular_diameter_mm=0.0, is_lymph_node=False),
        ]
    )
    assert lug_res[1].response_call == "CR"
    mixed_a = compute_serial_response_assessments([SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="RECIST_1_1", lesion_id="L1", longest_diameter_mm=20.0)])
    mixed_b = compute_serial_response_assessments([SerialLesionRecord(scan_date=date(2026, 1, 1), criteria_system="LUGANO", lesion_id="N1", longest_diameter_mm=20.0, perpendicular_diameter_mm=10.0, is_lymph_node=True)])
    assert summarize_response_trajectory([*mixed_a, *mixed_b]) == summarize_response_trajectory([*mixed_b, *mixed_a])

    # 2. artifact_forensics: Grade 3/4 in 0/N AE text & alpha validation
    assert audit_zero_ae_claim(
        event_name="Hepatotoxicity",
        claimed_zero=True,
        source_text="Hepatotoxicity (Grade 3/4): 0/30.",
        claimed_denominator_n=30,
        actual_cohort_n=30,
    ).compliant is True
    assert audit_zero_ae_claim(
        event_name="Hepatotoxicity",
        claimed_zero=True,
        source_text="Hepatotoxicity, Grade 3/4: 0/30.",
        claimed_denominator_n=30,
        actual_cohort_n=30,
    ).compliant is True
    with pytest.raises(ValueError, match="alpha"):
        clopper_pearson_upper_bound(0, 30, alpha=0.0)

    # 3. pharmacology_gate: germline list negation isolation, allergy negation, combo zero_inference_ae propagation, Unicode >=
    p_lfs_isolated = PatientSafetyProfile(
        age_years_or_bracket="40s",
        germline_predisposition_hazards=["No BRCA1 mutation", "TP53 germline pathogenic variant"],
        hepatic_status_summary="ALT ≥ 3x ULN",
        documented_allergies_hypersensitivities=["No history of cisplatin allergy", "Carboplatin anaphylaxis"],
    )
    assert any("GERMLINE_TP53_LFS_HAZARD" in c for c in check_patient_safety_collisions("temozolomide", p_lfs_isolated).hard_contraindications)
    assert any("HEPATOTOXICITY_ACTIVE_LFT_COLLISION" in c for c in check_patient_safety_collisions("vorasidenib", p_lfs_isolated).hard_contraindications)
    assert not any("ALLERGY_HYPERSENSITIVITY_COLLISION" in c for c in check_patient_safety_collisions("cisplatin", p_lfs_isolated).hard_contraindications)
    assert any("ALLERGY_HYPERSENSITIVITY_COLLISION" in c for c in check_patient_safety_collisions("carboplatin", p_lfs_isolated).hard_contraindications)
    sref = SentenceRef(doc_id="fda", sentence_ids=[1], provenance="BIO_API_GROUNDED", hydrated_verbatim="fu = 0.1.")
    c_bad_ae = evaluate_small_molecule_gate(candidate_name="A", potency_nm=10.0, fu_primary=0.1, fu_source_ref=sref, cmax_total_um=1.0, zero_inference_ae_compliant=False)
    c_ok = evaluate_small_molecule_gate(candidate_name="B", potency_nm=10.0, fu_primary=0.1, fu_source_ref=sref, cmax_total_um=1.0)
    combo = evaluate_combination_gate(candidate_name="A+B", component_gates=[c_bad_ae, c_ok])
    assert combo.verdict == "REJECT_ARTIFACT" and combo.zero_inference_ae_compliant is False
    with pytest.raises(ValueError, match="cns_kpuu_brain"):
        evaluate_small_molecule_gate(candidate_name="C", potency_nm=10.0, fu_primary=0.1, fu_source_ref=sref, cmax_total_um=1.0, cns_kpuu_brain=-0.1)

    # 4. bibtex_builder: escaped braces, parenthesis entry with inner ')', empty DOI/PMID guard
    bib_esc = (
        '@article(parenkey, author={Smith, Jane}, title={{Model \\{A\\} (Phase 1) Study}}, year={2024}, doi={10.1000/abc})\n'
    )
    parsed_esc = parse_bibtex(bib_esc)
    assert len(parsed_esc) == 1 and parsed_esc[0].cite_key == "parenkey"
    rendered_esc = render_bibtex([BibEntry(cite_key="k1", title="Model \\{A\\} Study", authors=["Smith, Jane"], year=2024)])
    assert "\\{A\\}" in rendered_esc
    with pytest.raises(ValueError, match="DOI"):
        BibTeXBuilder(None).fetch_from_doi("doi:   ")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="PMID"):
        BibTeXBuilder(None).fetch_from_pmid("PMID: ")  # type: ignore[arg-type]

    # 5. compute/backends: pub-only ed25519 does not mask valid ecdsa; host validation; rsync -s
    ssh_dir = tmp_path / "ssh_keys"
    ssh_dir.mkdir()
    (ssh_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAAC3 test\n", encoding="utf-8")
    (ssh_dir / "id_ecdsa").write_text("PRIVATE\n", encoding="utf-8")
    ok_ssh, ktype, kpath, _ = check_ssh_key_compatibility(ssh_dir)
    assert ok_ssh is True and ktype == "ecdsa" and kpath == ssh_dir / "id_ecdsa"
    with pytest.raises(ValueError, match="ssh_host"):
        ColabComputeBackend(ssh_host="-oProxyCommand=id")
    big_bam = tmp_path / "my sample.bam"
    big_bam.write_bytes(b"0")
    cb = ColabComputeBackend(max_upload_download_mb=0, transfer_tool="rsync")
    plan = cb.plan_file_transfers([big_bam])
    assert "-s" in plan[0]["command"]

    # 6. compute/bam_forensics: multi-BAM depth-0 line, indel exact key (no aggregate fallback), ref="N" resolution, remote script merge
    mp_multi = parse_mpileup_base_counts("chr1\t100\tA\t0\t*\t*\t5\t.....\tIIIII\n", ref_base="A")
    assert mp_multi["depth"] == 5 and mp_multi["A"] == 5 and mp_multi["del"] == 0
    def _fake_indel(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, "chr1\t10\tA\t4\t.+2CC**\tIIII\n", "")
    st_ins = stratify_locus_by_mapq("t.bam", "chr1", 10, "A", "AG", runner=_fake_indel)
    st_del = stratify_locus_by_mapq("t.bam", "chr1", 10, "AT", "A", runner=_fake_indel)
    assert st_ins["raw_alt"] == 0 and st_del["raw_alt"] == 0
    def _fake_refn(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, "chr1\t10\tG\t3\t...\tIII\n", "")
    st_refn = stratify_locus_by_mapq("t.bam", "chr1", 10, "N", "A", runner=_fake_refn)
    assert st_refn["raw_ref"] == 3 and st_refn["clean_ref"] == 3
    remote_src = generate_remote_stage2c_script([BamLocusQuery(gene="G1", chrom="chr1", start_1b=1, end_1b=100, exon_pairs=[(10, 50, "j1")], query_kind="splice_junctions")])
    assert "out_path.with_name" in remote_src and "m_jc" in remote_src

    # 7. ideation/divergent_engine & reconciler
    assert is_negated_nct_mention("NCT01111111 was terminated.\nConsider NCT02222222.", 37) is False
    assert is_negated_nct_mention("Distinct from NCT01111111, consider NCT02222222.", 35) is False
    assert _normalize_day1_falsification_dict({"turnaround_days": "2 weeks"})["turnaround_days"] == 14
    assert _normalize_day1_falsification_dict({"turnaround_days": "1 month"})["turnaround_days"] == 30
    assert _normalize_day1_falsification_dict({"turnaround_days": "30 hours"})["turnaround_days"] == 2
    def _prop(pid: str, title: str, entity_name: str, lane: str = "LANE4_CONFIRMATORY_ASSAY") -> RawModelProposal:
        return RawModelProposal(
            proposal_id=pid,
            lane=lane,  # type: ignore[arg-type]
            title=title,
            summary="x",
            entity_name=entity_name,
            epistemic_tier=EpistemicTier.TIER_1_CLINICAL_RECORD,
            access_tier=AccessTier.T1_ON_LABEL_SOC,
            evidence_stratum=EvidenceStratum.E1_GUIDELINE_OR_MISSED_SOC,
            target_channel="CHANNEL_A_CLINICAL",
            proposing_family=ModelFamily.GEMINI,
            sentence_refs=[sref],
        )

    p_dll3 = _prop("p1", "Order RT-PCR for DLL3", "DLL3")
    p_sez6 = _prop("p2", "Order RT-PCR for SEZ6", "SEZ6")
    assert canonicalize_action_dedup_key(p_dll3) == "action:rt_pcr:dll3"
    assert canonicalize_action_dedup_key(p_sez6) == "action:rt_pcr:sez6"
    p_sbrt = _prop("p3", "Consider SBRT once washout criteria met", "SBRT", lane="LANE1_SOC_AUDIT")
    v_met = _NormalizedVeto(target_entity="MET", canonical_key="gene:MET", trap_category="SILENT_CNV_GAIN", reason="silent", severity="CRITICAL", source="kimi")
    assert _veto_matches_proposal(v_met, p_sbrt) is False
    p_ihc_ok = _prop("p4", "Order archival IHC for DLL3 (do not rely on CNV alone)", "DLL3")
    assert is_defensive_non_action_memo(p_ihc_ok)[0] is False
    assert canonicalize_entity_key("Unlike terminated NCT01111111, evaluate NCT02222222") == "NCT02222222"

    # 8. lab_forensics: hemolysis regex/flag, biotin dose proximity & multi-entry, screening negation, unit variants,
    #    negated finding verb, ALP ALT check, QTc cue, Child-Pugh B/C summary & ODWG safe coercion
    assert _is_hemolyzed_draw(LabDraw(draw_date=date(2026, 1, 1), value_raw="2+ hemolysis", value_num=None, unit_canonical="grade", raw_series_id="h")) is True
    assert _is_hemolyzed_draw(LabDraw(draw_date=date(2026, 1, 1), value_raw="5", value_num=5.0, unit_canonical="mg/dL", abnormal_flag="N", raw_series_id="h")) is False
    b_low_then_hi = detect_herbal_otc_interferences(["Multivitamin (biotin 30 mcg, Vitamin C 60 mg)", "Biotin 10 mg daily"])
    assert any(f.flag_code == "BIOTIN_IMMUNOASSAY_INTERFERENCE" and f.parsed_dose_mg == pytest.approx(10.0) for f in b_low_then_hi)
    b_only_low = detect_herbal_otc_interferences(["Multivitamin (biotin 30 mcg, Vitamin C 60 mg)"])
    assert not any(f.flag_code == "BIOTIN_IMMUNOASSAY_INTERFERENCE" for f in b_only_low)
    assert _is_test_documented("DPYD", ("dpyd",), {"DPYD": "not performed"}, None, "") is False
    assert _is_test_documented("HBsAg", ("hbsag",), None, None, "HBsAg, anti-HBc, and anti-HBs not done.") is False
    assert _is_test_documented("DPYD", ("dpyd",), None, None, "Baseline DPYD ordered.") is False
    assert _normalize_ctcae_value("Platelets", 250.0, "10×3/uL") == pytest.approx(250000.0)
    assert _normalize_ctcae_value("ANC", 1.5, "10x9/L") == pytest.approx(1500.0)
    assert _keyword_is_negated("No imaging shows midline shift.", 17) is True
    assert _keyword_is_negated("Acute hemorrhage absent.", 0) is True
    assert _keyword_is_negated("Spinal cord compression ruled out.", 0) is True
    alp_alt_hi = detect_alp_bone_vs_hepatic_hint(
        {
            "ALP": _audit("ALP", "U/L", [_draw(date(2026, 4, 1), 300.0, "U/L")]),
            "ALT": _audit("ALT", "U/L", [_draw(date(2026, 4, 1), 500.0, "U/L")]),
        },
        has_bone_metastases=True,
    )
    assert alp_alt_hi is None
    qtc_zero = detect_cumulative_qtc_burden([], qtc_ms=485.0)
    assert "485" in qtc_zero.discussion_cue
    pharm = run_oncology_pharmacy_and_calculator_forensics(
        lab_audits={
            "Total_Bilirubin": _audit("Total_Bilirubin", "mg/dL", [_draw(date(2026, 4, 1), 2.5, "mg/dL")]),
            "Albumin": _audit("Albumin", "g/dL", [_draw(date(2026, 4, 1), 2.6, "g/dL")]),
            "AST": _audit("AST", "U/L", [_draw(date(2026, 4, 1), 35.0, "U/L")]),
        },
        patient_demographics={"inr": 1.8, "ascites": None, "encephalopathy": None, "tbil_uln_mg_dl": None, "ast_uln_u_l": 0.0},
    )
    assert pharm.child_pugh is not None and f"CHILD_PUGH_CLASS_{pharm.child_pugh.child_pugh_class}" in pharm.summary_flags

    # 9. local_omics_forensics: underscore CLNSIG, word-bounded RNA, unmatched normal, biomarker polarities,
    #    MAPQ=60/0, indel regex, WT peptide mismatch, acid decalc negation, hyphenated fusion, caller_filter FAIL
    assert _is_clinvar_benign_sig("Likely_benign") is True
    assert _is_clinvar_pathogenic_sig("Likely_pathogenic") is True
    assert _is_clinvar_benign_sig("Not likely benign") is False
    assert detect_clingen_expert_benign(gene="RYR1", clinvar_sig="Likely_benign", clinvar_review_stars=3) is not None
    assert _assay_has_rna_or_fish("External DNA panel") is False
    assert _assay_is_dna_only("External DNA panel") is True
    adeq = audit_preanalytical_tissue_and_assay_adequacy(
        SpecimenAssayMetadata(
            specimen_id="S1",
            sequencing_panel_type="external_dna_only",
            dna_ngs_performed=True,
            decalcification_method="EDTA (no strong-acid decalcification)",
            is_bone_specimen=True,
        )
    )
    assert "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT" in adeq.flagged_codes
    assert "BONE_BIOPSY_ACID_DECALCIFICATION_RISK" not in adeq.flagged_codes
    assert _normalize_assay_type("without matched normal") == "tumor_only"
    assert _normalize_assay_type("unmatched normal") == "tumor_only"
    assert _looks_like_indel_or_frameshift("p.Arg100His model") is False
    assert _is_truncating_variant(hgvs_p="p.E23fsX17") is True
    assert _is_fusion_variant_record({"variant": "KIF5B-RET"}) is True
    assert _is_fusion_variant_record({"variant": "BRCA1-DEL"}) is False
    assert detect_paralog_mapq_drop(gene="G", by_mapq={"MQ=60": {"C": 10, "T": 8}, "MQ<20": {"C": 10, "T": 5}}) is None
    assert detect_paralog_mapq_drop(gene="G", by_mapq={"MQ>=60": {"C": 10, "T": 0}, "MQ=0": {"C": 10, "T": 5}}) is not None
    wt_pep = audit_vaccine_peptides_against_uniprot([VaccinePeptideCandidate(peptide_id="WT1", gene="IDH1", printed_sequence="GWVKPIIIGRHAYGDQYRAT", expected_mutation="p.R132C")])
    assert wt_pep[0].status == "TYPO_OR_MISMATCH_DETECTED"
    gt = triage_tumor_only_germline_conversion([{"gene": "BRCA2", "variant": "c.5946delT", "caller_filter": "FAIL", "vaf": 0.45, "assay_type": "tumor_only"}])
    assert gt.flags == []
    mat_pol = build_pan_tumor_biomarker_matrix(
        biomarker_results={
            "MSI": "MLH1/PMS2 absent",
            "TMB": "<10 mut/Mb",
            "HER2_IHC": "IHC not 3+",
            "ERBB2_CNV": "amplified",
            "POLE": "POLE/POLD1 p.S478N",
        },
        specimen_metadata={"her2_ihc_performed": True},
    )
    by_bm = {e.biomarker_id: e for e in mat_pol.entries}
    assert by_bm["MSI_H_DMMR"].status == "TESTED_POSITIVE"
    assert by_bm["TMB_H"].status == "TESTED_NEGATIVE"
    assert by_bm["HER2_IHC_3PLUS"].status == "TESTED_NEGATIVE"
    assert by_bm["POLE_POLD1"].status == "TESTED_POSITIVE"
    for pole_dict in (
        {"POLE": "p.P286R"},
        {"POLE": "p.P286R", "POLD1": "negative"},
        {"POLE": "p.P286R", "POLD1": "p.S478N"},
        {"POLE": "POLE p.P286R", "POLD1": "negative"},
    ):
        m_p = build_pan_tumor_biomarker_matrix(
            biomarker_results=pole_dict,
            specimen_metadata={"dna_ngs_performed": True},
        )
        assert {e.biomarker_id: e for e in m_p.entries}["POLE_POLD1"].status == "TESTED_POSITIVE", pole_dict
    m_syn = build_pan_tumor_biomarker_matrix(
        biomarker_results={"POLE": "p.pro286pro"},
        specimen_metadata={"dna_ngs_performed": True},
    )
    assert {e.biomarker_id: e for e in m_syn.entries}["POLE_POLD1"].status == "TESTED_NEGATIVE"
    m_pole_single = build_pan_tumor_biomarker_matrix(
        biomarker_results={"POLE": "p.P286R"},
        specimen_metadata={"dna_ngs_performed": True},
    )
    assert {e.biomarker_id: e for e in m_pole_single.entries}["POLE_POLD1"].observed_value == "p.P286R"
    mat_neg = build_pan_tumor_biomarker_matrix(
        clinical_notes_text="MSI-H negative. HER2 assay negative for IHC 3+. POLE assay negative for P286R."
    )
    by_neg = {e.biomarker_id: e for e in mat_neg.entries}
    assert by_neg["MSI_H_DMMR"].status != "TESTED_POSITIVE"
    assert by_neg["HER2_IHC_3PLUS"].status != "TESTED_POSITIVE"
    assert by_neg["POLE_POLD1"].status != "TESTED_POSITIVE"


