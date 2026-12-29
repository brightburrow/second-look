"""Offline zero-network pytest suite for Section 3:
- Hidden `ALT 49` normality bug fix (chart flag & per-draw ref bounds honored FIRST)
- Harmonized `_compact_lab_series()` in `benchmarks/kind_fern_shore/runner.py`
- Deterministic Stage 2/3 forensic flags in `local_omics_forensics.py`
- Compact `<= 4 KB` `bio-query` (`ctgov`, `openfda_label`, `compact_response_payload`)
- Upgraded `harness case-query` (`lab_summary`, `bam_locus`, `gene_lookup`, `peptide_check`)
  including verification on the real frozen `kind-fern-shore` dataset and strict path confinement.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.kind_fern_shore.runner import (
    DEFAULT_DATASET_DIR,
    _compact_lab_series,
    build_benchmark_prompt,
)
from patient_harness.bio_apis.literature_and_fda import parse_fda_label_ddi
from patient_harness.bio_apis.live_fetcher import (
    DEFAULT_COMPACT_MAX_BYTES,
    LiveBioEvidenceFetcher,
    compact_response_payload,
    summarize_ctgov_study,
    summarize_openfda_label,
)
from patient_harness.bio_apis.rate_limiter import BioApiClient
from patient_harness.cli import build_parser, main as cli_main
from patient_harness.core.credentials import CredentialStore
from patient_harness.forensics.lab_forensics import (
    DEFAULT_REFERENCE_BOUNDS,
    audit_lab_series,
    canonicalize_raw_lab_name,
    compute_window_stats,
    harmonize_raw_lab_series,
    is_draw_normal,
)
from patient_harness.forensics.local_omics_forensics import (
    VaccinePeptideCandidate,
    align_vaccine_peptides_against_uniprot,
    detect_clingen_expert_benign,
    detect_isoform_exon_depth_split,
    detect_paralog_mapq_drop,
    detect_ref_minor_allele_artifact,
    detect_retrocopy_psv,
    scan_bam_locus_forensic_flags,
)
from patient_harness.schemas.contracts import LabDraw


def _make_offline_store(tmp_path: Path) -> CredentialStore:
    return CredentialStore(
        project_env_path=tmp_path / "no_proj.env",
        vault_path=tmp_path / "no_vault.env",
        home_env_path=tmp_path / "no_home.env",
        environ={},
    )


# ---------------------------------------------------------------------------
# 1. Hidden `ALT 49` Normality Precedence Fix (`lab_forensics.py`)
# ---------------------------------------------------------------------------


def test_alt_49_chart_flag_and_per_draw_bounds_precedence() -> None:
    """Normal `2026-02-11 ALT 49 U/L` (`flag=None`, lab ULN >= 49) MUST NOT be flagged abnormal."""
    strict_fallback = {"ALT": (0.0, 44.0)}

    # 1. Per-draw reference bounds (low=6, high=55, flag=None) take precedence over tighter fallback (0, 44)
    raw_pt_normal = {"at": "2026-02-11", "value": "49", "number": 49.0, "low": 6.0, "high": 55.0, "flag": None}
    assert is_draw_normal("ALT", raw_pt_normal, strict_fallback) is True

    # 2. LabDraw + draw_ref_bounds mapping also honors per-draw bounds BEFORE fallback (0, 44)
    alt_draw_49 = LabDraw(
        draw_date=date(2026, 2, 11),
        value_raw="49",
        value_num=49.0,
        unit_canonical="U/L",
        abnormal_flag=None,
        raw_series_id="ALT",
    )
    assert is_draw_normal("ALT", alt_draw_49, strict_fallback, draw_low=6.0, draw_high=55.0) is True
    stats_with_bounds = compute_window_stats(
        "ALT",
        [alt_draw_49],
        ref_bounds=strict_fallback,
        draw_ref_bounds={(date(2026, 2, 11), "ALT"): (6.0, 55.0)},
    )
    assert stats_with_bounds is not None
    assert stats_with_bounds.all_normal is True

    # 3. Default global bounds alone ALSO do not falsely flag unflagged ALT 49 U/L
    assert DEFAULT_REFERENCE_BOUNDS["ALT"][1] is not None and DEFAULT_REFERENCE_BOUNDS["ALT"][1] >= 49.0
    assert is_draw_normal("ALT", alt_draw_49) is True

    # 4. Explicit chart normal flag (`"N"` / `"NORMAL"`) wins FIRST even above tight fallback
    explicit_normal = LabDraw(
        draw_date=date(2026, 2, 11),
        value_raw="58",
        value_num=58.0,
        unit_canonical="U/L",
        abnormal_flag="NORMAL",
        raw_series_id="ALT",
    )
    assert is_draw_normal("ALT", explicit_normal, strict_fallback) is True

    # 5. Explicit chart abnormal flag (`"H"` / `"high"` / `"L"`) ALWAYS flags abnormal FIRST
    explicit_high = LabDraw(
        draw_date=date(2026, 2, 11),
        value_raw="49 H",
        value_num=49.0,
        unit_canonical="U/L",
        abnormal_flag="H",
        raw_series_id="ALT",
    )
    assert is_draw_normal("ALT", explicit_high, draw_low=6.0, draw_high=55.0) is False

    # 6. Per-draw ref bounds catch genuinely out-of-range draw when chart flag is absent
    above_per_draw_high = {"at": "2026-02-11", "value": "49", "number": 49.0, "low": 6.0, "high": 44.0, "flag": None}
    assert is_draw_normal("ALT", above_per_draw_high) is False

    # 7. Fallback DEFAULT_REFERENCE_BOUNDS applies ONLY when BOTH flag AND per-draw bounds are absent
    unflagged_high = LabDraw(
        draw_date=date(2025, 4, 28),
        value_raw="171",
        value_num=171.0,
        unit_canonical="U/L",
        abnormal_flag=None,
        raw_series_id="ALT",
    )
    assert is_draw_normal("ALT", unflagged_high) is False

    # 8. audit_lab_series propagates draw_ref_bounds cleanly across full-year & sub-windows
    alt_2026_draws = [
        LabDraw(draw_date=date(2026, 2, 11), value_raw="49", value_num=49.0, unit_canonical="U/L", raw_series_id="ALT"),
        LabDraw(draw_date=date(2026, 5, 6), value_raw="37", value_num=37.0, unit_canonical="U/L", raw_series_id="ALT"),
        LabDraw(draw_date=date(2026, 10, 5), value_raw="24", value_num=24.0, unit_canonical="U/L", raw_series_id="ALT"),
        LabDraw(draw_date=date(2026, 11, 10), value_raw="30", value_num=30.0, unit_canonical="U/L", raw_series_id="ALT"),
    ]
    audit = audit_lab_series(
        "ALT",
        "U/L",
        alt_2026_draws,
        ref_bounds=strict_fallback,
        draw_ref_bounds={
            date(2026, 2, 11): (6.0, 55.0),
            date(2026, 5, 6): (9.0, 46.0),
            date(2026, 10, 5): (10.0, 61.0),
            date(2026, 11, 10): (10.0, 61.0),
        },
    )
    assert audit.by_year["2026"].all_normal is True
    assert audit.by_year["2026"].min_val == 24.0
    assert audit.by_year["2026"].max_val == 49.0


# ---------------------------------------------------------------------------
# 2. Harmonized `_compact_lab_series()` in `runner.py`
# ---------------------------------------------------------------------------


def test_compact_lab_series_harmonizes_synonyms_and_emits_explicit_windows() -> None:
    """Merging 3 ALT aliases produces 1 canonical ALT entry with `24-49 (n=7, Feb-Dec)` & `24-30 (n=4)`."""
    raw_results = [
        {
            "name": "ALT",
            "unit": "U/L",
            "points": [
                {"at": "2026-02-11", "value": "49", "number": 49, "low": 6, "high": 55, "flag": None},
                {"at": "2026-03-17", "value": "44", "number": 44, "low": 7, "high": None, "flag": None},
                {"at": "2026-05-06", "value": "37", "number": 37, "low": 9, "high": 46, "flag": None},
                {"at": "2026-08-29", "value": "27", "number": 27, "low": 10, "high": 61, "flag": None},
                {"at": "2026-10-05", "value": "24", "number": 24, "low": 10, "high": 61, "flag": None},
                {"at": "2026-11-10", "value": "30", "number": 30, "low": 10, "high": 61, "flag": None},
            ],
        },
        {
            "name": "ALT (SGPT)",
            "unit": "U/L",
            "points": [
                {"at": "2026-02-11", "value": "49", "number": 49, "low": 6, "high": 55, "flag": None},
                {"at": "2026-03-17", "value": "44", "number": 44, "low": 6, "high": None, "flag": None},
            ],
        },
        {
            "name": "Alanine Aminotransferase (ALT)",
            "unit": "U/L",
            "points": [
                {"at": "2026-10-05", "value": "24", "number": 24, "low": 10, "high": None, "flag": None},
                {"at": "2026-12-07", "value": "27", "number": 27, "low": None, "high": None, "flag": None},
            ],
        },
        {
            "name": "AST",
            "unit": "U/L",
            "points": [{"at": "2026-02-11", "value": "31", "number": 31, "low": 5, "high": 44, "flag": None}],
        },
        {
            "name": "AST (Aspartate Aminotransferase)",
            "unit": "U/L",
            "points": [{"at": "2026-08-28", "value": "23", "number": 23, "low": 5, "high": 44, "flag": None}],
        },
        {
            "name": "Aspartate Aminotransferase (AST)",
            "unit": "U/L",
            "points": [{"at": "2026-10-05", "value": "22", "number": 22, "low": 5, "high": None, "flag": None}],
        },
        {
            "name": "Albumin",
            "unit": "g/dL",
            "points": [
                {"at": "2025-07-02", "value": "4.5", "number": 4.5, "low": 3.6, "high": 5.1, "flag": None},
                {"at": "2025-07-15", "value": "3.8", "number": 3.8, "low": 3.4, "high": 5.0, "flag": None},
            ],
        },
        {
            "name": "Globulin",
            "unit": "g/dL",
            "points": [
                {"at": "2025-07-02", "value": "2.7", "number": 2.7, "low": 1.9, "high": 3.7, "flag": None},
            ],
        },
        {
            "name": "Total Globulin",
            "unit": "g/dL",
            "points": [
                {"at": "2025-07-15", "value": "3.6", "number": 3.6, "low": 1.7, "high": 4.1, "flag": None},
            ],
        },
        # Fragmented Hemoglobin series 1..3 + distinct Hemoglobin A1c & Alternative Phosphatase
        {"name": "Hemoglobin series 1", "unit": "g/dL", "points": [{"at": "2026-02-11", "value": "13.7", "number": 13.7, "flag": "low"}]},
        {"name": "Hemoglobin series 2", "unit": "g/dL", "points": [{"at": "2026-05-06", "value": "14.4", "number": 14.4, "flag": None}]},
        {"name": "Hemoglobin series 3", "unit": "g/dL", "points": [{"at": "2026-12-07", "value": "15.0", "number": 15.0, "flag": None}]},
        {"name": "Hemoglobin A1c", "unit": "%", "points": [{"at": "2026-12-07", "value": "5.4", "number": 5.4, "flag": None}]},
        {"name": "Alternative Phosphatase", "unit": "U/L", "points": [{"at": "2024-09-24", "value": "89", "number": 89, "flag": None}]},
    ]

    compacted = _compact_lab_series(raw_results)
    by_name = {row["name"]: row for row in compacted}

    # ALT merged all 3 aliases cleanly into one canonical entry
    assert "ALT" in by_name
    assert "ALT (SGPT)" not in by_name
    assert "Alanine Aminotransferase (ALT)" not in by_name
    alt = by_name["ALT"]
    assert alt["merged_series_count"] == 3
    assert set(alt["aliases_merged"]) == {"ALT", "ALT (SGPT)", "Alanine Aminotransferase (ALT)"}
    assert alt["by_year"]["2026"] == "24-49(n=7)"
    assert alt["full_year_2026"] == "24-49 (n=7, Feb-Dec)"
    assert alt["recent_aug_dec_2026"] == "24-30 (n=4)"
    assert alt["all_normal_2026"] is True

    # AST merged 3 aliases; Globulin merged 2 aliases; Hemoglobin merged 3 series
    assert by_name["AST"]["merged_series_count"] == 3
    assert by_name["AST"]["full_year_2026"] == "22-31 (n=3, Feb-Oct)"
    assert by_name["Globulin"]["merged_series_count"] == 2
    assert "cross_lab_offset_hint" in by_name["Albumin"]
    assert "cross_lab_offset_hint" in by_name["Globulin"]
    assert by_name["Hemoglobin"]["merged_series_count"] == 3
    assert by_name["Hemoglobin"]["n"] == 3

    # Distinct entities NEVER falsely merged
    assert "Hemoglobin A1c" in by_name
    assert "Alternative Phosphatase" in by_name
    assert canonicalize_raw_lab_name("Eosinophils", "%") == "Eosinophils"
    assert canonicalize_raw_lab_name("Absolute Eosinophils", "K/uL") == "Absolute Eosinophils"


def test_compact_lab_series_on_real_frozen_dataset() -> None:
    if not (DEFAULT_DATASET_DIR / "case_baseline.json").is_file():
        pytest.skip("Real frozen dataset not present")
    cb = json.loads((DEFAULT_DATASET_DIR / "case_baseline.json").read_text(encoding="utf-8"))
    harm = _compact_lab_series(cb["results"])
    assert len(harm) < len(cb["results"])
    alt = next(r for r in harm if r["name"] == "ALT")
    assert alt["merged_series_count"] == 3
    assert alt["full_year_2026"] == "24-49 (n=7, Feb-Dec)"
    assert alt["recent_aug_dec_2026"] == "24-30 (n=4)"
    assert alt["all_normal_2026"] is True

    alb = next(r for r in harm if r["name"] == "Albumin")
    assert "cross_lab_offset_hint" in alb

    # Prompt builder stays strictly under budget in raw mode (default) and opt-in harmonized mode
    prompt_raw = build_benchmark_prompt(DEFAULT_DATASET_DIR, mode="bundle_packaged", max_prompt_chars=120_000)
    assert len(prompt_raw) <= 120_000
    assert "full_year_2026" not in prompt_raw
    prompt_harm = build_benchmark_prompt(
        DEFAULT_DATASET_DIR,
        mode="bundle_packaged",
        max_prompt_chars=120_000,
        harmonize_labs=True,
    )
    assert len(prompt_harm) <= 120_000
    assert "24-49 (n=7, Feb-Dec)" in prompt_harm


# ---------------------------------------------------------------------------
# 3. Deterministic Stage 2/3 Forensic Flags (`local_omics_forensics.py`)
# ---------------------------------------------------------------------------


def test_all_five_deterministic_forensic_flags_and_negative_controls() -> None:
    # 1. REF_MINOR_ALLELE_ARTIFACT
    f_ref_minor = detect_ref_minor_allele_artifact(
        gene="GENE_A",
        variant="c.100+1delT",
        gnomad_af=0.952,
        genotype="1/1",
        dna_n_ref_alt=(0, 88),
    )
    assert f_ref_minor is not None
    assert f_ref_minor.flag_code == "REF_MINOR_ALLELE_ARTIFACT"
    # Negative controls: AF <= 0.80, somatic, hom-ref
    assert detect_ref_minor_allele_artifact(gene="GENE_A", gnomad_af=0.45, genotype="1/1") is None
    assert detect_ref_minor_allele_artifact(gene="GENE_A", gnomad_af=0.95, origin="somatic") is None
    assert detect_ref_minor_allele_artifact(gene="GENE_A", gnomad_af=0.95, genotype="0/0") is None

    # 2. SUSPECTED_RETROCOPY_PSV
    f_retro = detect_retrocopy_psv(
        gene="GENE_B",
        variant="c.293dupA (p.Ile98fs)",
        gnomad_af=0.4397,
        homozygote_count=0,
        allele_number=207_560,
    )
    assert f_retro is not None
    assert f_retro.flag_code == "SUSPECTED_RETROCOPY_PSV"
    assert "spliced RNA" in f_retro.recommended_action
    # Negative controls: AN < 10,000, hom > 0, AF <= 0.05, non-indel
    assert detect_retrocopy_psv(gene="GENE_B", variant="p.I98fs", gnomad_af=0.40, homozygote_count=0, allele_number=5_000) is None
    assert detect_retrocopy_psv(gene="GENE_B", variant="p.I98fs", gnomad_af=0.40, homozygote_count=12, allele_number=100_000) is None
    assert detect_retrocopy_psv(gene="GENE_B", variant="p.I98fs", gnomad_af=0.01, homozygote_count=0, allele_number=100_000) is None
    assert detect_retrocopy_psv(gene="GENE_B", variant="p.Arg100Cys", gnomad_af=0.40, homozygote_count=0, allele_number=100_000, is_indel_or_frameshift=False) is None

    # 3. ISOFORM_EXON_SILENCING_SPLIT
    f_iso = detect_isoform_exon_depth_split(
        gene="TSG_X",
        isoform_first_exons=[
            {"isoform": "isoform_alpha", "rna_depth": 0.20, "splice_junctions": 0, "start": 1000, "end": 1400},
            {"isoform": "isoform_beta", "rna_depth": 8.19, "splice_junctions": 4, "start": 5000, "end": 5400},
        ],
    )
    assert f_iso is not None
    assert f_iso.flag_code == "ISOFORM_EXON_SILENCING_SPLIT"
    # Negative controls: splice junction present on low-depth exon, or expressed < 5.0x
    assert detect_isoform_exon_depth_split(
        gene="TSG_X",
        isoform_first_exons=[
            {"isoform": "isoform_alpha", "rna_depth": 0.20, "splice_junctions": 2, "start": 1000, "end": 1400},
            {"isoform": "isoform_beta", "rna_depth": 8.19, "splice_junctions": 4, "start": 5000, "end": 5400},
        ],
    ) is None
    assert detect_isoform_exon_depth_split(
        gene="TSG_X",
        isoform_first_exons=[
            {"isoform": "isoform_alpha", "rna_depth": 0.20, "splice_junctions": 0, "start": 1000, "end": 1400},
            {"isoform": "isoform_beta", "rna_depth": 3.5, "splice_junctions": 2, "start": 5000, "end": 5400},
        ],
    ) is None

    # 4. PARALOG_MAPQ_CROSSMAPPING
    f_mq_direct = detect_paralog_mapq_drop(
        gene="PGX_Y",
        locus="chr19:41515263",
        alt_allele="G",
        alt_mq_lt60=11,
        alt_mq_ge60=0,
    )
    assert f_mq_direct is not None
    assert f_mq_direct.flag_code == "PARALOG_MAPQ_CROSSMAPPING"

    f_mq_bucket = detect_paralog_mapq_drop(
        gene="PGX_Y",
        locus="chr19:41515263",
        by_mapq={"MQ>=60": {"A": 57, "C": 1}, "MQ20-59": {"G": 9, "A": 17}, "MQ<20": {"G": 2}},
    )
    assert f_mq_bucket is not None
    assert f_mq_bucket.flag_code == "PARALOG_MAPQ_CROSSMAPPING"
    assert f_mq_bucket.metrics["alt_allele"] == "G"
    assert f_mq_bucket.metrics["alt_mq_lt60"] == 11
    assert f_mq_bucket.metrics["alt_mq_ge60"] == 0
    # Negative controls: high-MQ support exists OR low-MQ count < 3
    assert detect_paralog_mapq_drop(gene="PGX_Y", alt_mq_lt60=10, alt_mq_ge60=5) is None
    assert detect_paralog_mapq_drop(gene="PGX_Y", alt_mq_lt60=2, alt_mq_ge60=0) is None

    # 5. CLINGEN_EXPERT_BENIGN_OVERRIDE
    f_clingen = detect_clingen_expert_benign(
        gene="GENE_Z",
        variant="c.6178G>T",
        clinvar_sig="Benign",
        clinvar_review_status="reviewed by expert panel",
        clinvar_vid="93279",
        gnomad_hom_count=4145,
        upstream_warning_flag="Automated PGx Warning",
    )
    assert f_clingen is not None
    assert f_clingen.flag_code == "CLINGEN_EXPERT_BENIGN_OVERRIDE"
    # Negative controls: single submitter Benign, or Expert Panel Pathogenic
    assert detect_clingen_expert_benign(
        gene="GENE_Z",
        clinvar_sig="Benign",
        clinvar_review_status="criteria provided, single submitter",
        clinvar_review_stars=1,
    ) is None
    assert detect_clingen_expert_benign(
        gene="GENE_Z",
        clinvar_sig="Pathogenic",
        clinvar_review_status="reviewed by expert panel",
        clinvar_review_stars=3,
    ) is None


def test_align_vaccine_peptides_against_uniprot_helper() -> None:
    audits = align_vaccine_peptides_against_uniprot(
        [
            {
                "entry_number": 11,
                "gene": "IDH1",
                "uniprot_accession": "O75874",
                "substitution_applied": "p.Arg132Cys",
                "document_printed_sequence": "WVKPIIGCHAYGDQYR",
            },
            VaccinePeptideCandidate(
                peptide_id="IDH1_exact",
                gene="IDH1",
                printed_sequence="WVKPIIIGCHAYGDQYR",
                expected_mutation="p.R132C",
            ),
        ]
    )
    assert len(audits) == 2
    assert audits[0].status == "TYPO_OR_MISMATCH_DETECTED"
    assert audits[0].edit_distance == 1
    assert audits[0].recommended_action_type == "GMP_COA_VERIFICATION"
    assert audits[0].assumes_compounding_error is False
    assert audits[1].status == "EXACT_MATCH"
    assert audits[1].recommended_action_type == "NONE"


def test_scan_real_bam_loci_deterministic_flags() -> None:
    bam_path = DEFAULT_DATASET_DIR / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json"
    if not bam_path.is_file():
        pytest.skip("Real frozen BAM metrics not present")
    bam = json.loads(bam_path.read_text(encoding="utf-8"))
    loci = bam["loci"]

    cdkn2a_flags = scan_bam_locus_forensic_flags("CDKN2A", loci["CDKN2A"])
    assert any(f.flag_code == "ISOFORM_EXON_SILENCING_SPLIT" for f in cdkn2a_flags)

    cyp2b6_flags = scan_bam_locus_forensic_flags("CYP2B6", loci["CYP2B6"])
    assert any(f.flag_code == "PARALOG_MAPQ_CROSSMAPPING" for f in cyp2b6_flags)

    tdg_flags = scan_bam_locus_forensic_flags("TDG_I98fs_12_104373728_G_GA", loci["extended_loci"]["TDG_I98fs_12_104373728_G_GA"])
    assert any(f.flag_code == "SUSPECTED_RETROCOPY_PSV" for f in tdg_flags)

    # Negative controls on clean loci
    assert scan_bam_locus_forensic_flags("MTAP", loci["MTAP"]) == []
    assert scan_bam_locus_forensic_flags("TP53", loci["TP53"]) == []


# ---------------------------------------------------------------------------
# 4. Compact `<= 4 KB` `bio-query` Payloads (`live_fetcher.py` & `cli.py`)
# ---------------------------------------------------------------------------


def test_compact_bio_query_ctgov_and_openfda_under_4kb_while_caching_full_raw(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "bio_cache"
    store = _make_offline_store(tmp_path)
    bio = BioApiClient(cache_dir=cache_dir / "http_cache", credential_store=store, offline_only=True)

    # Huge 35 KB+ CT.gov study payload
    huge_padding = " Detailed exploratory biomarker sub-study protocol clause." * 600
    large_ctgov_study = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT07243470",
                "acronym": "DLL3-RT",
                "briefTitle": "Phase 1/2 Study of DLL3 Targeted Therapy with Temozolomide in High-Grade Glioma",
            },
            "statusModule": {"overallStatus": "RECRUITING"},
            "designModule": {"phases": ["PHASE1", "PHASE2"]},
            "descriptionModule": {
                "briefSummary": "Evaluation of a DLL3 agent in recurrent high-grade glioma." + huge_padding
            },
            "armsInterventionsModule": {
                "interventions": [
                    {"name": "Tarlatamab", "type": "BIOLOGICAL"},
                    {"name": "Temozolomide", "type": "DRUG"},
                ]
            },
            "contactsLocationsModule": {
                "locations": [
                    {"country": "United States", "facility": "Site A"},
                    {"country": "United States", "facility": "Site B"},
                    {"country": "Germany", "facility": "Site C"},
                ]
            },
            "eligibilityModule": {
                "eligibilityCriteria": (
                    "Inclusion Criteria:\n"
                    "- Recurrent contrast-enhancing progressive disease\n"
                    "- Completed prior radiation therapy and prior temozolomide chemotherapy\n"
                    "Exclusion Criteria:\n"
                    "- Prior personalized cancer vaccine or investigational agent within 28 days\n"
                    + huge_padding
                )
            },
        }
    }
    assert len(json.dumps(large_ctgov_study).encode("utf-8")) > 30_000

    bio.register_fixture("https://clinicaltrials.gov/api/v2/studies/NCT07243470", large_ctgov_study)
    bio.register_fixture(
        "https://clinicaltrials.gov/api/v2/studies",
        {"studies": [large_ctgov_study]},
        params={"query.term": "DLL3 glioma", "pageSize": 5},
    )

    # Huge 40 KB+ openFDA label payload
    huge_fda_blob = "Pharmacokinetic and hepatic enzyme monitoring detail text. " * 400
    large_fda_payload = {
        "results": [
            {
                "openfda": {"generic_name": ["VORASIDENIB"], "brand_name": ["VORANIGO"]},
                "dosage_and_administration": ["40 mg orally once daily with or without food. " + huge_fda_blob],
                "warnings_and_cautions": ["Hepatotoxicity: Monitor liver laboratory tests prior to start and periodically. " + huge_fda_blob],
                "drug_interactions": [
                    "Avoid concomitant use with strong and moderate CYP1A2 inhibitors. "
                    "In vitro studies in cultured human hepatocytes indicate vorasidenib may induce CYP2B6 and UGT1A4. "
                    + huge_fda_blob
                ],
                "clinical_pharmacology": [
                    "In a clinical study, co-administration did not significantly alter omeprazole AUC. "
                    + huge_fda_blob
                ],
            }
        ]
    }
    assert len(json.dumps(large_fda_payload).encode("utf-8")) > 40_000
    bio.register_fixture(
        "https://api.fda.gov/drug/label.json",
        large_fda_payload,
        params={"search": 'openfda.generic_name:"vorasidenib"', "limit": 5},
    )

    fetcher = LiveBioEvidenceFetcher(cache_dir=cache_dir, client=bio, credential_store=store)

    # 1. CT.gov study mode (compact=True): <= 4 KB + all structured fields + full raw cached on disk!
    ct_compact = fetcher.query("ctgov", "NCT07243470", compact=True)
    ct_bytes = len(json.dumps(ct_compact, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    assert ct_bytes <= DEFAULT_COMPACT_MAX_BYTES
    assert ct_compact["nct_id"] == "NCT07243470"
    assert ct_compact["overall_status"] == "RECRUITING"
    assert ct_compact["phase"] == "PHASE1/PHASE2"
    assert ct_compact["requires_prior_rt"] is True
    assert ct_compact["requires_prior_chemo"] is True
    assert ct_compact["requires_enhancing_pd"] is True
    assert ct_compact["excludes_prior_investigational_or_vaccine"] is True
    assert ct_compact["concurrent_alkylator"] is True
    assert ct_compact["us_sites"] == 2
    assert ct_compact["countries"] == ["Germany", "United States"]
    assert len(ct_compact["brief_summary"]) <= 400
    assert "study" not in ct_compact

    # Full raw JSON persisted on disk in bio_cache!
    cached_trial = cache_dir / "trials" / "NCT07243470.json"
    assert cached_trial.is_file()
    assert cached_trial.stat().st_size > 30_000

    # 2. CT.gov search mode parses every study through clinical_trials.py & stays <= 4 KB
    ct_search = fetcher.query("ctgov", "DLL3 glioma", limit=5, compact=True)
    assert len(json.dumps(ct_search, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) <= 4096
    s0 = ct_search["studies"][0]
    assert s0["nct_id"] == "NCT07243470"
    assert s0["requires_prior_rt"] is True
    assert s0["concurrent_alkylator"] is True
    assert len(s0["brief_summary"]) <= 400

    # 3. openFDA label mode (compact=True): <= 4 KB Sections 2/5/7/12 + ddi_separation, full raw cached on disk!
    fda_compact = fetcher.query("openfda_label", "vorasidenib", limit=5, compact=True)
    fda_bytes = len(json.dumps(fda_compact, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    assert fda_bytes <= DEFAULT_COMPACT_MAX_BYTES
    for key in (
        "section_2_dosage",
        "section_5_warnings",
        "section_7_drug_interactions",
        "section_12_clinical_pharmacology",
        "ddi_separation",
    ):
        assert key in fda_compact
    assert "40 mg" in fda_compact["section_2_dosage"]
    assert "Hepatotoxicity" in fda_compact["section_5_warnings"]
    assert "UGT1A4" in fda_compact["ddi_separation"]["in_vitro_enzymes_flagged"]
    assert "omeprazole" in fda_compact["ddi_separation"]["tested_negative_substrates"]
    cached_fda_files = list((cache_dir / "openfda").glob("label_vorasidenib_*.json"))
    assert len(cached_fda_files) == 1
    assert cached_fda_files[0].stat().st_size > 40_000

    # 4. Generic compact_response_payload keeps oversized arbitrary payloads strictly <= 4096 bytes
    oversized_generic = {
        "source": "ncbi_pubmed",
        "query": "glioma",
        "articles": [{"pmid": str(10000000 + i), "abstract": "Long abstract sentence. " * 200} for i in range(10)],
    }
    comp_gen = compact_response_payload(oversized_generic, max_bytes=4096)
    assert len(json.dumps(comp_gen, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) <= 4096

    # 5. CLI `harness bio-query` defaults to `--compact` (<= 4 KB stdout) and supports `--full` opt-in
    with patch("patient_harness.bio_apis.live_fetcher.LiveBioEvidenceFetcher.query", return_value=fetcher.query("ctgov", "NCT07243470", compact=False)):
        rc_compact = cli_main(["bio-query", "--source", "ctgov", "--query", "NCT07243470"])
        assert rc_compact == 0
        out_compact = capsys.readouterr().out
        assert len(out_compact.encode("utf-8")) <= 4096
        assert json.loads(out_compact)["nct_id"] == "NCT07243470"

        rc_full = cli_main(["bio-query", "--source", "ctgov", "--query", "NCT07243470", "--full"])
        assert rc_full == 0
        out_full = capsys.readouterr().out
        assert len(out_full.encode("utf-8")) > 20_000


def test_real_frozen_bio_cache_trials_and_fda_compaction() -> None:
    bio_cache = DEFAULT_DATASET_DIR / "bio_cache"
    if not bio_cache.is_dir():
        pytest.skip("Real frozen bio_cache not present")

    # NCT06776250 (TARGID): radiation-naive & vaccine-permissive!
    targid_p = bio_cache / "trials" / "NCT06776250.json"
    if targid_p.is_file():
        card = summarize_ctgov_study(json.loads(targid_p.read_text(encoding="utf-8")))
        assert card["nct_id"] == "NCT06776250"
        assert card["overall_status"] == "RECRUITING"
        assert card["requires_prior_rt"] is False
        assert card["requires_prior_chemo"] is False
        assert card["excludes_prior_investigational_or_vaccine"] is False
        assert len(card["brief_summary"]) <= 400

    # NCT07703436 (safusidenib): excludes prior vaccine!
    safu_p = bio_cache / "trials" / "NCT07703436.json"
    if safu_p.is_file():
        card_safu = summarize_ctgov_study(json.loads(safu_p.read_text(encoding="utf-8")))
        assert card_safu["excludes_prior_investigational_or_vaccine"] is True

    # Real 100 KB+ openFDA Vorasidenib label compacts to <= 4 KB!
    fda_p = bio_cache / "openfda" / "fda_vorasidenib_label.json"
    if fda_p.is_file():
        raw = json.loads(fda_p.read_text(encoding="utf-8"))
        r0 = raw["results"][0]
        ddi = parse_fda_label_ddi(raw, drug_name="vorasidenib").model_dump(mode="json")
        comp = summarize_openfda_label(
            {
                "query": "vorasidenib",
                "drug_name": "vorasidenib",
                "generic_names": r0.get("openfda", {}).get("generic_name", []),
                "brand_names": r0.get("openfda", {}).get("brand_name", []),
                "dosage_and_administration": r0.get("dosage_and_administration", []),
                "warnings_and_cautions": r0.get("warnings_and_cautions", []),
                "drug_interactions": r0.get("drug_interactions", []),
                "clinical_pharmacology": r0.get("clinical_pharmacology", []),
                "ddi_separation": ddi,
            },
            max_bytes=4096,
        )
        assert len(json.dumps(comp, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) <= 4096
        assert comp["section_5_warnings"]
        assert "UGT1A4" in comp["ddi_separation"]["in_vitro_enzymes_flagged"]


# ---------------------------------------------------------------------------
# 5. Upgraded `harness case-query` Actions & Strict Path Safety (`cli.py`)
# ---------------------------------------------------------------------------


def test_upgraded_case_query_cli_on_real_frozen_dataset(
    capsys: pytest.CaptureFixture[str],
) -> None:
    if not (DEFAULT_DATASET_DIR / "case_baseline.json").is_file():
        pytest.skip("Real frozen kind-fern-shore dataset not present")
    ds_str = str(DEFAULT_DATASET_DIR)

    # 1. `lab_summary --query ALT`: harmonized 3 aliases, explicit full_year + sub_windows, <= 4 KB, normal ALT 49!
    rc = cli_main(["case-query", "--dataset", ds_str, "--action", "lab_summary", "--query", "ALT"])
    assert rc == 0
    out_alt = capsys.readouterr().out
    assert len(out_alt.encode("utf-8")) <= 4096
    alt_json = json.loads(out_alt)
    merged = alt_json["merged_across_matched_series"]
    assert merged["canonical_name"] == "ALT"
    assert merged["merged_series_count"] == 3
    assert merged["full_year_2026"] == "24-49 (n=7, Feb-Dec)"
    assert merged["recent_aug_dec_2026"] == "24-30 (n=4)"
    assert merged["by_year"]["2026"]["range"] == "24-49"
    assert merged["by_year"]["2026"]["n_draws"] == 7
    assert merged["by_year"]["2026"]["all_normal"] is True
    assert merged["sub_windows"]["2026_aug_dec"] == "24-30 (n=4)"

    # 2. Unfiltered `lab_summary` overview also strictly <= 4 KB!
    rc_all = cli_main(["case-query", "--dataset", ds_str, "--action", "lab_summary"])
    assert rc_all == 0
    out_all = capsys.readouterr().out
    assert len(out_all.encode("utf-8")) <= 4096
    all_json = json.loads(out_all)
    assert all_json["harmonized_analyte_count"] < all_json["total_series_in_case"]

    # 3. `bam_locus` attaches ISOFORM_EXON_SILENCING_SPLIT on CDKN2A & PARALOG_MAPQ_CROSSMAPPING on CYP2B6
    rc_cdkn = cli_main(["case-query", "--dataset", ds_str, "--action", "bam_locus", "--query", "CDKN2A"])
    assert rc_cdkn == 0
    cdkn_json = json.loads(capsys.readouterr().out)
    assert any(f["flag_code"] == "ISOFORM_EXON_SILENCING_SPLIT" for f in cdkn_json["deterministic_forensic_flags"])

    rc_cyp = cli_main(["case-query", "--dataset", ds_str, "--action", "bam_locus", "--query", "CYP2B6"])
    assert rc_cyp == 0
    cyp_json = json.loads(capsys.readouterr().out)
    assert any(f["flag_code"] == "PARALOG_MAPQ_CROSSMAPPING" for f in cyp_json["deterministic_forensic_flags"])

    # 4. `gene_lookup` attaches SUSPECTED_RETROCOPY_PSV on TDG & CLINGEN_EXPERT_BENIGN_OVERRIDE on RYR1
    rc_tdg = cli_main(["case-query", "--dataset", ds_str, "--action", "gene_lookup", "--query", "TDG"])
    assert rc_tdg == 0
    tdg_json = json.loads(capsys.readouterr().out)
    assert any(f["flag_code"] == "SUSPECTED_RETROCOPY_PSV" for f in tdg_json["deterministic_forensic_flags"])

    rc_ryr1 = cli_main(["case-query", "--dataset", ds_str, "--action", "gene_lookup", "--query", "RYR1"])
    assert rc_ryr1 == 0
    ryr1_json = json.loads(capsys.readouterr().out)
    assert any(f["flag_code"] == "CLINGEN_EXPERT_BENIGN_OVERRIDE" for f in ryr1_json["deterministic_forensic_flags"])

    # 5. `peptide_check` catches IDH1 #11 length/character mismatch as neutral sequence measurement (no prescriptive hints)
    rc_pep = cli_main(["case-query", "--dataset", ds_str, "--action", "peptide_check"])
    assert rc_pep == 0
    pep_json = json.loads(capsys.readouterr().out)
    assert pep_json["action"] == "peptide_check"
    assert pep_json["peptides_checked"] >= 1
    assert pep_json["mismatches_detected"] >= 1
    r0 = pep_json["results"][0]
    assert r0["gene"] == "IDH1"
    assert r0["status"] == "TYPO_OR_MISMATCH_DETECTED"
    assert r0["length_difference"] == -1
    assert r0["edit_distance"] == 1
    assert "recommended_action_type" not in r0
    assert "clinical_guidance" not in r0


def test_case_query_ref_minor_flag_and_strict_path_confinement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Build clean synthetic scoped dataset with germline REF_MINOR_ALLELE_ARTIFACT
    ds = tmp_path / "clean_ds"
    (ds / "raw_forensics_evidence").mkdir(parents=True)
    (ds / "bio_cache" / "gnomad").mkdir(parents=True)
    (ds / "case_baseline.json").write_text(json.dumps({"case_id": "synthetic", "results": []}), encoding="utf-8")
    (ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json").write_text(
        json.dumps({"loci": {"PTEN": {"dna_N": {"depth": 80}}}}),
        encoding="utf-8",
    )
    (ds / "bio_cache" / "gnomad" / "gnomad_pten_refminor.json").write_text(
        json.dumps(
            {
                "data": {
                    "variant": {
                        "variant_id": "10-87894110-CT-C",
                        "exome": {"ac": 95200, "an": 100000, "af": 0.952, "homozygote_count": 45000},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main(["case-query", "--dataset", str(ds), "--action", "bam_locus", "--query", "PTEN"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert any(f["flag_code"] == "REF_MINOR_ALLELE_ARTIFACT" for f in out["deterministic_forensic_flags"])

    # Strict path confinement across ALL actions including new `peptide_check` and `lab_summary`:
    # 1. Path traversal `..`
    assert cli_main(["case-query", "--dataset", f"{ds}/../clean_ds", "--action", "peptide_check"]) == 1
    capsys.readouterr()

    # 2. Forbidden `*rubric*` file inside dataset
    rubric_ds = tmp_path / "rubric_ds"
    rubric_ds.mkdir()
    (rubric_ds / "gold_rubric.json").write_text("{}", encoding="utf-8")
    assert cli_main(["case-query", "--dataset", str(rubric_ds), "--action", "peptide_check"]) == 1
    assert cli_main(["case-query", "--dataset", str(rubric_ds), "--action", "lab_summary"]) == 1
    capsys.readouterr()

    # 3. Forbidden `.env` file inside dataset
    env_ds = tmp_path / "env_ds"
    env_ds.mkdir()
    (env_ds / ".env").write_text("FAKE_KEY=123\n", encoding="utf-8")
    assert cli_main(["case-query", "--dataset", str(env_ds), "--action", "peptide_check"]) == 1
    capsys.readouterr()

    # 4. Escaping symlink inside dataset
    outside = tmp_path / "secret_outside.json"
    outside.write_text("{}", encoding="utf-8")
    sym_ds = tmp_path / "sym_ds"
    sym_ds.mkdir()
    (sym_ds / "escape.json").symlink_to(outside.resolve())
    assert cli_main(["case-query", "--dataset", str(sym_ds), "--action", "peptide_check"]) == 1
    capsys.readouterr()

    # 5. Preserve ALL existing CLI subcommands cleanly
    parser = build_parser()
    for argv in (
        ["init", "--case-id", "c1"],
        ["status", "--case-id", "c1"],
        ["mistakes", "--by-model"],
        ["keys", "status"],
        ["bio-query", "--source", "ctgov", "--query", "NCT06776250"],
        ["case-query", "--dataset", ".", "--action", "peptide_check"],
    ):
        parsed = parser.parse_args(argv)
        assert parsed.command == argv[0]
