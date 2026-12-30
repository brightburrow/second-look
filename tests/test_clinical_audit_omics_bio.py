"""Comprehensive 100% offline clinical-audit verification tests for Stage 2B, Stage 2C & Stage 3A.

Covers every Wave 1 clinical/bioinformatics fix owned by `omics-bio` with `NO_NETWORK=1`
(zero live network calls, zero real secrets, zero directive-language or neutral-JSON violations).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import subprocess
from typing import Any

import httpx
import pytest

from patient_harness.bio_apis.live_fetcher import LiveBioEvidenceFetcher
from patient_harness.bio_apis.openalex_and_alphagenome import (
    _is_lcl_track_key,
    parse_openalex_work,
)
from patient_harness.bio_apis.precision_oncology import (
    CPIC_LEVEL_A_FALLBACK_TABLE,
    EnsemblRestClient,
    OncoKbClient,
    apply_cyp2d6_phenoconversion,
    make_ensembl_assembly_mapper,
    make_ensembl_sequence_fetcher,
    summarize_oncokb_payload,
    translate_pgx_diplotype_to_phenotype,
    verify_grch38_liftover_ref_base,
)
from patient_harness.bio_apis.rate_limiter import BioApiClient
from patient_harness.compute.backends import (
    ColabComputeBackend,
    GcpBatchComputeBackend,
    dispatch_stage2c_compute,
    sanitize_sam_header_phi,
    slice_target_loci_mini_bams,
)
from patient_harness.compute.bam_forensics import (
    BamLocusQuery,
    compute_gc_normalized_exon_depth,
    count_splice_junctions_from_sam,
    measure_tandem_repeat_alleles,
    preflight_fastq_file,
    run_local_bam_forensics,
    stratify_locus_by_mapq,
    summarize_sam_structural_metrics,
)
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.policy import PolicyViolationError
from patient_harness.forensics.alphagenome_runner import (
    AlphaGenomeTrackRecord,
    AlphaGenomeVusCandidate,
    AsoCandidateSpec,
    design_steric_blocking_asos,
    load_calibration_thresholds,
    reverse_complement_dna,
    run_alphagenome_vus_funnel,
)
from patient_harness.forensics.local_omics_forensics import (
    ChipVariantInput,
    CnvExpressionInput,
    SpecimenAssayMetadata,
    VaccinePeptideCandidate,
    VariantAuditCandidate,
    audit_cnv_against_rna_expression,
    audit_preanalytical_tissue_and_assay_adequacy,
    audit_vaccine_peptides_against_uniprot,
    audit_variant_candidate,
    build_pan_tumor_biomarker_matrix,
    candidate_from_vcf_record,
    candidates_from_vcf_record,
    detect_clinical_paralog_watchlist_locus,
    detect_internal_oncogenic_exon_skipping_or_deletion,
    detect_paralog_mapq_drop,
    detect_suspected_chip_variant,
    run_local_omics_forensics,
    scan_bam_locus_forensic_flags,
    triage_tumor_only_germline_conversion,
)
from patient_harness.grounding.ontology_tables import (
    CLINICAL_PARALOG_WATCHLIST,
    lookup_cpic_gene,
    resolve_oncotree_code,
)
from patient_harness.ingest.genomics_archive_adapter import (
    LiftoverInterval,
    liftover_coordinate,
    pair_cnv_records_with_rna,
    parse_cnv_table_text,
    parse_vcf_text,
    scan_genomics_archive,
)
from patient_harness.schemas.contracts import CasePolicyMode
from patient_harness.verifiers.preflight_gate import _DIRECTIVE_PATTERNS

_NEUTRAL_FORBIDDEN_WORDS = (
    "brightburrow",
    "debunk",
    "artifact",
    "false_positive",
    "false positive",
    "silenced",
    "benign",
    "pathogenic",
    "recommend",
    "pseudogene",
    "contraindicated",
    "ineligible",
)


def _assert_non_directive(texts: list[str]) -> None:
    for txt in texts:
        for rule_name, pat in _DIRECTIVE_PATTERNS:
            assert pat.search(txt) is None, f"Directive violation ({rule_name}) in: {txt!r}"


# ===========================================================================
# 1. Stage 2B — Archive CNV Parsing, Minus-Strand Indel Liftover & VCF Parsing
# ===========================================================================


def test_stage2b_cnv_table_ingestion_and_minus_strand_indel_liftover(tmp_path: Path) -> None:
    gen_dir = tmp_path / "archive"
    gen_dir.mkdir()
    cnv_tsv = (
        "gene\tchrom\tstart\tend\tcopy_number\tlog2_ratio\tcall_type\tbaf\tpipeline\n"
        "ERBB2\tchr17\t39700000\t39730000\t9.4\t2.23\tAMP\t0.89\tfacets\n"
        "CDKN2A\tchr9\t21967751\t21995300\t0.1\t-4.32\tHOMDEL\t0.50\tfacets\n"
    )
    (gen_dir / "tumor.cnv.tsv").write_text(cnv_tsv, encoding="utf-8")

    scan = scan_genomics_archive(gen_dir, case_id="case_cnv_01")
    assert scan.cnv_files == ["tumor.cnv.tsv"]
    assert len(scan.parsed_cnv_records) == 2
    assert "cnv" in scan.coverage_manifest.modalities_present
    assert scan.parsed_cnv_records[0].gene == "ERBB2"
    assert scan.parsed_cnv_records[0].call_type == "AMP"
    assert scan.parsed_cnv_records[1].gene == "CDKN2A"
    assert scan.parsed_cnv_records[1].call_type == "HOMDEL"

    paired = pair_cnv_records_with_rna(
        scan.parsed_cnv_records,
        rna_tpm_by_gene={"ERBB2": 1.1, "CDKN2A": 18.0},
        gtex_normal_tpm_by_gene={"ERBB2": 12.0},
    )
    assert len(paired) == 2
    assert paired[0]["gene"] == "ERBB2" and paired[0]["approx_tpm"] == 1.1

    # Also test CSV parsing with log2-only copy-number derivation
    csv_recs = parse_cnv_table_text("symbol,log2\nMET,1.8\n", source_path="sample.cnv.csv")
    assert len(csv_recs) == 1
    assert csv_recs[0].gene == "MET"
    assert csv_recs[0].copy_number == pytest.approx(2.0 * (2.0 ** 1.8), rel=1e-3)

    # Minus-strand indel liftover:
    # GRCh37 99..103 (+) = G A G T C  <-- inverted -->  GRCh38 200..204 (+) = G A C T C
    # Deleting GT (101..102 on GRCh37, VCF pos=100 REF=AGT ALT=A) deletes AC (201..202 on GRCh38)
    # -> exact 5'-reanchored GRCh38 VCF indel is pos=200 REF=GAC ALT=G!
    inv = LiftoverInterval(
        grch37_chrom="12",
        grch37_start=99,
        grch37_end=103,
        grch38_chrom="chr12",
        grch38_start=200,
        grch38_end=204,
        strand="-",
    )
    # (a) Without target reference sequence -> fails closed with ref_base_verified=False
    unverified_del = liftover_coordinate(
        "12",
        100,
        "AGT",
        "A",
        source_build="GRCh37",
        target_build="GRCh38",
        intervals=[inv],
    )
    assert unverified_del.ref_base_verified is False
    assert unverified_del.reanchored_5prime is False
    assert unverified_del.failure_reason is not None and "5' VCF padding" in unverified_del.failure_reason

    # (b) With target reference sequence -> re-anchors onto GRCh38 pos 200 ('G'): GAC > G!
    verified_del = liftover_coordinate(
        "12",
        100,
        "AGT",
        "A",
        source_build="GRCh37",
        target_build="GRCh38",
        intervals=[inv],
        reference_windows={"chr12": (200, "GACTC")},
        reanchor_minus_strand_indels=True,
    )
    assert verified_del.ref_base_verified is True
    assert verified_del.reanchored_5prime is True
    assert verified_del.target_coord == "chr12:200:GAC>G"

    # (c) Minus-strand insertion: GRCh37 99..102 (+) = G A T C <-> GRCh38 200..203 (+) = G A T C
    # Inserting CC after pos 100 ('A') on GRCh37 (pos=100 REF=A ALT=ACC) inserts GG after 201 ('A') on GRCh38 -> pos=201 REF=A ALT=AGG!
    inv_ins = LiftoverInterval(
        grch37_chrom="12",
        grch37_start=99,
        grch37_end=102,
        grch38_chrom="chr12",
        grch38_start=200,
        grch38_end=203,
        strand="-",
    )
    verified_ins = liftover_coordinate(
        "12",
        100,
        "A",
        "ACC",
        source_build="GRCh37",
        target_build="GRCh38",
        intervals=[inv_ins],
        reference_windows={"chr12": (200, "GATC")},
        reanchor_minus_strand_indels=True,
    )
    assert verified_ins.ref_base_verified is True
    assert verified_ins.reanchored_5prime is True
    assert verified_ins.target_coord == "chr12:201:A>AGG"


def test_stage2b_vcf_csq_ann_multiallelic_tn_columns_and_unfiltered_qc() -> None:
    vcf_text = (
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38\n"
        "##normal_sample=PATIENT_WBC_NORMAL\n"
        "##tumor_sample=PATIENT_TUMOR_01\n"
        '##INFO=<ID=CSQ,Number=.,Type=String,Description="Consequence annotations from Ensembl VEP. Format: Allele|Consequence|IMPACT|SYMBOL|Feature|BIOTYPE|HGVSc|HGVSp|MANE_SELECT">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPATIENT_WBC_NORMAL\tPATIENT_TUMOR_01\n"
        "chr7\t140753336\t.\tA\tT,G\t99\t.\t"
        "CSQ=T|missense_variant|MODERATE|BRAF|ENST00000646891|protein_coding|ENST00000646891.2:c.1799T>A|ENSP00000493543.1:p.Val600Glu|NM_004333.6,"
        "G|synonymous_variant|LOW|BRAF|ENST00000646891|protein_coding|ENST00000646891.2:c.1799T>C|p.Val600=|NM_004333.6\t"
        "GT:AD:DP\t0/0:80,0,0:80\t0/1:50,35,2:87\n"
    )
    parsed = parse_vcf_text(vcf_text)
    assert parsed.tumor_sample_name == "PATIENT_TUMOR_01"
    assert parsed.normal_sample_name == "PATIENT_WBC_NORMAL"
    cands = candidates_from_vcf_record(parsed.variants[0])
    assert len(cands) == 2

    # Allele 0 (A>T, V600E): tumor AD=35/87, normal AD=0/80, unfiltered "." rescued to PASS
    c0 = cands[0]
    assert c0.gene == "BRAF"
    assert c0.hgvs_c == "c.1799T>A"
    assert c0.hgvs_p == "p.Val600Glu"
    assert c0.mane_transcript == "NM_004333.6"
    assert c0.bam_dna_t_alt_dp == (35, 87)
    assert c0.bam_dna_n_alt_dp == (0, 80)
    assert c0.caller_filter == "PASS"
    vv0, _, _ = audit_variant_candidate(c0)
    assert vv0.verdict == "VERIFIED_ACTIONABLE"

    # Allele 1 (A>G, synonymous, only 2 alt reads on unfiltered ".") -> quarantined low-qual unfiltered
    c1 = cands[1]
    assert c1.bam_dna_t_alt_dp == (2, 87)
    assert "low_qual_unfiltered" in c1.caller_filter
    vv1, ro1, _ = audit_variant_candidate(c1)
    assert vv1.verdict == "FALSE_POSITIVE_ARTIFACT"
    assert ro1 is not None

    # Unknown genome build without explicit ref_base_verified fails closed
    vcf_unknown_build = (
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr2\t208248389\t.\tG\tA\t99\tPASS\tANN=A|missense_variant|MODERATE|IDH1|IDH1|transcript|NM_005896.4|protein_coding|4/10|c.394C>T|p.Arg132Cys\n"
    )
    parsed_unk = parse_vcf_text(vcf_unknown_build)
    cand_unk = candidate_from_vcf_record(parsed_unk.variants[0])
    assert cand_unk.gene == "IDH1"
    assert cand_unk.hgvs_p == "p.Arg132Cys"
    assert cand_unk.ref_base_verified is False


def test_stage2b_somatic_vus_routing_clinvar_bypass_retrocopy_an_and_paralogs() -> None:
    # 1. Uncharacterized somatic missense & synonymous PASS variants MUST NOT be promoted to VERIFIED_ACTIONABLE
    for gene, hgvs_c, hgvs_p in (
        ("OR4F5", "c.35C>T", "p.Ala12Val"),
        ("TTN", "c.3000G>A", "p.Pro1000Pro"),
        ("BRAF", "c.300G>A", "p.Leu100="),
    ):
        vv_pas, ro_pas, _ = audit_variant_candidate(
            VariantAuditCandidate(
                gene=gene,
                hgvs_c=hgvs_c,
                hgvs_p=hgvs_p,
                grch38_coord="chr1:69124:C>T",
                origin="somatic",
                caller_filter="PASS",
            )
        )
        assert vv_pas.verdict == "VUS_FRONTIER_CANDIDATE"
        assert ro_pas is None

    # 2. Known somatic drivers & somatic Oncogenic override germline ClinVar Benign!
    vv_som_drv, ro_som_drv, _ = audit_variant_candidate(
        VariantAuditCandidate(
            gene="KRAS",
            hgvs_c="c.35G>A",
            hgvs_p="p.Gly12Asp",
            grch38_coord="chr12:25245350:C>T",
            origin="somatic",
            caller_filter="PASS",
            clinvar_sig="Benign",  # Misleading germline ClinVar submission must not filter KRAS G12D!
            clinvar_review_stars=3,
        )
    )
    assert vv_som_drv.verdict == "VERIFIED_ACTIONABLE"
    assert ro_som_drv is None

    # 3. Subpop-only AF > 0.80 with global AF = 0.25 MUST NOT trigger GRCH37_REF_MINOR_ALLELE
    vv_subpop, ro_subpop, _ = audit_variant_candidate(
        VariantAuditCandidate(
            gene="GENE_ANCESTRY",
            hgvs_c="c.100A>G",
            grch38_coord="chr1:100:A>G",
            origin="germline",
            caller_filter="PASS",
            gnomad_global_af=0.25,
            gnomad_max_pop_af=0.88,
            gnomad_hom_count=1200,
        )
    )
    assert vv_subpop.verdict == "VUS_FRONTIER_CANDIDATE"
    assert ro_subpop is None

    # 4. Retrocopy PSV Rule 4 requires gnomad_an >= 10,000 when gnomad_an is supplied
    vv_low_an, ro_low_an, _ = audit_variant_candidate(
        VariantAuditCandidate(
            gene="GENE_LOW_AN",
            hgvs_c="c.100delA",
            grch38_coord="chr1:100:CA>C",
            origin="germline",
            caller_filter="PASS",
            gnomad_global_af=0.08,
            gnomad_hom_count=0,
            gnomad_an=400,  # Low coverage AN < 10,000 -> must NOT filter as retrocopy PSV!
        )
    )
    assert vv_low_an.verdict == "VUS_FRONTIER_CANDIDATE"
    assert ro_low_an is None

    # 5. Bowtie2 (MAPQ ceiling 42) paralog drop detection + 8-gene clinical paralog watchlist
    flg_bt2 = detect_paralog_mapq_drop(
        gene="PMS2",
        locus="chr7:5973000",
        by_mapq={"MQ>=42": {"C": 55}, "MQ<42": {"T": 14}},
    )
    assert flg_bt2 is not None
    assert flg_bt2.flag_code == "PARALOG_MAPQ_CROSSMAPPING"
    assert flg_bt2.metrics["clean_mapq_cutoff"] == 42

    for p_gene in ("PMS2", "CHEK2", "PIK3CA", "CYP2D6", "CYP21A2", "SMN1", "IKBKG", "PKD1"):
        assert p_gene in CLINICAL_PARALOG_WATCHLIST
        iv = CLINICAL_PARALOG_WATCHLIST[p_gene]["grch38_interval"]
        chrom = CLINICAL_PARALOG_WATCHLIST[p_gene]["grch38_chrom"]
        mid_pos = (iv[0] + iv[1]) // 2
        w_flg = detect_clinical_paralog_watchlist_locus(
            gene=p_gene,
            grch38_coord=f"{chrom}:{mid_pos}:G>A",
            hgvs_c="c.1200G>A",
        )
        assert w_flg is not None and w_flg.flag_code == "PARALOG_MAPQ_CROSSMAPPING"
        _assert_non_directive([w_flg.summary, w_flg.recommended_action])


def test_stage2b_cnv_homdel_gain_amp_and_internal_exon_skipping() -> None:
    audits, _, ruled = audit_cnv_against_rna_expression(
        [
            # Concordant HOMDEL (low TPM) -> SILENT_NON_EXPRESSED, blocks=False (not an amp pitch)
            CnvExpressionInput(gene="CDKN2A", copy_number=0.1, call_type="HOMDEL", rna_value=0.3),
            # Discordant HOMDEL (high TPM = 24.0) -> LOW_EXPRESSION_CAVEAT flagging putative FFPE GC-dropout
            CnvExpressionInput(gene="PTEN", copy_number=0.0, call_type="HOMDEL", rna_value=24.0),
            # Low-level GAIN (CN=3.5) with tumor TPM (12) ~1.0x normal tissue baseline (11.5) -> LOW_EXPRESSION_CAVEAT
            CnvExpressionInput(
                gene="MET",
                copy_number=3.5,
                call_type="GAIN",
                rna_value=12.0,
                gtex_normal_brain_tpm=11.5,
            ),
            # High-level focal AMP (CN=14.0) with high tumor TPM (85.0) -> EXPRESSED_TARGET
            CnvExpressionInput(
                gene="ERBB2",
                copy_number=14.0,
                call_type="AMP",
                rna_value=85.0,
                gtex_normal_brain_tpm=6.0,
            ),
        ]
    )
    by_gene = {a.gene: a for a in audits}
    assert by_gene["CDKN2A"].status == "SILENT_NON_EXPRESSED"
    assert by_gene["CDKN2A"].blocks_targeted_therapy is False
    assert "biallelic" in by_gene["CDKN2A"].rationale
    assert by_gene["PTEN"].status == "LOW_EXPRESSION_CAVEAT"
    assert "Discordant CNV/RNA" in by_gene["PTEN"].rationale
    assert by_gene["MET"].status == "LOW_EXPRESSION_CAVEAT"
    assert "without transcriptional overexpression" in by_gene["MET"].rationale
    assert by_gene["ERBB2"].status == "EXPRESSED_TARGET"
    assert ruled == []

    # Internal oncogenic exon skipping & intragenic BRCA1 exon deletion
    met_skip = detect_internal_oncogenic_exon_skipping_or_deletion(
        gene="MET",
        splice_junction_counts={"MET_ex13->ex15": 19},
    )
    assert met_skip is not None and "MET exon 14 skipping" in met_skip.summary
    egfr_v3 = detect_internal_oncogenic_exon_skipping_or_deletion(
        gene="EGFR",
        splice_junction_counts={"EGFRvIII_ex1_ex8": 11},
    )
    assert egfr_v3 is not None and "EGFRvIII" in egfr_v3.summary
    ar_v7 = detect_internal_oncogenic_exon_skipping_or_deletion(
        gene="AR",
        splice_junction_counts={"AR_V7_ex3_CE3": 8},
    )
    assert ar_v7 is not None and "AR-V7" in ar_v7.summary
    brca_lgr = scan_bam_locus_forensic_flags(
        "BRCA1",
        {
            "gc_normalized_exon_depths": [
                {"exon": "ex12", "estimated_copy_number": 2.0},
                {"exon": "ex13", "estimated_copy_number": 0.48},
                {"exon": "ex14", "estimated_copy_number": 2.05},
            ]
        },
    )
    assert any("intragenic_exon_drop:ex13" in f.locus_or_variant for f in brca_lgr)


def test_stage2b_chip_esmo_preanalytical_pantumor_and_vaccine_peptides() -> None:
    # 1. CHIP: constitutional germline WBC VAF >= 0.35 excluded; AML suppressed; high-purity tissue >15% suppressed;
    #    ctDNA TP53 at 22% VAF exceeding 0.6% KRAS tumor shed flagged!
    assert (
        detect_suspected_chip_variant(
            ChipVariantInput(
                gene="TP53",
                variant="p.R248Q",
                vaf=0.49,
                assay_type="ctdna",
                matched_normal_sequenced=True,
                matched_normal_vaf=0.48,
                matched_normal_depth=120,
            )
        )
        is None
    )
    assert (
        detect_suspected_chip_variant(
            ChipVariantInput(gene="DNMT3A", variant="p.R882H", vaf=0.22, assay_type="tumor_only", tumor_type="AML")
        )
        is None
    )
    assert (
        detect_suspected_chip_variant(
            ChipVariantInput(
                gene="DNMT3A",
                variant="p.R882H",
                vaf=0.28,
                assay_type="tumor_only",
                tumor_purity=0.65,
            )
        )
        is None
    )
    ctdna_high_chip = detect_suspected_chip_variant(
        ChipVariantInput(
            gene="TP53",
            variant="p.R175H",
            vaf=0.22,
            assay_type="ctdna",
            ctdna_max_somatic_driver_vaf=0.006,
        )
    )
    assert ctdna_high_chip is not None and ctdna_high_chip.flag_code == "SUSPECTED_CHIP_ARTIFACT"
    ctdna_idh2_chip = detect_suspected_chip_variant(
        ChipVariantInput(gene="IDH2", variant="p.R140Q", vaf=0.03, assay_type="ctdna")
    )
    assert ctdna_idh2_chip is not None

    # 2. ESMO PMWG: 22% indel passes (>=0.20), <30y APC passes, founder CHEK2 c.1100delC & TP53 R337H (age 52) pass!
    esmo = triage_tumor_only_germline_conversion(
        [
            {"gene": "BRCA2", "variant": "c.5946delT", "vaf": 0.22},
            {"gene": "APC", "variant": "p.R1450*", "clinvar_sig": "Pathogenic", "vaf": 0.44, "patient_age_years": 24},
            {"gene": "CHEK2", "variant": "c.1100delC", "vaf": 0.24, "patient_age_years": 52},
            {"gene": "TP53", "variant": "p.Arg337His", "vaf": 0.46, "patient_age_years": 52},
            {"gene": "POLE", "variant": "p.Leu424Val", "vaf": 0.48, "patient_age_years": 49},
        ],
        matched_normal_sequenced=False,
    )
    assert {f.gene for f in esmo.flags} == {"BRCA2", "APC", "CHEK2", "TP53", "POLE"}

    # 3. Pre-analytical: named DNA-only panel (FoundationOne CDx) + ctDNA <1% TF + FFPE C>T deamination
    pre = audit_preanalytical_tissue_and_assay_adequacy(
        SpecimenAssayMetadata(
            specimen_id="spec_ctdna_ffpe",
            tumor_type="intrahepatic cholangiocarcinoma",
            sequencing_panel_type="FoundationOne CDx",
            ctdna_tumor_fraction=0.004,
            ffpe_low_vaf_snv_count=18,
            ffpe_low_vaf_ct_ga_fraction=0.83,
        )
    )
    assert "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT" in pre.flagged_codes
    assert "CTDNA_LOW_TUMOR_FRACTION_RISK" in pre.flagged_codes
    assert "FFPE_DEAMINATION_CT_ARTIFACT_RISK" in pre.flagged_codes
    _assert_non_directive([f.summary for f in pre.findings] + [f.recommended_action for f in pre.findings])

    # 4. Pan-tumor 9-marker matrix: TMB 0.65 Mb & bTMB -> INADEQUATE_ASSAY; breast HER2-low note;
    #    ovarian BRCA-WT without GIS/gLOH -> INADEQUATE_ASSAY; POLE non-hotspot EDM VUS with low TMB -> TESTED_NEGATIVE!
    mat_ovarian = build_pan_tumor_biomarker_matrix(
        tumor_type="high-grade serous ovarian cancer",
        biomarker_results={
            "TMB": {"value": 14.0, "assay": "Guardant360 ctDNA bTMB"},
            "POLE": {"value": "POLE p.Ala310Val"},
        },
        specimen_metadata=SpecimenAssayMetadata(
            dna_ngs_performed=True,
            rna_fusion_testing_performed=True,
            panel_genes=["BRCA1", "BRCA2", "POLE", "POLD1", "BRAF"],
        ),
    )
    by_bm = {e.biomarker_id: e for e in mat_ovarian.entries}
    assert by_bm["TMB_H"].status == "INADEQUATE_ASSAY"
    assert "bTMB" in by_bm["TMB_H"].evidence_summary
    assert by_bm["HRD_BRCA1_2"].status == "INADEQUATE_ASSAY"
    assert "ovarian" in by_bm["HRD_BRCA1_2"].evidence_summary.lower()
    assert by_bm["POLE_POLD1"].status == "TESTED_NEGATIVE"
    assert "non-hotspot" in by_bm["POLE_POLD1"].evidence_summary.lower()

    mat_breast = build_pan_tumor_biomarker_matrix(
        tumor_type="invasive breast carcinoma",
        biomarker_results={
            "HER2": {"value": "IHC 1+", "assay": "HER2 IHC"},
            "HRD": {"loh_score": 21.4, "assay": "FoundationOne gLOH"},
        },
    )
    bm_br = {e.biomarker_id: e for e in mat_breast.entries}
    assert bm_br["HER2_IHC_3PLUS"].status == "TESTED_NEGATIVE"
    assert "HER2-low" in bm_br["HER2_IHC_3PLUS"].evidence_summary
    assert bm_br["HRD_BRCA1_2"].status == "TESTED_POSITIVE"

    mat_glioma = build_pan_tumor_biomarker_matrix(
        tumor_type="IDH-mutant diffuse astrocytoma",
        specimen_metadata=SpecimenAssayMetadata(suppress_primary_cns_her2_tissue_wasting_gap=True),
    )
    assert "HER2 IHC 3+" not in mat_glioma.missing_or_inadequate_biomarkers
    msi_gl = next(e for e in mat_glioma.entries if e.biomarker_id == "MSI_H_DMMR")
    assert any("MSH6" in c for c in msi_gl.histology_and_assay_caveats)
    for e in [*mat_ovarian.entries, *mat_breast.entries, *mat_glioma.entries]:
        _assert_non_directive([e.evidence_summary, e.therapeutic_context, e.discussion_cue, *e.histology_and_assay_caveats])

    # 5. UniProt vaccine peptides: frameshift neoORF, isoform residue mismatch, and window missing mutant site
    pep_audits = audit_vaccine_peptides_against_uniprot(
        [
            VaccinePeptideCandidate(
                peptide_id="pep_fs",
                gene="IDH1",
                printed_sequence="KPIIIGRHAYGDQYR",
                expected_mutation="p.Arg132ProfsTer14",
            ),
            VaccinePeptideCandidate(
                peptide_id="pep_isoform_err",
                gene="IDH1",
                printed_sequence="KPIIIGCHAYGDQYR",
                expected_mutation="p.Lys132Cys",  # canonical IDH1 pos 132 is 'R', not 'K'!
            ),
            VaccinePeptideCandidate(
                peptide_id="pep_wrong_window",
                gene="IDH1",
                printed_sequence="MSKKISGGSVVEMQG",  # aa 1-15, misses mutated residue 132!
                expected_mutation="p.Arg132Cys",
            ),
        ]
    )
    assert pep_audits[0].status == "NO_REFERENCE_ALIGNMENT"
    assert "NON_CANONICAL_NEOORF" in (pep_audits[0].discrepancy_summary or "")
    assert pep_audits[1].status == "NO_REFERENCE_ALIGNMENT"
    assert "ISOFORM_RESIDUE_MISMATCH" in (pep_audits[1].discrepancy_summary or "")
    assert pep_audits[2].status == "TYPO_OR_MISMATCH_DETECTED"
    assert "does not span expected mutated position 132" in (pep_audits[2].discrepancy_summary or "")
    _assert_non_directive([a.clinical_guidance for a in pep_audits])


# ===========================================================================
# 2. Stage 2C — BAM Forensics & HIPAA-Safe Remote Compute
# ===========================================================================


def test_stage2c_baseq20_dedup_whole_gene_cnv_sv_metrics_and_fastq_preflight(tmp_path: Path) -> None:
    # 1. Clean high-MAPQ pileup defaults to -Q 20
    seen_cmds: list[list[str]] = []

    def fake_mpileup(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "chr2\t100\tG\t20\t..........,,,,,,,,,,\t" + "I" * 20 + "\n", "")

    stratify_locus_by_mapq("dna_T.bam", "chr2", 100, "G", "A", runner=fake_mpileup)
    assert seen_cmds[0][seen_cmds[0].index("-Q") + 1] == "0"
    assert seen_cmds[1][seen_cmds[1].index("-Q") + 1] == "20"

    # 2. Duplicate reads (0x400 = 1024) are skipped by default in splice junctions & tandem repeats
    sam_with_dups = [
        "r_uniq\t0\tchr7\t951\t60\t50M1000N50M\t*\t0\t0\t" + "A" * 100 + "\t" + "I" * 100,
        "r_dup1\t1024\tchr7\t951\t60\t50M1000N50M\t*\t0\t0\t" + "A" * 100 + "\t" + "I" * 100,
        "r_dup2\t1040\tchr7\t951\t60\t50M1000N50M\t*\t0\t0\t" + "A" * 100 + "\t" + "I" * 100,
    ]
    assert count_splice_junctions_from_sam(sam_with_dups, [(1001, 2000, "j1")]) == {"j1": 1}

    rep_seq = "CCCCCCCCCC" + ("TA" * 7) + "GGGGGGGGGG"
    sam_rep_dups = [
        f"u1\t0\tchr2\t91\t60\t10M2I22M\t*\t0\t0\t{rep_seq}\t{'I' * len(rep_seq)}",
        f"d1\t1024\tchr2\t91\t60\t10M2I22M\t*\t0\t0\t{rep_seq}\t{'I' * len(rep_seq)}",
    ]
    assert measure_tandem_repeat_alleles(sam_rep_dups, "TA", 101, 112) == {"TA7": 1}

    # 3. Single-gene whole-locus CDKN2A HOMDEL & ERBB2 AMP do NOT self-cancel to CN=2.0!
    homdel_rows = compute_gc_normalized_exon_depth(
        normal_depths=[100.0, 100.0, 100.0],
        tumor_depths=[40.0, 40.0, 40.0],  # 60% tumor purity with 0 copies in tumor -> 0.40 T/N from stroma!
        exon_gc_pcts=[62.0, 68.0, 64.0],
        tumor_purity=0.60,
    )
    assert all(r["estimated_copy_number"] == pytest.approx(0.8) for r in homdel_rows)
    assert all(r["purity_adjusted_copy_number"] == pytest.approx(0.0) for r in homdel_rows)

    amp_rows = compute_gc_normalized_exon_depth(
        normal_depths=[100.0, 100.0, 100.0],
        tumor_depths=[600.0, 620.0, 590.0],
        exon_gc_pcts=[52.0, 56.0, 54.0],
    )
    assert all(r["estimated_copy_number"] >= 11.8 for r in amp_rows)

    # 4. Structural / chimeric / TLEN metrics + `.fastq.gz` preflight + strict JSON neutrality
    sv_sam = [
        "r1\t99\tchr2\t100\t60\t20S80M\t=\t420\t320\t" + "A" * 100 + "\t" + "I" * 100 + "\tSA:Z:chr5,5000,+,80M20S,60,0;",
        "r2\t97\tchr2\t150\t60\t100M\tchr9\t9000\t0\t" + "C" * 100 + "\t" + "I" * 100,
    ]
    sv_stats = summarize_sam_structural_metrics(sv_sam)
    assert sv_stats["soft_clipped_reads"] == 1
    assert sv_stats["chimeric_sa_reads"] == 1
    assert sv_stats["discordant_mate_reads"] == 1
    assert sv_stats["median_abs_tlen"] == pytest.approx(320.0)

    gen_dir = tmp_path / "gen_fq"
    gen_dir.mkdir()
    (gen_dir / "dna_T.bam").write_bytes(b"BAM\x01")
    (gen_dir / "dna_T.bam.bai").write_bytes(b"BAI\x01")
    fq_gz = gen_dir / "reads_R1.fastq.gz"
    with gzip.open(fq_gz, "wt", encoding="utf-8") as fh:
        fh.write("@read1\nACGTACGTACGTAGATCGGAAGAGC\n+\n" + "I" * 25 + "\n")
        fh.write("@read2\nGCGCGCGCGCGCGCGCGCGCGCGCG\n+\n" + "I" * 25 + "\n")

    rep = run_local_bam_forensics(
        gen_dir,
        [BamLocusQuery(gene="SV_GENE", chrom="chr2", start_1b=1, end_1b=500, query_kind="structural_sv")],
        output_json_path=tmp_path / "neutral.json",
        runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "\n".join(sv_sam) + "\n", ""),
    )
    fq_metrics = rep.neutral_metrics["alignment_qc"]["fastqs"]["reads_R1.fastq.gz"]
    assert fq_metrics["format_valid"] is True
    assert fq_metrics["reads_sampled"] == 2
    assert fq_metrics["phred_encoding"] == "Phred+33"
    assert fq_metrics["illumina_adapter_read_fraction"] == pytest.approx(0.5)
    raw_json_low = json.dumps(rep.neutral_metrics).lower()
    for bad_word in _NEUTRAL_FORBIDDEN_WORDS:
        assert bad_word not in raw_json_low


def test_stage2c_hipaa_private_case_colab_block_gcp_baa_mini_bam_slice_and_gcs_teardown(tmp_path: Path) -> None:
    gen_dir = tmp_path / "phi_genomics"
    gen_dir.mkdir()
    (gen_dir / "patient_wgs_normal.bam").write_bytes(b"BAM\x01" * 1024)
    (gen_dir / "patient_wgs_normal.bam.bai").write_bytes(b"BAI\x01")

    # 1. Colab is strictly forbidden in PRIVATE_CASE
    with pytest.raises(PolicyViolationError, match="COLAB is strictly forbidden in PRIVATE_CASE"):
        ColabComputeBackend(policy_mode=CasePolicyMode.PRIVATE_CASE)
    with pytest.raises(PolicyViolationError, match="COLAB is strictly forbidden in PRIVATE_CASE"):
        dispatch_stage2c_compute(
            "colab",
            genomics_dir=gen_dir,
            work_dir=tmp_path / "w_colab",
            policy_mode="PRIVATE_CASE",
        )

    # 2. GCP Batch in PRIVATE_CASE requires hipaa_baa_confirmed=True
    with pytest.raises(PolicyViolationError, match="hipaa_baa_confirmed=True"):
        GcpBatchComputeBackend(gcp_project="hipaa-proj", policy_mode=CasePolicyMode.PRIVATE_CASE)

    # 3. SAM header PHI stripping removes SM patient identifier, DS/CN tags, and @CO comments
    phi_sam = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@RG\tID:rg1\tSM:Jane_Doe_MRN_998877\tLB:lib1\tPL:ILLUMINA\tDS:DOB_1980_01_01\tCN:Outside_Clinic\n"
        "@CO\tPatient Name Jane Doe Confidential\n"
        "r1\t0\tchr2\t208248389\t60\t100M\t*\t0\t0\t" + "A" * 100 + "\t" + "I" * 100 + "\n"
    )
    scrubbed = sanitize_sam_header_phi(phi_sam)
    assert "Jane_Doe" not in scrubbed
    assert "DOB_1980" not in scrubbed
    assert "@CO" not in scrubbed
    assert "SM:REDACTED_SAMPLE" in scrubbed

    # 4. Local mini-BAM slicing + noExternalIpAddress + mandatory `gcloud storage rm --recursive` in `finally`
    recorded_cmds: list[list[str]] = []

    def hipaa_runner(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        if cmd[0] == "samtools":
            if cmd[1:3] == ["view", "-h"]:
                return subprocess.CompletedProcess(cmd, 0, phi_sam, "")
            if cmd[1:3] == ["view", "-b"]:
                out_bam = Path(cmd[cmd.index("-o") + 1])
                out_bam.write_bytes(b"MINIBAM")
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if cmd[1] == "index":
                Path(f"{cmd[2]}.bai").write_bytes(b"MINIBAI")
                return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1:3] == ["storage", "cp"]:
            if cmd[-1].endswith("raw_bam_metrics_neutral.json"):
                Path(cmd[-1]).write_text('{"loci": {}}', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
        if cmd[1:4] == ["batch", "jobs", "submit"]:
            return subprocess.CompletedProcess(cmd, 0, '{"name": "hipaa-job"}', "")
        if cmd[1:4] == ["batch", "jobs", "describe"]:
            return subprocess.CompletedProcess(cmd, 0, '{"status": {"state": "SUCCEEDED"}}', "")
        if cmd[1:4] == ["compute", "instances", "list"]:
            return subprocess.CompletedProcess(cmd, 0, "[]", "")
        if cmd[1:4] == ["storage", "rm", "--recursive"]:
            return subprocess.CompletedProcess(cmd, 0, "deleted\n", "")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    res_hipaa = GcpBatchComputeBackend(
        gcp_project="hipaa-proj",
        gcs_bucket="gs://hipaa-baa-bucket",
        policy_mode=CasePolicyMode.PRIVATE_CASE,
        hipaa_baa_confirmed=True,
        slice_target_loci_locally=True,
    ).execute(
        genomics_dir=gen_dir,
        work_dir=tmp_path / "w_hipaa",
        loci_specs=[BamLocusQuery(gene="IDH1", chrom="chr2", pos_1b=208248389, ref="G", alt="A")],
        runner=hipaa_runner,
        job_name="stage2c-hipaa",
    )
    assert res_hipaa.status == "COMPLETED"
    assert res_hipaa.teardown_verified is True
    assert res_hipaa.job_spec is not None
    net_ifaces = res_hipaa.job_spec["allocationPolicy"]["network"]["networkInterfaces"]
    assert net_ifaces == [{"noExternalIpAddress": True}]
    # Verify sliced mini-BAM (not the raw unsliced directory) was staged AND GCS prefix was recursively deleted in finally!
    assert any("sliced_mini_bams" in c[3] for c in recorded_cmds if c[:3] == ["gcloud", "storage", "cp"])
    assert ["gcloud", "storage", "rm", "--recursive", "gs://hipaa-baa-bucket/stage2c/stage2c-hipaa"] in recorded_cmds


# ===========================================================================
# 3. Stage 3A — Ensembl Sequence Liftover, CPIC PGx, OpenAlex & AlphaGenome 2
# ===========================================================================


def test_stage3a_ensembl_sequence_liftover_cpic_pgx_phenoconversion_oncotree_and_live_fetcher(
    tmp_path: Path,
) -> None:
    # 1. Ensembl `/sequence/region/human` verifies GRCh38 ref base & powers minus-strand indel liftover
    def ens_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/map/human/GRCh37/12:100..100:1/GRCh38":
            return httpx.Response(
                200,
                json={"mappings": [{"mapped": {"coord_system": "chromosome", "seq_region_name": "12", "start": 203, "end": 203, "strand": -1}}]},
            )
        if req.url.path.startswith("/sequence/region/human/12:"):
            # Return sequence starting at requested start_1b where pos 200..204 == GACTC
            m = req.url.path.rsplit("/", 1)[-1]
            s_pos = int(m.split(":", 1)[1].split("..", 1)[0])
            e_pos = int(m.split("..", 1)[1].split(":", 1)[0])
            genome_slice = {200: "G", 201: "A", 202: "C", 203: "T", 204: "C"}
            seq = "".join(genome_slice.get(p, "N") for p in range(s_pos, e_pos + 1))
            return httpx.Response(200, json={"seq": seq})
        return httpx.Response(404)

    with EnsemblRestClient(transport=httpx.MockTransport(ens_handler)) as ens:
        ref_chk = verify_grch38_liftover_ref_base(ens, "chr12", 200, "GAC")
        assert ref_chk["ref_base_verified"] is True
        lifted = liftover_coordinate(
            "12",
            100,
            "AGT",
            "A",
            source_build="GRCh37",
            target_build="GRCh38",
            assembly_mapper=make_ensembl_assembly_mapper(ens),
            target_sequence_fetcher=make_ensembl_sequence_fetcher(ens),
        )
        assert lifted.target_coord == "chr12:200:GAC>G"
        assert lifted.ref_base_verified is True
        assert lifted.reanchored_5prime is True

    # 2. Deterministic CPIC PGx Diplotype / Variant -> Phenotype & CYP2D6 Inhibitor Phenoconversion
    assert any("c.557A>G" in a["allele"] for a in CPIC_LEVEL_A_FALLBACK_TABLE["DPYD"]["key_alleles"])
    assert any("rs115232898" in loc for loc in (lookup_cpic_gene("DPYD") or {})["fallback_loci"])

    dpyd_557 = translate_pgx_diplotype_to_phenotype("DPYD", observed_variants=["c.557A>G (rs115232898)"])
    assert dpyd_557["activity_score"] == pytest.approx(1.5)
    assert dpyd_557["phenotype"] == "Intermediate Metabolizer"

    dpyd_proxy = translate_pgx_diplotype_to_phenotype(
        "DPYD",
        observed_variants=["c.1236G>A (rs56038477)"],
        assay_modality="WES_exome",
    )
    assert dpyd_proxy["activity_score"] == pytest.approx(1.5)
    assert any("DPYD_HAPB3_PROXY_INCOMPLETE_LD" in w for w in dpyd_proxy["warnings"])
    assert any("DPYD_EXOME_INTRONIC_BLIND_SPOT" in w for w in dpyd_proxy["warnings"])

    # Co-reported c.1236G>A + causal c.1129-5923C>G on same HapB3 allele must NOT double-count to AS 1.0!
    dpyd_both_hapb3 = translate_pgx_diplotype_to_phenotype(
        "DPYD",
        observed_variants=["c.1236G>A", "c.1129-5923C>G"],
    )
    assert dpyd_both_hapb3["activity_score"] == pytest.approx(1.5)

    # UGT1A1 compound heterozygote (*28 TA6/TA7 from Stage 2C BAM + *6 c.211G>A) -> Poor Metabolizer
    ugt_comp_het = translate_pgx_diplotype_to_phenotype(
        "UGT1A1",
        observed_variants=["c.211G>A (rs4148323)"],
        tandem_repeat_alleles={"TA6": 62, "TA7": 58},
    )
    assert ugt_comp_het["phenotype"] == "Poor Metabolizer"

    # TPMT unphased c.460G>A + c.719A>G -> Indeterminate + cis/trans phasing warning
    tpmt_unphased = translate_pgx_diplotype_to_phenotype(
        "TPMT",
        observed_variants=["c.460G>A", "c.719A>G"],
        variants_phased=False,
    )
    assert tpmt_unphased["phasing_ambiguous"] is True
    assert "Indeterminate" in tpmt_unphased["phenotype"]
    assert any("TPMT_CIS_TRANS_PHASING_REQUIRED" in w for w in tpmt_unphased["warnings"])

    nudt_im = translate_pgx_diplotype_to_phenotype("NUDT15", diplotype="*1/*3")
    assert nudt_im["phenotype"] == "Intermediate Metabolizer"

    # CYP2D6 *1/*1 (AS=2.0, Normal Metabolizer) + strong inhibitor paroxetine -> phenoconverted Poor Metabolizer (AS=0.0)!
    cyp2d6_conv = translate_pgx_diplotype_to_phenotype(
        "CYP2D6",
        diplotype="*1/*1",
        concomitant_medications=["tamoxifen 20 mg daily", "paroxetine 20 mg daily"],
    )
    assert cyp2d6_conv["genotype_phenotype"] == "Normal Metabolizer"
    assert cyp2d6_conv["activity_score"] == pytest.approx(0.0)
    assert cyp2d6_conv["phenotype"] == "Poor Metabolizer"
    assert apply_cyp2d6_phenoconversion(2.0, ["duloxetine"])["effective_activity_score"] == pytest.approx(1.0)

    # 3. Free-text diagnosis -> OncoTree resolver + OncoKB R1 resistance + bare-gene skip + FAERS Primary Suspect
    assert resolve_oncotree_code("WHO Grade 2 IDH-mutant diffuse astrocytoma") == "DIFG"
    assert resolve_oncotree_code("pancreatic ductal adenocarcinoma") == "PAAD"
    assert resolve_oncotree_code("LUAD") == "LUAD"

    store = CredentialStore(
        project_env_path=tmp_path / "no.env",
        vault_path=tmp_path / "no.vault",
        home_env_path=tmp_path / "no.home",
        environ={},
    )
    with OncoKbClient(credential_store=store) as okb:
        sk = okb.annotate_mutation("IDH1", "R132C", tumor_type="IDH-mutant astrocytoma")
        assert sk["tumor_type"] == "DIFG"
    summ_r1 = summarize_oncokb_payload(
        {
            "source": "oncokb",
            "status": "OK",
            "enabled": True,
            "gene": "EGFR",
            "alteration": "T790M",
            "highest_resistance_level": "LEVEL_R1",
            "resistance_levels": ["R1"],
            "treatments": [{"level": "LEVEL_R1", "is_resistance": True, "drugs": ["Erlotinib"]}],
        },
        max_bytes=512,
    )
    assert summ_r1["highest_resistance_level"] == "LEVEL_R1"

    seen_faers_urls: list[str] = []

    def fda_handler(req: httpx.Request) -> httpx.Response:
        seen_faers_urls.append(str(req.url))
        return httpx.Response(200, json={"results": [{"term": "FATIGUE", "count": 2}], "meta": {"results": {"total": 20}}})

    with httpx.Client(transport=httpx.MockTransport(fda_handler)) as hc:
        bio = BioApiClient(offline_only=False, http_client=hc, credential_store=store, max_retries=0, sleeper=lambda _: None)
        fetcher = LiveBioEvidenceFetcher(client=bio, credential_store=store)
        bare_okb = fetcher.query("oncokb", "IDH1")
        assert bare_okb["status"] == "SKIPPED_BARE_GENE_NO_ALTERATION"
        faers_out = fetcher.query("openfda_faers", "vorasidenib", limit=1)
        assert faers_out["primary_suspect_drugcharacterization_1"] is True
        assert any("drugcharacterization" in u for u in seen_faers_urls)


def test_stage3a_openalex_retraction_preprint_and_alphagenome_v2_clinical_guards() -> None:
    # 1. OpenAlex retraction & preprint detection + EFO:0005292 / CLO:0009318 LCL markers
    w_ret = parse_openalex_work(
        {"id": "https://openalex.org/W1", "title": "Study X", "is_retracted": True, "type": "article"}
    )
    assert w_ret.is_retracted is True and w_ret.is_preprint is False

    w_pre = parse_openalex_work(
        {
            "id": "https://openalex.org/W2",
            "title": "Preprint Y",
            "doi": "https://doi.org/10.1101/2026.05.01.123456",
            "type": "preprint",
            "primary_location": {"source": {"display_name": "bioRxiv"}},
        }
    )
    assert w_pre.is_preprint is True and w_pre.is_retracted is False
    assert _is_lcl_track_key("EFO:0005292:rna_seq") is True
    assert _is_lcl_track_key("CLO:0009318:splice_junctions") is True

    # 2. Calibration thresholds include PHYLOP & additional LCL ontology IDs while keeping lcl_ontology_ids backward-compatible
    cal = load_calibration_thresholds()
    assert cal["lcl_ontology_ids"] == ["EFO:0002784", "EFO:0000572"]
    assert "EFO:0005292" in cal["additional_lcl_ontology_ids"]
    assert "CLO:0009318" in cal["additional_lcl_ontology_ids"]
    assert "PHYLOP_241_WAY" in cal["suite1c_conservation_confounding_guard"]["conservation_only_features"]

    # 3. AlphaGenome 2 funnel guards:
    #    - EFO:0005292 LCL-only signal NEVER promotes to PRIORITIZED when disease-tissue tracks are empty
    #    - PHYLOP conservation confounder rejected; 5'UTR uORF flagged UNASSESSABLE_TRANSLATIONAL_MODALITY + exclude_from_benign_ruled_out
    #    - require_population_af=True fails closed on missing AF; autosomal_recessive allows AF=0.002 (<0.005) + small indels
    #    - Somatic VUS routes strictly to TUMOR_RNA_SEQ_OR_MINIGENE (never BLOOD_LCL_RT_PCR!) & marks ASO INFEASIBLE_SOMATIC_SOLID_TUMOR_DELIVERY
    #    - Germline NMD-predicted cryptic pseudoexon on minus-strand genomic_plus sequence reverse-complements cleanly,
    #      appends cycloheximide NMD-inhibition guidance, and marks 5-mC CpG + uniform non-RNase-H chemistry!
    genomic_plus_for_minus_gene = reverse_complement_dna(
        "TCTTCCCTTCCAG" + ("ATGCGATCGATAGCTAGCAT" * 3 + "GCTAGCATGCT") + "GTAAGTCCTTGA"
    )
    rep = run_alphagenome_vus_funnel(
        [
            # (a) LCL-only EFO:0005292 high score, 0 disease-tissue tracks -> MONITOR_OR_LOW_EFFECT (NOT PRIORITIZED!)
            AlphaGenomeVusCandidate(
                candidate_id="lcl_only_efo5292",
                gene="GENE_LCL_ONLY",
                variant_grch38="chr3:100000:A>G",
                max_subpop_af=0.0,
                tracks=[
                    AlphaGenomeTrackRecord(
                        track_type="SPLICE_JUNCTIONS",
                        ontology_id="EFO:0005292",
                        score=0.82,
                        delta_junction=0.82,
                        track_strand="+",
                    )
                ],
            ),
            # (b) 5'UTR uORF with PHYLOP conservation FI -> UNASSESSABLE_TRANSLATIONAL_MODALITY (exclude_from_benign_ruled_out=True)
            AlphaGenomeVusCandidate(
                candidate_id="utr5_uorf",
                gene="GENE_UTR5",
                variant_grch38="chr5:200000:C>T",
                locus_category="utr_translational",
                regulatory_element_class="5utr_uorf",
                max_subpop_af=0.0,
                conservation_feature_importances={"PHYLOP_241_WAY": 0.92},
                tracks=[
                    AlphaGenomeTrackRecord(track_type="RNA_SEQ", ontology_id="UBERON:0000955", score=0.01, track_strand="+")
                ],
            ),
            # (c) Missing AF with require_population_af=True -> Stage 1 fail-closed
            AlphaGenomeVusCandidate(
                candidate_id="missing_af_strict",
                gene="GENE_NO_AF",
                variant_grch38="chr6:300000:G>T",
            ),
            # (d) Autosomal recessive small-indel carrier VUS (AF=0.002 < 0.005) on minus-strand genomic_plus input
            AlphaGenomeVusCandidate(
                candidate_id="ar_indel_minus_strand",
                gene="GENE_AR_MINUS",
                variant_grch38="chr7:117559590:CTT>C",
                gene_strand="-",
                sequence_strand="genomic_plus",
                inheritance_pattern="autosomal_recessive",
                max_subpop_af=0.002,
                tracks=[
                    AlphaGenomeTrackRecord(
                        track_type="SPLICE_JUNCTIONS",
                        ontology_id="UBERON:0000955",
                        score=0.67,
                        delta_junction=0.67,
                        track_strand="-",
                    )
                ],
                splice_context_sequence=(
                    reverse_complement_dna("GTAAGTCCTTGA")
                    + "|"
                    + reverse_complement_dna("ATGCGATCGATAGCTAGCAT" * 3 + "GCTAGCATGCT")
                    + "|"
                    + reverse_complement_dna("TCTTCCCTTCCAG")
                ),
                ptc_distance_upstream_last_junction_nt=110,
            ),
            # (e) Somatic VUS in LCL-high gene (lcl_tpm=40.0) -> MUST route to TUMOR_RNA_SEQ_OR_MINIGENE, never BLOOD_LCL_RT_PCR!
            AlphaGenomeVusCandidate(
                candidate_id="somatic_noncoding",
                gene="TERT",
                variant_grch38="chr5:1295113:G>A",
                gene_strand="-",
                origin="somatic",
                locus_category="proximal_promoter",
                lcl_tpm=40.0,
                tracks=[
                    AlphaGenomeTrackRecord(track_type="CAGE", ontology_id="UBERON:0000955", score=0.58, track_strand="-"),
                    AlphaGenomeTrackRecord(track_type="CHIP_TF", ontology_id="UBERON:0000955", score=0.44),
                ],
                delta_junction=0.35,
            ),
        ],
        require_population_af=True,
    )
    assert genomic_plus_for_minus_gene  # sanity check non-empty

    by_id = {r.candidate_id: r for r in rep.results}

    r_lcl = by_id["lcl_only_efo5292"]
    assert r_lcl.ag2_tissue_scores == {}
    assert "EFO:0005292:splice_junctions" in r_lcl.ag2_lcl_scores
    assert r_lcl.status == "MONITOR_OR_LOW_EFFECT"
    # Note: EFO:0005292 track was SPLICE_JUNCTIONS (not RNA_SEQ), so it does NOT falsely claim LCL expression!
    assert r_lcl.assay_route == "MINIGENE_OR_DISEASE_TISSUE"

    r_uorf = by_id["utr5_uorf"]
    assert r_uorf.status == "REJECTED"
    assert r_uorf.modality_classification == "UNASSESSABLE_TRANSLATIONAL_MODALITY"
    assert r_uorf.exclude_from_benign_ruled_out is True

    r_no_af = by_id["missing_af_strict"]
    assert r_no_af.status == "REJECTED"
    assert any("STAGE1_MISSING_POP_AF_FAIL_CLOSED" in m for m in r_no_af.rejection_reasons)

    r_ar = by_id["ar_indel_minus_strand"]
    assert r_ar.status == "PRIORITIZED"
    assert "cycloheximide" in r_ar.assay_route_rationale.lower()
    assert r_ar.pseudoexon_nmd_spec is not None
    assert r_ar.pseudoexon_nmd_spec.canonical_ag_gt_verified is True
    assert r_ar.pseudoexon_nmd_spec.nmd_predicted is True
    assert r_ar.pseudoexon_nmd_spec.aso_clinical_feasibility == "ELIGIBLE_GERMLINE_SPLICE_RESCUE"
    assert len(r_ar.pseudoexon_nmd_spec.aso_candidates) > 0
    for aso in r_ar.pseudoexon_nmd_spec.aso_candidates:
        assert aso.chemistry_backbone == "uniform_2MOE_PS_or_PMO_steric_blocker_non_RNaseH"
        assert aso.requires_5mc_cpg_modification == ("CG" in aso.sequence_5to3)

    # Gapmer backbone is rejected fail-closed on steric-blocking ASO spec
    with pytest.raises(ValueError, match="gapmer"):
        AsoCandidateSpec(
            oligo_id="bad_gapmer",
            sequence_5to3="ATCGATCGATCGATCGATCG",
            target_sense_5to3=reverse_complement_dna("ATCGATCGATCGATCGATCG"),
            offset_from_splice_site_nt=0,
            length_nt=20,
            gc_fraction=0.50,
            chemistry_backbone="2MOE_DNA_gapmer_RNaseH",
        )

    r_som = by_id["somatic_noncoding"]
    assert r_som.status == "PRIORITIZED"
    assert r_som.assay_route == "TUMOR_RNA_SEQ_OR_MINIGENE"
    assert rep.assay_routing_counts.get("TUMOR_RNA_SEQ_OR_MINIGENE") == 1
    assert r_som.pseudoexon_nmd_spec is not None
    assert r_som.pseudoexon_nmd_spec.aso_clinical_feasibility == "INFEASIBLE_SOMATIC_SOLID_TUMOR_DELIVERY"

    # LiveBioEvidenceFetcher literature retraction quarantine & preprint/EoC tagging
    kept_lit, quarantined_lit, prep_n, eoc_n = LiveBioEvidenceFetcher._tag_and_quarantine_literature_items(
        [
            {"pmid": "11111111", "title": "Retracted Trial", "is_retracted": True, "is_preprint": False},
            {"pmid": "22222222", "title": "bioRxiv Preprint", "is_retracted": False, "is_preprint": True},
            {"pmid": "33333333", "title": "Peer Reviewed Trial", "is_retracted": False, "has_expression_of_concern": True},
        ],
        filter_retracted=True,
    )
    assert len(kept_lit) == 2
    assert len(quarantined_lit) == 1
    assert quarantined_lit[0]["quarantined_retracted"] is True
    assert quarantined_lit[0]["evidence_warning"] == "RETRACTED_PUBLICATION_DO_NOT_CITE"
    assert prep_n == 1
    assert eoc_n == 1
    assert kept_lit[0]["evidence_warning"] == "UNPEER_REVIEWED_PREPRINT"
    assert kept_lit[1]["evidence_warning"] == "EXPRESSION_OF_CONCERN"

