"""Comprehensive offline (NO_NETWORK=1) pytest suite for Wave 1 Item 4:
Second Look v0.3.0 (NCI Comprehensive Cancer Center Edition) Omics & Biomarker Forensics.

Covers:
  1. CHIP (Clonal Hematopoiesis) Detector (`SUSPECTED_CHIP_ARTIFACT`)
  2. Tumor-Only Somatic -> Germline Conversion Triage per ESMO PMWG (`GERMLINE_CONFIRMATION_INDICATED`)
  3. Pre-Analytical Tissue & Assay Adequacy Auditor (all 5 NCI-CCC blind spots)
  4. Pan-Tumor / Tissue-Agnostic Biomarker Completeness Matrix (all 9 biomarkers + assay/histology caveats)
  5. Top-Level JSON-serializable aggregator (`run_wave1_omics_and_biomarker_forensics`)
  6. Non-directive Stage 6A hygiene check & backwards compatibility
"""

from __future__ import annotations

from datetime import date
import json
from typing import Any

import pytest

from patient_harness.forensics.local_omics_forensics import (
    CANONICAL_CHIP_GENES,
    ESMO_HIGH_GCR_GENES,
    LOW_VAF_CHIP_CONFOUNDER_GENES,
    PAN_TUMOR_BIOMARKER_ORDER,
    PREANALYTICAL_CHECK_CODES,
    RNA_FUSION_BLIND_SPOT_TARGETS,
    ChipVariantInput,
    CnvExpressionInput,
    GermlineTriageVariantInput,
    SpecimenAssayMetadata,
    VariantAuditCandidate,
    audit_preanalytical_tissue_and_assay_adequacy,
    build_pan_tumor_biomarker_matrix,
    build_wave1_omics_and_biomarker_report,
    detect_suspected_chip_variant,
    detect_suspected_chip_variants,
    run_local_omics_forensics,
    run_wave1_omics_and_biomarker_forensics,
    triage_tumor_only_germline_conversion,
)
from patient_harness.verifiers.preflight_gate import (
    _DIRECTIVE_PATTERNS,
    _is_negated_or_safe_directive_context,
)


def _assert_non_directive(texts: list[str]) -> None:
    """Assert that every emitted clinical discussion string passes Stage 6A non-directive rules."""
    for text in texts:
        if not text:
            continue
        for rule_name, rx in _DIRECTIVE_PATTERNS:
            for match in rx.finditer(text):
                assert _is_negated_or_safe_directive_context(
                    text, match.start(), match.end(), rule_name
                ), f"Directive leak ({rule_name}) in text: {text!r}"


# ===========================================================================
# 1. CHIP (Clonal Hematopoiesis of Indeterminate Potential) Detector
# ===========================================================================


@pytest.mark.parametrize("gene", sorted(CANONICAL_CHIP_GENES))
@pytest.mark.parametrize("assay_type", ["ctdna", "liquid_biopsy", "tumor_only"])
def test_chip_flags_all_canonical_chip_genes_on_ctdna_and_unmatched_tumor_only(
    gene: str, assay_type: str
) -> None:
    flg = detect_suspected_chip_variant(
        ChipVariantInput(
            gene=gene,
            variant="p.R882H",
            vaf=0.18,  # canonical CHIP genes flag regardless of VAF when unmatched
            assay_type=assay_type,
        )
    )
    assert flg is not None
    assert flg.flag_code == "SUSPECTED_CHIP_ARTIFACT"
    assert flg.gene == gene
    assert flg.metrics["chip_category"] == "canonical_chip_gene"
    assert "WBC" in flg.recommended_action or "PBMC" in flg.recommended_action
    _assert_non_directive([flg.summary, flg.recommended_action])


@pytest.mark.parametrize("gene", sorted(LOW_VAF_CHIP_CONFOUNDER_GENES))
@pytest.mark.parametrize("vaf_val", [0.005, 0.04, 0.10])
def test_chip_flags_low_vaf_tp53_atm_chek2_and_includes_parp_cue(
    gene: str, vaf_val: float
) -> None:
    flg = detect_suspected_chip_variant(
        {
            "gene": gene,
            "variant": "p.Q120*",
            "vaf": vaf_val,
            "assay_type": "ctDNA",
        }
    )
    assert flg is not None
    assert flg.flag_code == "SUSPECTED_CHIP_ARTIFACT"
    assert flg.metrics["chip_category"] == "low_vaf_ddr_tp53_chip_confounder"
    assert flg.metrics["vaf"] == pytest.approx(vaf_val, abs=1e-6)
    if gene in {"ATM", "CHEK2"}:
        assert flg.metrics["parp_selection_confounder"] is True
        assert "PARP" in flg.recommended_action
    else:
        assert flg.metrics["parp_selection_confounder"] is False
    _assert_non_directive([flg.summary, flg.recommended_action])


def test_chip_negative_controls_matched_normal_clearance_and_boundaries() -> None:
    # 1. Matched WBC/PBMC normal explicitly confirms tumor-specific (normal VAF == 0 with adequate depth >= 30)
    cleared_dnmt3a = detect_suspected_chip_variant(
        ChipVariantInput(
            gene="DNMT3A",
            variant="p.R882H",
            vaf=0.05,
            assay_type="tumor_normal",
            matched_normal_sequenced=True,
            matched_normal_vaf=0.0,
            matched_normal_depth=120,
        )
    )
    assert cleared_dnmt3a is None

    # 2. VariantAuditCandidate with bam_dna_n_alt_dp=(0, 80) clears low-VAF ATM automatically
    cleared_cand = VariantAuditCandidate(
        gene="ATM",
        hgvs_c="c.100C>T",
        hgvs_p="p.Q34*",
        grch38_coord="chr11:108236100:C>T",
        bam_dna_t_alt_dp=(6, 100),  # 6% tumor VAF
        bam_dna_n_alt_dp=(0, 80),   # 0% normal VAF at 80x depth -> tumor-specific!
    )
    assert detect_suspected_chip_variant(cleared_cand) is None

    # 3. Fail-closed: inadequate matched normal depth (< 30x) MUST NOT clear suspected CHIP
    shallow_normal = detect_suspected_chip_variant(
        ChipVariantInput(
            gene="DNMT3A",
            variant="p.R882H",
            vaf=0.03,
            assay_type="tumor_normal",
            matched_normal_sequenced=True,
            matched_normal_vaf=0.0,
            matched_normal_depth=12,
        )
    )
    assert shallow_normal is not None
    assert shallow_normal.flag_code == "SUSPECTED_CHIP_ARTIFACT"
    assert "12x" in shallow_normal.summary

    # 4. Present in matched WBC normal -> MUST flag even at >10% VAF in TP53
    in_wbc_tp53 = detect_suspected_chip_variant(
        ChipVariantInput(
            gene="TP53",
            variant="p.R248Q",
            vaf=0.14,
            assay_type="ctdna",
            matched_normal_sequenced=True,
            matched_normal_vaf=0.12,
            matched_normal_depth=200,
        )
    )
    assert in_wbc_tp53 is not None
    assert in_wbc_tp53.metrics["observed_in_wbc_normal"] is True

    # 5. High-VAF (> 10%) TP53 / ATM / CHEK2 without WBC evidence -> NOT false-flagged
    assert (
        detect_suspected_chip_variant(
            {"gene": "TP53", "variant": "p.R175H", "vaf": 0.101, "assay_type": "tumor_only"}
        )
        is None
    )
    assert (
        detect_suspected_chip_variant(
            {"gene": "ATM", "variant": "p.R3008C", "vaf": 0.45, "assay_type": "ctdna"}
        )
        is None
    )

    # 6. Non-CHIP solid-tumor oncogene at low VAF on ctDNA -> NOT false-flagged
    assert (
        detect_suspected_chip_variant(
            {"gene": "KRAS", "variant": "p.G12D", "vaf": 0.02, "assay_type": "ctdna"}
        )
        is None
    )

    # 7. Percentage string & vaf_pct parsing; zero/NaN/non-PASS/germline-blood fail-closed
    pct_flg = detect_suspected_chip_variant(
        {"gene": "CHEK2", "variant": "c.1100delC", "vaf": "4.5%", "assay_type": "ctdna"}
    )
    assert pct_flg is not None and pct_flg.metrics["vaf"] == pytest.approx(0.045)
    assert detect_suspected_chip_variant({"gene": "DNMT3A", "vaf": 0.0, "assay_type": "ctdna"}) is None
    assert detect_suspected_chip_variant({"gene": "ATM", "vaf": float("nan"), "assay_type": "ctdna"}) is None
    assert (
        detect_suspected_chip_variant(
            {"gene": "TET2", "vaf": 0.05, "assay_type": "ctdna", "caller_filter": "strand_bias"}
        )
        is None
    )
    assert (
        detect_suspected_chip_variant(
            {"gene": "DNMT3A", "vaf": 0.05, "assay_type": "germline_blood"}
        )
        is None
    )

    # Batch deduplication
    batch = detect_suspected_chip_variants(
        [
            {"gene": "TET2", "variant": "p.Q500*", "vaf": 0.06, "assay_type": "ctdna"},
            {"gene": "TET2", "variant": "p.Q500*", "vaf": 0.06, "assay_type": "ctdna"},
            {"gene": "ATM", "variant": "p.W100*", "vaf_pct": 3.2, "assay_type": "ctdna"},
        ]
    )
    assert len(batch) == 2


# ===========================================================================
# 2. Tumor-Only Somatic -> Germline Conversion Triage (ESMO PMWG)
# ===========================================================================


@pytest.mark.parametrize("gene", sorted(ESMO_HIGH_GCR_GENES))
def test_esmo_germline_triage_flags_all_18_high_gcr_genes(gene: str) -> None:
    rep = triage_tumor_only_germline_conversion(
        [
            GermlineTriageVariantInput(
                gene=gene,
                variant="p.Q200*" if gene != "RET" else "p.M918T",
                clinvar_sig="Pathogenic",
                vaf=0.48,
                assay_type="tumor_only",
            )
        ],
        patient_age_years=62,
        matched_normal_sequenced=False,
    )
    assert len(rep.flags) == 1
    flg = rep.flags[0]
    assert flg.flag_code == "GERMLINE_CONFIRMATION_INDICATED"
    assert flg.gene == gene
    assert flg.metrics["vaf_regime"] == "germline_heterozygous_range"
    assert "genetics counseling" in flg.recommended_action.lower()
    assert "blood" in flg.recommended_action.lower() or "saliva" in flg.recommended_action.lower()
    _assert_non_directive([flg.summary, flg.recommended_action])


def test_esmo_germline_triage_vaf_regimes_loh_and_missing_vaf() -> None:
    rep = triage_tumor_only_germline_conversion(
        [
            # Exact lower boundary 0.30 -> heterozygous range
            {"gene": "BRCA1", "variant": "c.68_69delAG", "clinvar_sig": "Pathogenic", "vaf": 0.30},
            # High VAF > 0.70 (tumor LOH) -> indicated
            {"gene": "BRCA2", "variant": "p.S1982fs", "vaf": 0.86},
            # Missing VAF on high-GCR P/LP tumor-only report -> indicated with explicit verify VAF note
            {"gene": "PALB2", "variant": "p.R414*", "clinvar_sig": "Pathogenic", "vaf": None},
            # Sub-threshold VAF (< 0.30) -> suppressed with rationale
            {"gene": "MLH1", "variant": "c.350C>T", "clinvar_sig": "Pathogenic", "vaf": 0.14},
        ],
        matched_normal_sequenced=False,
    )
    indicated_by_gene = {f.gene: f for f in rep.flags}
    assert set(indicated_by_gene.keys()) == {"BRCA1", "BRCA2", "PALB2"}
    assert indicated_by_gene["BRCA1"].metrics["vaf_regime"] == "germline_heterozygous_range"
    assert indicated_by_gene["BRCA2"].metrics["vaf_regime"] == "germline_loh_compatible"
    assert "LOH" in indicated_by_gene["BRCA2"].summary
    assert indicated_by_gene["PALB2"].metrics["vaf_regime"] == "vaf_missing_verify"
    assert indicated_by_gene["PALB2"].metrics["verify_vaf_required"] is True
    assert "verify" in indicated_by_gene["PALB2"].recommended_action.lower()

    suppressed_by_gene = {d.gene: d for d in rep.suppressed_decisions}
    assert "MLH1" in suppressed_by_gene
    assert suppressed_by_gene["MLH1"].reason_code == "SUPPRESSED_LOW_VAF"


def test_esmo_germline_triage_tp53_age_lfs_and_low_gcr_suppression() -> None:
    # 1. TP53 at age < 45 -> INDICATED
    rep_young = triage_tumor_only_germline_conversion(
        [{"gene": "TP53", "variant": "p.R175H", "vaf": 0.52}],
        patient_age_years=34,
    )
    assert len(rep_young.flags) == 1
    assert rep_young.flags[0].flag_code == "GERMLINE_CONFIRMATION_INDICATED"

    # 2. TP53 at age >= 45 WITHOUT LFS -> EXPLICITLY SUPPRESSED with rationale
    rep_older = triage_tumor_only_germline_conversion(
        [{"gene": "TP53", "variant": "p.R175H", "clinvar_sig": "Pathogenic", "vaf": 0.52}],
        patient_age_years=45,
        hereditary_or_lfs_context=False,
    )
    assert rep_older.flags == []
    assert len(rep_older.suppressed_decisions) == 1
    assert rep_older.suppressed_decisions[0].reason_code == "SUPPRESSED_TP53_OLDER_ADULT_NO_LFS"
    assert "ESMO PMWG" in rep_older.suppressed_decisions[0].rationale

    # 3. TP53 at age >= 45 WITH strong LFS context (flag or clinical notes) -> INDICATED
    rep_lfs = triage_tumor_only_germline_conversion(
        [{"gene": "TP53", "variant": "p.R248Q", "clinvar_sig": "Pathogenic", "vaf": 0.49}],
        patient_age_years=58,
        clinical_notes_text="Strong family history consistent with Li-Fraumeni syndrome (LFS).",
    )
    assert len(rep_lfs.flags) == 1
    assert rep_lfs.flags[0].metrics["hereditary_or_lfs_context"] is True

    # 4. Low-GCR predominantly somatic APC and STK11 -> EXPLICITLY SUPPRESSED with clinician rationale
    rep_low_gcr = triage_tumor_only_germline_conversion(
        [
            {"gene": "APC", "variant": "p.R1450*", "clinvar_sig": "Pathogenic", "vaf": 0.46},
            {"gene": "STK11", "variant": "p.Q37*", "clinvar_sig": "Pathogenic", "vaf": 0.51},
        ],
        patient_age_years=40,
    )
    assert rep_low_gcr.flags == []
    assert {d.gene for d in rep_low_gcr.suppressed_decisions} == {"APC", "STK11"}
    assert all(d.reason_code == "SUPPRESSED_LOW_GCR_SOMATIC_GENE" for d in rep_low_gcr.suppressed_decisions)
    assert all("low germline conversion rate" in d.rationale.lower() for d in rep_low_gcr.suppressed_decisions)

    # 5. Matched normal present, VUS/Benign, non-PASS artifact, and somatic RET fusion -> all suppressed
    rep_neg = triage_tumor_only_germline_conversion(
        [
            {"gene": "BRCA1", "variant": "p.C61G", "clinvar_sig": "Pathogenic", "vaf": 0.50, "matched_normal_sequenced": True},
            {"gene": "BRCA2", "variant": "p.V123A", "clinvar_sig": "Uncertain significance", "vaf": 0.50},
            {"gene": "PALB2", "variant": "p.Q100*", "clinvar_sig": "Pathogenic", "vaf": 0.50, "caller_filter": "weak_evidence"},
            {"gene": "RET", "variant": "KIF5B-RET fusion", "pathogenicity": "Oncogenic", "vaf": 0.45},
        ],
        matched_normal_sequenced=False,
    )
    assert rep_neg.flags == []
    codes = {d.reason_code for d in rep_neg.suppressed_decisions}
    assert codes == {
        "SUPPRESSED_MATCHED_NORMAL_PRESENT",
        "SUPPRESSED_NON_PATHOGENIC",
        "SUPPRESSED_NON_PASS_ARTIFACT",
        "SUPPRESSED_SOMATIC_FUSION_NOT_GERMLINE",
    }


# ===========================================================================
# 3. Pre-Analytical Tissue & Assay Adequacy Auditor (5 NCI-CCC Blind Spots)
# ===========================================================================


def test_preanalytical_all_five_blind_spots_structured_metadata() -> None:
    sp = SpecimenAssayMetadata(
        specimen_id="bone_archival_01",
        tumor_type="soft tissue sarcoma",
        specimen_site="right iliac crest bone metastasis",
        decalcification_method="hydrochloric acid",
        tumor_cellularity_pct=15.0,
        dna_ngs_performed=True,
        rna_fusion_testing_performed=False,
        is_driver_negative=True,
        specimen_collection_date="2024-01-15",
        disease_progression_documented=True,
        prior_targeted_or_endocrine_therapy=True,
        fresh_rebiopsy_performed=False,
        pathology_origin="outside_community",
        academic_or_subspecialty_rereview_documented=False,
    )
    rep = audit_preanalytical_tissue_and_assay_adequacy(sp, reference_date=date(2026, 6, 15))
    assert rep.adequacy_status == "HIGH_RISK_BLIND_SPOTS"
    assert set(rep.flagged_codes) == set(PREANALYTICAL_CHECK_CODES)
    assert rep.passed_checks == []
    assert len(rep.deterministic_forensic_flags) == 5

    by_code = {f.flag_code: f for f in rep.findings}
    # (a) Low cellularity
    assert by_code["LOW_TUMOR_CELLULARITY_PURITY"].metrics["tumor_cellularity_pct"] == 15.0
    assert "false-negative" in by_code["LOW_TUMOR_CELLULARITY_PURITY"].summary.lower()
    # (b) Bone decalcification
    assert by_code["BONE_BIOPSY_ACID_DECALCIFICATION_RISK"].metrics["explicit_acid_decalcification"] is True
    assert "IHC" in by_code["BONE_BIOPSY_ACID_DECALCIFICATION_RISK"].summary
    # (c) DNA-only RNA fusion blind spot names ALL required fusion targets
    rna_finding = by_code["DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT"]
    for target in RNA_FUSION_BLIND_SPOT_TARGETS:
        assert target in rna_finding.summary
    # (d) Stale archival biopsy notes histologic transformation & receptor conversion
    stale_finding = by_code["STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION"]
    assert "transformation" in stale_finding.summary.lower()
    assert "receptor conversion" in stale_finding.summary.lower()
    # (e) Unreviewed outside pathology highlights 15-25% discordance & sarcoma
    path_finding = by_code["UNREVIEWED_OUTSIDE_PATHOLOGY"]
    assert path_finding.severity == "HIGH"
    assert "15-25%" in path_finding.summary
    assert "sarcoma" in path_finding.metrics["high_discordance_histology_matches"]

    _assert_non_directive([f.summary for f in rep.findings] + [f.recommended_action for f in rep.findings])


def test_preanalytical_free_text_extraction_and_negation_guards() -> None:
    # Free-text positive detection across all 5 blind spots
    notes_bad = (
        "Outside community hospital pathology report; subspecialty pathology re-review has not been completed. "
        "Vertebral body bone biopsy obtained without EDTA decalcification. "
        "Estimated tumor cellularity: 12%. "
        "DNA-only NGS panel performed; RNA fusion testing was not performed; tumor is driver-negative. "
        "Archival biopsy from 20 months ago used at disease progression on letrozole; fresh re-biopsy was not performed."
    )
    rep_bad = audit_preanalytical_tissue_and_assay_adequacy(clinical_notes_text=notes_bad)
    assert set(rep_bad.flagged_codes) == set(PREANALYTICAL_CHECK_CODES)

    # Negation-safe clean specimen notes MUST produce ZERO false alarms!
    notes_clean = (
        "Outside pathology slides were reviewed by NCI-CCC subspecialty pathology (concordant). "
        "Bone biopsy of iliac crest was decalcified in EDTA (no acid decalcification used). "
        "Tumor cellularity 55% (>= 20% minimum required). "
        "DNA NGS and RNA fusion panel completed with no fusions identified. "
        "Fresh re-biopsy performed at disease progression on osimertinib."
    )
    rep_clean = audit_preanalytical_tissue_and_assay_adequacy(clinical_notes_text=notes_clean)
    assert rep_clean.adequacy_status == "ADEQUATE"
    assert rep_clean.findings == []
    assert rep_clean.passed_checks == list(PREANALYTICAL_CHECK_CODES)

    # Driver-positive solid tumor (EGFR L858R) on DNA-only NGS MUST NOT trigger driver-negative RNA blind spot
    rep_driver_pos = audit_preanalytical_tissue_and_assay_adequacy(
        SpecimenAssayMetadata(
            tumor_type="NSCLC",
            tumor_cellularity_pct=40.0,
            dna_ngs_performed=True,
            rna_fusion_testing_performed=False,
            detected_drivers=["EGFR L858R"],
            pathology_origin="nci_ccc_academic",
        )
    )
    assert "DNA_ONLY_NGS_RNA_FUSION_BLIND_SPOT" not in rep_driver_pos.flagged_codes

    # Short-interval archival biopsy (6 months) obtained PRIOR to targeted/endocrine therapy progression STILL flags
    rep_prior_tx = audit_preanalytical_tissue_and_assay_adequacy(
        SpecimenAssayMetadata(
            tumor_type="HR+ breast cancer",
            tumor_cellularity_pct=50.0,
            specimen_age_months=6.0,
            disease_progression_documented=True,
            prior_targeted_or_endocrine_therapy=True,
            fresh_rebiopsy_performed=False,
            pathology_origin="nci_ccc_academic",
        )
    )
    assert "STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION" in rep_prior_tx.flagged_codes

    # Stable non-progressed 15-month specimen MUST NOT false-flag stale progression biopsy
    rep_stable = audit_preanalytical_tissue_and_assay_adequacy(
        SpecimenAssayMetadata(
            tumor_type="NSCLC",
            tumor_cellularity_pct=50.0,
            specimen_age_months=15.0,
            disease_progression_documented=False,
            pathology_origin="nci_ccc_academic",
        )
    )
    assert "STALE_ARCHIVAL_BIOPSY_AT_PROGRESSION" not in rep_stable.flagged_codes


# ===========================================================================
# 4. Pan-Tumor / Tissue-Agnostic Biomarker Completeness Matrix (9 Biomarkers)
# ===========================================================================


def test_pan_tumor_matrix_empty_fails_closed_with_all_9_biomarkers_and_caveats() -> None:
    mat = build_pan_tumor_biomarker_matrix()
    assert len(mat.entries) == 9
    assert [(e.biomarker_id, e.biomarker_name) for e in mat.entries] == list(PAN_TUMOR_BIOMARKER_ORDER)
    assert all(e.status == "NOT_TESTED" for e in mat.entries)
    assert mat.summary_counts["NOT_TESTED"] == 9
    assert len(mat.missing_or_inadequate_biomarkers) == 9

    by_id = {e.biomarker_id: e for e in mat.entries}
    # Mandatory caveats present even when NOT_TESTED
    assert any("glioma" in c.lower() and "mss crc" in c.lower() for c in by_id["TMB_H"].histology_and_assay_caveats)
    assert any("ihc" in c.lower() for c in by_id["HER2_IHC_3PLUS"].histology_and_assay_caveats)
    assert any("encorafenib" in c.lower() and "crc" in c.lower() for c in by_id["BRAF_V600E"].histology_and_assay_caveats)
    assert any("zenocutuzumab" in c.lower() for c in by_id["NRG1_FUSIONS"].histology_and_assay_caveats)
    assert any("exonuclease" in c.lower() for c in by_id["POLE_POLD1"].histology_and_assay_caveats)


def test_pan_tumor_matrix_inadequate_assay_her2_cnv_and_dna_only_fusions() -> None:
    # DNA-only panel with ERBB2 CNV checked (NO HER2 IHC) + NO RNA fusion testing
    mat = build_pan_tumor_biomarker_matrix(
        biomarker_results={
            "MSI-H/dMMR": {"result": "MSS", "assay": "DNA NGS"},
            "TMB": {"value": 16.4, "assay": "DNA NGS"},
            "ERBB2": {"result": "ERBB2 CN=8 amplified", "assay": "DNA NGS CNV"},
            "NTRK": {"result": "negative", "assay": "DNA-only NGS"},
            "RET": {"result": "negative", "assay": "DNA-only NGS"},
            "BRAF V600E": {"result": "positive (p.V600E)", "assay": "DNA NGS"},
            "NRG1": {"result": "negative", "assay": "DNA-only NGS"},
            "HRD": {"result": "GIS 18 (proficient)", "gis_score": 18},
            "POLE/POLD1": {"result": "POLE p.R1500Q", "assay": "DNA NGS"},  # outside exonuclease domain!
        },
        specimen_metadata=SpecimenAssayMetadata(
            tumor_type="colorectal adenocarcinoma (CRC)",
            dna_ngs_performed=True,
            rna_fusion_testing_performed=False,
            her2_ihc_performed=False,
            erbb2_dna_cnv_checked=True,
        ),
    )
    by_id = {e.biomarker_id: e for e in mat.entries}
    assert by_id["MSI_H_DMMR"].status == "TESTED_NEGATIVE"
    assert by_id["TMB_H"].status == "TESTED_POSITIVE"
    assert any("MSS CRC" in c for c in by_id["TMB_H"].histology_and_assay_caveats)

    # CRITICAL: ERBB2 DNA CNV without HER2 IHC MUST be INADEQUATE_ASSAY (never TESTED_POSITIVE!)
    assert by_id["HER2_IHC_3PLUS"].status == "INADEQUATE_ASSAY"
    assert "DNA" in by_id["HER2_IHC_3PLUS"].evidence_summary

    # CRITICAL: DNA-only NTRK, RET, NRG1 without RNA fusion coverage MUST be INADEQUATE_ASSAY!
    assert by_id["NTRK_FUSIONS"].status == "INADEQUATE_ASSAY"
    assert by_id["RET_FUSIONS"].status == "INADEQUATE_ASSAY"
    assert by_id["NRG1_FUSIONS"].status == "INADEQUATE_ASSAY"

    # CRITICAL: BRAF V600E in CRC highlights non-agnostic combination exception
    assert by_id["BRAF_V600E"].status == "TESTED_POSITIVE"
    assert any("EXCLUDES colorectal cancer" in c for c in by_id["BRAF_V600E"].histology_and_assay_caveats)
    assert "encorafenib" in by_id["BRAF_V600E"].discussion_cue.lower()

    assert by_id["HRD_BRCA1_2"].status == "TESTED_NEGATIVE"

    # CRITICAL: Non-EDM POLE p.R1500Q MUST NOT be promoted to TESTED_POSITIVE ultramutator
    assert by_id["POLE_POLD1"].status == "TESTED_NEGATIVE"
    assert any("outside the proofreading exonuclease domain" in c.lower() for c in by_id["POLE_POLD1"].histology_and_assay_caveats)


def test_pan_tumor_matrix_positive_ihc_rna_fusions_edm_pole_and_artifact_rejection() -> None:
    mat = build_pan_tumor_biomarker_matrix(
        biomarker_results={
            "MSI": "MSI-H (dMMR)",
            "TMB": 10.0,  # exact cutoff >= 10 -> TESTED_POSITIVE
            "HER2 IHC": {"result": "3+", "assay": "HER2 IHC"},
            "NTRK": {"result": "negative", "assay": "RNA fusion panel"},
            "RET": {"result": "negative", "assay": "Anchored multiplex PCR RNA"},
        },
        variants=[
            # Verified NRG1 fusion
            {"gene": "NRG1", "variant": "CD74-NRG1 fusion", "consequence": "fusion", "caller_filter": "PASS"},
            # Verified pathogenic BRCA2
            {"gene": "BRCA2", "variant": "p.S1982fs", "clinvar_sig": "Pathogenic", "caller_filter": "PASS"},
            # Verified POLE exonuclease domain hotspot (codon 286 in 268-471)
            {"gene": "POLE", "hgvs_p": "p.Pro286Arg", "caller_filter": "PASS"},
            # Quarantined non-PASS BRAF V600E artifact -> MUST NOT become TESTED_POSITIVE!
            {"gene": "BRAF", "hgvs_p": "p.Val600Glu", "caller_filter": "strand_bias;weak_evidence"},
        ],
        specimen_metadata=SpecimenAssayMetadata(
            tumor_type="pancreatic adenocarcinoma (PDAC)",
            dna_ngs_performed=True,
            rna_fusion_testing_performed=True,
            her2_ihc_performed=True,
        ),
    )
    by_id = {e.biomarker_id: e for e in mat.entries}
    assert by_id["MSI_H_DMMR"].status == "TESTED_POSITIVE"
    assert by_id["TMB_H"].status == "TESTED_POSITIVE"
    assert by_id["HER2_IHC_3PLUS"].status == "TESTED_POSITIVE"
    assert by_id["NTRK_FUSIONS"].status == "TESTED_NEGATIVE"
    assert by_id["RET_FUSIONS"].status == "TESTED_NEGATIVE"
    assert by_id["BRAF_V600E"].status == "TESTED_NEGATIVE"  # quarantined artifact rejected!
    assert by_id["NRG1_FUSIONS"].status == "TESTED_POSITIVE"
    assert any("PDAC" in c or "pancrea" in c.lower() for c in by_id["NRG1_FUSIONS"].histology_and_assay_caveats)
    assert by_id["HRD_BRCA1_2"].status == "TESTED_POSITIVE"
    assert by_id["POLE_POLD1"].status == "TESTED_POSITIVE"

    # Negative-phrasing clinical notes check (must not false-positive!)
    mat_notes = build_pan_tumor_biomarker_matrix(
        clinical_notes_text=(
            "BRAF V600E negative. NTRK1 fusion not detected. RET fusion negative. "
            "HER2 IHC 1+ (non-3+). MSS / pMMR. TMB 4.2 mut/Mb. BRCA1/2 wild-type. POLE negative."
        ),
        specimen_metadata=SpecimenAssayMetadata(rna_fusion_testing_performed=True),
    )
    notes_by_id = {e.biomarker_id: e for e in mat_notes.entries}
    assert notes_by_id["BRAF_V600E"].status == "TESTED_NEGATIVE"
    assert notes_by_id["NTRK_FUSIONS"].status == "TESTED_NEGATIVE"
    assert notes_by_id["RET_FUSIONS"].status == "TESTED_NEGATIVE"
    assert notes_by_id["HER2_IHC_3PLUS"].status == "TESTED_NEGATIVE"
    assert notes_by_id["MSI_H_DMMR"].status == "TESTED_NEGATIVE"
    assert notes_by_id["TMB_H"].status == "TESTED_NEGATIVE"
    assert notes_by_id["HRD_BRCA1_2"].status == "TESTED_NEGATIVE"
    assert notes_by_id["POLE_POLD1"].status == "TESTED_NEGATIVE"

    # Additional boundary checks: TMB 9.9 negative, TMB small panel (<0.5 Mb) INADEQUATE_ASSAY,
    # HER2 FISH-only without IHC INADEQUATE_ASSAY, POLD1 S478N EDM positive, BRAF V600K non-V600E negative
    mat_bounds = build_pan_tumor_biomarker_matrix(
        biomarker_results={
            "TMB": {"value": 12.0, "panel_size_mb": 0.25},
            "HER2": {"result": "HER2 FISH amplified", "assay": "FISH"},
            "BRAF": {"result": "BRAF p.V600K", "assay": "DNA NGS"},
        },
        variants=[
            {"gene": "POLD1", "hgvs_p": "p.Ser478Asn", "caller_filter": "PASS"},
        ],
    )
    b_by_id = {e.biomarker_id: e for e in mat_bounds.entries}
    assert b_by_id["TMB_H"].status == "INADEQUATE_ASSAY"
    assert b_by_id["HER2_IHC_3PLUS"].status == "INADEQUATE_ASSAY"
    assert b_by_id["BRAF_V600E"].status == "TESTED_NEGATIVE"
    assert b_by_id["POLE_POLD1"].status == "TESTED_POSITIVE"

    mat_tmb_border = build_pan_tumor_biomarker_matrix(biomarker_results={"TMB": 9.9})
    assert {e.biomarker_id: e for e in mat_tmb_border.entries}["TMB_H"].status == "TESTED_NEGATIVE"


# ===========================================================================
# 5. Top-Level Wave 1 Aggregator, JSON Serializability, Hygiene & Backwards Compat
# ===========================================================================


def test_run_wave1_omics_and_biomarker_forensics_end_to_end_json_and_hygiene() -> None:
    payload: dict[str, Any] = run_wave1_omics_and_biomarker_forensics(
        variants=[
            # CHIP canonical on ctDNA
            {"gene": "DNMT3A", "variant": "p.R882H", "vaf": 0.08, "assay_type": "ctdna"},
            # CHIP low-VAF ATM on ctDNA (PARP confounder)
            {"gene": "ATM", "variant": "p.Q400*", "vaf": 0.03, "assay_type": "ctdna"},
            # High-GCR tumor-only BRCA1 -> GERMLINE_CONFIRMATION_INDICATED
            {"gene": "BRCA1", "variant": "c.68_69delAG", "clinvar_sig": "Pathogenic", "vaf": 0.54, "assay_type": "tumor_only"},
            # Older-adult TP53 -> suppressed germline referral
            {"gene": "TP53", "variant": "p.R273H", "clinvar_sig": "Pathogenic", "vaf": 0.61, "assay_type": "tumor_only"},
            # Low-GCR APC -> suppressed germline referral
            {"gene": "APC", "variant": "p.R1450*", "clinvar_sig": "Pathogenic", "vaf": 0.48, "assay_type": "tumor_only"},
        ],
        cnv_inputs=[
            CnvExpressionInput(gene="ERBB2", copy_number=6.0, call_type="AMP", rna_value=12.0),
        ],
        specimen_metadata=SpecimenAssayMetadata(
            specimen_id="outside_bone_block",
            tumor_type="glioblastoma",
            specimen_site="rib bone lesion",
            tumor_cellularity_pct=14.0,
            dna_ngs_performed=True,
            rna_fusion_testing_performed=False,
            her2_ihc_performed=False,
            is_driver_negative=True,
            specimen_age_months=26.0,
            disease_progression_documented=True,
            pathology_origin="outside_community",
        ),
        biomarker_results={"TMB": 22.0, "MSI": "MSS"},
        tumor_type="glioblastoma",
        patient_age_years=64,
        matched_normal_sequenced=False,
    )

    # Strictly JSON-serializable with allow_nan=False
    serialized = json.dumps(payload, allow_nan=False)
    roundtripped = json.loads(serialized)
    assert roundtripped["summary_counts"]["chip_flag_count"] == 2
    assert roundtripped["summary_counts"]["germline_confirmation_count"] == 1
    assert roundtripped["summary_counts"]["germline_suppressed_count"] >= 2
    assert roundtripped["summary_counts"]["preanalytical_finding_count"] == 5
    assert len(roundtripped["pan_tumor_biomarker_matrix"]["entries"]) == 9
    assert roundtripped["summary_counts"]["total_flag_count"] == 8

    # Verify HER2 IHC 3+ caught ERBB2 CNV from cnv_inputs as INADEQUATE_ASSAY
    mat_by_id = {e["biomarker_id"]: e for e in roundtripped["pan_tumor_biomarker_matrix"]["entries"]}
    assert mat_by_id["HER2_IHC_3PLUS"]["status"] == "INADEQUATE_ASSAY"
    assert mat_by_id["TMB_H"]["status"] == "TESTED_POSITIVE"
    assert any("glioma" in c.lower() for c in mat_by_id["TMB_H"]["histology_and_assay_caveats"])

    # Verify typed builder matches JSON payload
    typed_rep = build_wave1_omics_and_biomarker_report(
        variants=[{"gene": "TET2", "variant": "p.Q100*", "vaf": 0.05, "assay_type": "ctdna"}]
    )
    assert typed_rep.to_json_dict()["summary_counts"]["chip_flag_count"] == 1

    # Stage 6A non-directive verification across EVERY emitted text string
    all_texts: list[str] = list(roundtripped["clinical_discussion_cues"])
    for flg in roundtripped["all_deterministic_flags"]:
        all_texts.extend([flg["summary"], flg["recommended_action"]])
    for dec in roundtripped["germline_conversion_triage"]["evaluated_decisions"]:
        all_texts.append(dec["rationale"])
        if dec.get("recommended_action"):
            all_texts.append(dec["recommended_action"])
    for entry in roundtripped["pan_tumor_biomarker_matrix"]["entries"]:
        all_texts.extend(
            [entry["evidence_summary"], entry["therapeutic_context"], entry["discussion_cue"]]
            + entry["histology_and_assay_caveats"]
        )
    _assert_non_directive(all_texts)


def test_existing_run_local_omics_forensics_remains_backwards_compatible() -> None:
    report = run_local_omics_forensics(
        variants=[
            VariantAuditCandidate(
                gene="IDH1",
                hgvs_c="c.394C>T",
                hgvs_p="p.Arg132Cys",
                grch38_coord="chr2:208248389:G>A",
                origin="somatic",
                caller_filter="PASS",
            )
        ]
    )
    assert len(report.verified_variants) == 1
    assert report.verified_variants[0].verdict == "VERIFIED_ACTIONABLE"
