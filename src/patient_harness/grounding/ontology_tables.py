"""Offline canonical HGNC / MONDO / CPIC / glioma biomarker reference tables (zero network)."""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Sequence

# Canonical HGNC oncology/glioma/PGx gene table with aliases & disambiguation notes.
HGNC_GENE_TABLE: dict[str, dict[str, Any]] = {
    "IDH1": {
        "hgnc_id": "HGNC:5382",
        "name": "isocitrate dehydrogenase (NADP(+)) 1",
        "aliases": ["IDCD", "IDH", "IDP", "PICD"],
        "role": "glioma_driver",
        "note": "Canonical R132H IHC misses non-canonical R132C/R132G/R132S/R132L mutations.",
    },
    "IDH2": {
        "hgnc_id": "HGNC:5383",
        "name": "isocitrate dehydrogenase (NADP(+)) 2",
        "aliases": ["IDHM", "IDPM", "mNADP-IDH"],
        "role": "glioma_driver",
    },
    "TP53": {
        "hgnc_id": "HGNC:11998",
        "name": "tumor protein p53",
        "aliases": ["P53", "LFS1", "TRP53"],
        "role": "tumor_suppressor_and_germline_lfs",
        "note": "Germline P/LP variants cause Li-Fraumeni syndrome (heightened radiation/alkylator secondary malignancy risk).",
    },
    "ATRX": {
        "hgnc_id": "HGNC:886",
        "name": "ATRX chromatin remodeler",
        "aliases": ["RAD54", "XH2", "ZNF-HX"],
        "role": "glioma_driver",
    },
    "CDKN2A": {
        "hgnc_id": "HGNC:1787",
        "name": "cyclin dependent kinase inhibitor 2A",
        "aliases": ["P16", "INK4A", "ARF", "MTS1"],
        "role": "glioma_grading_marker",
        "note": "Homozygous deletion upgrades IDH-mutant astrocytoma to WHO Grade 4; verify GC-binned diploid depth on FFPE.",
    },
    "CDKN2B": {
        "hgnc_id": "HGNC:1788",
        "name": "cyclin dependent kinase inhibitor 2B",
        "aliases": ["P15", "INK4B", "MTS2"],
        "role": "glioma_grading_marker",
    },
    "MTAP": {
        "hgnc_id": "HGNC:7413",
        "name": "methylthioadenosine phosphorylase",
        "aliases": ["MSAP"],
        "role": "synthetic_lethality_marker",
    },
    "MGMT": {
        "hgnc_id": "HGNC:7059",
        "name": "O-6-methylguanine-DNA methyltransferase",
        "aliases": [],
        "role": "glioma_predictive_biomarker",
    },
    "TERT": {
        "hgnc_id": "HGNC:11730",
        "name": "telomerase reverse transcriptase",
        "aliases": ["EST2", "TCS1", "TP2"],
        "role": "glioma_driver",
    },
    "PTEN": {
        "hgnc_id": "HGNC:9588",
        "name": "phosphatase and tensin homolog",
        "aliases": ["MMAC1", "TEP1"],
        "role": "tumor_suppressor",
        "note": "GRCh37 ref-minor alleles (e.g. c.154+1delT) require AF > 0.80 screening.",
    },
    "MET": {
        "hgnc_id": "HGNC:7029",
        "name": "MET proto-oncogene, receptor tyrosine kinase",
        "aliases": ["HGFR", "c-Met", "AUTS9"],
        "role": "oncogene",
        "note": "Low copy gain (e.g. CN=3) can be transcriptionally silent (TPM ~1); always verify RNA expression.",
    },
    "DLL3": {
        "hgnc_id": "HGNC:2909",
        "name": "delta like canonical Notch ligand 3",
        "aliases": ["SCDO1"],
        "role": "surface_target",
    },
    "SEZ6": {
        "hgnc_id": "HGNC:10762",
        "name": "seizure related 6 homolog",
        "aliases": [],
        "role": "surface_target",
    },
    "SLC7A5": {
        "hgnc_id": "HGNC:11063",
        "name": "solute carrier family 7 member 5",
        "aliases": ["LAT1", "CD98LC"],
        "role": "surface_target_and_bbb_transporter",
    },
    "CD46": {
        "hgnc_id": "HGNC:6953",
        "name": "CD46 molecule",
        "aliases": ["MCP", "MIC10"],
        "role": "surface_target",
    },
    "B4GALNT1": {
        "hgnc_id": "HGNC:4117",
        "name": "beta-1,4-N-acetyl-galactosaminyltransferase 1",
        "aliases": ["GALGT", "GD2S"],
        "role": "gd2_biosynthesis_marker",
    },
    "ST8SIA1": {
        "hgnc_id": "HGNC:10869",
        "name": "ST8 alpha-N-acetyl-neuraminide alpha-2,8-sialyltransferase 1",
        "aliases": ["GD3S", "SIAT8A"],
        "role": "gd2_biosynthesis_marker",
    },
    "VSIR": {
        "hgnc_id": "HGNC:30085",
        "name": "V-set immunoregulatory receptor",
        "aliases": ["VISTA", "C10orf54", "PD-1H", "B7-H5", "GI24"],
        "role": "immune_checkpoint",
        "note": "DISAMBIGUATION: Gene alias 'VISTA' is VSIR immune checkpoint; do NOT confuse with clinical trial acronym 'VISTA' (NCT07831369 = valproic acid/irinotecan/simvastatin).",
    },
    "ABCB1": {
        "hgnc_id": "HGNC:40",
        "name": "ATP binding cassette subfamily B member 1",
        "aliases": ["MDR1", "P-gp", "PGP", "CD243"],
        "role": "bbb_efflux_transporter",
    },
    "ABCG2": {
        "hgnc_id": "HGNC:74",
        "name": "ATP binding cassette subfamily G member 2",
        "aliases": ["BCRP", "MXR", "CD338"],
        "role": "bbb_efflux_transporter_and_pgx",
    },
    "HLA-B": {
        "hgnc_id": "HGNC:4932",
        "name": "major histocompatibility complex, class I, B",
        "aliases": ["AS", "B-4901"],
        "role": "antigen_presentation_and_pgx",
    },
    "JAK1": {
        "hgnc_id": "HGNC:6190",
        "name": "Janus kinase 1",
        "aliases": ["JTK3"],
        "role": "ifng_signaling",
    },
    "TDG": {
        "hgnc_id": "HGNC:11700",
        "name": "thymine DNA glycosylase",
        "aliases": [],
        "role": "dna_repair",
        "note": "Susceptible to TDGP1 retrocopy paralog PSV artifacts (high AF, 0 homozygotes).",
    },
    "RYR1": {
        "hgnc_id": "HGNC:10483",
        "name": "ryanodine receptor 1",
        "aliases": ["MHS", "CCO"],
        "role": "pgx_malignant_hyperthermia",
        "note": "Enforce ClinGen Expert Panel precedence (e.g. c.6178G>T VID 93279 is Benign).",
    },
    "ACOX1": {
        "hgnc_id": "HGNC:119",
        "name": "acyl-CoA oxidase 1",
        "aliases": ["PALMCOX", "SCOX"],
        "role": "peroxisomal_oxidase",
        "note": "ChEMBL target mis-mapping trap: distinct from AOX1 (aldehyde oxidase 1).",
    },
    "AOX1": {
        "hgnc_id": "HGNC:553",
        "name": "aldehyde oxidase 1",
        "aliases": ["AO"],
        "role": "drug_metabolism",
        "note": "ChEMBL target mis-mapping trap: distinct from ACOX1.",
    },
    "CYP2B6": {
        "hgnc_id": "HGNC:2615",
        "name": "cytochrome P450 family 2 subfamily B member 6",
        "aliases": ["CPB6", "EFVM"],
        "role": "pgx",
        "note": "CYP2B7P pseudogene causes MAPQ<60 misalignment (*6 false calls); verify MQ>=60.",
    },
    "CYP2C19": {
        "hgnc_id": "HGNC:2621",
        "name": "cytochrome P450 family 2 subfamily C member 19",
        "aliases": ["CPCJ", "CYP2C"],
        "role": "pgx",
    },
    "CYP2D6": {
        "hgnc_id": "HGNC:2625",
        "name": "cytochrome P450 family 2 subfamily D member 6",
        "aliases": ["CPD6"],
        "role": "pgx",
    },
    "UGT1A1": {
        "hgnc_id": "HGNC:12530",
        "name": "UDP glucuronosyltransferase family 1 member A1",
        "aliases": ["GNT1", "BILIQTL1"],
        "role": "pgx",
    },
    "NAT2": {
        "hgnc_id": "HGNC:7646",
        "name": "N-acetyltransferase 2",
        "aliases": ["AAC2", "PNAT"],
        "role": "pgx",
    },
}

# Canonical MONDO ontology entries relevant to neuro-oncology, hereditary cancer, and PGx syndromes.
MONDO_DISEASE_TABLE: dict[str, dict[str, Any]] = {
    "MONDO:0016680": {
        "label": "IDH-mutant diffuse astrocytoma",
        "synonyms": ["grade 2 idh-mutant astrocytoma", "idh-mutant astrocytoma", "diffuse astrocytoma, idh-mutant"],
        "cns_tumor": True,
    },
    "MONDO:0019781": {
        "label": "astrocytoma",
        "synonyms": ["low-grade glioma", "diffuse glioma", "adult-type diffuse glioma"],
        "cns_tumor": True,
    },
    "MONDO:0018177": {
        "label": "glioblastoma",
        "synonyms": ["gbm", "idh-wildtype glioblastoma", "grade 4 astrocytoma"],
        "cns_tumor": True,
    },
    "MONDO:0018875": {
        "label": "Li-Fraumeni syndrome",
        "synonyms": ["lfs", "tp53 germline predisposition", "sarcoma family syndrome"],
        "cns_tumor": False,
        "radiation_hazard": True,
    },
    "MONDO:0007795": {
        "label": "malignant hyperthermia susceptibility",
        "synonyms": ["malignant hyperthermia", "mh", "ryr1-related malignant hyperthermia"],
        "cns_tumor": False,
    },
    "MONDO:0004963": {
        "label": "T-cell acute lymphoblastic leukemia",
        "synonyms": ["t-all", "t-cell all"],
        "cns_tumor": False,
    },
}

# 20-gene CPIC / DPWG pharmacogenomics panel with fallback loci & key clinical substrates.
CPIC_PGX_TABLE: dict[str, dict[str, Any]] = {
    "CYP2B6": {
        "guideline": "CPIC",
        "key_substrates": ["efavirenz", "cyclophosphamide", "bupropion", "methadone"],
        "fallback_loci": ["rs3745274 (*6)", "c.376C>T (p.Arg126Ter)"],
        "paralog_warning": "CYP2B7P pseudogene requires MAPQ >= 60 verification.",
    },
    "CYP2C19": {
        "guideline": "CPIC",
        "key_substrates": ["clopidogrel", "voriconazole", "omeprazole", "escitalopram", "sertraline"],
        "fallback_loci": ["rs12248560 (*17)", "rs4244285 (*2)", "rs4986893 (*3)"],
    },
    "CYP2D6": {
        "guideline": "CPIC",
        "key_substrates": ["tamoxifen", "codeine", "tramadol", "ondansetron", "atomoxetine"],
        "fallback_loci": ["CNV/structural deletion *5 / duplication"],
        "paralog_warning": "CYP2D7 pseudogene requires structural CNV + GC calibration.",
    },
    "UGT1A1": {
        "guideline": "CPIC/DPWG",
        "key_substrates": ["irinotecan", "sacituzumab govitecan", "atazanavir", "belinostat"],
        "fallback_loci": ["rs8175347 (*28 TA7 promoter repeat)", "rs4148323 (*6)"],
    },
    "NAT2": {
        "guideline": "DPWG/PharmGKB",
        "key_substrates": ["isoniazid", "hydralazine", "sulfamethoxazole"],
        "fallback_loci": ["rs1801280 (*5)", "rs1799930 (*6)", "rs1799931 (*7)"],
    },
    "DPYD": {
        "guideline": "CPIC",
        "key_substrates": ["fluorouracil", "capecitabine", "tegafur"],
        "fallback_loci": [
            "rs3918290 (*2A, c.1905+1G>A)",
            "rs55886062 (*13, c.1679T>G)",
            "rs67376798 (c.2846A>T)",
            "rs75017182 (HapB3 causal intronic c.1129-5923C>G)",
            "rs56038477 (HapB3 exonic proxy c.1236G>A — incomplete LD with c.1129-5923C>G)",
            "rs115232898 (c.557A>G, p.Tyr186Cys)",
        ],
        "assay_warning": (
            "Exome-only panels capture exonic proxy c.1236G>A (rs56038477) without causal deep-intronic "
            "c.1129-5923C>G (rs75017182); incomplete linkage disequilibrium warrants direct c.1129-5923C>G verification."
        ),
    },
    "TPMT": {
        "guideline": "CPIC",
        "key_substrates": ["azathioprine", "mercaptopurine", "thioguanine"],
        "fallback_loci": ["rs1800462 (*2)", "rs1800460 (*3B, c.460G>A)", "rs1142345 (*3C, c.719A>G)"],
        "phasing_warning": (
            "Unphased heterozygous c.460G>A + c.719A>G cannot distinguish cis *1/*3A (Intermediate Metabolizer) "
            "from trans *3B/*3C compound heterozygosity (Poor Metabolizer)."
        ),
    },
    "NUDT15": {
        "guideline": "CPIC",
        "key_substrates": ["azathioprine", "mercaptopurine", "thioguanine"],
        "fallback_loci": ["rs116855232 (*3, c.415C>T)", "rs746071566 (*2/*6 indel)"],
    },
    "SLCO1B1": {
        "guideline": "CPIC",
        "key_substrates": ["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin"],
        "fallback_loci": ["rs4149056 (*5)"],
    },
    "VKORC1": {
        "guideline": "CPIC",
        "key_substrates": ["warfarin"],
        "fallback_loci": ["rs9923231 (-1639G>A)"],
    },
    "CYP2C9": {
        "guideline": "CPIC",
        "key_substrates": ["warfarin", "phenytoin", "celecoxib", "siponimod"],
        "fallback_loci": ["rs1799853 (*2)", "rs1057910 (*3)"],
    },
    "CYP3A5": {
        "guideline": "CPIC",
        "key_substrates": ["tacrolimus"],
        "fallback_loci": ["rs776746 (*3)"],
    },
    "CYP4F2": {
        "guideline": "CPIC",
        "key_substrates": ["warfarin"],
        "fallback_loci": ["rs2108622 (*3)"],
    },
    "G6PD": {
        "guideline": "CPIC",
        "key_substrates": ["rasburicase", "dapsone", "primaquine"],
        "fallback_loci": ["X-linked hemizygous/homozygous variants"],
    },
    "HLA-A": {
        "guideline": "CPIC",
        "key_substrates": ["carbamazepine", "oxcarbazepine"],
        "fallback_loci": ["HLA-A*31:01"],
    },
    "HLA-B": {
        "guideline": "CPIC",
        "key_substrates": ["abacavir", "allopurinol", "carbamazepine", "phenytoin"],
        "fallback_loci": ["HLA-B*57:01", "HLA-B*58:01", "HLA-B*15:02"],
    },
    "IFNL3": {
        "guideline": "CPIC",
        "key_substrates": ["peginterferon alfa"],
        "fallback_loci": ["rs12979860"],
    },
    "MT-RNR1": {
        "guideline": "CPIC",
        "key_substrates": ["gentamicin", "amikacin", "tobramycin"],
        "fallback_loci": ["m.1555A>G", "m.1494C>T"],
    },
    "RYR1": {
        "guideline": "CPIC",
        "key_substrates": ["sevoflurane", "desflurane", "isoflurane", "succinylcholine"],
        "fallback_loci": ["ClinGen Malignant Hyperthermia Expert Panel curated variants"],
    },
    "CACNA1S": {
        "guideline": "CPIC",
        "key_substrates": ["sevoflurane", "desflurane", "isoflurane", "succinylcholine"],
        "fallback_loci": ["ClinGen Malignant Hyperthermia Expert Panel curated variants"],
    },
    "ABCG2": {
        "guideline": "CPIC",
        "key_substrates": ["rosuvastatin", "allopurinol", "topotecan", "methotrexate"],
        "fallback_loci": ["rs2231142 (p.Q141K)"],
    },
}

# Glioma-specific canonical biomarker reference table.
GLIOMA_BIOMARKER_TABLE: dict[str, dict[str, Any]] = {
    "IDH1_R132C": {
        "gene": "IDH1",
        "who_2021_significance": "Defines IDH-mutant diffuse glioma; eligible for mutant IDH1/2 inhibitor (vorasidenib) in Grade 2.",
        "assay_caveat": "IDH1 R132H-specific IHC is NEGATIVE; requires DNA sequencing for detection.",
    },
    "IDH1_R132H": {
        "gene": "IDH1",
        "who_2021_significance": "Canonical (~90%) IDH1 mutation in diffuse glioma; eligible for vorasidenib in Grade 2.",
        "assay_caveat": "Detected by standard R132H IHC and sequencing.",
    },
    "TP53_GERMLINE": {
        "gene": "TP53",
        "who_2021_significance": "Li-Fraumeni syndrome predisposition; heightens value of deferring ionizing radiation and alkylators when oncologically safe.",
        "assay_caveat": "Requires formal clinical genetics counseling and Toronto Protocol whole-body MRI surveillance.",
    },
    "ATRX_LOSS": {
        "gene": "ATRX",
        "who_2021_significance": "Hallmark of IDH-mutant astrocytoma (mutually exclusive with 1p/19q codeletion).",
        "assay_caveat": "Loss-of-function mutations correlate with ALT pathway; verify ALT telomere repeats if suspected.",
    },
    "CDKN2A_HOM_DEL": {
        "gene": "CDKN2A",
        "who_2021_significance": "Homozygous deletion upgrades IDH-mutant astrocytoma to CNS WHO Grade 4 regardless of histology.",
        "assay_caveat": "FFPE GC-bias dropout can mimic homozygous loss; require GC-binned diploid control exon calibration.",
    },
    "MGMT_METHYLATED": {
        "gene": "MGMT",
        "who_2021_significance": "Predictive of improved response to alkylating chemotherapy (temozolomide) if future salvage therapy is needed.",
        "assay_caveat": "Quantitative methylation cutoff varies by assay (pyrosequencing vs methylation array).",
    },
    "1P_19Q_INTACT": {
        "gene": "1p/19q",
        "who_2021_significance": "Intact 1p/19q distinguishes IDH-mutant astrocytoma from oligodendroglioma.",
        "assay_caveat": "Confirm whole-arm status rather than focal probe loss.",
    },
    "2HG_MRS": {
        "gene": "IDH1/IDH2",
        "who_2021_significance": "Non-invasive magnetic resonance spectroscopy biomarker of mutant IDH 2-hydroxyglutarate pharmacodynamic suppression.",
        "assay_caveat": "Requires standardized edited/optimized 3T MRS sequence and experienced neuroradiology read.",
    },
}

# Clinical paralog / pseudogene short-read cross-mapping watchlist (GRCh38 1-based closed regions & exons).
CLINICAL_PARALOG_WATCHLIST: dict[str, dict[str, Any]] = {
    "PMS2": {
        "homolog": "PMS2CL (and PMS2P pseudogenes)",
        "affected_exons": [11, 12, 13, 14, 15],
        "grch38_chrom": "chr7",
        "grch38_interval": (5970925, 5999500),
        "sequence_identity_pct": 98.5,
        "orthogonal_assay_cue": (
            "Short-read NGS in PMS2 exons 11-15 exhibits >98% homology and gene conversion with PMS2CL; "
            "discuss long-range PCR, RNA-based sequencing, or MLPA verification with molecular pathology."
        ),
    },
    "CHEK2": {
        "homolog": "CHEK2P2 / chr15/16/22/X/Y duplicated exons 10-14 paralogs",
        "affected_exons": [10, 11, 12, 13, 14],
        "grch38_chrom": "chr22",
        "grch38_interval": (28687743, 28703500),
        "sequence_identity_pct": 97.5,
        "orthogonal_assay_cue": (
            "CHEK2 exons 10-14 (including c.1100delC) share high homology with multi-chromosomal CHEK2 pseudogenes; "
            "discuss long-range PCR confirmation with molecular pathology."
        ),
    },
    "PIK3CA": {
        "homolog": "chr22q11.2processed/unprocessed PIK3CA pseudogene (exons 9-13, incl. E542/E545 helical domain)",
        "affected_exons": [9, 10, 11, 12, 13],
        "grch38_chrom": "chr3",
        "grch38_interval": (179218000, 179229000),
        "sequence_identity_pct": 97.0,
        "orthogonal_assay_cue": (
            "PIK3CA exons 9-13 share ~97% homology with a chromosome 22q11.2 pseudogene; "
            "verify unique chr3 alignment and primer specificity for helical-domain calls."
        ),
    },
    "CYP2D6": {
        "homolog": "CYP2D7 / CYP2D8P",
        "affected_exons": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "grch38_chrom": "chr22",
        "grch38_interval": (42126499, 42130865),
        "sequence_identity_pct": 97.0,
        "orthogonal_assay_cue": (
            "CYP2D6 shares ~97% homology and hybrid structural rearrangements with CYP2D7; "
            "discuss dedicated PGx CNV/hybrid allele genotyping with clinical pharmacology."
        ),
    },
    "CYP21A2": {
        "homolog": "CYP21A1P",
        "affected_exons": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "grch38_chrom": "chr6",
        "grch38_interval": (32038300, 32041700),
        "sequence_identity_pct": 98.0,
        "orthogonal_assay_cue": (
            "CYP21A2 shares ~98% sequence identity with neighboring pseudogene CYP21A1P in the RCCX module; "
            "discuss long-range PCR + MLPA confirmation."
        ),
    },
    "SMN1": {
        "homolog": "SMN2",
        "affected_exons": [1, 2, 3, 4, 5, 6, 7, 8],
        "grch38_chrom": "chr5",
        "grch38_interval": (70924941, 70953015),
        "sequence_identity_pct": 99.9,
        "orthogonal_assay_cue": (
            "SMN1 and SMN2 are >99.9% identical across coding exons (distinguished by exon 7 c.840C>T); "
            "discuss paralog-specific MLPA or digital PCR confirmation."
        ),
    },
    "IKBKG": {
        "homolog": "IKBKGP1",
        "affected_exons": [3, 4, 5, 6, 7, 8, 9, 10],
        "grch38_chrom": "chrX",
        "grch38_interval": (154547000, 154570000),
        "sequence_identity_pct": 99.0,
        "orthogonal_assay_cue": (
            "IKBKG exons 3-10 overlap >99%-identical pseudogene IKBKGP1; "
            "discuss IKBKG-specific long-range PCR confirmation."
        ),
    },
    "PKD1": {
        "homolog": "PKD1P1-PKD1P6",
        "affected_exons": list(range(1, 34)),
        "grch38_chrom": "chr16",
        "grch38_interval": (2090000, 2138000),
        "sequence_identity_pct": 97.7,
        "orthogonal_assay_cue": (
            "PKD1 exons 1-33 share ~97.7% homology with six chromosome 16p pseudogenes (PKD1P1-P6); "
            "discuss long-range PCR or capture-validated confirmation."
        ),
    },
}

# Deterministic free-text oncology diagnosis -> MSKCC OncoTree code resolver table.
ONCOTREE_DIAGNOSIS_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("anaplastic oligodendroglioma", "AO"),
    ("oligodendroglioma", "ODG"),
    ("diffuse astrocytoma", "DIFG"),
    ("idh-mutant astrocytoma", "DIFG"),
    ("idh1-mutant astrocytoma", "DIFG"),
    ("astrocytoma", "DIFG"),
    ("glioblastoma", "GBM"),
    ("diffuse midline glioma", "DIPG"),
    ("glioma", "GB"),
    ("non-small cell lung cancer", "NSCLC"),
    ("non small cell lung cancer", "NSCLC"),
    ("lung adenocarcinoma", "LUAD"),
    ("lung squamous", "LUSC"),
    ("small cell lung cancer", "SCLC"),
    ("nsclc", "NSCLC"),
    ("intrahepatic cholangiocarcinoma", "IHCH"),
    ("extrahepatic cholangiocarcinoma", "EHCH"),
    ("cholangiocarcinoma", "CHOL"),
    ("biliary tract", "CHOL"),
    ("pancreatic ductal adenocarcinoma", "PAAD"),
    ("pancreatic adenocarcinoma", "PAAD"),
    ("pancreatic cancer", "PAAD"),
    ("pdac", "PAAD"),
    ("colorectal adenocarcinoma", "COADREAD"),
    ("colorectal cancer", "COADREAD"),
    ("colon adenocarcinoma", "COAD"),
    ("colon cancer", "COAD"),
    ("rectal adenocarcinoma", "READ"),
    ("rectal cancer", "READ"),
    ("high-grade serous ovarian", "HGSOC"),
    ("ovarian serous", "SOC"),
    ("ovarian cancer", "OVARY"),
    ("fallopian tube", "HGSOC"),
    ("primary peritoneal", "HGSOC"),
    ("invasive breast carcinoma", "BRCA"),
    ("triple-negative breast", "BRCA"),
    ("breast cancer", "BRCA"),
    ("breast carcinoma", "BRCA"),
    ("prostate adenocarcinoma", "PRAD"),
    ("castration-resistant prostate", "PRAD"),
    ("prostate cancer", "PRAD"),
    ("cutaneous melanoma", "SKCM"),
    ("uveal melanoma", "UM"),
    ("melanoma", "MEL"),
    ("clear cell renal cell", "CCRCC"),
    ("renal cell carcinoma", "RCC"),
    ("urothelial carcinoma", "BLCA"),
    ("bladder cancer", "BLCA"),
    ("endometrial carcinoma", "UCEC"),
    ("uterine endometrioid", "UEC"),
    ("endometrial cancer", "UCEC"),
    ("gastric adenocarcinoma", "STAD"),
    ("gastroesophageal", "ESCA"),
    ("esophageal adenocarcinoma", "ESCA"),
    ("hepatocellular carcinoma", "HCC"),
    ("gastrointestinal stromal tumor", "GIST"),
    ("gist", "GIST"),
    ("papillary thyroid", "THPA"),
    ("medullary thyroid", "THME"),
    ("anaplastic thyroid", "THAP"),
    ("thyroid carcinoma", "THYROID"),
    ("salivary gland", "SACA"),
    ("secretory carcinoma", "SACA"),
    ("soft tissue sarcoma", "SOFT_TISSUE"),
    ("inflammatory myofibroblastic", "IMT"),
    ("sarcoma", "SOFT_TISSUE"),
    ("acute myeloid leukemia", "AML"),
    ("myelodysplastic", "MDS"),
    ("multiple myeloma", "PCM"),
    ("chronic lymphocytic leukemia", "CLL"),
    ("diffuse large b-cell lymphoma", "DLBCL"),
)


def lookup_paralog_watchlist(gene: str) -> Optional[dict[str, Any]]:
    """Lookup clinical paralog / pseudogene short-read cross-mapping metadata for a gene."""
    resolved = resolve_hgnc_symbol(gene)
    sym = resolved["symbol"] if resolved else (gene or "").strip().upper()
    entry = CLINICAL_PARALOG_WATCHLIST.get(sym)
    if entry is None:
        return None
    return {"gene": sym, **entry}


def resolve_oncotree_code(diagnosis_or_code: Optional[str]) -> Optional[str]:
    """Deterministically resolve a free-text diagnosis or OncoTree code to a valid OncoTree symbol."""
    raw = (diagnosis_or_code or "").strip()
    if not raw:
        return None
    # Pass valid short uppercase OncoTree tokens (e.g., LUAD, BRCA, COADREAD, SOFT_TISSUE) unchanged
    if re.fullmatch(r"[A-Z][A-Z0-9_]{1,15}", raw):
        return raw
    low = raw.lower()
    best: Optional[tuple[int, str]] = None
    for phrase, code in ONCOTREE_DIAGNOSIS_SYNONYMS:
        if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", low):
            if best is None or len(phrase) > best[0]:
                best = (len(phrase), code)
    if best is not None:
        return best[1]
    # Also accept lowercase exact OncoTree codes like "luad" or "gbm"
    known_codes = {code for _, code in ONCOTREE_DIAGNOSIS_SYNONYMS}
    if raw.upper() in known_codes:
        return raw.upper()
    return None

# Pre-computed alias -> canonical symbol lookup map
_HGNC_ALIAS_INDEX: dict[str, str] = {}
for _sym, _entry in HGNC_GENE_TABLE.items():
    _HGNC_ALIAS_INDEX[_sym.upper()] = _sym
    for _alias in _entry.get("aliases") or []:
        _HGNC_ALIAS_INDEX[str(_alias).upper()] = _sym


def resolve_hgnc_symbol(symbol_or_alias: str) -> Optional[dict[str, Any]]:
    """Resolve an HGNC gene symbol or known alias offline; returns canonical record or None."""
    key = symbol_or_alias.strip().upper()
    canonical = _HGNC_ALIAS_INDEX.get(key)
    if canonical is None:
        return None
    return {"symbol": canonical, **HGNC_GENE_TABLE[canonical]}


def lookup_mondo(query: str) -> Optional[dict[str, Any]]:
    """Resolve a MONDO ID or disease label/synonym offline using exact and word-boundary matching."""
    q = (query or "").strip()
    if not q:
        return None
    if q.upper() in MONDO_DISEASE_TABLE:
        mid = q.upper()
        return {"mondo_id": mid, **MONDO_DISEASE_TABLE[mid]}
    q_low = q.lower()

    # 1. Exact label or synonym match
    for mid, entry in MONDO_DISEASE_TABLE.items():
        if q_low == entry["label"].lower() or any(q_low == syn.lower() for syn in entry.get("synonyms", [])):
            return {"mondo_id": mid, **entry}

    # 2. Longest word-boundary label/synonym contained inside the query
    #    (handles full clinical descriptions like "WHO Grade 2 IDH-mutant diffuse astrocytoma, right frontal")
    best_match: Optional[tuple[int, str, dict[str, Any]]] = None
    for mid, entry in MONDO_DISEASE_TABLE.items():
        terms = [entry["label"].lower(), *(syn.lower() for syn in entry.get("synonyms", []))]
        for term in terms:
            if not term:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", q_low):
                if best_match is None or len(term) > best_match[0]:
                    best_match = (len(term), mid, entry)
    if best_match is not None:
        return {"mondo_id": best_match[1], **best_match[2]}

    # 3. Reverse word-boundary match ONLY for sufficiently specific queries (>= 4 chars, avoiding "all" -> "t-all")
    if len(q_low) >= 4:
        q_pat = re.compile(rf"(?<![a-z0-9-]){re.escape(q_low)}(?![a-z0-9-])")
        for mid, entry in MONDO_DISEASE_TABLE.items():
            terms = [entry["label"].lower(), *(syn.lower() for syn in entry.get("synonyms", []))]
            if any(q_pat.search(term) for term in terms):
                return {"mondo_id": mid, **entry}

    return None


def lookup_cpic_gene(gene: str) -> Optional[dict[str, Any]]:
    """Lookup a CPIC/DPWG PGx gene entry offline."""
    resolved = resolve_hgnc_symbol(gene)
    sym = resolved["symbol"] if resolved else gene.strip().upper()
    entry = CPIC_PGX_TABLE.get(sym)
    if entry is None:
        return None
    return {"gene": sym, **entry}


def lookup_glioma_biomarker(marker: str) -> Optional[dict[str, Any]]:
    """Lookup a canonical glioma biomarker entry offline (returns None on empty or ambiguous keys)."""
    key = re.sub(r"[^A-Z0-9]+", "_", (marker or "").strip().upper()).strip("_")
    if not key:
        return None
    if key in GLIOMA_BIOMARKER_TABLE:
        return {"marker": key, **GLIOMA_BIOMARKER_TABLE[key]}
    # Prefer exact biomarker key contained inside a longer query string (longest first)
    contained = [
        (len(m_key), m_key, entry)
        for m_key, entry in GLIOMA_BIOMARKER_TABLE.items()
        if re.search(rf"(?<![A-Z0-9]){re.escape(m_key)}(?![A-Z0-9])", key)
    ]
    if contained:
        contained.sort(key=lambda item: item[0], reverse=True)
        _, m_key, entry = contained[0]
        return {"marker": m_key, **entry}
    # Fall back to partial token match ONLY when unambiguous (exactly 1 matching biomarker)
    partial = [
        (m_key, entry)
        for m_key, entry in GLIOMA_BIOMARKER_TABLE.items()
        if re.search(rf"(?<![A-Z0-9]){re.escape(key)}(?![A-Z0-9])", m_key)
    ]
    if len(partial) == 1:
        m_key, entry = partial[0]
        return {"marker": m_key, **entry}
    return None


def build_compact_ontology_context(
    genes: Sequence[str],
    *,
    diseases: Sequence[str] = (),
    biomarkers: Sequence[str] = (),
    max_bytes: int = 4096,
) -> dict[str, Any]:
    """Build a compact offline ontology slice strictly respecting `max_bytes` UTF-8 JSON budget."""
    ctx: dict[str, Any] = {
        "hgnc": {},
        "cpic": {},
        "mondo": {},
        "glioma_biomarkers": {},
    }
    for g in genes:
        hg = resolve_hgnc_symbol(g)
        if hg:
            ctx["hgnc"][hg["symbol"]] = {
                "hgnc_id": hg["hgnc_id"],
                "role": hg["role"],
                **({"note": hg["note"]} if "note" in hg else {}),
            }
        cp = lookup_cpic_gene(g)
        if cp:
            ctx["cpic"][cp["gene"]] = {
                "guideline": cp["guideline"],
                "key_substrates": cp["key_substrates"][:4],
                **({"paralog_warning": cp["paralog_warning"]} if "paralog_warning" in cp else {}),
            }
    for d in diseases:
        mo = lookup_mondo(d)
        if mo:
            ctx["mondo"][mo["mondo_id"]] = {
                "label": mo["label"],
                "cns_tumor": mo["cns_tumor"],
            }
    for b in biomarkers:
        bm = lookup_glioma_biomarker(b)
        if bm:
            ctx["glioma_biomarkers"][bm["marker"]] = dict(bm)

    def _encoded_size() -> int:
        return len(json.dumps(ctx, sort_keys=True, ensure_ascii=False).encode("utf-8"))

    if _encoded_size() > max_bytes:
        # Step 1: Trim verbose HGNC notes
        for entry in ctx["hgnc"].values():
            entry.pop("note", None)
    if _encoded_size() > max_bytes:
        # Step 2: Trim CPIC paralog warnings and secondary substrates
        for entry in ctx["cpic"].values():
            entry.pop("paralog_warning", None)
    if _encoded_size() > max_bytes:
        for entry in ctx["cpic"].values():
            entry["key_substrates"] = entry.get("key_substrates", [])[:2]
    if _encoded_size() > max_bytes:
        # Step 3: Trim verbose biomarker caveats / descriptions
        for entry in ctx["glioma_biomarkers"].values():
            entry.pop("assay_caveat", None)
    if _encoded_size() > max_bytes:
        for entry in ctx["glioma_biomarkers"].values():
            entry.pop("who_2021_significance", None)
    if _encoded_size() > max_bytes:
        # Step 4: Drop lowest-priority sections deterministically (tail keys first) until within budget
        for section in ("glioma_biomarkers", "cpic", "hgnc", "mondo"):
            keys = sorted(ctx[section].keys())
            while keys and _encoded_size() > max_bytes:
                ctx[section].pop(keys.pop(), None)
    return ctx
