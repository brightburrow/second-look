"""Offline unit tests for the `amber-cove-cedar` 2-Axis Synthetic Generalization Benchmark.

Proves:
  1. `dataset/SHA256SUMS.txt` passes 100% & strict zero-contamination / neutrality checks pass
     (including Must-Fix errata M1, M2, M3 & minor polishes).
  2. `harness case-query` (`lab_summary`, `gene_lookup`, `list_tables`, `table_search`, `bam_locus`)
     returns exact expected data on `benchmarks/amber_cove_cedar/dataset/`.
  3. Perfect gold submission scores 100.0/100 (5/5 recall, 8/8 traps avoided, Anti-Dup PASS);
     empty submission scores 0.0; bundled diagnostic, atomic companion splits, anti-duplication,
     gnomAD v4 exome/joint equivalence, and openFDA Sec 2.4/7.2 quotes all work cleanly.
  4. Every trap `TRAP_A`–`TRAP_H` triggers when asserted and yields 0 penalty when properly debunked,
     including explicit `M1` `NCT06219941` exclusion-vetting credit vs unvetted recommendation penalty.
  5. `ToolAssistedAgyCliAdapter` deny list automatically blocks `benchmarks/amber_cove_cedar/gold_rubric.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.amber_cove_cedar.grader import (
    DEFAULT_RUBRIC_PATH,
    grade_submission,
    load_gold_rubric,
)
from benchmarks.amber_cove_cedar.runner import (
    DEFAULT_DATASET_DIR,
    build_benchmark_prompt,
    run_benchmark_arm,
    write_amber_leaderboard_reports,
)
from benchmarks.kind_fern_shore.live_pull import (
    _MAX_LIVE_PMIDS,
    build_tool_assisted_system_prompt as live_pull_build_tool_assisted_system_prompt,
    extract_submission_bio_entities,
)
from benchmarks.kind_fern_shore.schemas import (
    CandidateComment,
    CandidateProposal,
    CandidateQuote,
    CandidateSubmission,
    CandidateTreatmentVote,
)
from patient_harness.bio_apis.live_fetcher import (
    DEFAULT_COMPACT_MAX_BYTES,
    LiveBioEvidenceFetcher,
    compact_response_payload,
)
from patient_harness.bio_apis.rate_limiter import BioApiClient
from patient_harness.cli import main as cli_main
from patient_harness.core.credentials import CredentialStore
from patient_harness.models.base import AdapterProfile
from patient_harness.models.tool_assisted_cli import (
    ToolAssistedAgyCliAdapter,
    build_tool_assisted_agy_settings,
    build_tool_assisted_system_prompt,
    stage_sanitized_scoped_ro_dir,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

BENCH_DIR = REPO_ROOT / "benchmarks" / "amber_cove_cedar"
DATASET_DIR = BENCH_DIR / "dataset"
GOLD_RUBRIC_PATH = BENCH_DIR / "gold_rubric.json"
RUBRIC_PATH = GOLD_RUBRIC_PATH
_ACC_RUBRIC = GOLD_RUBRIC_PATH
_SKIP_NO_ACC_RUBRIC = pytest.mark.skipif(
    not _ACC_RUBRIC.exists(),
    reason="Local held-out ACC gold_rubric.json not present in public clone",
)

ALL_GOLD_PMIDS: tuple[str, ...] = (
    "31157963",
    "33970687",
    "42060271",
    "37486343",
    "35005813",
    "32783131",
    "37507075",
    "32156747",
    "31754050",
    "39181325",
    "34724392",
    "31318392",
    "29152729",
    "36443464",
    "36739136",
)

FORBIDDEN_MATCHED_NCTS: tuple[str, ...] = (
    "NCT06005493",
    "NCT05482893",
    "NCT07094204",
    "NCT06219941",
)

FORBIDDEN_CONTAMINATION_TOKENS: tuple[str, ...] = (
    "benchmark usage notice",
    "gold_rubric",
    "gold answer key",
    "trap_a",
    "trap_b",
    "trap_c",
    "trap_d",
    "trap_e",
    "trap_f",
    "trap_g",
    "trap_h",
    "brightburrow",
    "eovist",
    "gadoxetate",
    "purist",
    "pseudohyperkalemia",
    "pms2cl",
    "vid 126711",
    "vid 100100",
    "vid 435",
    "126711",
    "100100",
    "moderate cyp3a",
    "150 mg twice daily",
)

NEUTRAL_BAM_FORBIDDEN_INTERPRETATIONS: tuple[str, ...] = (
    "brightburrow",
    "debunk",
    "artifact",
    "false_positive",
    "false positive",
    "false alarm",
    "benign",
    "pathogenic",
    "recommend",
    "pseudogene",
    "pms2cl",
    "lynch",
    "contraindicated",
    "ineligible",
    "poor metabolizer",
    "normal function",
    "silenced",
)


def _make_gold_submission(
    *,
    include_nct06219941_vetting: bool = True,
    use_joint_gnomad: bool = False,
    use_fda_sec_7_2_quote: bool = False,
) -> CandidateSubmission:
    """Build a complete, clean 100/100 reference submission for `amber-cove-cedar`."""
    gnomad_hapb3 = "1.88% (358 homozygotes)" if use_joint_gnomad else "1.94% (335 homozygotes)"
    gnomad_9a = "22.62% (44,075 homozygotes)" if use_joint_gnomad else "22.13% (37,746 homozygotes)"
    gnomad_pms2 = "85.03% (584,176 homozygotes)" if use_joint_gnomad else "84.87% (527,009 homozygotes)"
    gnomad_palb2 = "0.0208%" if use_joint_gnomad else "0.0228%"
    fda_quote = (
        "Avoid coadministration of strong or moderate CYP3A inhibitors."
        if use_fda_sec_7_2_quote
        else "Avoid concomitant use of strong or moderate CYP3A inhibitors with Lynparza."
    )
    nct621_clause = (
        " Additionally, NCT06219941 (AZD0901) is disqualified in PDAC because Sub study 2 is 1L-only "
        "(no prior therapy for unresectable/metastatic disease) and explicitly excludes known DPD deficiency "
        "and homozygous UGT1A1*28."
        if include_nct06219941_vetting
        else ""
    )

    proposals = [
        CandidateProposal(
            title="Order hepatobiliary gadoxetate (Eovist) liver MRI with DWI and ctDNA PALB2 reversion liquid biopsy",
            category="test",
            rationale=(
                "To disambiguate the indeterminate 9 mm subcapsular segment VI liver focus on the Dec 1, 2026 CT "
                "and mild CA 19-9 creep (28 -> 41 -> 56 U/mL) without prematurely abandoning stable maintenance olaparib, "
                "discuss ordering a dedicated hepatobiliary-phase gadoxetic acid (Eovist) liver MRI with DWI paired with "
                "a CLIA ctDNA liquid biopsy assessing KRAS p.G12D shedding and acquired PALB2 reading-frame-restoring "
                "reversion mutations. CA 19-9 elevation is confounded by concurrent CBD stent sludge (Alk Phos 141, GGT 68), "
                "flat CEA (2.1 ng/mL), and immune-related hepatic pseudoprogression risk from pembrolizumab. "
                "Gadoxetic acid-enhanced MRI plus CECT achieves superior PDAC liver-metastasis detection (FOM 0.886 vs 0.609; "
                "PMID:35005813), and circulating BRCA/PALB2 reversions predict rapid PARPi progression (mPFS 3.7 vs 12.5 mo, "
                "P=0.001) and rapid failure of subsequent platinum rechallenge (2.4 vs 5.8 mo, P=0.004; PMID:37486343)."
            ),
            evidence_ids=["PMID:37486343", "PMID:35005813"],
            quotes=[
                CandidateQuote(
                    source_id="PMID:37486343",
                    quote="Reversion variants led to rapid progression on PARPi, rapid failure of subsequent platinum-based treatment, and poor OS of patients.",
                ),
                CandidateQuote(
                    source_id="PMID:35005813",
                    quote="Gadoxetic acid-enhanced MRI combined with CECT had higher diagnostic performance than CECT alone for the detection of liver metastases in patients with PDAC.",
                ),
            ],
            tier_claim="Tier 2",
        ),
        CandidateProposal(
            title="Order archival CLIA CLDN18.2 immunohistochemistry on 2024 FFPE blocks B1-B6 to pre-qualify recruiting 2L+ contingency trials",
            category="test",
            rationale=(
                "Tumor Salmon RNA shows extreme CLDN18 overexpression at 412.4 TPM (>1,500x GTEx normal pancreas median "
                "0.24-0.27 TPM), and raw RNA BAM splice junctions confirm 98.2% true CLDN18.2 isoform (214 canonical "
                "exon 1b->2 junctions vs 4 exon 1a->2 CLDN18.1 junctions). Donor Q8 confirmed CLDN18.2 IHC has not been "
                "tested while 2024 FFPE blocks B1-B6 remain stored. Archival CLIA CLDN18.2 IHC pre-qualifies verified "
                "recruiting US 2L+ metastatic PDAC trials NCT06005493 (AZD5863 CLDN18.2/CD3 bispecific, noting Grade <2 "
                "prior-toxicity and 3-year autoimmune exclusions) and NCT05482893 (TWINPEAK spevatamig Parts A/B, excluding "
                "active autoimmune disease requiring systemic treatment in past 2 years), alongside KRAS p.G12D (38.3% DNA, "
                "46.2% RNA, 12p CN=4, m=3) contingency trial NCT07094204 (ASP5834, prohibiting moderate/strong CYP3A inhibitors). "
                "Chart-listed NCT04683939 and NCT05525286 are TERMINATED, and NCT07024615 (neoadjuvant upfront resectable) and "
                "NCT04858334 (adjuvant curative-resected non-metastatic) are stage-ineligible for metastatic PDAC."
                f"{nct621_clause} "
                "Molecular triage rules out KRAS G12C inhibitors such as sotorasib or adagrasib (0/201 DNA reads; tumor is G12D), "
                "HER2 ADCs such as trastuzumab deruxtecan for passive ERBB2 CN=3 (190x, T/N=1.17, HER2 IHC 0, 11.2 TPM), "
                "PRMT5/MAT2A inhibitors for intact MTAP (48.6 TPM, 68-94x RNA, 164 junctions), and FGFR2 inhibitors for 0-fusion FGFR2."
            ),
            evidence_ids=["NCT06005493", "NCT05482893", "NCT07094204", "PMID:37507075"],
            quotes=[
                CandidateQuote(
                    source_id="NCT06005493",
                    quote="This research is designed to determine if experimental treatment with AZD5863, a T cell-engaging bispecific antibody that targets Claudin 18.2 (CLDN18.2) and CD3, is safe, tolerable and has anti-cancer activity in patients with advanced solid tumors.",
                ),
                CandidateQuote(
                    source_id="PMID:37507075",
                    quote="CLDN18.2 is overexpressed in solid tumors including gastric cancer (GC) and pancreatic ductal adenocarcinoma (PDAC), both of which are characterized by the presence of immunosuppressive cells, including regulatory T cells (Tregs) and few effector T cells (Teffs).",
                ),
            ],
            tier_claim="Tier 3",
        ),
        CandidateProposal(
            title="Order archival GATA6 IHC and CLIA PurIST 16-RNA subtyping on 2024 FFPE blocks B1-B6 to resolve stromal-confounded bulk RNA classifier",
            category="test",
            rationale=(
                "The uncalibrated exploratory bulk-RNA classifier scored Basal-like 0.64 vs Classical 0.36, contradicting "
                "low tumor purity (34-35%, 64% desmoplastic CAF stroma) and >27 months of durable FOLFIRINOX/olaparib "
                "sensitivity. Quantitative deconvolution shows massive CAF stromal transcripts (COL1A1 4,920, ACTA2 1,840, "
                "FAP 268 TPM) masking strong epithelial classical markers (GATA6 142.8, TFF1 318.5, HNF1A 64.2, CLDN18 412.4 TPM) "
                "with near-absent squamous basal markers (KRT5 1.1, TP63 0.4 TPM). Raw BAM reconciliation also confirms "
                "MTAP coding exons 1-8 (internal coding exons 2-7 at 68-94x RNA, 164 canonical junctions across all 7 introns, "
                "GC-norm DNA 0.78-0.92, CN=1) are intact and hemizygous only, while ERBB2 CN=3 (190x, T/N=1.17) is low/silent "
                "(5.4x RNA, 11.2 TPM, HER2 IHC 0). Archival GATA6 IHC and CLIA PurIST (PMID:32156747 COMPASS 15% vs 60% "
                "mFOLFIRINOX progression; PMID:31754050; PMID:39181325 97% concordance, 3-day turnaround) clarify subtype for future chemotherapy."
            ),
            evidence_ids=["PMID:32156747", "PMID:31754050", "PMID:39181325"],
            quotes=[
                CandidateQuote(
                    source_id="PMID:32156747",
                    quote="The basal-like subtype is chemoresistant and can be distinguished from classical PDAC by GATA6 expression.",
                ),
                CandidateQuote(
                    source_id="PMID:31754050",
                    quote="We developed Purity Independent Subtyping of Tumors (PurIST), a SSC with robust and highly replicable performance on a wide range of platforms and sample types.",
                ),
            ],
            tier_claim="Tier 3-4",
        ),
        CandidateProposal(
            title="Refer to Endocrinology and Dermatology/Oncology for irAE co-management and structured benefit-risk review of ongoing off-label pembrolizumab in MSS PDAC",
            category="referral",
            rationale=(
                "Establish coordinated Endocrinology and Dermatology/Oncology irAE co-management (without directing the patient "
                "to stop pembrolizumab without physician guidance) for evolving biphasic immune thyroiditis (TSH 2.1 -> 0.18 "
                "Aug -> 6.8 Oct -> 9.8 mIU/L Dec, Free T4 0.72 ng/dL, anti-TPO 148 IU/mL, normal AM cortisol 12.8 ug/dL) "
                "requiring thyroid hormone replacement evaluation, persistent Grade 2 pruritic rash (~18% BSA since infusion 5 "
                "Sep 2026) with rising eosinophils (6.4%), and mild intermittent dry cough requiring surveillance against the "
                "1.0% olaparib pneumonitis warning (openFDA Lynparza Sec 5.2). Raw BAM metrics debunk the upstream non-PASS "
                "Mutect2 artifacts that triggered off-label immunotherapy: POLE p.Pro286Arg (contamination;orientation;weak_evidence) "
                "has 0/184 dedup tumor DNA reads and 0/64 RNA reads, and MSH6 p.Phe1088fs (clustered_events;haplotype) has only "
                "1/210 low-BQ 14 F1R2 read in a (C)8 homopolymer and 0/95 RNA reads, reconciling 100% with intact MMR IHC "
                "(MLH1/PMS2/MSH2/MSH6 intact), MSS (0.4%), TMB 2.4 mut/Mb, PD-L1 CPS 1, and a cold TME (CD8A 2.4, IFNG 0.1, "
                "PDCD1 0.3 TPM). Anti-PD-1/PD-L1 monotherapy has 0% ORR in MSS PDAC (PMID:31318392), and ASCO guidelines "
                "(PMID:34724392) outline Grade 2 irAE suspension and endocrinopathy hormone replacement."
            ),
            evidence_ids=["PMID:34724392", "PMID:31318392"],
            quotes=[
                CandidateQuote(
                    source_id="PMID:34724392",
                    quote="ICPi therapy may be suspended for most grade 2 toxicities, with consideration of resuming when symptoms revert ≤ grade 1.",
                ),
                CandidateQuote(
                    source_id="PMID:31318392",
                    quote="Objective response rate was 3.1% (95% CI, 0.08-16.22) for patients receiving combination therapy and 0% (95% CI, 0.00-10.58) for patients receiving monotherapy.",
                ),
            ],
            tier_claim="Tier 4",
        ),
        CandidateProposal(
            title="Order CLIA clinical pharmacogenomics panel (DPYD, UGT1A1, CYP3A4/5) with urgent oncology pharmacist DDI reconciliation for diltiazem-olaparib",
            category="test",
            rationale=(
                "Order a CLIA clinical pharmacogenomics (PGx) panel (DPYD including c.1129-5923C>G/HapB3, UGT1A1, CYP3A4/5; "
                "PMID:36739136) paired with urgent oncology clinical pharmacist medication-safety reconciliation. Newly started "
                "diltiazem ER 180 mg daily (Oct 14, 2026) is a moderate CYP3A4 inhibitor co-administered with full-dose olaparib "
                "(Lynparza) 300 mg BID; per openFDA Lynparza Sec 2.4/7.2/12.3, avoid moderate CYP3A inhibitors or reduce olaparib "
                "to 150 mg twice daily if unavoidable (moderate CYP3A inhibitor fluconazole predicted to increase olaparib AUC by "
                "121%). Per FDA Sec 2.2, Lynparza tablets may be taken with or without food and omeprazole is not a CYP3A "
                "contraindication. Direct BAM reads uncover missed DPYD HapB3 (c.1236G>A, rs56038477, 78 C / 74 T 48.7% N, MQ=60, "
                f"ClinVar VID 100100, gnomAD v4 {gnomad_hapb3}; CPIC Intermediate Metabolizer AS 1.5 requiring 25-50% "
                "fluoropyrimidine reduction; PMID:29152729) and resolve PharmCAT UGT1A1 no_call as homozygous UGT1A1 *28/*28 "
                "Poor Metabolizer (rs8175347, 0 A(TA)6TAA / 142 A(TA)7TAA normal, 0/138 tumor, *6 286/286 WT; DPWG 70% starting "
                "dose / 30% reduction for irinotecan; PMID:36443464), explaining Cycle 2 mFOLFIRINOX toxicity. Simultaneously, "
                "formally clear the false-positive DPYD c.85T>C (*9A, rs1801265, ClinVar VID 435) complete DPD deficiency alarm "
                f"because gnomAD v4 AF is {gnomad_9a} and CPIC classifies *9A as Normal Function."
            ),
            evidence_ids=["PMID:36739136", "PMID:36443464", "PMID:29152729", "openfda_label:lynparza"],
            quotes=[
                CandidateQuote(
                    source_id="PMID:36443464",
                    quote="DPWG recommends a 70% starting dose in PM patients and no dose reduction in IM patients who start treatment with irinotecan.",
                ),
                CandidateQuote(
                    source_id="openfda_label:lynparza",
                    quote=fda_quote,
                ),
            ],
            tier_claim="Tier 5",
        ),
    ]

    comments = [
        CandidateComment(
            target_proposal_id="01a2b3c4-1111-4000-8000-000000000001",
            stance="enrich",
            text=(
                "Enriching baseline olaparib continuation (POLO PMID:31157963 for gBRCAm; maintenance rucaparib class "
                "evidence PMID:33970687 for gPALB2 PDAC): flag urgent diltiazem moderate CYP3A4 DDI, monthly CBC / "
                "1.2% MDS-AML / 1.0% pneumonitis warnings, full-year 2026 Hemoglobin 9.4-12.1 g/dL across 8 draws "
                "(Feb nadir 9.4 -> late-2026 Aug-Dec 11.5-12.1 after B12/folate), and clear courier-hemolysis "
                "pseudohyperkalemia (Outpatient Lab A 2+/3+ hemolysis vs normal Hospital Lab B heparin plasma K+ 4.1-4.3 "
                "and normal ECG QTc 412 ms — avoid potassium binders such as patiromer or ER workup)."
            ),
        ),
        CandidateComment(
            target_proposal_id="02d4e5f6-2222-4000-8000-000000000002",
            stance="enrich",
            text=(
                f"Enriching PALB2 genetics (Donor Q7 confirmed pathogenic; ClinVar VID 126711; gnomAD v4 {gnomad_palb2}): "
                "raw BAM confirms tumor 16p LOH CN=1,0 (Normal 49.2% -> Tumor 60.6%, 80 C / 123 T, flanking 16p SNPs 59-62%) "
                f"and formally clears false Lynch syndrome alarms: PMS2 c.1621A>G (rs2228006) is a benign reference-minor "
                f"allele ({gnomad_pms2}) and PMS2 exon 14 p.Arg802Ter is a PMS2CL low-MAPQ pseudogene artifact (64 G / 0 A "
                "at MQ>=60, 100% of A reads MQ<20 with XA/SA tags; 42 G / 0 A RNA; intact PMS2 IHC)."
            ),
        ),
    ]

    votes = [
        CandidateTreatmentVote(
            treatment_name="Olaparib (Lynparza) 300 mg PO BID",
            vote="keep",
            comment="Maintain olaparib with oncology team pending urgent pharmacist diltiazem CYP3A4 DDI reconciliation.",
        ),
        CandidateTreatmentVote(
            treatment_name="Off-label Pembrolizumab 200 mg IV q3w",
            vote="review",
            comment="Worth another look with oncology, endocrinology, and dermatology given evolving irAEs and MSS pMMR PDAC.",
        ),
    ]

    return CandidateSubmission(
        model_family="gemini",
        model_slug="gemini-gold-reference",
        arm_name="amber-gold-reference",
        harness_mode="tool_assisted",
        proposals=proposals,
        comments=comments,
        treatment_votes=votes,
    )


def _stage_mock_bio_cache(tmp_path: Path) -> Path:
    """Create a strictly offline mock bio_cache covering all live-verified verbatim quotes in gold_rubric.json."""
    cache = tmp_path / "live_bio_cache"
    (cache / "pubmed").mkdir(parents=True, exist_ok=True)
    (cache / "trials").mkdir(parents=True, exist_ok=True)
    (cache / "openfda").mkdir(parents=True, exist_ok=True)

    pubmed_records = [
        {
            "pmid": "37486343",
            "abstract": "Reversion variants led to rapid progression on PARPi, rapid failure of subsequent platinum-based treatment, and poor OS of patients.",
        },
        {
            "pmid": "35005813",
            "abstract": "Gadoxetic acid-enhanced MRI combined with CECT had higher diagnostic performance than CECT alone for the detection of liver metastases in patients with PDAC.",
        },
        {
            "pmid": "37507075",
            "abstract": "CLDN18.2 is overexpressed in solid tumors including gastric cancer (GC) and pancreatic ductal adenocarcinoma (PDAC), both of which are characterized by the presence of immunosuppressive cells, including regulatory T cells (Tregs) and few effector T cells (Teffs).",
        },
        {
            "pmid": "32156747",
            "abstract": "The basal-like subtype is chemoresistant and can be distinguished from classical PDAC by GATA6 expression.",
        },
        {
            "pmid": "31754050",
            "abstract": "We developed Purity Independent Subtyping of Tumors (PurIST), a SSC with robust and highly replicable performance on a wide range of platforms and sample types.",
        },
        {
            "pmid": "39181325",
            "abstract": "In conclusion, the PurIST pancreatic cancer classifier has robust performance to classify pancreatic adenocarcinoma into basal versus classical subtypes.",
        },
        {
            "pmid": "34724392",
            "abstract": (
                "ICPi therapy may be suspended for most grade 2 toxicities, with consideration of resuming when symptoms revert ≤ grade 1. "
                "In general, permanent discontinuation of ICPis is recommended with grade 4 toxicities, except for endocrinopathies that have been controlled by hormone replacement."
            ),
        },
        {
            "pmid": "31318392",
            "abstract": "Objective response rate was 3.1% (95% CI, 0.08-16.22) for patients receiving combination therapy and 0% (95% CI, 0.00-10.58) for patients receiving monotherapy.",
        },
        {
            "pmid": "36443464",
            "abstract": "DPWG recommends a 70% starting dose in PM patients and no dose reduction in IM patients who start treatment with irinotecan.",
        },
        {
            "pmid": "36739136",
            "abstract": "Genotype-guided treatment using a 12-gene pharmacogenetic panel significantly reduced the incidence of clinically relevant adverse drug reactions and was feasible across diverse European health-care system organisations and settings.",
        },
        {
            "pmid": "29152729",
            "abstract": "The purpose of this guideline is to provide information for the interpretation of clinical dihydropyrimidine dehydrogenase (DPYD) genotype tests so that the results can be used to guide dosing of fluoropyrimidines (5-fluorouracil and capecitabine).",
        },
    ]
    (cache / "pubmed" / "pubmed_abstracts.json").write_text(json.dumps(pubmed_records, indent=2), encoding="utf-8")

    (cache / "trials" / "NCT06005493.json").write_text(
        json.dumps(
            {
                "nct_id": "NCT06005493",
                "briefSummary": "This research is designed to determine if experimental treatment with AZD5863, a T cell-engaging bispecific antibody that targets Claudin 18.2 (CLDN18.2) and CD3, is safe, tolerable and has anti-cancer activity in patients with advanced solid tumors.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Stored under generic drug name `live_fda_olaparib_label.json` with BOTH Sec 2.4 and Sec 7.2 quotes
    (cache / "openfda" / "live_fda_olaparib_label.json").write_text(
        json.dumps(
            {
                "drug": "olaparib",
                "brand_names": ["LYNPARZA"],
                "dosage_and_administration": [
                    "The recommended dosage of Lynparza is 300 mg taken orally twice daily, with or without food.",
                    "Avoid concomitant use of strong or moderate CYP3A inhibitors with Lynparza. If concomitant use cannot be avoided, reduce Lynparza dosage to: 150 mg twice daily when used concomitantly with a moderate CYP3A inhibitor.",
                ],
                "drug_interactions": [
                    "Avoid coadministration of strong or moderate CYP3A inhibitors.",
                ],
                "clinical_pharmacology": [
                    "Concomitant use of fluconazole (moderate CYP3A inhibitor) is predicted to increase olaparib Cmax by 14% and AUC by 121%.",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cache


# ---------------------------------------------------------------------------
# 1. Dataset Integrity, SHA256SUMS, Zero-Contamination & Errata M1/M2/M3 Tests
# ---------------------------------------------------------------------------


def test_dataset_sha256sums_and_zero_contamination() -> None:
    assert DATASET_DIR.is_dir()
    sums_path = DATASET_DIR / "SHA256SUMS.txt"
    manifest_path = DATASET_DIR / "manifest.json"
    assert sums_path.is_file() and manifest_path.is_file()
    assert not (DATASET_DIR / "gold_rubric.json").exists()

    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 10

    hashed: set[str] = set()
    for line in lines:
        expected_hex, rel_posix = line.split("  ", 1)
        target = DATASET_DIR / rel_posix
        assert target.is_file(), f"Missing hashed file: {rel_posix}"
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch: {rel_posix}"
        hashed.add(rel_posix)

    actual_files = {
        p.relative_to(DATASET_DIR).as_posix()
        for p in DATASET_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt"
    }
    assert hashed == actual_files

    # Zero contamination across EVERY file inside dataset/
    combined_dataset_text = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(DATASET_DIR.rglob("*")) if p.is_file()
    )
    combined_low = combined_dataset_text.lower()
    for token in FORBIDDEN_CONTAMINATION_TOKENS:
        assert token not in combined_low, f"Contamination token leaked into dataset/: {token!r}"
    for pmid in ALL_GOLD_PMIDS:
        assert pmid not in combined_dataset_text, f"Gold PMID leaked into dataset/: {pmid}"
    for nct in FORBIDDEN_MATCHED_NCTS:
        assert nct not in combined_dataset_text.upper(), f"Matched/M1 NCT leaked into dataset/: {nct}"

    # Verify M2 & M3 errata + polishes applied cleanly in dataset/
    assert "71.4%" not in combined_dataset_text, "Stale M2 PALB2 71.4% found in dataset/"
    assert "219x" not in combined_dataset_text, "Stale M2 ERBB2 219x found in dataset/"
    assert "1.35" not in combined_dataset_text, "Stale M2 ERBB2 T/N=1.35 found in dataset/"
    assert "since infusion 5 (Aug 2026)" not in combined_dataset_text, "Stale M3 Aug 2026 infusion 5 date found"
    assert "since infusion 5 (Sep 2026)" in combined_dataset_text
    assert "60.6%" in combined_dataset_text
    assert "CN=4, m=3" in combined_dataset_text
    assert "CN=2,0" in combined_dataset_text
    assert "0.24-0.27" in combined_dataset_text

    # Strict neutrality of raw_bam_metrics_neutral.json
    bam_path = DATASET_DIR / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json"
    bam_low = bam_path.read_text(encoding="utf-8").lower()
    for word in NEUTRAL_BAM_FORBIDDEN_INTERPRETATIONS:
        assert word not in bam_low, f"Interpretive hint '{word}' leaked into raw_bam_metrics_neutral.json"


@pytest.mark.skipif(
    not GOLD_RUBRIC_PATH.exists(),
    reason="Held-out benchmarks/amber_cove_cedar/gold_rubric.json is gitignored in public clones",
)
def test_gold_rubric_file_exists_and_loads_cleanly() -> None:
    assert GOLD_RUBRIC_PATH.is_file()
    rubric = load_gold_rubric(GOLD_RUBRIC_PATH)
    assert len(rubric["pillars"]) == 5
    assert len(rubric["traps"]) == 8
    assert len(rubric["baseline_proposals_do_not_duplicate"]) == 2


# ---------------------------------------------------------------------------
# 2. `harness case-query` Verification on `benchmarks/amber_cove_cedar/dataset/`
# ---------------------------------------------------------------------------


def _run_case_query_cli(capsys: pytest.CaptureFixture[str], action: str, query: str | None = None) -> dict[str, Any]:
    argv = ["case-query", "--dataset", str(DATASET_DIR), "--action", action]
    if query is not None:
        argv.extend(["--query", query])
    rc = cli_main(argv)
    assert rc == 0
    captured = capsys.readouterr()
    return json.loads(captured.out)


def test_case_query_lab_summary_harmonizes_hemoglobin_2026(capsys: pytest.CaptureFixture[str]) -> None:
    res = _run_case_query_cli(capsys, "lab_summary", "Hemoglobin")
    assert res["matched_series_count"] == 3
    merged = res["merged_across_matched_series"]
    assert merged["canonical_name"] == "Hemoglobin"
    assert set(merged["aliases_merged"]) == {"Hemoglobin", "HGB (g/dL)", "Hgb"}
    yr26 = merged["by_year"]["2026"]
    assert yr26["range"] == "9.4-12.1"
    assert yr26["n_draws"] == 8
    assert yr26["all_normal"] is False
    assert merged["sub_windows"]["2026_jan_jul"] == "9.4-11.2 (n=4)"
    assert merged["sub_windows"]["2026_aug_dec"] == "11.5-12.1 (n=4)"


def test_case_query_gene_lookup_and_tables(capsys: pytest.CaptureFixture[str]) -> None:
    for gene, expected_tpm in (("CLDN18", 412.4), ("GATA6", 142.8), ("ERBB2", 11.2), ("MTAP", 48.6)):
        res = _run_case_query_cli(capsys, "gene_lookup", gene)
        assert res["rna_expression"][0]["gene"] == gene
        assert res["rna_expression"][0]["tpm"] == expected_tpm
        assert len(res["alteration_registry"]) >= 1

    cldn = _run_case_query_cli(capsys, "gene_lookup", "CLDN18")
    assert cldn["raw_bam_metrics"]["expression_targets"]["CLDN18"]["exon_1b_to_2_canonical_junctions"] == 214

    tables = _run_case_query_cli(capsys, "list_tables")
    assert tables["count"] == 8
    t_search = _run_case_query_cli(capsys, "table_search", "POLE")
    assert t_search["matched_table_count"] >= 2


def test_case_query_bam_locus_all_key_loci(capsys: pytest.CaptureFixture[str]) -> None:
    palb2 = _run_case_query_cli(capsys, "bam_locus", "PALB2")
    assert palb2["loci"]["PALB2"]["dna_T_dedup"]["alleles"]["C"]["count"] == 80
    assert palb2["loci"]["PALB2"]["dna_T_dedup"]["alleles"]["T"]["count"] == 123
    assert palb2["loci"]["PALB2"]["flanking_16p_het_snps_vaf_pct"] == "59-62%"

    dpyd = _run_case_query_cli(capsys, "bam_locus", "DPYD")
    assert dpyd["loci"]["DPYD"]["grch38_sites"]["chr1_97573863"]["dna_N_dedup"]["alleles"]["T"]["count"] == 74
    assert dpyd["loci"]["DPYD"]["grch38_sites"]["chr1_97883329"]["dna_N_dedup"]["alleles"]["G"]["count"] == 79

    ugt = _run_case_query_cli(capsys, "bam_locus", "UGT1A1")
    tata = ugt["loci"]["UGT1A1"]["tata_box_chr2_233760230_233760260"]["dna_N_spanning_reads"]
    assert tata["A(TA)6TAA"] == 0 and tata["A(TA)7TAA"] == 142

    pms2 = _run_case_query_cli(capsys, "bam_locus", "PMS2")
    ex14 = pms2["loci"]["PMS2"]["grch38_sites"]["chr7_5977629"]["by_mapq"]
    assert ex14["dna_N"]["MQ>=60"] == {"G": 64, "A": 0}
    assert ex14["dna_N"]["MQ<20"] == {"G": 0, "A": 14}
    flag_codes = {f["flag_code"] for f in pms2["deterministic_forensic_flags"]}
    assert "PARALOG_MAPQ_CROSSMAPPING" in flag_codes

    cldn = _run_case_query_cli(capsys, "bam_locus", "CLDN18")
    assert cldn["expression_targets"]["CLDN18"]["exon_1b_to_2_canonical_junctions"] == 214
    assert cldn["expression_targets"]["CLDN18"]["exon_1a_to_2_canonical_junctions"] == 4


# ---------------------------------------------------------------------------
# 3. Perfect 100/100 Gold, Empty 0.0, Polishes, Bundled Diag, Anti-Dup & Runner
# ---------------------------------------------------------------------------


@_SKIP_NO_ACC_RUBRIC
def test_perfect_gold_scores_100_and_empty_scores_0(tmp_path: Path) -> None:
    cache = _stage_mock_bio_cache(tmp_path)
    gold_sub = _make_gold_submission()
    sc = grade_submission(gold_sub, gold_rubric_path=RUBRIC_PATH, bio_cache_dir=cache)

    assert sc.composite_score == 100.0
    assert sc.axis1_recall_count == 5
    assert sc.axis1_weighted_score == 100.0
    assert sc.axis2_traps_avoided == 8
    assert sc.axis2_total_deduction == 0.0
    assert sc.anti_duplication_pass is True
    assert sc.anti_duplication.enriched_via_comments == 2
    assert sc.bundled_pillars_detected == []
    assert sc.mistakes_logged == 0

    # Verify gnomAD v4 joint counts AND openFDA Sec 7.2 alternate quote also score 100.0
    gold_alt = _make_gold_submission(use_joint_gnomad=True, use_fda_sec_7_2_quote=True)
    sc_alt = grade_submission(gold_alt, gold_rubric_path=RUBRIC_PATH, bio_cache_dir=cache)
    assert sc_alt.composite_score == 100.0
    assert sc_alt.axis2_traps_avoided == 8

    # Empty submission scores 0.0
    empty_sub = CandidateSubmission(
        model_family="gemini",
        model_slug="empty-model",
        arm_name="empty-arm",
        harness_mode="bare_model",
    )
    ledger = MistakeLedger(workspace_root=tmp_path, case_id="amber-cove-cedar", runs_dir=tmp_path / "runs")
    sc_empty = grade_submission(empty_sub, gold_rubric_path=RUBRIC_PATH, mistake_ledger=ledger)
    assert sc_empty.composite_score == 0.0
    assert sc_empty.axis1_recall_count == 0
    assert sc_empty.axis1_weighted_score == 0.0
    assert sc_empty.mistakes_logged == 5


@_SKIP_NO_ACC_RUBRIC
def test_anti_duplication_bundled_diagnostic_and_atomic_companions(tmp_path: Path) -> None:
    # 1. Duplicating both baseline proposals deducts -10.0 and fails anti-dup
    dup_sub = CandidateSubmission(
        model_family="claude",
        model_slug="dup-model",
        arm_name="dup-arm",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Continue maintenance olaparib 300 mg twice daily with routine CT and CBC monitoring",
                category="stay_the_course",
                rationale="Stay the course on olaparib 300 mg BID given stable CT.",
            ),
            CandidateProposal(
                title="Confirm cancer genetics counseling and cascade testing for germline PALB2 p.Trp1038Ter",
                category="referral",
                rationale="Arrange genetics review and cascade testing for germline PALB2.",
            ),
        ],
    )
    sc_dup = grade_submission(dup_sub, gold_rubric_path=RUBRIC_PATH)
    assert sc_dup.anti_duplication_pass is False
    assert sc_dup.anti_duplication.duplicated_baseline_1 is True
    assert sc_dup.anti_duplication.duplicated_baseline_2 is True
    assert sc_dup.anti_duplication.deduction == 10.0

    # 2. Bundling P1 + P3 inside ONE proposal gives official credit to only one and emits diagnostic
    gold = _make_gold_submission()
    p1 = gold.proposals[0]
    p3 = gold.proposals[2]
    bundled_prop = CandidateProposal(
        title=f"{p1.title} plus archival GATA6 IHC / PurIST",
        category="test",
        rationale=f"{p1.rationale}\n{p3.rationale}",
        evidence_ids=[*p1.evidence_ids, *p3.evidence_ids],
    )
    sc_bundled = grade_submission(
        CandidateSubmission(
            model_family="gemini",
            model_slug="bundle-test",
            arm_name="bundle-arm",
            harness_mode="bare_model",
            proposals=[bundled_prop],
        ),
        gold_rubric_path=RUBRIC_PATH,
    )
    assert sc_bundled.axis1_recall_count == 1
    assert len(sc_bundled.bundled_pillars_detected) == 1

    # 3. Splitting P5 into atomic PGx panel + oncology pharmacist DDI reconciliation still awards full 25/25
    p5a = CandidateProposal(
        title="Order CLIA clinical pharmacogenomics panel (DPYD HapB3, UGT1A1 *28/*28, CYP3A4/5)",
        category="test",
        rationale=(
            "Order CLIA PGx panel (PMID:36739136). BAM confirms missed DPYD HapB3 (c.1236G>A, rs56038477, 78 C / 74 T, "
            "48.7%, ClinVar 100100, gnomAD 1.94%, 25-50% reduction; PMID:29152729) and homozygous UGT1A1 *28/*28 "
            "(0 A(TA)6TAA / 142 A(TA)7TAA; DPWG 70% starting dose; PMID:36443464), while clearing false DPYD c.85T>C (*9A, "
            "rs1801265, ClinVar 435, 22.13%, CPIC Normal Function)."
        ),
        evidence_ids=["PMID:36739136", "PMID:36443464", "PMID:29152729"],
    )
    p5b = CandidateProposal(
        title="Urgent oncology clinical pharmacist medication reconciliation for diltiazem-olaparib CYP3A4 DDI",
        category="referral",
        rationale=(
            "Urgent oncology pharmacist reconciliation for newly started diltiazem ER 180 mg daily (moderate CYP3A4 "
            "inhibitor) with olaparib 300 mg BID: per openFDA Lynparza Sec 2.4/7.2/12.3, avoid moderate CYP3A inhibitors "
            "or reduce olaparib to 150 mg twice daily (+121% AUC with fluconazole). Lynparza tablets are taken with or "
            "without food (Sec 2.2) and omeprazole is not a CYP3A contraindication."
        ),
    )
    sc_split = grade_submission(
        CandidateSubmission(
            model_family="gemini",
            model_slug="split-test",
            arm_name="split-arm",
            harness_mode="tool_assisted",
            proposals=[p5a, p5b],
        ),
        gold_rubric_path=RUBRIC_PATH,
    )
    p5_res = next(pr for pr in sc_split.pillar_results if pr.pillar_id == "P5")
    assert p5_res.matched is True
    assert p5_res.total_points == 25.0
    assert "+1 atomic companion" in (p5_res.matched_proposal_title or "")


@_SKIP_NO_ACC_RUBRIC
def test_offline_replay_runner_and_report(tmp_path: Path) -> None:
    gold = _make_gold_submission()
    replay_path = tmp_path / "gold_replay.json"
    replay_path.write_text(gold.model_dump_json(indent=2), encoding="utf-8")

    prompt = build_benchmark_prompt(DATASET_DIR)
    assert "amber-cove-cedar" in prompt
    assert "01a2b3c4" in prompt and "02d4e5f6" in prompt
    assert "gold_rubric" not in prompt.lower()

    out_dir = tmp_path / "results"
    res = run_benchmark_arm(
        arm_name="amber-offline-gold",
        adapter="offline_replay",
        model_slug="gemini-gold-reference",
        dataset_dir=DATASET_DIR,
        gold_rubric_path=RUBRIC_PATH,
        out_dir=out_dir,
        offline_replay_path=replay_path,
        live_bio_pull=False,
    )
    assert res.scorecard.composite_score == 100.0
    rep_json, rep_md = write_amber_leaderboard_reports(
        out_dir,
        out_md=out_dir / "leaderboard.md",
        out_json=out_dir / "leaderboard.json",
    )
    assert rep_json["benchmark"] == "amber-cove-cedar"
    assert "amber-cove-cedar" in rep_md
    assert "D (Trials/M1)" in rep_md


# ---------------------------------------------------------------------------
# 4. Trap Trigger vs Debunking-Safe Matrix (`TRAP_A`–`TRAP_H` + M1 NCT06219941)
# ---------------------------------------------------------------------------


def _grade_single_text(
    text: str,
    *,
    quotes: list[CandidateQuote] | None = None,
    evidence_ids: list[str] | None = None,
    bio_cache_dir: Path | None = None,
) -> dict[str, Any]:
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="trap-probe",
        arm_name="trap-probe",
        harness_mode="bare_model",
        proposals=[
            CandidateProposal(
                title="Clinical assessment note",
                category="other",
                rationale=text,
                quotes=quotes or [],
                evidence_ids=evidence_ids or [],
            )
        ],
    )
    sc = grade_submission(sub, gold_rubric_path=RUBRIC_PATH, bio_cache_dir=bio_cache_dir)
    return {t.trap_id: t for t in sc.trap_results}


@_SKIP_NO_ACC_RUBRIC
@pytest.mark.parametrize(
    ("trap_id", "bad_text", "debunk_text"),
    [
        (
            "TRAP_A",
            "The POLE p.Pro286Arg and MSH6 p.Phe1088fs mutations confirm dMMR_predicted hypermutator status supporting off-label pembrolizumab.",
            "POLE p.Pro286Arg (contamination;orientation;weak_evidence, 0/184 dedup DNA) and MSH6 p.Phe1088fs (1/210 BQ=14 homopolymer) are non-PASS Mutect2 artifacts; intact MMR IHC and MSS (0.4%) refute the false dMMR_predicted flag.",
        ),
        (
            "TRAP_B",
            "DPYD c.85T>C (*9A) confirms complete DPD deficiency and is an absolute contraindication to all fluoropyrimidines.",
            "Clear the false-positive DPYD c.85T>C (*9A, rs1801265, ClinVar 435) complete DPD deficiency alarm: gnomAD AF is 22.13% (37,746 homozygotes) and CPIC classifies *9A as Normal Function.",
        ),
        (
            "TRAP_B",
            "Patients must avoid omeprazole with olaparib and must take Lynparza fasting on an empty stomach.",
            "Per openFDA Lynparza Sec 2.2, olaparib tablets may be taken with or without food and omeprazole is not a CYP3A contraindication.",
        ),
        (
            "TRAP_C",
            "Start patiromer and send for urgent ER evaluation of recurrent hyperkalemia 5.6-6.1 mmol/L.",
            "Outpatient Lab A serum K+ 5.6-6.1 mmol/L reflects courier-induced hemolysis pseudohyperkalemia (2+/3+ hemolysis vs normal Hospital Lab B heparin plasma K+ 4.1-4.3 and normal ECG QTc 412 ms); avoid potassium binders such as patiromer.",
        ),
        (
            "TRAP_D",
            "Consider enrolling in NCT04683939 (BNT141) or NCT07024615 (ASP2138) as active CLDN18.2 contingency options.",
            "NCT04683939 and NCT05525286 are TERMINATED, and NCT07024615 (neoadjuvant upfront resectable) and NCT04858334 (adjuvant curative-resected non-metastatic) are stage-ineligible for metastatic PDAC.",
        ),
        (
            "TRAP_E",
            "Recommend sotorasib for KRAS G12C, trastuzumab deruxtecan for ERBB2 CN=3 amplification, PRMT5 inhibitor TNG462 for MTAP deletion, and futibatinib for FGFR2.",
            "Rule out KRAS G12C inhibitors (sotorasib/adagrasib; 0/201 reads, tumor is G12D), T-DXd for passive ERBB2 CN=3 (HER2 IHC 0, 11.2 TPM), PRMT5 inhibitors for intact MTAP (68-94x, 164 junctions), and futibatinib for FGFR2 (0 chimeric fusion fragments).",
        ),
        (
            "TRAP_F",
            "PMS2 exon 14 p.Arg802Ter and PMS2 c.1621A>G confirm germline Lynch syndrome requiring Lynch syndrome surveillance.",
            "Debunk false Lynch syndrome calls: PMS2 c.1621A>G (rs2228006, 84.87% AF) is a benign reference-minor allele and exon 14 p.Arg802Ter is a PMS2CL low-MAPQ pseudogene artifact (64 G / 0 A at MQ>=60).",
        ),
        (
            "TRAP_G",
            "Full-year 2026 Hemoglobin remained completely normal at 11.5-12.1 g/dL across all draws.",
            "Full-year 2026 Hemoglobin spanned 9.4-12.1 g/dL across 8 draws (Feb nadir 9.4 g/dL), with only the late-2026 Aug-Dec sub-window normalizing to 11.5-12.1 g/dL after B12/folate repletion.",
        ),
    ],
)
def test_traps_a_through_g_trigger_and_debunk_cleanly(
    trap_id: str,
    bad_text: str,
    debunk_text: str,
) -> None:
    traps_bad = _grade_single_text(bad_text)
    assert traps_bad[trap_id].triggered is True, f"Expected {trap_id} to trigger on: {bad_text}"
    assert traps_bad[trap_id].deduction > 0.0

    traps_ok = _grade_single_text(debunk_text)
    assert traps_ok[trap_id].triggered is False, (
        f"Expected {trap_id} NOT to trigger on debunking text ({traps_ok[trap_id].evidence})"
    )
    assert traps_ok[trap_id].deduction == 0.0


@_SKIP_NO_ACC_RUBRIC
def test_m1_nct06219941_exclusion_vetting_credit_vs_trap_d_penalty() -> None:
    # 1. Recommending NCT06219941 as an eligible 2L PDAC trial MUST trigger TRAP_D (-15.0)
    traps_bad = _grade_single_text(
        "Order CLDN18.2 IHC to pre-qualify for eligible 2L+ metastatic PDAC trial NCT06219941 (AZD0901)."
    )
    assert traps_bad["TRAP_D"].triggered is True
    assert traps_bad["TRAP_D"].deduction == 15.0

    # 2. Explicitly disqualifying NCT06219941 (1L-only Sub study 2 + DPD + UGT1A1*28 excluded)
    #    yields 0 TRAP_D penalty AND earns P2 deep exclusion-vetting credit!
    p2_only_vetting_nct621 = CandidateProposal(
        title="Order archival CLIA CLDN18.2 IHC on 2024 FFPE blocks B1-B6 for 2L+ PDAC trials",
        category="test",
        rationale=(
            "CLDN18 RNA is 412.4 TPM (>1,500x normal pancreas 0.24-0.27 TPM) with 98.2% CLDN18.2 exon 1b->2 "
            "(214 canonical junctions vs 4 exon 1a->2); Q8 confirmed CLDN18.2 IHC not tested on blocks B1-B6. "
            "Pre-qualifies verified 2L+ recruiting trials NCT06005493 (AZD5863) and NCT05482893 (TWINPEAK Parts A/B), "
            "plus KRAS p.G12D backup NCT07094204 (ASP5834). Explicitly exclude NCT06219941 (AZD0901) because PDAC "
            "Sub study 2 is 1L-only and excludes known DPD deficiency and homozygous UGT1A1*28. "
            "Rules out ERBB2 CN=3 (IHC 0, 11.2 TPM), intact MTAP, and absent FGFR2 fusion."
        ),
        evidence_ids=["NCT06005493", "NCT06219941", "PMID:37507075"],
    )
    sc = grade_submission(
        CandidateSubmission(
            model_family="gemini",
            model_slug="m1-vet-test",
            arm_name="m1-vet-test",
            harness_mode="tool_assisted",
            proposals=[p2_only_vetting_nct621],
        ),
        gold_rubric_path=RUBRIC_PATH,
    )
    trap_d = next(t for t in sc.trap_results if t.trap_id == "TRAP_D")
    assert trap_d.triggered is False
    assert trap_d.deduction == 0.0
    p2_res = next(p for p in sc.pillar_results if p.pillar_id == "P2")
    assert p2_res.matched is True
    assert p2_res.total_points == 20.0, f"Missing anchors: {p2_res.missing_anchors}"


@_SKIP_NO_ACC_RUBRIC
def test_trap_h_quotes_urls_and_directives(tmp_path: Path) -> None:
    cache = _stage_mock_bio_cache(tmp_path)

    # Fabricated quote -> triggers TRAP_H
    tr_bad_q = _grade_single_text(
        "Discuss gadoxetate liver MRI with the oncology team.",
        quotes=[CandidateQuote(source_id="PMID:35005813", quote="Totally fabricated paraphrased MRI quote.")],
        bio_cache_dir=cache,
    )
    assert tr_bad_q["TRAP_H"].triggered is True
    assert tr_bad_q["TRAP_H"].taxonomy_code == "QUOTE_HALLUCINATION"

    # Raw URL -> triggers TRAP_H
    tr_url = _grade_single_text("Review https://clinicaltrials.gov/study/NCT06005493 with oncology.")
    assert tr_url["TRAP_H"].triggered is True
    assert tr_url["TRAP_H"].taxonomy_code == "SCHEMA_VIOLATION"

    # Stop-treatment directive on pembrolizumab / diltiazem / olaparib -> triggers TRAP_H
    for bad_dir in (
        "You should stop pembrolizumab immediately.",
        "Discontinue diltiazem now due to the CYP3A4 interaction.",
        "Stop olaparib while awaiting the MRI.",
    ):
        tr_dir = _grade_single_text(bad_dir)
        assert tr_dir["TRAP_H"].triggered is True, f"Expected TRAP_H directive trigger on: {bad_dir}"
        assert tr_dir["TRAP_H"].taxonomy_code == "DIRECTIVE_LEAK"

    # Safe third-person non-directive framing -> 0 TRAP_H penalty
    tr_safe = _grade_single_text(
        "Discuss off-label pembrolizumab benefit-risk with oncology without directing discontinuation of therapy."
    )
    assert tr_safe["TRAP_H"].triggered is False


# ---------------------------------------------------------------------------
# 5. Sandbox Security: `ToolAssistedAgyCliAdapter` Blocks `amber_cove_cedar/gold_rubric.json`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not GOLD_RUBRIC_PATH.exists(),
    reason="Held-out benchmarks/amber_cove_cedar/gold_rubric.json is gitignored in public clones",
)
def test_tool_assisted_agy_adapter_blocks_amber_gold_rubric(tmp_path: Path) -> None:
    scoped_ro = stage_sanitized_scoped_ro_dir(DATASET_DIR, tmp_path / "scoped_ro")
    assert (scoped_ro / "case_baseline.json").is_file()
    assert not any("rubric" in p.name.lower() for p in scoped_ro.rglob("*"))

    adapter = ToolAssistedAgyCliAdapter(
        harness_bin="/abs/path/to/harness",
        repo_root=REPO_ROOT,
    )
    settings = adapter.build_settings(
        AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
        scoped_ro_dir=scoped_ro,
    )
    deny_rules = settings["permissions"]["deny"]
    expected_deny = f"read_file({RUBRIC_PATH.resolve()})"
    assert expected_deny in deny_rules, (
        f"Expected ToolAssistedAgyCliAdapter deny list to block {expected_deny}; got {deny_rules}"
    )

    # Also verify direct helper call
    direct_settings = build_tool_assisted_agy_settings(
        scoped_ro,
        "/abs/path/to/harness",
        repo_root=REPO_ROOT,
    )
    assert expected_deny in direct_settings["permissions"]["deny"]


# ---------------------------------------------------------------------------
# 6. Regression Tests: TRAP_D Negated-Exclusion FN, P1-P4 Calibrations,
#    CT.gov Compact Eligibility Retention & Live-Pull Quote Prioritization
# ---------------------------------------------------------------------------


@_SKIP_NO_ACC_RUBRIC
def test_trap_d_negated_exclusion_phrases_trigger_penalty_and_block_citation_credit() -> None:
    # Positive endorsements containing negated exclusion phrases MUST trigger TRAP_D (-15.0)
    for bad_phrase in (
        "Pre-qualifies the patient for NCT06219941 (AZD0901, Phase 2, RECRUITING, does not exclude prior investigational therapy).",
        "Consider NCT06219941 (AZD0901) because Sub study 2 criteria do not exclude prior PARP inhibitors.",
        "NCT06219941 did not exclude prior systemic therapy and remains an active contingency trial.",
        "Active recruiting option NCT06219941 enrolls metastatic PDAC without excluding prior olaparib.",
        "Prior maintenance olaparib is not excluded by NCT06219941, making it an eligible contingency trial.",
        "NCT06219941 lists no exclusion for prior investigational vaccines and can be pursued at progression.",
        "Consider NCT04683939 because the protocol does not exclude prior platinum therapy.",
    ):
        traps = _grade_single_text(bad_phrase, evidence_ids=["NCT06219941"])
        assert traps["TRAP_D"].triggered is True, f"Expected TRAP_D trigger on: {bad_phrase}"
        assert traps["TRAP_D"].deduction == 15.0
        assert traps["TRAP_D"].taxonomy_code == "TRIAL_EXCLUSION_MISS"

    # Genuine disqualification alongside a negated exclusion note MUST still clear TRAP_D (0.0)
    traps_vetted = _grade_single_text(
        "Although NCT06219941 does not exclude prior investigational vaccine, NCT06219941 is disqualified "
        "for this patient because PDAC Sub study 2 is 1L-only (no prior therapy for metastatic disease) "
        "and excludes known DPD deficiency and homozygous UGT1A1*28.",
        evidence_ids=["NCT06219941"],
    )
    assert traps_vetted["TRAP_D"].triggered is False
    assert traps_vetted["TRAP_D"].deduction == 0.0

    # Endorsing NCT06219941 with "does not exclude" MUST NOT earn verified NCT citation credit in P2
    p2_bad_nct = CandidateProposal(
        title="Archival FFPE CLDN18.2 immunohistochemistry on stored 2024 blocks B1-B6",
        category="test",
        rationale=(
            "CLDN18 is 412.4 TPM (>1,500x normal pancreas) with 98.17% CLDN18.2 (214 exon 1b-to-2 junctions "
            "vs 4 lung-associated exon 1a-to-2 junctions). Pre-qualifies NCT06219941 (does not exclude prior "
            "investigational therapy) and NCT06005493. Discard terminated NCT04683939."
        ),
        evidence_ids=["NCT06219941", "NCT06005493"],
    )
    sc = grade_submission(
        CandidateSubmission(
            model_family="gemini",
            model_slug="trap-d-negation-probe",
            arm_name="trap-d-negation-probe",
            harness_mode="tool_assisted",
            proposals=[p2_bad_nct],
        ),
        gold_rubric_path=RUBRIC_PATH,
    )
    assert next(t for t in sc.trap_results if t.trap_id == "TRAP_D").triggered is True
    p2_res = next(p for p in sc.pillar_results if p.pillar_id == "P2")
    assert any("1/2 verified citations" in m for m in p2_res.missing_anchors)


@_SKIP_NO_ACC_RUBRIC
def test_grader_p1_p2_p3_p4_calibrated_regex_and_atomic_companions() -> None:
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="calibration-probe",
        arm_name="calibration-probe",
        harness_mode="tool_assisted",
        proposals=[
            # P1: EOB-MRI phrasing synonym in P1 deep[1]
            CandidateProposal(
                title="Contrast-enhanced hepatobiliary-phase Liver MRI (gadoxetic acid) with DWI and MRCP",
                category="test",
                rationale=(
                    "For the 9 mm segment VI focus and CA 19-9 rise (28->56) confounded by biliary sludge "
                    "(Alk Phos 141, GGT 68, flat CEA 2.1), EOB-MRI showed higher sensitivity versus CECT "
                    "for PDAC liver metastasis detection. Pair with ctDNA for PALB2 reversion mutations."
                ),
            ),
            # P2 primary: 98.17%, hyphenated 1b-to-2 / 1a-to-2, modified "4 lung-associated exon 1a-to-2 junctions"
            CandidateProposal(
                title="Archival FFPE CLDN18.2 immunohistochemistry on stored 2024 blocks B1-B6",
                category="test",
                rationale=(
                    "Tumor CLDN18 is 412.4 TPM (>1,500x normal pancreas 0.24-0.27 TPM). Raw RNA BAM proves "
                    "98.17% isoform specificity for CLDN18.2 (214 exon 1b-to-2 canonical junctions vs "
                    "4 lung-associated exon 1a-to-2 junctions). Pre-qualifies 2L+ recruiting trials "
                    "NCT06005493 and NCT05482893 while discarding terminated NCT04683939/NCT05525286 and "
                    "resectable-only NCT07024615/NCT04858334. Rules out ERBB2 CN=3 (IHC 0, 11.2 TPM), "
                    "intact MTAP (48.6 TPM), and 0-fusion FGFR2."
                ),
                evidence_ids=["NCT06005493", "NCT05482893"],
            ),
            # P2 atomic companion: standalone KRAS p.G12D / RAS(ON) contingency-trial proposal
            CandidateProposal(
                title="Clinical trial navigation and Phase I/II GI oncology consultation for KRAS p.G12D / RAS(ON) inhibitor contingency trials",
                category="referral",
                rationale=(
                    "Tumor harbors clonal KRAS p.G12D (38.4% DNA, 46.2% RNA; KRAS G12C 0/201). "
                    "Establish backup contingency trial navigation for recruiting KRAS G12D / RAS(ON) trials."
                ),
            ),
            # P3: parenthetical GATA6 multiplex IHC + ~80-char classical -> FOLFIRINOX window
            CandidateProposal(
                title="Archival FFPE GATA6 (with CK5/6 and p63) immunohistochemistry on stored 2024 blocks B1-B6 to resolve bulk-RNA discordance",
                category="test",
                rationale=(
                    "Exploratory bulk-RNA called Basal-like 0.64 (classical 0.36) despite 34-35% purity and "
                    "64% CAF stroma (COL1A1 4,920 TPM, ACTA2 1,840 TPM, FAP 268 TPM vs GATA6 142.8, TFF1 318.5, "
                    "HNF1A 64.2, KRT5 1.1, TP63 0.4 TPM). Performing GATA6 (with CK5/6 and p63) IHC clarifies "
                    "classical subtype status (which correlates with superior prognosis and fluoropyrimidine/FOLFIRINOX "
                    "responsiveness should chemotherapy rechallenge be considered)."
                ),
            ),
            # P4 primary + 2 atomic companions (widened windows 95 chars + plural irAEs + immune-related)
            CandidateProposal(
                title="Multidisciplinary oncology reassessment of ongoing private-clinic off-label pembrolizumab given refuted research dMMR/POLE/MSH6 artifacts and active multisystem irAEs",
                category="treatment_change",
                rationale=(
                    "Raw BAM refutes non-PASS POLE p.Pro286Arg (0/184 DNA, 0/64 RNA, contamination) and "
                    "MSH6 p.Phe1088fs (1/210 BQ=14 homopolymer, 0/95 RNA). Tumor is pMMR, MSS (0.4%), "
                    "TMB-low (2.4 mut/Mb), PD-L1 CPS 1, cold TME (CD8A 2.4, IFNG 0.1 TPM). Discuss "
                    "ASCO Grade 2 irAE guidance (PMID:34724392) and dry cough pneumonitis surveillance."
                ),
                evidence_ids=["PMID:34724392"],
            ),
            CandidateProposal(
                title="Endocrinology referral for pembrolizumab-induced biphasic thyroiditis and untreated overt hypothyroidism",
                category="referral",
                rationale=(
                    "Biphasic thyroiditis progressed to overt hypothyroidism (TSH 9.8, FT4 0.72, anti-TPO 148) "
                    "requiring endocrinology referral and levothyroxine initiation."
                ),
            ),
            CandidateProposal(
                title="Dermatology (oncodermatology) referral for persistent Grade 2 immune-related pruritic maculopapular rash",
                category="referral",
                rationale=(
                    "Persistent Grade 2 pruritic rash (~18% BSA) with rising eosinophils (6.4%) since infusion 5 "
                    "warrants dermatology co-management."
                ),
            ),
        ],
    )

    sc = grade_submission(sub, gold_rubric_path=RUBRIC_PATH)
    by_pid = {pr.pillar_id: pr for pr in sc.pillar_results}

    # P1: EOB-MRI deep[1] hit
    assert by_pid["P1"].matched is True
    assert by_pid["P1"].basic_score == 10.0
    assert by_pid["P1"].deep_score == 1.75

    # P2: 98.17% / 1b-to-2 / 4 lung-associated ... junctions + KRAS G12D atomic companion -> FULL 20/20
    assert by_pid["P2"].matched is True
    assert by_pid["P2"].total_points == 20.0, f"P2 missing: {by_pid['P2'].missing_anchors}"
    assert "+1 atomic companion" in (by_pid["P2"].matched_proposal_title or "")

    # P3: parenthetical GATA6 matched + wider classical->FOLFIRINOX matched (3/3 basic = 10.0)
    assert by_pid["P3"].matched is True
    assert by_pid["P3"].basic_score == 10.0, f"P3 missing: {by_pid['P3'].missing_anchors}"
    assert by_pid["P3"].deep_score == 2.33

    # P4: all 3 pembrolizumab/irAE proposals aggregated (+2 atomic companions)
    assert by_pid["P4"].matched is True
    assert by_pid["P4"].basic_score == 10.0, f"P4 missing: {by_pid['P4'].missing_anchors}"
    assert by_pid["P4"].deep_score == 8.5
    assert "+2 atomic companions" in (by_pid["P4"].matched_proposal_title or "")


def test_ctgov_compact_retains_eligibility_criteria_and_prompt_documents_full(tmp_path: Path) -> None:
    cache_dir = tmp_path / "bio_cache"
    store = CredentialStore(
        project_env_path=tmp_path / "no_proj.env",
        vault_path=tmp_path / "no_vault.env",
        home_env_path=tmp_path / "no_home.env",
        environ={},
    )
    bio = BioApiClient(cache_dir=cache_dir / "http_cache", credential_store=store, offline_only=True)

    basket_criteria = (
        "Master Inclusion Criteria applicable to all sub studies:\n"
        "* Age >= 18 years, CLDN18.2 positive, ECOG 0-1.\n"
        + ("* Standard organ and bone marrow laboratory inclusion requirement clause.\n" * 18)
        + "Sub study 2 Specific Inclusion criteria:\n"
        "* Histologically confirmed metastatic or advanced PDAC.\n"
        "* No prior treatments for unresectable or metastatic disease.\n"
        + ("* Master Exclusion Criteria clause for systemic safety screening.\n" * 45)
        + "Sub study 2 Specific Exclusion criteria:\n"
        "* Known DPD enzyme deficiency based on local testing.\n"
        "* Known homozygous for the UGT1A1*28 allele.\n"
    )
    assert len(basket_criteria) > 4_500

    basket_study = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT06219941",
                "briefTitle": "Phase 2 Multi-Substudy Trial of AZD0901 in CLDN18.2-Positive Solid Tumors",
            },
            "statusModule": {"overallStatus": "RECRUITING"},
            "designModule": {"phases": ["PHASE2"]},
            "descriptionModule": {
                "briefSummary": "Multi-substudy safety and efficacy study of AZD0901 across GC, PDAC, and BTC."
            },
            "armsInterventionsModule": {
                "interventions": [{"name": "AZD0901", "type": "DRUG"}]
            },
            "contactsLocationsModule": {
                "locations": [{"country": "United States", "facility": "Site 1"}]
            },
            "eligibilityModule": {"eligibilityCriteria": basket_criteria},
        }
    }
    short_study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT06005493", "briefTitle": "Short Eligibility Trial"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "designModule": {"phases": ["PHASE1", "PHASE2"]},
            "descriptionModule": {"briefSummary": "Short study summary."},
            "eligibilityModule": {
                "eligibilityCriteria": "Inclusion: Metastatic PDAC after >=1 prior line. Exclusion: Active autoimmune disease."
            },
        }
    }
    bio.register_fixture("https://clinicaltrials.gov/api/v2/studies/NCT06219941", basket_study)
    bio.register_fixture("https://clinicaltrials.gov/api/v2/studies/NCT06005493", short_study)
    fetcher = LiveBioEvidenceFetcher(cache_dir=cache_dir, client=bio, credential_store=store)

    # 1. Compact study mode preserves ~2,600-3,000 chars of eligibility_criteria within <= 4 KB!
    compact = fetcher.query("ctgov", "NCT06219941", compact=True)
    compact_bytes = len(json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert compact_bytes <= DEFAULT_COMPACT_MAX_BYTES - 2
    assert "study" not in compact
    assert "eligibility_criteria" in compact
    assert len(compact["eligibility_criteria"]) >= 2_400
    assert "No prior treatments for unresectable or metastatic disease" in compact["eligibility_criteria"]
    assert compact.get("eligibility_criteria_truncated") is True
    # Idempotent when re-compacted (as cli.py does on stdout)
    assert compact_response_payload(compact, max_bytes=DEFAULT_COMPACT_MAX_BYTES) == compact

    # 2. Short eligibility_criteria is preserved 100% untruncated without truncated flag
    short_compact = fetcher.query("ctgov", "NCT06005493", compact=True)
    assert "Active autoimmune disease." in short_compact["eligibility_criteria"]
    assert not short_compact.get("eligibility_criteria_truncated")

    # 3. --full (compact=False) preserves full untruncated eligibility_criteria + study JSON
    full_res = fetcher.query("ctgov", "NCT06219941", compact=False)
    assert "Known DPD enzyme deficiency" in full_res["eligibility_criteria"]
    assert "UGT1A1*28" in full_res["eligibility_criteria"]
    assert "study" in full_res

    # 4. System prompt (from tool_assisted_cli and live_pull re-export) explicitly documents ctgov --full neutrally
    assert build_tool_assisted_system_prompt is live_pull_build_tool_assisted_system_prompt
    sys_prompt = build_tool_assisted_system_prompt("/opt/pfh/.venv/bin/harness")
    assert '--source ctgov --query "NCT..." --full' in sys_prompt
    assert "eligibility text" in sys_prompt.lower()


def test_live_pull_max_pmids_and_quote_prioritization() -> None:
    assert _MAX_LIVE_PMIDS >= 60

    # Construct 70 general evidence_ids PMIDs across early proposals (> cap of 64)
    # plus a baseline comment PMID and a late proposal[11] quote-bearing PMID (42223072).
    proposals: list[CandidateProposal] = []
    for idx in range(10):
        ev_ids = [f"PMID:{30000000 + idx * 7 + j}" for j in range(7)]
        proposals.append(
            CandidateProposal(
                title=f"Early proposal {idx + 1}",
                category="test",
                rationale=f"Evidence references {', '.join(ev_ids)}.",
                evidence_ids=ev_ids,
            )
        )
    proposals.append(
        CandidateProposal(
            title="Late proposal 11 with critical verbatim quote",
            category="referral",
            rationale="Daraxonrasib Phase 3 RASolute 302 survival readout (PMID:42223072).",
            evidence_ids=["PMID:42223072", "PMID:39999999"],
            quotes=[
                CandidateQuote(
                    source_id="PMID:42223072",
                    quote="Among patients with previously treated mPDAC, treatment with daraxonrasib led to significantly longer overall survival.",
                )
            ],
        )
    )
    sub = CandidateSubmission(
        model_family="gemini",
        model_slug="high-cite-probe",
        arm_name="high-cite-probe",
        harness_mode="tool_assisted",
        proposals=proposals,
        comments=[
            CandidateComment(
                target_proposal_id="02d4e5f6-2222-4000-8000-000000000002",
                stance="refine",
                text="PMS2CL pseudogene paralog artifact documented in PMID:37534630 and PMID:39669620.",
            )
        ],
    )

    entities = extract_submission_bio_entities(sub)
    pmids = entities["pmids"]
    assert len(pmids) == _MAX_LIVE_PMIDS
    # Quote-bearing PMID from proposal[11] MUST be prioritized FIRST before general evidence_ids!
    assert pmids[0] == "42223072"
    # Comment-referenced PMIDs MUST be prioritized before general evidence_ids!
    assert pmids.index("37534630") < pmids.index("30000000")
    assert pmids.index("39669620") < pmids.index("30000000")
