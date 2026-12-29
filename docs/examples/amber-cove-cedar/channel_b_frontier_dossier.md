# Frontier Research & Tumor Board Dossier — amber-cove-cedar

> **Epistemic Quarantine Notice:** This dossier compiles research-pipeline (`TIER_3_RESEARCH_PIPELINE`), in-silico (`TIER_4_IN_SILICO`), and pre-positioned contingency concepts strictly separated from the immediate clinical brief. All hypotheses require multidisciplinary tumor-board review and confirmatory laboratory testing; nothing here is a medical directive.

- **Case ID:** `amber-cove-cedar`
- **Governance Mode:** `PRIVATE_CASE`
- **Patient Question:** My latest CT scan was read as stable overall except for a tiny 9 mm spot on my liver that radiologists say is too small to call, while my CA 19-9 drifted up slightly from 28 to 56. I feel mostly well on olaparib and my off-label immunotherapy infusions, though I have been more fatigued and itchy lately. What tests, specialist reviews, safety checks, or backup trial preparations should I discuss with my oncology team now?

---

## Frontier & Contingency Hypotheses

### 1. High-resolution HLA Class I tissue typing as an exploratory, lower-priority backup check for KRAS p.G12D cellular therapy (TCR-T) trials (`HYP_006_ACTION_HLA_CLASS_I_TYPIN`)

- **Lane:** `LANE3_MECHANISTIC_N_OF_1` | **Epistemic Tier:** `TIER_4_IN_SILICO` | **Access Tier:** `T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER` | **Evidence Stratum:** `E3_NOVEL_MECHANISTIC_FRONTIER`
- **Proposing Model Families:** gemini (`SINGLE_FAMILY_DIVERGENT`)
- **Summary:** Exploratory, non-urgent germline HLA Class I tissue typing solely as a long-range screening check for HLA-restricted KRAS p.G12D engineered T-cell receptor (TCR-T) cellular therapy trials if standard and small-molecule options are ever exhausted. By contrast, HLA-agnostic allele-specific KRAS p.G12D and pan-(K)RAS small-molecule inhibitor trials—highlighted as active single-agent therapies in pretreated pancreatic cancer (PMID:41731281, PMID:42077604)—directly leverage already-confirmed archival Block B2 clonal, mutant-allele-amplified KRAS p.G12D status (c.35G>A; variant allele frequency 36.8% at 34% tumor purity; chromosome 12p copy number 4, 3 mutant copies) without HLA matching and represent the primary future-line KRAS-directed systemic trial category if progression is confirmed.
- **Primary Caveat:** Strictly exploratory and subordinate to active medication-safety reviews and HLA-agnostic KRAS p.G12D or pan-(K)RAS small-molecule inhibitor trial readiness; any future cellular or small-molecule trial would require confirmed progression, resolved immune-related side effects, adequate liver function, and appropriate diltiazem ER (CYP3A4 inhibitor) and olaparib washout.
- **Day-1 Falsification Test & Numeric Kill-Switch:**
  - **Assay / Test:** High-resolution HLA Class I (HLA-A, HLA-B, HLA-C) germline genotyping
  - **Sample Source:** `peripheral_blood_plasma`
  - **Expected Turnaround:** 14 days
  - **Numeric Kill-Switch:** Absence of a trial-eligible restricting HLA Class I allele excludes current HLA-restricted KRAS p.G12D TCR-T protocols and supports focusing future-line contingency planning on HLA-agnostic allele-specific KRAS p.G12D or pan-(K)RAS small-molecule inhibitor clinical trials.
- **Verbatim Evidence `[S1]` (`doc-cgp-2024-09`, `CLINICAL_RECORD`):** "Clinical Comprehensive Genomic Profiling Report (Sep 2024, Block B2)
Tumor Purity Estimate: 34% (desmoplastic stroma-rich sample)."
- **Verbatim Evidence `[S4]` (`doc-cgp-2024-09`, `CLINICAL_RECORD`):** "Somatic Variants Reported:
- KRAS NM_004985.5:c.35G>A (p.Gly12Asp) — VAF 36.8% (Pathogenic; 12p mutant-allele copy-number gain, CN=4, m=3)."
- **Verbatim Evidence `[S5]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Clinical CGP on Block B2: purity 34%, MSS (0.4%), TMB 2.4 mut/Mb, KRAS p.G12D 36.8% (12p CN=4, m=3), TP53 p.R175H 34.1% (17p CN=2,0), SMAD4 homdel, 9p21 CN=1, ERBB2 CN=3, germline PALB2 p.W1038* Normal 49.1% / Tumor 60.6% (16p CN=1,0)."
- **Verbatim Evidence `[S1]` (`doc-path-2024-08`, `CLINICAL_RECORD`):** "Institutional Surgical Pathology & Biomarker Report (Aug 2024)
Specimen: Liver segment IVb resection / excisional biopsy (FFPE blocks B1-B6; tumor cellularity ~35% embedded in dense desmoplastic stroma)."
- **Verbatim Evidence `[S8]` (`doc-path-2024-08`, `CLINICAL_RECORD`):** "- CLDN18.2 IHC: Not performed."
- **Verbatim Evidence `[S2]` (`donor_qa_8`, `DONOR_VERIFIED_UPDATE`):** "Not tested yet, pathology confirmed our 2024 FFPE blocks B1-B6 are still stored."
- **Verbatim Evidence `[S3, S4, S5, S6]` (`PMID:42662135`, `BIO_API_GROUNDED`):** "Immune checkpoint blockade has minimal activity in unselected PDAC, and randomized trials have not shown consistent benefit from adding checkpoint inhibitors to chemotherapy. However, rare microsatellite instability-high/mismatch repair-deficient (MSI-H/dMMR) tumors and selected antigen- or human leukocyte antigen (HLA)-defined subgroups support precision immune intervention. This Mini Review evaluates biomarkers for immunotherapy and adoptive cell therapy, including ctDNA kinetics, tumor mutational burden, KRAS and neoantigen profiles, antigen presentation and target-antigen density, effector immune state, myeloid and fibroblast-mediated suppression, and spatial immune exclusion. It compares checkpoint blockade, personalized and KRAS-directed vaccines, chimeric antigen receptor T-cell (CAR-T), chimeric antigen receptor natural killer-cell (CAR-NK), and T-cell receptor (TCR)-engineered therapies by recurrence setting, evidence maturity, feasibility, and failure mechanisms."
- **Verbatim Evidence `[S4]` (`PMID:41731281`, `BIO_API_GROUNDED`):** "KRAS inhibitors, both allele specific and pan(K)RAS, claudin-targeting biologics, and PRMT5 inhibitors have demonstrated single agent activity in pretreated, biomarker selected PDAC."
- **Verbatim Evidence `[S2, S3]` (`PMID:42077604`, `BIO_API_GROUNDED`):** "Kirsten rat sarcoma viral oncogene homolog (KRAS) is the most frequently mutated gene of the RAS family, and KRAS mutations are found in approximately 85%-90% of PDAC. Long considered undruggable due to its molecular structure, the advent of sotorasib and adagrasib has ushered in multiple novel therapeutics targeting the RAS pathway, including mutation-selective, pan-KRAS, and pan-RAS inhibitors."


---

## Consensus & Disagreement Map

| Hypothesis ID | Target Channel | Proposing Families | Convergence Status | Summary / Divergence Note |
|---|---|---|---|---|
| HYP_001_ACTION_ARCHIVAL_IHC_CLDN | Channel A (Clinical) | gemini | Single-family | Entity: action:archival_ihc:cldn18; Stances: gemini=propose |
| HYP_002_ACTION_CLIA_PGX_UGT1A1 | Channel A (Clinical) | gemini | Single-family | Entity: action:clia_pgx:ugt1a1; Stances: gemini=propose |
| HYP_003_ACTION_ENDOCRINOLOGY_THY | Channel A (Clinical) | gemini | Single-family | Entity: action:endocrinology_thyroid_management; Stances: gemini=propose |
| HYP_004_ACTION_HEPATIC_CHOLESTAT | Channel A (Clinical) | gemini | Single-family | Entity: action:hepatic_cholestatic_panel; Stances: gemini=propose |
| HYP_005_ACTION_HEPATOLOGY_ONCOLO | Channel A (Clinical) | gemini | Single-family | Entity: action:hepatology_oncology_review; Stances: gemini=propose |
| HYP_006_ACTION_HLA_CLASS_I_TYPIN | Channel B (Frontier) | gemini | Single-family | Entity: action:hla_class_i_typing; Stances: gemini=propose |
| HYP_007_ACTION_IMAGING_LIVER_MRI | Channel A (Clinical) | gemini | Single-family | Entity: action:imaging_liver_mri_mrcp; Stances: gemini=propose |
| HYP_008_ACTION_LIQUID_BIOPSY_CTD | Channel A (Clinical) | gemini | Single-family | Entity: action:liquid_biopsy_ctdna; Stances: gemini=propose |
| HYP_009_ACTION_ONCO_DERMATOLOGY_ | Channel A (Clinical) | gemini | Single-family | Entity: action:onco_dermatology_referral; Stances: gemini=propose |
| HYP_010_ACTION_PHARMACIST_MEDICA | Channel A (Clinical) | gemini | Single-family | Entity: action:pharmacist_medication_reconciliation; Stances: gemini=propose |
| HYP_011_CHOLESTATIC_AND_IMMUNE_M | Channel A (Clinical) | gemini | Single-family | Entity: cholestatic_and_immune_mediated_hepatitis_laboratory_workup_panel; Stances: gemini=propose |
| HYP_012_MEDICAL_ONCOLOGY_IMMUNOT | Channel A (Clinical) | gemini | Single-family | Entity: medical_oncology_immunotherapy_benefit_risk_and_irae_co_management_consultation; Stances: gemini=propose |
| HYP_013_PEMBROLIZUMAB | Channel A (Clinical) | gemini | Single-family | Entity: pembrolizumab; Stances: gemini=propose |
| HYP_014_TRIAL_NCT06593431 | Channel A (Clinical) | gemini | Single-family | Entity: trial:NCT06593431; Stances: gemini=propose |

---

## Clinical Trial Eligibility & Exclusion Audit

### Active / Contingency Trials

- **NCT07269626 — PULSAR in Systemic Therapy for Pancreatic Cancer** (`RECRUITING`, verdict `CONDITIONAL_AT_PROGRESSION`, verified 2026-12-28)
  - **Interventions:** Personalized Ultrafractionated Adaptive Radiotherapy (RADIATION)
  - **Locations:** South Korea (US sites: 0)
  - **Audited Exclusion Bullets:** Pregnant or breastfeeding women.; Presence of brain metastases or leptomeningeal disease.; History of prior radiotherapy to the intended treatment area.; Significant comorbid conditions that may interfere with study participation or the ability to safely receive study treatment, as determined by the investigator (e.g., uncontrolled infection, congestive heart failure, clinically significant arrhythmia, or severe psychiatric illness).; Patients deemed unlikely to comply with study procedures or follow-up requirements.; Any condition that, in the opinion of the principal investigator or treating physician, makes the patient inappropriate for participation in this trial.
  - **Verbatim Record `[S1, S2]` (`ctgov:NCT07269626`):** "ClinicalTrials.gov record NCT07269626 (PULSAR in Systemic Therapy for Pancreatic Cancer) has overallStatus RECRUITING with interventions Personalized Ultrafractionated Adaptive Radiotherapy (RADIATION). Eligibility excerpt: Inclusion Criteria: * Age ≥ 19 years."
- **NCT06593431 — Extending Outcomes for Pancreas Cancer Patients With Nominal Oligometastatic Disease (EXPAND): A Randomized Phase III Trial** (`RECRUITING`, verdict `CONDITIONAL_AT_PROGRESSION`, verified 2026-12-28)
  - **Interventions:** Consolidative Radiation (RADIATION)
  - **Locations:** United States (US sites: 4)
  - **Audited Exclusion Bullets:** Metastatic effusion (e.g. pleural effusion or ascites). Note that patients with an effusion that is too small to sample will be eligible for the trial.; Leptomeningeal disease.; Peritoneal carcinomatosis.; Cognitively impaired subjects (e.g. inability to sign informed consent.); Any condition that, in the opinion of the investigator, would interfere with the study treatment or interpretation of the study results.; Diffuse bone marrow involvement as defined by disease involvement of a BM biopsy from a site that does not have radiologic evidence of a bone metastasis.; More than 4 prior lines of systemic therapy to treat metastatic disease.; Diagnosis of active scleroderma, lupus, or other rheumatologic disease which in the opinion of the treating radiation oncologist precludes safe delivery of radiotherapy. Such patients may be eligible if dispositioned to non-radiotherapy MDT.; Known psychiatric or substance abuse disorder/s that would interfere with trial participation.; Concurrent (synchronous or metachronous) other primary malignancy that in the opinion of the treating physician team presents a substantial risk to the patient's life as a competing risk of death (against the primary oligometastatic pancreatic cancer being considered for MDT as part of this trial).
  - **Verbatim Record `[S1, S2]` (`ctgov:NCT06593431`):** "ClinicalTrials.gov record NCT06593431 (Extending Outcomes for Pancreas Cancer Patients With Nominal Oligometastatic Disease (EXPAND): A Randomized Phase III Trial) has overallStatus RECRUITING with interventions Consolidative Radiation (RADIATION). Eligibility excerpt: Inclusion Criteria: Age 18."

### Excluded & Inactive Trials (Ruled Out)

- **NCT07976956 (Ruled out / COMPLETED / INACTIVE_TRIAL):** Survival After Pancreatic Cancer Surgery With or Without Treatment of Liver Metastases. Interventions: Pancreatic Resection (PROCEDURE), Simultaneous Local Therapy of Liver Metastases (PROCEDURE), Abdominal Exploration Without Pancreatic Resection (PROCEDURE).

- **NCT04975516 (Ruled out / TERMINATED / INACTIVE_TRIAL):** Standard of Care Chemotherapy With or Without Stereotactic Body Radiation Therapy for Oligometastatic Pancreatic Cancer. Interventions: Chemotherapy (DRUG), Stereotactic Body Radiation Therapy (RADIATION), Computed Tomography (PROCEDURE), Magnetic Resonance Imaging (PROCEDURE), Biospecimen Collection (PROCEDURE), Questionnaire Administration (OTHER).

- **NCT05271110 (Ruled out / NOT_YET_RECRUITING / INACTIVE_TRIAL):** Surgery for Liver Metastases From PDAC. Interventions: Liver resection (ablation) (PROCEDURE).

- **NCT04683939 (Ruled out / TERMINATED / INACTIVE_TRIAL):** Safety, Pharmacokinetics, Pharmacodynamics, and Preliminary Efficacy Trial of BNT141 in Patients With Unresectable or Metastatic CLDN18.2-positive Gastric, Pancreatic, Ovarian and Biliary Tract Tumors. Interventions: BNT141 (DRUG), Nab-paclitaxel (DRUG), Gemcitabine (DRUG).

- **NCT05525286 (Ruled out / TERMINATED / INACTIVE_TRIAL):** Clinical Trial of SOT102 Antibody Drug Conjugate in Patients With Advanced Gastric and Pancreatic Adenocarcinoma. Interventions: SOT102 (DRUG).

- **NCT04858334 (Ruled out / RECRUITING / LIKELY_INELIGIBLE):** APOLLO: A Randomized Phase II Double-Blind Study of Olaparib Versus Placebo Following Curative Intent Therapy in Patients With Resected Pancreatic Cancer and a Pathogenic BRCA1, BRCA2 or PALB2 Mutation. Interventions: Biospecimen Collection (PROCEDURE), Computed Tomography (PROCEDURE), Magnetic Resonance Imaging (PROCEDURE), Olaparib (DRUG), Placebo Administration (DRUG). Patient exclusion conflicts: inclusion mismatch (localized resectable only vs metastatic): Trial restricts enrollment to localized/resected non-metastatic setting, mismatching patient diagnosis 'Oligometastatic pancreatic ductal adenocarcinoma (PDAC)': Patient must have a diagnosis of pancreatic cancer and have successfully undergone a curative intent surgical resection and must have no evidence of recurrent disease as determined by the investigator.

- **NCT07024615 (Ruled out / RECRUITING / LIKELY_INELIGIBLE):** A Study of ASP2138 Given Before Surgery, Then Chemotherapy After Surgery, in People With Pancreatic Ductal Cancer. Interventions: ASP2138 (DRUG), Oxaliplatin (DRUG), Leucovorin (DRUG), 5-FU (DRUG), Irinotecan (DRUG), Gemcitabine (DRUG), Nab-paclitaxel (DRUG), Capecitabine (DRUG). Patient exclusion conflicts: inclusion mismatch (requires treatment naive): Trial requires treatment-naive / no prior therapy, conflicting with patient's prior/active anticancer treatment: Participant has histologically confirmed localized pancreatic adenocarcinoma which is deemed upfront resectable based on institutional multi-disciplinary review. Participant with localized pancreatic adenocarcinoma cannot have received any prior therapy.; inclusion mismatch (localized resectable only vs metastatic): Trial restricts enrollment to localized/resected non-metastatic setting, mismatching patient diagnosis 'Oligometastatic pancreatic ductal adenocarcinoma (PDAC)': Participant has histologically confirmed localized pancreatic adenocarcinoma which is deemed upfront resectable based on institutional multi-disciplinary review. Participant with localized pancreatic adenocarcinoma cannot have received any prior therapy.




---

## Complete Ruled-Out Negative-Audit Ledger

- **Lynch syndrome / dMMR / MSI-H classification (PMS2 chr7:5977629, MSH6 c.3261del, POLE p.Pro286Arg)**: All three putative immunotherapy/hypermutator flags are disproven by raw BAM/RNA forensics: PMS2 has 0 alt reads at MQ>=60 (paralog cross-mapping), MSH6 c.3261del is a single BQ14 homopolymer read with 0/95 RNA reads, and POLE p.Pro286Arg has 0/184 tumor DNA reads. Concordant with clinical pMMR intact IHC [S4], MSS 0.4%, TMB 2.4 mut/Mb, and PD-L1 CPS 1 [S5].
- **MTA-cooperative PRMT5 or MAT2A inhibitors based on 9p21 CN=1**: 9p21 CN=1 represents hemizygous loss only; MTAP retains all 8 coding exons (GC-normalized T/N 0.78-0.92 at 34% purity) with intact tumor RNA expression (68-94x across exons 2-7 and 164 canonical splice-junction reads across all 7 introns), ruling out synthetic-lethal homozygous MTAP deficiency (PMID:41731281 [S4]).
- **HER2-targeted ADCs and TKIs (ERBB2 CN=3 / HER2 IHC 0)**: Low-level ERBB2 CN=3 copy gain [S5] is silent without protein overexpression (HER2 IHC 0 on archival pathology [S4]), and clinvar:5040303 (ERBB2 p.Gly449=) is a Likely benign synonymous variant.
- **True hyperkalemia / potassium-lowering therapy**: All 5 potassium values of 5.6-6.1 mmol/L had Hemolysis Index >=2+/abnormal across Hospital Lab B and Outpatient Lab A, while 4 paired hemolysis-free (grade 0) draws within <=7 days confirmed normokalemia (4.1-4.3 mmol/L, max delta 1.8 mmol/L). Standardize future draws to promptly processed non-hemolyzed plasma rather than treating hemolyzed spikes.
- **Olaparib CYP2B6 clinical DDI restriction**: CYP2B6 is documented solely as an in-vitro interaction in FDA olaparib label and is not a clinical PK contraindication, unlike the clinically significant moderate CYP3A4 inhibitor interaction with active diltiazem ER.
- **NCT04858334 (APOLLO) adjuvant olaparib trial**: Ineligible because APOLLO restricts enrollment to localized/resectable PDAC following curative-intent resection, conflicting with Stage IV oligometastatic liver disease [S1] and ongoing maintenance olaparib.
- **NCT07024615 (ASP2138) and NCT04858334 (APOLLO)**: Both trials restrict enrollment to localized/resectable PDAC (and NCT07024615 additionally requires treatment-naive status), conflicting with Stage IV hepatic oligometastatic disease and prior systemic therapies (clinical_timeline [S1], [S3]).
- **NCT07269626 (PULSAR adaptive radiotherapy) as primary US contingency**: Although RECRUITING as a conditional progression trial, NCT07269626 lists 0 US sites; US-recruiting NCT06593431 (EXPAND, 4 US sites) is the practical oligometastatic radiotherapy contingency if MRI confirms oligoprogression (after ruling out metastatic effusion/leptomeningeal disease).
- **Immediate empiric switch away from maintenance olaparib to cytotoxic chemotherapy**: Overall disease is RECIST 1.1 stable [S17] on biologically validated germline PALB2 p.Trp1038Ter LOH PARP maintenance (PMID:42077604). Switching based on an uncharacterized 9 mm liver focus and cholestasis-confoundable CA 19-9 rise (28 to 56 U/mL) [S18] before liver MRI/ctDNA confirmation risks premature loss of PARP control and severe toxicity given homozygous UGT1A1*28/*28 [S3].
- **ClinVar benign/VUS/unmatched cards (KRAS synonymous 5023410/5023411/5023412, CLDN18 VUS 4654139, ERBIN VUS 4999196/5000136, 3q dup 4682580/5002655, BMPR1A 5042307)**: Benign synonymous KRAS polymorphisms and single-submitter CLDN18/ERBIN VUSs are clinically non-actionable, and 3q duplication / BMPR1A database records are not present in this patient's genomic data [S5].
- **MSH6 c.3261del (p.Phe1088fs) (dMMR / MSI-H claim)**: Single low-BQ (bq=14) F1R2 read (1/210, 0.48% VAF) in a (C)8 homopolymer with 0/198 normal DNA and 0/95 tumor RNA reads; tumor is pMMR intact and MSS (0.4%) [S4, S5].
- **dMMR / MSI-H / POLE-ultramutated phenotype and rationale for off-label pembrolizumab**: Outside research-pipeline dMMR_predicted: true and POLE p.Pro286Arg calls are completely falsified by raw BAM metrics (PMS2 chr7:5977629 G>A has 0 MQ>=60 alt reads vs 14 normal/12 tumor MQ<60 paralog reads; MSH6 c.3261del has 1/210 tumor read at BQ=14 F1R2 in a C8 homopolymer and 0/95 RNA reads; POLE p.Pro286Arg has 0/184 tumor DNA and 0/64 RNA reads) and contradicted by institutional pMMR IHC (all 4 proteins intact), MSS 0.4%, TMB 2.4 mut/Mb, and PD-L1 CPS 1 (doc-path-2024-08 [S4, S6]; clinical_timeline [S5]; PMID:42662135 [S3]).
- **FGFR2-fusion targeted therapy**: FGFR2 is diploid with 0 interchromosomal or >500 kb chimeric fusion fragments and baseline RNA depth 34.2x.
- **NCT04683939 (BNT141 CLDN18.2 trial)**: Verified TERMINATED on ClinicalTrials.gov despite appearing as Recruiting on the outdated Sep 2024 CGP appendix (ctgov:NCT04683939; doc-cgp-2024-09 [S10]).
- **NCT05525286 (SOT102 CLDN18.2 ADC) as an immediately actionable lead**: Listed only on the outdated Sep 2024 CGP report appendix (doc-cgp-2024-09 [S10]) without active verified trial card support, and CLDN18.2 IHC has not yet been performed on archival blocks B1-B6 (doc-path-2024-08 [S8]; donor_qa_8 [S2]).
- **NCT04975516 (Chemo +/- SBRT Oligometastatic PDAC)**: TERMINATED clinical trial; closed to enrollment.
- **NCT05271110 (Surgery for Liver Metastases From PDAC)**: NOT_YET_RECRUITING (0 US sites); unavailable for current enrollment.
- **NCT07976956 (Surgery +/- Liver Metastasis Treatment)**: COMPLETED trial (0 US sites); closed to enrollment.
- **UGT1A1*6 (rs4148323) variant carrier status**: Wild-type G/G (0/286 alt reads at MQ=60); only UGT1A1*28/*28 is present.
- **Premature empiric switch to irinotecan/nal-IRI or second-line chemotherapy**: Latest CT shows overall RECIST 1.1 stable disease with only an indeterminate 9 mm liver focus [S17]; premature escalation would sacrifice validated biallelic PALB2 PARP-inhibitor maintenance (PMID:42077604) and expose a homozygous UGT1A1*28/*28 host with prior Grade 4 neutropenia/Grade 3 diarrhea [S3] to unwarranted toxicity.
- **Premature discontinuation of maintenance olaparib or immediate salvage cytotoxic escalation**: Dec 1, 2026 CT shows RECIST 1.1 stable disease with only a 9 mm indeterminate subcapsular segment VI focus and unchanged mild distal CBD stent sludge that can confound mild CA 19-9 drift (28 to 56) (doc-rad-2026-12 [S3, S4, S6]); premature escalation would forfeit effective PALB2 16p-LOH maintenance and risk severe UGT1A1*28/*28 irinotecan toxicity.
- **Unadjusted concurrent full-dose olaparib 300 mg BID with moderate CYP3A4 inhibitor diltiazem 180 mg daily**: FDA Lynparza Section 7.2 advises avoiding strong or moderate CYP3A inhibitors (FDA olaparib label; FDA diltiazem label); care-team pharmacy/cardiology reconciliation is required rather than continuing unadjusted co-administration.
- **Premature discontinuation of maintenance olaparib without orthogonal progression confirmation**: Germline PALB2 p.Trp1038Ter with confirmed 16p LOH (tumor VAF 60.6%, CN=1,0; clinical_timeline [S5]) strongly supports maintenance PARP inhibition (PMID:42077604 [S6]), while the 9 mm CT lesion is indeterminate (donor_qa_5 [S2]) and mild CA 19-9 drift (28 to 56 U/mL) may reflect cholestatic/ICI inflammation (clinical_timeline [S18]).
