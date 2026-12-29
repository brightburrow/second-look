# Care-Team Clinical Action Brief — amber-cove-cedar

> **Clinical Discussion Notice:** Prepared for physician and multidisciplinary care-team review only. This brief synthesizes verified clinical-record and raw-sequencing findings and does not constitute a medical directive or prescription.

- **Case ID:** `amber-cove-cedar`
- **Governance Mode:** `PRIVATE_CASE`
- **Patient Question:** My latest CT scan was read as stable overall except for a tiny 9 mm spot on my liver that radiologists say is too small to call, while my CA 19-9 drifted up slightly from 28 to 56. I feel mostly well on olaparib and my off-label immunotherapy infusions, though I have been more fatigued and itchy lately. What tests, specialist reviews, safety checks, or backup trial preparations should I discuss with my oncology team now?
- **Snapshot Captured (UTC):** 2026-12-29

---

## Primary Clinical Risk & Lead Caveat

- **Lead Clinical Caveat:** Patients should not adjust pembrolizumab or olaparib independently; however, multi-organ immune-related side effects in a proficient mismatch-repair, microsatellite-stable, low tumor mutational burden tumor with a new dry cough warrant urgent Medical Oncology evaluation for holding off-label pembrolizumab, assessing overlapping pembrolizumab and olaparib pneumonitis risk, and protecting safe olaparib maintenance after resolving the diltiazem ER interaction.
- **Age / Bracket:** unknown
- **Pregnancy / Lactation Status:** unknown
- **Germline Predisposition Hazards:**
  - Germline PALB2 c.3113G>A (p.Trp1038Ter) (pathogenic)
- **Hepatic Status:** Latest hepatic labs: ALP 141 U/L (2026-12-09), GGT 68 U/L (2026-12-09), ALT 44 U/L (2026-12-09), AST 36 U/L (2026-12-09), Total Bilirubin 0.9 mg/dL (2026-12-09).
- **Renal Function (eGFR):** 79 mL/min
- **Baseline QTc:** 412 ms

---

## Verified Clinical Findings & Care-Team Discussion Points

### 1. Archival liver tumor CLDN18.2 (43-14A) and GATA6 IHC on stored 2024 segment IVb blocks (B1/B3-B6) for future trial readiness and subtype review (`HYP_001_ACTION_ARCHIVAL_IHC_CLDN`)

- **Lane:** `LANE4_CONFIRMATORY_ASSAY` | **Epistemic Tier:** `TIER_2_RAW_SEQUENCING` | **Access Tier:** `T3_RECRUITING_TRIAL` | **Evidence Stratum:** `E2_HUMAN_TRIAL_OR_CASE_SIGNAL`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Low-urgency pathology discussion to perform clinical-grade CLDN18.2 (43-14A antibody) and GATA6 protein immunohistochemistry (IHC) on stored 2024 segment IVb liver biopsy blocks (B1/B3-B6) to clarify tumor subtype and support future-line biomarker readiness without a new biopsy. No actively recruiting metastatic pancreatic CLDN18.2-directed trials were verified in the current search window (NCT05525286 [SOT102] is verified terminated on ClinicalTrials.gov as of December 28, 2026), and this test is unrelated to consolidative radiation study NCT06593431 (EXPAND), which has no CLDN18.2 requirement. For near-term backup systemic trial planning if progression is later confirmed, already-confirmed archival Block B2 KRAS p.G12D provides a more immediately actionable target for allele-specific KRAS p.G12D or pan-(K)RAS small-molecule inhibitor trials.
- **Key Caveat:** Subordinate to priority medication-safety and immunotherapy benefit-risk reviews: archival CLDN18.2/GATA6 staining does not guide current olaparib maintenance, is unrelated to radiation trial NCT06593431 (EXPAND), and currently has no verified actively recruiting metastatic pancreatic CLDN18.2 trials (with NCT05525286 confirmed terminated as of December 28, 2026).
- **Confirmatory / Falsification Check:** Clinical-grade CLDN18.2 (43-14A antibody) and GATA6 protein immunohistochemistry (IHC) on stored 2024 segment IVb liver tumor blocks (B1/B3-B6) (sample: `archival_ffpe`; turnaround 10 days; stop rule: CLDN18.2 membranous staining below 75% of tumor cells at moderate-to-strong (2+/3+) intensity, or insufficient archival tumor cellularity, argues against prioritizing CLDN18.2-directed future trial screening and supports focusing backup systemic trial readiness on already-confirmed KRAS p.G12D targets.)
- **Source `[S1]` (`donor_qa_8`, `DONOR_VERIFIED_UPDATE`):** "Has Claudin 18.2 protein IHC testing been performed on archival tissue?"
- **Source `[S2]` (`donor_qa_8`, `DONOR_VERIFIED_UPDATE`):** "Not tested yet, pathology confirmed our 2024 FFPE blocks B1-B6 are still stored."
- **Source `[S4]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Laparoscopic staging biopsy / debulking of residual segment IVb liver focus (FFPE blocks B1-B6 archived; ~35% tumor cellularity in dense desmoplastic stroma; pMMR intact; HER2 IHC 0; PD-L1 CPS 1)."
- **Source `[S5]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Clinical CGP on Block B2: purity 34%, MSS (0.4%), TMB 2.4 mut/Mb, KRAS p.G12D 36.8% (12p CN=4, m=3), TP53 p.R175H 34.1% (17p CN=2,0), SMAD4 homdel, 9p21 CN=1, ERBB2 CN=3, germline PALB2 p.W1038* Normal 49.1% / Tumor 60.6% (16p CN=1,0)."
- **Source `[S4]` (`PMID:41731281`, `BIO_API_GROUNDED`):** "KRAS inhibitors, both allele specific and pan(K)RAS, claudin-targeting biologics, and PRMT5 inhibitors have demonstrated single agent activity in pretreated, biomarker selected PDAC."
- **Source `[S2, S3]` (`PMID:42077604`, `BIO_API_GROUNDED`):** "Kirsten rat sarcoma viral oncogene homolog (KRAS) is the most frequently mutated gene of the RAS family, and KRAS mutations are found in approximately 85%-90% of PDAC. Long considered undruggable due to its molecular structure, the advent of sotorasib and adagrasib has ushered in multiple novel therapeutics targeting the RAS pathway, including mutation-selective, pan-KRAS, and pan-RAS inhibitors."
- **Source `[S3, S4]` (`PMID:41731281`, `BIO_API_GROUNDED`):** "Recent breakthroughs in targeting tumors with homologous repair deficiency, KRASG12C mutations, rare gene fusions, and other molecular abnormalities have improved outcomes in subsets of patients. KRAS inhibitors, both allele specific and pan(K)RAS, claudin-targeting biologics, and PRMT5 inhibitors have demonstrated single agent activity in pretreated, biomarker selected PDAC."
- **Source `[S1]` (`ctgov:NCT06593431`, `BIO_API_GROUNDED`):** "ClinicalTrials.gov record NCT06593431 (Extending Outcomes for Pancreas Cancer Patients With Nominal Oligometastatic Disease (EXPAND): A Randomized Phase III Trial) has overallStatus RECRUITING with interventions Consolidative Radiation (RADIATION)."

### 2. Clinical germline UGT1A1 (*28/*6) and DPYD pharmacogenomic blood test to confirm research-flagged UGT1A1*28/*28 and evaluate chemotherapy toxicity risk (`HYP_002_ACTION_CLIA_PGX_UGT1A1`)

- **Lane:** `LANE4_CONFIRMATORY_ASSAY` | **Epistemic Tier:** `TIER_2_RAW_SEQUENCING` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E1_GUIDELINE_OR_MISSED_SOC`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Routine blood-based clinical pharmacogenomic panel testing inherited UGT1A1 (*28 and *6) and DPYD variants to determine whether research-sequencing-flagged homozygous UGT1A1*28/*28 is confirmed by clinical-grade (CLIA) testing and to evaluate inherited fluoropyrimidine (5-FU or capecitabine) toxicity risk before any future chemotherapy rechallenge. Confirming UGT1A1 status also clarifies whether reduced inherited bilirubin clearance (Gilbert-type pattern) contributes alongside biliary or hepatic causes to bilirubin changes.
- **Key Caveat:** Homozygous UGT1A1*28/*28 is currently only research-sequencing-flagged pending formal CLIA confirmation and should not be treated as an established clinical genotype until verified; this panel prepares for future-line chemotherapy safety rather than delaying urgent active medication-interaction and immunotherapy reviews.
- **Confirmatory / Falsification Check:** Clinical-grade (CLIA) germline UGT1A1 (*28/*6) and DPYD pharmacogenomic genotyping panel (sample: `clia_pgx`; turnaround 10 days; stop rule: Confirmed germline DPYD decreased-function or no-function variants (activity score below 2.0) support Clinical Pharmacogenetics Implementation Consortium (CPIC) guideline-concordant fluoropyrimidine dose reduction or avoidance for oncology-team consideration, while confirmed homozygous UGT1A1*28/*28 supports irinotecan dose-reduction review if cytotoxic chemotherapy is ever reconsidered.)
- **Source `[S3]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Hospitalized 5 days post-Cycle 2 mFOLFIRINOX for Grade 3 oral mucositis, Grade 3 diarrhea (8-10 stools/day), and Grade 4 neutropenia (ANC 0.3 K/uL); empiric 25% dose reduction of 5-FU and irinotecan for Cycles 3-8."

### 3. Endocrinology consultation for pembrolizumab-related thyroid inflammation, underactive thyroid (hypothyroidism), thyroid-pill absorption planning, and fatigue workup (`HYP_003_ACTION_ENDOCRINOLOGY_THY`)

- **Lane:** `LANE1_SOC_AUDIT` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E1_GUIDELINE_OR_MISSED_SOC`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Endocrinology consultation to evaluate pembrolizumab-associated thyroid inflammation (thyroiditis) that has progressed to overt underactive thyroid function (primary hypothyroidism), guide safe thyroid hormone replacement planning (including dose separation from chronic omeprazole, coordinated with active pancreatic enzyme replacement [Creon] review), and assess overlapping causes of fatigue including thyroid deficiency, morning adrenal cortisol status, anemia, and sedating oral as-needed hydroxyzine.
- **Key Caveat:** Thyroid hormone replacement planning warrants coordination with Medical Oncology and Oncology Clinical Pharmacy to rule out concurrent adrenal insufficiency before starting levothyroxine and to address omeprazole absorption effects without disrupting pancreatic enzyme replacement therapy (Creon).
- **Confirmatory / Falsification Check:** Endocrinology evaluation with repeat thyroid panel (thyroid-stimulating hormone [TSH], free T4) and morning cortisol/adrenocorticotropic hormone (ACTH) assessment (sample: `peripheral_blood_plasma`; turnaround 5 days; stop rule: Persistently elevated TSH above 10 mIU/L, depressed free T4 below the reference range, or low morning cortisol warrants prompt Endocrinology and Medical Oncology evaluation for thyroid and adrenal hormone management alongside immune-checkpoint therapy benefit-risk review.)
- **Source `[S18]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CA 19-9 56 U/mL (up from 28), CEA 2.1, Alk Phos 141, GGT 68, TSH 9.8 mIU/L, Free T4 0.72 ng/dL, Anti-TPO 148 IU/mL, AM Cortisol 12.8, Hgb 11.9 g/dL, Eosinophils 6.4%."
- **Source `[S1]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "What is the current status of the off-label pembrolizumab infusions?"
- **Source `[S2]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "I am on infusion 8 and continuing every 3 weeks."
- **Source `[S4]` (`PMID:42662135`, `BIO_API_GROUNDED`):** "However, rare microsatellite instability-high/mismatch repair-deficient (MSI-H/dMMR) tumors and selected antigen- or human leukocyte antigen (HLA)-defined subgroups support precision immune intervention."
- **Source `[S9]` (`PMID:42662135`, `BIO_API_GROUNDED`):** "This framework supports trial design and disciplined clinical translation rather than empiric immunotherapy in unselected recurrent PDAC."

### 4. Hepatology consultation for bile-flow liver enzyme elevation, bile-duct stent evaluation, elevated eosinophils, and itching co-management (`HYP_005_ACTION_HEPATOLOGY_ONCOLO`)

- **Lane:** `LANE4_CONFIRMATORY_ASSAY` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E1_GUIDELINE_OR_MISSED_SOC`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Hepatology and Gastroenterology consultation to distinguish mechanical bile-duct stent narrowing or blockage from pembrolizumab-related immune liver or bile-duct inflammation (hepatitis or cholangitis) and medication-related liver injury in the setting of bile-flow (cholestatic) liver enzyme elevation, elevated allergy-type white blood cells (eosinophilia), and persistent itching (pruritus), while coordinating safe non-sedating itch relief.
- **Key Caveat:** Bile-duct obstruction from the indwelling distal common bile duct stent can mimic or overlap with immune-related liver inflammation; bilirubin patterns should also be interpreted alongside research-sequencing-flagged homozygous UGT1A1*28/*28 (pending formal CLIA confirmation) rather than assuming a single cause.
- **Confirmatory / Falsification Check:** Hepatology and Gastroenterology consultation integrating fractionated liver labs and liver MRI with specialized bile-duct imaging (MRCP) (sample: `clinical_evaluation`; turnaround 7 days; stop rule: Progressive bile-duct dilation, stent blockage on specialized bile-duct imaging (MRCP), rising direct bilirubin, or liver enzyme elevation reaching Grade 2 or higher (>=3 times upper limit of normal) warrants prompt Hepatology, Gastroenterology, and Medical Oncology evaluation for potential endoscopic bile-duct stent assessment (ERCP) and immune-related hepatitis management.)
- **Source `[S4]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Laparoscopic staging biopsy / debulking of residual segment IVb liver focus (FFPE blocks B1-B6 archived; ~35% tumor cellularity in dense desmoplastic stroma; pMMR intact; HER2 IHC 0; PD-L1 CPS 1)."
- **Source `[S5]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Clinical CGP on Block B2: purity 34%, MSS (0.4%), TMB 2.4 mut/Mb, KRAS p.G12D 36.8% (12p CN=4, m=3), TP53 p.R175H 34.1% (17p CN=2,0), SMAD4 homdel, 9p21 CN=1, ERBB2 CN=3, germline PALB2 p.W1038* Normal 49.1% / Tumor 60.6% (16p CN=1,0)."
- **Source `[S18]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CA 19-9 56 U/mL (up from 28), CEA 2.1, Alk Phos 141, GGT 68, TSH 9.8 mIU/L, Free T4 0.72 ng/dL, Anti-TPO 148 IU/mL, AM Cortisol 12.8, Hgb 11.9 g/dL, Eosinophils 6.4%."
- **Source `[S1]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "What is the current status of the off-label pembrolizumab infusions?"
- **Source `[S2]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "I am on infusion 8 and continuing every 3 weeks."
- **Source `[S3, S4]` (`PMID:42662135`, `BIO_API_GROUNDED`):** "Immune checkpoint blockade has minimal activity in unselected PDAC, and randomized trials have not shown consistent benefit from adding checkpoint inhibitors to chemotherapy. However, rare microsatellite instability-high/mismatch repair-deficient (MSI-H/dMMR) tumors and selected antigen- or human leukocyte antigen (HLA)-defined subgroups support precision immune intervention."
- **Source `[S17]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CT Chest/Abdomen/Pelvis: overall stable disease per RECIST 1.1; clear lungs; one newly visible 9 mm indeterminate subcapsular segment VI liver focus."

### 5. Specialized contrast liver MRI and MRCP to evaluate the 9 mm segment VI spot, bile-flow changes, and bile-duct stent (`HYP_007_ACTION_IMAGING_LIVER_MRI`)

- **Lane:** `LANE4_CONFIRMATORY_ASSAY` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E1_GUIDELINE_OR_MISSED_SOC`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Diagnostic hepatobiliary contrast liver MRI with magnetic resonance cholangiopancreatography (MRCP, specialized bile-duct imaging) for clinician consideration to clarify the indeterminate 9 mm liver segment VI spot noted on the December 1, 2026 CT scan (below the 10 mm standard tumor-measurement [RECIST 1.1] threshold), assess patency of the indwelling distal common bile duct stent as a potential cause of bile-flow (cholestatic) liver enzyme elevation, and document baseline status across the pancreas and prior liver sites (segments VII and IVb).
- **Key Caveat:** Imaging clarification of the 9 mm segment VI spot and bile-duct stent supports Hepatology, Medical Oncology, and Radiation Oncology decision-making, but should be scheduled alongside—not delay—priority medication-interaction and immunotherapy safety reviews.
- **Confirmatory / Falsification Check:** Hepatobiliary contrast liver MRI with specialized bile-duct imaging (MRCP) (sample: `clinical_imaging`; turnaround 7 days; stop rule: Benign characterization of the 9 mm segment VI focus with patent biliary drainage supports routine surveillance without metastasis-directed intervention, whereas confirmed malignant growth (>=10 mm measurable lesion), new metastases, or biliary obstruction warrants prompt multidisciplinary Medical Oncology, Hepatology, and Radiation Oncology review.)
- **Source `[S1]` (`donor_qa_5`, `DONOR_VERIFIED_UPDATE`):** "What did the latest Dec 1, 2026 CT abdomen/pelvis show?"
- **Source `[S2]` (`donor_qa_5`, `DONOR_VERIFIED_UPDATE`):** "Stable overall; one new 9 mm indeterminate subcapsular segment VI liver focus, too small to characterize."
- **Source `[S2]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "I am on infusion 8 and continuing every 3 weeks."
- **Source `[S1]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Diagnosed with oligometastatic PDAC (pancreatic body primary + 2 biopsy-confirmed hepatic metastases, segments IVb and VII); germline PALB2 c.3113G>A (p.Trp1038Ter) confirmed."
- **Source `[S3]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Hospitalized 5 days post-Cycle 2 mFOLFIRINOX for Grade 3 oral mucositis, Grade 3 diarrhea (8-10 stools/day), and Grade 4 neutropenia (ANC 0.3 K/uL); empiric 25% dose reduction of 5-FU and irinotecan for Cycles 3-8."
- **Source `[S5]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Clinical CGP on Block B2: purity 34%, MSS (0.4%), TMB 2.4 mut/Mb, KRAS p.G12D 36.8% (12p CN=4, m=3), TP53 p.R175H 34.1% (17p CN=2,0), SMAD4 homdel, 9p21 CN=1, ERBB2 CN=3, germline PALB2 p.W1038* Normal 49.1% / Tumor 60.6% (16p CN=1,0)."
- **Source `[S18]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CA 19-9 56 U/mL (up from 28), CEA 2.1, Alk Phos 141, GGT 68, TSH 9.8 mIU/L, Free T4 0.72 ng/dL, Anti-TPO 148 IU/mL, AM Cortisol 12.8, Hgb 11.9 g/dL, Eosinophils 6.4%."
- **Source `[S6]` (`PMID:42077604`, `BIO_API_GROUNDED`):** "For patients with metastatic disease carrying a germline BRCA1/2 or PALB2 pathogenic variant, PARP inhibitors remain an option as maintenance treatment after achieving at least stable disease with platinum-based chemotherapy."
- **Source `[S2]` (`PMID:40741546`, `BIO_API_GROUNDED`):** "Conventional chemotherapy offers limited survival benefits, prompting exploration of novel treatment strategies, including metastasis-directed therapies (MDT) for oligometastatic PDAC, characterized by a limited number of metastatic lesions."
- **Source `[S5]` (`PMID:40741546`, `BIO_API_GROUNDED`):** "She subsequently underwent a multimodal non-surgical treatment sequence involving percutaneous microwave ablation (MWA) for hepatic metastases and stereotactic body radiotherapy (SBRT) to the primary pancreatic tumor, achieving complete radiologic resolution of all lesions."
- **Source `[S2]` (`PMID:39078424`, `BIO_API_GROUNDED`):** "Maintenance therapy with olaparib after chemotherapy including a platinum-based regimen, which inhibits the poly ADP-ribose polymerase (PARP) involved in DNA repair, was approved for UR-M PDAC with positive BRCA mutations."
- **Source `[S7]` (`PMID:39078424`, `BIO_API_GROUNDED`):** "Since staging laparoscopy after chemotherapy proved that the liver metastasis had disappeared, laparoscopic distal pancreatectomy was performed, and curative resection was completed."
- **Source `[S17]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CT Chest/Abdomen/Pelvis: overall stable disease per RECIST 1.1; clear lungs; one newly visible 9 mm indeterminate subcapsular segment VI liver focus."
- **Source `[S1]` (`ctgov:NCT06593431`, `BIO_API_GROUNDED`):** "ClinicalTrials.gov record NCT06593431 (Extending Outcomes for Pancreas Cancer Patients With Nominal Oligometastatic Disease (EXPAND): A Randomized Phase III Trial) has overallStatus RECRUITING with interventions Consolidative Radiation (RADIATION)."

### 6. Circulating tumor DNA blood test for KRAS p.G12D tracking, PALB2 resistance screening, and backup KRAS p.G12D / pan-(K)RAS inhibitor trial readiness (`HYP_008_ACTION_LIQUID_BIOPSY_CTD`)

- **Lane:** `LANE1_SOC_AUDIT` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E2_HUMAN_TRIAL_OR_CASE_SIGNAL`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Blood-based circulating tumor DNA next-generation sequencing to track KRAS p.G12D molecular trends and screen for secondary PALB2 reversion mutations (which can restore DNA repair and signal emerging olaparib resistance), paired with contingency future-line systemic trial readiness for allele-specific KRAS p.G12D and pan-(K)RAS small-molecule inhibitor clinical trials. Recent 2026 pancreatic cancer reviews (PMID:41731281, PMID:42077604) identify KRAS p.G12D and pan-(K)RAS small-molecule inhibitors as active single-agent therapies in pretreated disease, directly matching the patient's already-confirmed archival Block B2 clonal, mutant-allele-amplified KRAS p.G12D mutation (c.35G>A; variant allele frequency 36.8% at 34% tumor purity; chromosome 12p copy number 4, 3 mutant copies)—an HLA-agnostic backup option while no actively recruiting metastatic CLDN18.2 trials are verified in the current search window.
- **Key Caveat:** Subordinate to priority medication-interaction and immunotherapy safety reviews: blood tumor DNA testing and KRAS p.G12D or pan-(K)RAS small-molecule inhibitor trial planning are strictly contingency measures for confirmed progression—not reasons to alter effective olaparib maintenance prematurely—and future-line trial eligibility would require resolved immune-related side effects, adequate liver function, and appropriate diltiazem ER (CYP3A4 inhibitor) and olaparib washout.
- **Confirmatory / Falsification Check:** Clinical-grade circulating tumor DNA next-generation sequencing panel covering KRAS p.G12D kinetics and PALB2 reversion mutations, paired with backup systemic trial readiness review (sample: `peripheral_blood_plasma`; turnaround 10 days; stop rule: Undetectable circulating tumor DNA with stable liver MRI supports continuing olaparib maintenance after resolving active safety issues; rising KRAS p.G12D blood tumor DNA (>=0.5% allele fraction or serial doubling) or detection of a PALB2 reversion mutation alongside confirmed radiographic progression warrants Medical Oncology evaluation of backup allele-specific KRAS p.G12D or pan-(K)RAS small-molecule inhibitor clinical trials.)
- **Source `[S5]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Clinical CGP on Block B2: purity 34%, MSS (0.4%), TMB 2.4 mut/Mb, KRAS p.G12D 36.8% (12p CN=4, m=3), TP53 p.R175H 34.1% (17p CN=2,0), SMAD4 homdel, 9p21 CN=1, ERBB2 CN=3, germline PALB2 p.W1038* Normal 49.1% / Tumor 60.6% (16p CN=1,0)."
- **Source `[S17]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CT Chest/Abdomen/Pelvis: overall stable disease per RECIST 1.1; clear lungs; one newly visible 9 mm indeterminate subcapsular segment VI liver focus."
- **Source `[S18]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CA 19-9 56 U/mL (up from 28), CEA 2.1, Alk Phos 141, GGT 68, TSH 9.8 mIU/L, Free T4 0.72 ng/dL, Anti-TPO 148 IU/mL, AM Cortisol 12.8, Hgb 11.9 g/dL, Eosinophils 6.4%."
- **Source `[S5]` (`PMID:42662135`, `BIO_API_GROUNDED`):** "This Mini Review evaluates biomarkers for immunotherapy and adoptive cell therapy, including ctDNA kinetics, tumor mutational burden, KRAS and neoantigen profiles, antigen presentation and target-antigen density, effector immune state, myeloid and fibroblast-mediated suppression, and spatial immune exclusion."
- **Source `[S2]` (`PMID:42077604`, `BIO_API_GROUNDED`):** "Kirsten rat sarcoma viral oncogene homolog (KRAS) is the most frequently mutated gene of the RAS family, and KRAS mutations are found in approximately 85%-90% of PDAC."
- **Source `[S6]` (`PMID:42077604`, `BIO_API_GROUNDED`):** "For patients with metastatic disease carrying a germline BRCA1/2 or PALB2 pathogenic variant, PARP inhibitors remain an option as maintenance treatment after achieving at least stable disease with platinum-based chemotherapy."
- **Source `[S2]` (`donor_qa_5`, `DONOR_VERIFIED_UPDATE`):** "Stable overall; one new 9 mm indeterminate subcapsular segment VI liver focus, too small to characterize."
- **Source `[S3]` (`doc-rad-2026-12`, `CLINICAL_RECORD`):** "One newly visible 9 mm hypoattenuating focus in subcapsular segment VI, indeterminate / too small to characterize on portal-venous CT (differential includes early metastasis, focal biliary micro-inflammation/cholangitis, or immune-related pseudoprogression)."
- **Source `[S4]` (`doc-rad-2026-12`, `CLINICAL_RECORD`):** "Mild non-obstructive intrahepatic biliary prominence (unchanged mild distal CBD stent sludge, no frank dilatation)."
- **Source `[S6]` (`doc-rad-2026-12`, `CLINICAL_RECORD`):** "Impression: Overall stable disease per RECIST 1.1; 9 mm indeterminate segment VI hepatic focus."
- **Source `[S4]` (`doc-cgp-2024-09`, `CLINICAL_RECORD`):** "Somatic Variants Reported:
- KRAS NM_004985.5:c.35G>A (p.Gly12Asp) — VAF 36.8% (Pathogenic; 12p mutant-allele copy-number gain, CN=4, m=3)."
- **Source `[S5]` (`doc-cgp-2024-09`, `CLINICAL_RECORD`):** "- TP53 NM_000546.6:c.524G>A (p.Arg175His) — VAF 34.1% (Pathogenic; 17p copy-neutral LOH, CN=2,0)."
- **Source `[S9]` (`doc-cgp-2024-09`, `CLINICAL_RECORD`):** "Germline Variants Reported:
- PALB2 NM_024675.4:c.3113G>A (p.Trp1038Ter) — Pathogenic (Normal VAF 49.1%, Tumor VAF 60.6% consistent with tumor 16p LOH CN=1,0)."
- **Source `[S3]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Hospitalized 5 days post-Cycle 2 mFOLFIRINOX for Grade 3 oral mucositis, Grade 3 diarrhea (8-10 stools/day), and Grade 4 neutropenia (ANC 0.3 K/uL); empiric 25% dose reduction of 5-FU and irinotecan for Cycles 3-8."

### 7. Oncodermatology consultation for pembrolizumab-related moderate skin rash, itching (hydroxyzine review), and elevated eosinophils (`HYP_009_ACTION_ONCO_DERMATOLOGY_`)

- **Lane:** `LANE1_SOC_AUDIT` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E1_GUIDELINE_OR_MISSED_SOC`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Oncodermatology consultation to evaluate the pembrolizumab-associated moderate (Grade 2) skin rash, persistent itching (pruritus), and elevated allergy-type white blood cells (eosinophilia), examine for warning signs of severe systemic drug reactions such as Drug Reaction with Eosinophilia and Systemic Symptoms (DRESS), and coordinate targeted topical or non-sedating itch relief so oral as-needed hydroxyzine 25 mg (which adds drowsiness, drying side effects, and heart-rhythm QTc risk) can be reassessed with the oncology team.
- **Key Caveat:** Skin rash accompanied by elevated eosinophils and liver enzyme changes warrants timely Oncodermatology and Medical Oncology coordination to screen for severe systemic drug reactions (DRESS) and align skin care with the overarching pembrolizumab benefit-risk review.
- **Confirmatory / Falsification Check:** Oncodermatology full skin examination (body surface area percentage, mucosal check, and blistering assessment) integrated with blood eosinophil count and liver panel (sample: `clinical_evaluation`; turnaround 7 days; stop rule: Rash expanding beyond 30% body surface area (BSA), skin blistering or mucosal sores, fever, lymph-node swelling, or worsening eosinophilia with hepatic injury warrants urgent Oncodermatology and Medical Oncology evaluation for severe drug rash (including DRESS), holding immunotherapy, and guideline-concordant systemic treatment.)
- **Source `[S18]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CA 19-9 56 U/mL (up from 28), CEA 2.1, Alk Phos 141, GGT 68, TSH 9.8 mIU/L, Free T4 0.72 ng/dL, Anti-TPO 148 IU/mL, AM Cortisol 12.8, Hgb 11.9 g/dL, Eosinophils 6.4%."
- **Source `[S1]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "What is the current status of the off-label pembrolizumab infusions?"
- **Source `[S2]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "I am on infusion 8 and continuing every 3 weeks."
- **Source `[S1]` (`PMID:42662135`, `BIO_API_GROUNDED`):** "Recurrent pancreatic ductal adenocarcinoma (PDAC) includes circulating tumor DNA (ctDNA)-defined molecular residual disease (MRD), isolated or oligometastatic relapse, disseminated measurable recurrence, and heavily pretreated refractory disease."

### 8. Priority medication safety review by an Oncology Clinical Pharmacist for diltiazem ER-olaparib interaction, olaparib blood-count and lung safety, hydroxyzine, omeprazole with Creon, and Vitamin B12 (`HYP_010_ACTION_PHARMACIST_MEDICA`)

- **Lane:** `LANE4_CONFIRMATORY_ASSAY` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E1_GUIDELINE_OR_MISSED_SOC`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Time-sensitive Oncology Clinical Pharmacist medication review covering four active safety issues: (1) moderate liver enzyme (CYP3A4) inhibition from diltiazem ER (started October 14, 2026), which can raise olaparib to potentially excessive levels—increasing low blood count (bone marrow suppression) risk and adding an overlapping potential cause alongside pembrolizumab for drug-induced lung inflammation (FDA Lynparza Section 5.2 fatal pneumonitis warning) behind the Infusion 7 dry cough, while noting the December 1, 2026 chest CT finding of clear lungs as reassuring baseline context; (2) FDA Lynparza Section 5.1 warning for secondary blood-cell disorders (myelodysplastic syndrome or acute myeloid leukemia, MDS/AML) and recommended monthly complete blood count (CBC) monitoring after >27 months of post-platinum (mFOLFIRINOX) olaparib maintenance, given only 1 full blood count recorded in 2026 and a February 2026 macrocytic anemia nadir (hemoglobin 9.4 g/dL, mean corpuscular volume 104 fL); (3) oral as-needed hydroxyzine 25 mg drowsiness, drying (anticholinergic) effects, and heart-rhythm (QTc interval) arrhythmia risk; and (4) chronic omeprazole necessity, Vitamin B12 testing, levothyroxine timing, and co-review of active pancreatic enzyme replacement (Creon 36,000 units with meals), whose effectiveness can be affected by stomach acidity.
- **Key Caveat:** Do not stop or adjust olaparib, the blood-pressure medication (diltiazem ER), hydroxyzine, omeprazole, Creon, or Vitamin B12 before oncology and pharmacist review. Because diltiazem ER (Cardizem CD 180 mg once daily, prescribed for high blood pressure) is a moderate CYP3A4 inhibitor that can raise olaparib levels and increase blood-count or lung toxicity risk, Medical Oncology, primary care, and an Oncology Clinical Pharmacist should coordinate whether to switch to a non-interacting blood-pressure therapy or adjust olaparib dosing, while reviewing hydroxyzine sedation risk and omeprazole co-use with Creon and Vitamin B12.
- **Confirmatory / Falsification Check:** Oncology Clinical Pharmacist comprehensive medication reconciliation paired with complete blood count (CBC) with differential, Vitamin B12/folate, and baseline electrocardiogram (ECG) for heart-rhythm (QTc) review (sample: `clinical_evaluation`; turnaround 2 days; stop rule: Confirmed co-administration of moderate liver enzyme (CYP3A4) inhibitor diltiazem ER with full-dose olaparib warrants urgent prescribing-team evaluation for switching to a non-CYP3A4-inhibiting cardiac alternative or applying FDA-labeled olaparib dose adjustment; persistent unexplained cytopenias or elevated red-cell size (hemoglobin below 10 g/dL or mean corpuscular volume above 100 fL despite normal B12/folate) warrants prompt hematology evaluation for secondary blood-cell disorders (MDS/AML) per FDA Lynparza Section 5.1, and heart-rhythm interval (QTc) above 470-500 ms warrants clinician reassessment of hydroxyzine.)
- **Source `[S1]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Diagnosed with oligometastatic PDAC (pancreatic body primary + 2 biopsy-confirmed hepatic metastases, segments IVb and VII); germline PALB2 c.3113G>A (p.Trp1038Ter) confirmed."
- **Source `[S5]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Clinical CGP on Block B2: purity 34%, MSS (0.4%), TMB 2.4 mut/Mb, KRAS p.G12D 36.8% (12p CN=4, m=3), TP53 p.R175H 34.1% (17p CN=2,0), SMAD4 homdel, 9p21 CN=1, ERBB2 CN=3, germline PALB2 p.W1038* Normal 49.1% / Tumor 60.6% (16p CN=1,0)."
- **Source `[S12]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Primary care started diltiazem ER (Cardizem CD) 180 mg PO daily for BP 148/92 mmHg (not yet reviewed with oncology pharmacist)."
- **Source `[S6]` (`PMID:42077604`, `BIO_API_GROUNDED`):** "For patients with metastatic disease carrying a germline BRCA1/2 or PALB2 pathogenic variant, PARP inhibitors remain an option as maintenance treatment after achieving at least stable disease with platinum-based chemotherapy."
- **Source `[S18]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CA 19-9 56 U/mL (up from 28), CEA 2.1, Alk Phos 141, GGT 68, TSH 9.8 mIU/L, Free T4 0.72 ng/dL, Anti-TPO 148 IU/mL, AM Cortisol 12.8, Hgb 11.9 g/dL, Eosinophils 6.4%."
- **Source `[S16]` (`clinical_timeline`, `CLINICAL_RECORD`):** "12-lead ECG normal sinus rhythm 74 bpm, QTc 412 ms, normal T-wave morphology; Hospital Lab B stat plasma K+ 4.2 mmol/L (hemolysis 0)."

### 9. Consolidated liver, bile-flow, immune hepatitis, and complete blood count panel with direct and indirect bilirubin (`HYP_011_CHOLESTATIC_AND_IMMUNE_M`)

- **Lane:** `LANE4_CONFIRMATORY_ASSAY` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E1_GUIDELINE_OR_MISSED_SOC`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Single consolidated blood draw measuring liver enzymes, bile-flow (cholestatic) markers, fractionated (direct and indirect) bilirubin, viral and immune-hepatitis screening labs, and a complete blood count (CBC) with differential (eosinophils, white blood cells, neutrophils, hemoglobin, mean corpuscular volume, and platelets). Combining these labs helps distinguish bile-duct stent obstruction from immune-related liver inflammation or inherited unconjugated bilirubin patterns while fulfilling overdue monthly complete blood count monitoring recommended during long-term olaparib therapy.
- **Key Caveat:** Indirect bilirubin elevation may partly reflect research-sequencing-flagged homozygous UGT1A1*28/*28 (pending formal CLIA confirmation) rather than acute liver injury alone, whereas rising direct bilirubin or bile-flow enzymes warrants prompt evaluation for biliary stent obstruction alongside immune-related hepatitis.
- **Confirmatory / Falsification Check:** Consolidated hepatic panel (liver transaminases [AST, ALT], alkaline phosphatase, GGT, fractionated direct/indirect bilirubin, clotting time [INR], albumin), viral/autoimmune hepatitis screening as clinically indicated, and complete blood count (CBC) with differential (sample: `peripheral_blood_plasma`; turnaround 3 days; stop rule: Liver enzymes or alkaline phosphatase rising to Grade 2 or higher (>=3 times upper limit of normal), rising direct bilirubin (>1.5 times upper limit of normal), worsening eosinophilia, or new low blood counts on complete blood count warrants prompt Medical Oncology and Hepatology evaluation for immune-related hepatitis workup, endoscopic biliary assessment, and hematologic safety review.)
- **Source `[S18]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CA 19-9 56 U/mL (up from 28), CEA 2.1, Alk Phos 141, GGT 68, TSH 9.8 mIU/L, Free T4 0.72 ng/dL, Anti-TPO 148 IU/mL, AM Cortisol 12.8, Hgb 11.9 g/dL, Eosinophils 6.4%."
- **Source `[S2]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "I am on infusion 8 and continuing every 3 weeks."

### 10. Priority Medical Oncology benefit-risk review of continuing off-label pembrolizumab given low-likelihood immunotherapy biomarkers, multi-organ immune side effects, and overlapping pembrolizumab/olaparib lung and blood-count safety (`HYP_013_PEMBROLIZUMAB`)

- **Lane:** `LANE1_SOC_AUDIT` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T1_ON_LABEL_SOC` | **Evidence Stratum:** `E1_GUIDELINE_OR_MISSED_SOC`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Time-sensitive multidisciplinary Medical Oncology benefit-risk reassessment of off-label pembrolizumab—not a recommendation to continue it—given discordant clinical biomarkers (proficient mismatch repair [pMMR], microsatellite-stable [MSS], low tumor mutational burden [TMB-low], and low PD-L1 expression [combined positive score 1], with manual review confirming that an earlier automated sequencing flag for mismatch-repair deficiency reflected technical sequencing artifacts rather than true mismatch-repair or POLE mutations) alongside multi-organ immune-related side effects (thyroid inflammation with overt hypothyroidism, moderate rash with eosinophilia, bile-flow liver enzyme elevation, and an Infusion 7 dry cough). Because the dry cough emerged shortly after starting moderate liver enzyme (CYP3A4) inhibitor diltiazem ER on October 14, 2026, respiratory evaluation warrants considering overlapping drug-induced lung inflammation (pneumonitis) from both pembrolizumab and elevated olaparib exposure (FDA Lynparza Section 5.2 warning), noting the December 1, 2026 chest CT finding of clear lungs as reassuring baseline context rather than excluding evolving toxicity. Ongoing maintenance planning for olaparib (>27 months post-mFOLFIRINOX) also warrants FDA Lynparza Section 5.1 monthly complete blood count (CBC) surveillance for secondary blood-cell disorders (MDS/AML), given prior February 2026 macrocytic anemia (hemoglobin 9.4 g/dL, mean corpuscular volume 104 fL) and only 1 full blood count recorded in 2026, coordinated with pharmacist review of diltiazem ER, omeprazole, and active pancrelipase (Creon).
- **Key Caveat:** Patients should not adjust pembrolizumab or olaparib independently; however, multi-organ immune-related side effects in a proficient mismatch-repair, microsatellite-stable, low tumor mutational burden tumor with a new dry cough warrant urgent Medical Oncology evaluation for holding off-label pembrolizumab, assessing overlapping pembrolizumab and olaparib pneumonitis risk, and protecting safe olaparib maintenance after resolving the diltiazem ER interaction.
- **Confirmatory / Falsification Check:** Multidisciplinary Medical Oncology benefit-risk review integrating clinical proficient mismatch-repair, microsatellite-stable, low tumor mutational burden pathology, respiratory symptom and oxygen-saturation check, monthly complete blood count (CBC) with differential, and multi-organ immune-toxicity labs (sample: `clinical_evaluation`; turnaround 3 days; stop rule: Persistent or worsening dry cough, new shortness of breath, resting oxygen saturation below 94%, or Grade 2 or higher multi-organ immune toxicity (hepatic, dermatologic, or endocrine) warrants urgent Medical Oncology evaluation for holding off-label pembrolizumab, assessing both pembrolizumab and olaparib-associated pneumonitis (FDA Lynparza Section 5.2), and initiating guideline-concordant immune-toxicity workup while coordinating monthly complete blood count surveillance (FDA Section 5.1).)
- **Source `[S4]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Laparoscopic staging biopsy / debulking of residual segment IVb liver focus (FFPE blocks B1-B6 archived; ~35% tumor cellularity in dense desmoplastic stroma; pMMR intact; HER2 IHC 0; PD-L1 CPS 1)."
- **Source `[S5]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Clinical CGP on Block B2: purity 34%, MSS (0.4%), TMB 2.4 mut/Mb, KRAS p.G12D 36.8% (12p CN=4, m=3), TP53 p.R175H 34.1% (17p CN=2,0), SMAD4 homdel, 9p21 CN=1, ERBB2 CN=3, germline PALB2 p.W1038* Normal 49.1% / Tumor 60.6% (16p CN=1,0)."
- **Source `[S18]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CA 19-9 56 U/mL (up from 28), CEA 2.1, Alk Phos 141, GGT 68, TSH 9.8 mIU/L, Free T4 0.72 ng/dL, Anti-TPO 148 IU/mL, AM Cortisol 12.8, Hgb 11.9 g/dL, Eosinophils 6.4%."
- **Source `[S1]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "What is the current status of the off-label pembrolizumab infusions?"
- **Source `[S2]` (`donor_qa_6`, `DONOR_VERIFIED_UPDATE`):** "I am on infusion 8 and continuing every 3 weeks."
- **Source `[S3, S4]` (`PMID:42662135`, `BIO_API_GROUNDED`):** "Immune checkpoint blockade has minimal activity in unselected PDAC, and randomized trials have not shown consistent benefit from adding checkpoint inhibitors to chemotherapy. However, rare microsatellite instability-high/mismatch repair-deficient (MSI-H/dMMR) tumors and selected antigen- or human leukocyte antigen (HLA)-defined subgroups support precision immune intervention."

### 11. Contingency Radiation Oncology consultation for limited-site (oligometastatic) radiation therapy and NCT06593431 (EXPAND) eligibility review (`HYP_014_TRIAL_NCT06593431`)

- **Lane:** `LANE1_SOC_AUDIT` | **Epistemic Tier:** `TIER_1_CLINICAL_RECORD` | **Access Tier:** `T3_RECRUITING_TRIAL` | **Evidence Stratum:** `E2_HUMAN_TRIAL_OR_CASE_SIGNAL`
- **Model Convergence:** Single-family (gemini)
- **Clinical Summary:** Contingency Radiation Oncology consultation—only if diagnostic liver MRI confirms true limited-site (oligometastatic) disease—to evaluate feasibility of metastasis-directed radiation therapy (MDT) and screen patient-specific eligibility for NCT06593431 (EXPAND). Vetting for EXPAND involves five checks: (1) formal Radiation Oncology and Medical Oncology hold-and-washout planning for olaparib because PARP inhibitors strongly sensitize normal liver and bowel tissue to radiation; (2) anatomical feasibility of treating all active sites including the intact pancreatic body primary adjacent to an indwelling distal common bile duct stent plus prior liver segment VII and IVb sites (not only the 9 mm segment VI spot); (3) EXPAND's explicit note that rising CA 19-9 may warrant diagnostic laparoscopy to rule out hidden peritoneal spread; (4) adequate liver function and resolution of active immune-related side effects within 4 weeks; and (5) confirmation of undocumented patient age (>=18 years) and pregnancy/contraception status. If systemic rather than limited-site progression occurs, backup systemic trial discussions focus on allele-specific KRAS p.G12D or pan-(K)RAS small-molecule inhibitor trials.
- **Key Caveat:** Contingency planning only: do not start radiation therapy until contrast liver MRI confirms whether the 9 mm segment VI spot is active cancer. NCT06593431 (EXPAND) is only an option if imaging confirms between 1 and 5 distant metastatic lesions and Radiation Oncology determines treatment is safe near the bile duct and liver. Separately, the PULSAR study (NCT07269626) does not apply here and is not a progression-salvage option: it is only open in South Korea (no US sites), enrolls patients right after initial first-line chemotherapy without disease progression, and does not fit a 9 mm unconfirmed spot or current maintenance therapy.
- **Confirmatory / Falsification Check:** Radiation Oncology and Medical Oncology feasibility and NCT06593431 (EXPAND) eligibility review integrating liver MRI with specialized bile-duct imaging (MRCP), liver function and immune-related side-effect status, CA 19-9 trend, and olaparib washout planning (sample: `clinical_evaluation`; turnaround 14 days; stop rule: Staging imaging via contrast liver MRI and MRCP showing more than 5 distant metastatic lesions (or zero confirmed distant metastatic lesions, such as a benign or inflammatory 9 mm segment VI spot) excludes NCT06593431 (EXPAND), which requires 1 to 5 distant metastatic lesions, and rules out limited-site oligometastatic radiation therapy; severe hepatic decompensation or unsafe lesion proximity to critical bile-duct or gastrointestinal structures likewise precludes ablative radiation.)
- **Source `[S1]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Diagnosed with oligometastatic PDAC (pancreatic body primary + 2 biopsy-confirmed hepatic metastases, segments IVb and VII); germline PALB2 c.3113G>A (p.Trp1038Ter) confirmed."
- **Source `[S17]` (`clinical_timeline`, `CLINICAL_RECORD`):** "CT Chest/Abdomen/Pelvis: overall stable disease per RECIST 1.1; clear lungs; one newly visible 9 mm indeterminate subcapsular segment VI liver focus."
- **Source `[S1]` (`donor_qa_5`, `DONOR_VERIFIED_UPDATE`):** "What did the latest Dec 1, 2026 CT abdomen/pelvis show?"
- **Source `[S2]` (`donor_qa_5`, `DONOR_VERIFIED_UPDATE`):** "Stable overall; one new 9 mm indeterminate subcapsular segment VI liver focus, too small to characterize."
- **Source `[S2]` (`PMID:40741546`, `BIO_API_GROUNDED`):** "Conventional chemotherapy offers limited survival benefits, prompting exploration of novel treatment strategies, including metastasis-directed therapies (MDT) for oligometastatic PDAC, characterized by a limited number of metastatic lesions."
- **Source `[S3]` (`PMID:40741546`, `BIO_API_GROUNDED`):** "We describe a 74-year-old woman with KRAS G12D-mutated PDAC and 5 liver metastases, exceeding typical oligometastatic criteria (≤3 lesions)."
- **Source `[S5]` (`PMID:40741546`, `BIO_API_GROUNDED`):** "She subsequently underwent a multimodal non-surgical treatment sequence involving percutaneous microwave ablation (MWA) for hepatic metastases and stereotactic body radiotherapy (SBRT) to the primary pancreatic tumor, achieving complete radiologic resolution of all lesions."
- **Source `[S9]` (`PMID:39078424`, `BIO_API_GROUNDED`):** "CONCLUSION: We report a case of PDAC with liver metastasis and BRCA mutation-positivity who underwent conversion surgery and achieved long-term survival after irinotecan-based chemotherapy followed by maintenance therapy with olaparib."
- **Source `[S7]` (`PMID:33981756`, `BIO_API_GROUNDED`):** "However, treatment by FOLFIRINOX led to a stable disease for 27 months after resection and was followed by atypical liver resection of multiple segments."
- **Source `[S4]` (`clinical_timeline`, `CLINICAL_RECORD`):** "Laparoscopic staging biopsy / debulking of residual segment IVb liver focus (FFPE blocks B1-B6 archived; ~35% tumor cellularity in dense desmoplastic stroma; pMMR intact; HER2 IHC 0; PD-L1 CPS 1)."
- **Source `[S1, S2]` (`ctgov:NCT06593431`, `BIO_API_GROUNDED`):** "ClinicalTrials.gov record NCT06593431 (Extending Outcomes for Pancreas Cancer Patients With Nominal Oligometastatic Disease (EXPAND): A Randomized Phase III Trial) has overallStatus RECRUITING with interventions Consolidative Radiation (RADIATION). Eligibility excerpt: Inclusion Criteria: Age 18."
- **Source `[S1, S2]` (`PMID:39078424`, `BIO_API_GROUNDED`):** "BACKGROUND: With recent dramatic developments in chemotherapy, attempts to incorporate surgery into the multidisciplinary treatment of unresectable pancreatic ductal adenocarcinoma with metastasis (UR-M PDAC) have emerged. Maintenance therapy with olaparib after chemotherapy including a platinum-based regimen, which inhibits the poly ADP-ribose polymerase (PARP) involved in DNA repair, was approved for UR-M PDAC with positive BRCA mutations."


---

## Medication Timeline

| Medication | Dose & Schedule | Status | Start Date | Hold Dates | Restart Dates | Notes |
|---|---|---|---|---|---|---|
| Vitamin B12 & Folic acid | 1,000 mcg PO daily & Folic acid 1 mg PO daily | ACTIVE | 2026-03-01 | None | None | Clinical record |
| diltiazem | 180 mg PO once daily | ACTIVE | 2026-10-14 | None | None | started Oct 14, 2026 by primary care for BP 148/92 mmHg |
| hydroxyzine | 25 mg PO PRN itching | ACTIVE | 2026-09-01 | None | None | Clinical record |
| olaparib | 300 mg PO BID | ACTIVE | 2024-09-01 | None | None | Clinical treatment record |
| omeprazole | 20 mg PO once daily | ACTIVE | 2022-01-01 | None | None | chronic GERD, since 2022 |
| pancrelipase | 36,000 units PO with meals | ACTIVE | Not recorded | None | None | Clinical record |
| pembrolizumab | 200 mg IV q3w | ACTIVE | 2026-06-01 | None | None | started Jun 2026; infusion 8 Nov 18, 2026; Clinical treatment record |


---

## Longitudinal Laboratory Audit & Analytical Offset Check

### ALP (U/L) — 1 merged series

- **Full-year 2025 ALP:** 92–92 U/L (n=1; all normal: Yes)
- **Full-year 2026 ALP:** 98–141 U/L (n=5; all normal: No)
- **Sub-window Aug-Dec 2026 ALP:** 118–141 U/L (n=3; all normal: No)
- **Sub-window Jan-Jul 2026 ALP:** 98–104 U/L (n=2; all normal: Yes)
- **Sub-window All time ALP:** 92–141 U/L (n=6; all normal: No)
- **Sub-window On treatment ALP:** 92–141 U/L (n=6; all normal: No)

### ALT (U/L) — 1 merged series

- **Full-year 2025 ALT:** 24–24 U/L (n=1; all normal: Yes)
- **Full-year 2026 ALT:** 28–48 U/L (n=5; all normal: No)
- **Sub-window Aug-Dec 2026 ALT:** 42–48 U/L (n=3; all normal: No)
- **Sub-window Jan-Jul 2026 ALT:** 28–31 U/L (n=2; all normal: Yes)
- **Sub-window All time ALT:** 24–48 U/L (n=6; all normal: No)
- **Sub-window On treatment ALT:** 24–48 U/L (n=6; all normal: No)

### AM Cortisol (ug/dL) — 1 merged series

- **Full-year 2026 AM Cortisol:** 12.8–13.4 ug/dL (n=2; all normal: Yes)
- **Sub-window Aug-Dec 2026 AM Cortisol:** 12.8–12.8 ug/dL (n=1; all normal: Yes)
- **Sub-window Jan-Jul 2026 AM Cortisol:** 13.4–13.4 ug/dL (n=1; all normal: Yes)
- **Sub-window On treatment AM Cortisol:** 12.8–13.4 ug/dL (n=2; all normal: Yes)

### ANC (/uL) — 1 merged series

- **Full-year 2026 ANC:** 2900–2900 /uL (n=1; all normal: Yes)
- **Sub-window On treatment ANC:** 2900–2900 /uL (n=1; all normal: Yes)

### AST (U/L) — 1 merged series

- **Full-year 2025 AST:** 22–22 U/L (n=1; all normal: Yes)
- **Full-year 2026 AST:** 25–38 U/L (n=5; all normal: Yes)
- **Sub-window Aug-Dec 2026 AST:** 34–38 U/L (n=3; all normal: Yes)
- **Sub-window Jan-Jul 2026 AST:** 25–26 U/L (n=2; all normal: Yes)
- **Sub-window All time AST:** 22–38 U/L (n=6; all normal: Yes)
- **Sub-window On treatment AST:** 22–38 U/L (n=6; all normal: Yes)

### Anti-TPO Ab (IU/mL) — 1 merged series

- **Full-year 2026 Anti-TPO Ab:** 148–148 IU/mL (n=1; all normal: No)
- **Sub-window On treatment Anti-TPO Ab:** 148–148 IU/mL (n=1; all normal: No)

### CA 19-9 (U/mL) — 1 merged series

- **Full-year 2025 CA 19-9:** 26–26 U/mL (n=1; all normal: Yes)
- **Full-year 2026 CA 19-9:** 28–56 U/mL (n=5; all normal: No)
- **Sub-window Aug-Dec 2026 CA 19-9:** 33–56 U/mL (n=3; all normal: No)
- **Sub-window Jan-Jul 2026 CA 19-9:** 28–29 U/mL (n=2; all normal: Yes)
- **Sub-window All time CA 19-9:** 26–56 U/mL (n=6; all normal: No)
- **Sub-window On treatment CA 19-9:** 26–56 U/mL (n=6; all normal: No)

### CEA (ng/mL) — 1 merged series

- **Full-year 2025 CEA:** 2–2 ng/mL (n=1; all normal: Yes)
- **Full-year 2026 CEA:** 1.9–2.2 ng/mL (n=5; all normal: Yes)
- **Sub-window Aug-Dec 2026 CEA:** 2–2.2 ng/mL (n=3; all normal: Yes)
- **Sub-window Jan-Jul 2026 CEA:** 1.9–2.1 ng/mL (n=2; all normal: Yes)
- **Sub-window All time CEA:** 1.9–2.2 ng/mL (n=6; all normal: Yes)
- **Sub-window On treatment CEA:** 1.9–2.2 ng/mL (n=6; all normal: Yes)

### Creatinine (mg/dL) — 1 merged series

- **Full-year 2026 Creatinine:** 0.82–0.89 mg/dL (n=9; all normal: Yes)
- **Sub-window Aug-Dec 2026 Creatinine:** 0.86–0.89 mg/dL (n=5; all normal: Yes)
- **Sub-window Jan-Jul 2026 Creatinine:** 0.82–0.86 mg/dL (n=4; all normal: Yes)
- **Sub-window On treatment Creatinine:** 0.82–0.89 mg/dL (n=9; all normal: Yes)

### Eosinophils (%) — 1 merged series

- **Full-year 2026 Eosinophils:** 1.8–6.4 % (n=2; all normal: No)
- **Sub-window Aug-Dec 2026 Eosinophils:** 6.4–6.4 % (n=1; all normal: No)
- **Sub-window Jan-Jul 2026 Eosinophils:** 1.8–1.8 % (n=1; all normal: Yes)
- **Sub-window On treatment Eosinophils:** 1.8–6.4 % (n=2; all normal: No)

### Free T4 (ng/dL) — 1 merged series

- **Full-year 2026 Free T4:** 0.72–1.9 ng/dL (n=4; all normal: No)
- **Sub-window Aug-Dec 2026 Free T4:** 0.72–1.9 ng/dL (n=3; all normal: No)
- **Sub-window Jan-Jul 2026 Free T4:** 1.3–1.3 ng/dL (n=1; all normal: Yes)
- **Sub-window On treatment Free T4:** 0.72–1.9 ng/dL (n=4; all normal: No)

### GGT (U/L) — 1 merged series

- **Full-year 2025 GGT:** 31–31 U/L (n=1; all normal: Yes)
- **Full-year 2026 GGT:** 36–68 U/L (n=5; all normal: No)
- **Sub-window Aug-Dec 2026 GGT:** 48–68 U/L (n=3; all normal: No)
- **Sub-window Jan-Jul 2026 GGT:** 36–39 U/L (n=2; all normal: Yes)
- **Sub-window All time GGT:** 31–68 U/L (n=6; all normal: No)
- **Sub-window On treatment GGT:** 31–68 U/L (n=6; all normal: No)

### Hemoglobin (g/dL) — 3 merged series

- **Full-year 2025 Hemoglobin:** 10.8–11.2 g/dL (n=2; all normal: No)
- **Full-year 2026 Hemoglobin:** 9.4–12.1 g/dL (n=8; all normal: No)
- **Sub-window Aug-Dec 2025 Hemoglobin:** 10.8–10.8 g/dL (n=1; all normal: No)
- **Sub-window Jan-Jul 2025 Hemoglobin:** 11.2–11.2 g/dL (n=1; all normal: No)
- **Sub-window Aug-Dec 2026 Hemoglobin:** 11.5–12.1 g/dL (n=4; all normal: Yes)
- **Sub-window Jan-Jul 2026 Hemoglobin:** 9.4–11.2 g/dL (n=4; all normal: No)
- **Sub-window All time Hemoglobin:** 9.4–12.1 g/dL (n=10; all normal: No)
- **Sub-window On treatment Hemoglobin:** 9.4–12.1 g/dL (n=10; all normal: No)

### Hemolysis Index (grade) — 1 merged series

- **Full-year 2026 Hemolysis Index:** 0–3 grade (n=9; all normal: No)
- **Sub-window Aug-Dec 2026 Hemolysis Index:** 0–3 grade (n=5; all normal: No)
- **Sub-window Jan-Jul 2026 Hemolysis Index:** 0–3 grade (n=4; all normal: No)
- **Sub-window On treatment Hemolysis Index:** 0–3 grade (n=9; all normal: No)
- **Analytical Lab Offset Flagged:** Cross-laboratory assay oscillation detected.
  - Pre-analytical hemolysis-associated pseudohyperkalemia offset detected across distinct labs (Hospital Lab B, Outpatient Lab A): 5 elevated Potassium draws (5.6-6.1 mmol/L) occurred with documented Hemolysis Index >=2+/abnormal, whereas 4 paired hemolysis-free (grade 0) draws confirmed normokalemia (4.1-4.3 mmol/L; max paired delta 1.8 mmol/L within <=7d). Standardize routine chemistry to promptly processed non-hemolyzed plasma rather than reacting to hemolyzed serum spikes.

### MCV (fL) — 1 merged series

- **Full-year 2026 MCV:** 95–104 fL (n=2; all normal: No)
- **Sub-window Aug-Dec 2026 MCV:** 95–95 fL (n=1; all normal: Yes)
- **Sub-window Jan-Jul 2026 MCV:** 104–104 fL (n=1; all normal: No)
- **Sub-window On treatment MCV:** 95–104 fL (n=2; all normal: No)

### Platelets (/uL) — 1 merged series

- **Full-year 2026 Platelets:** 188000–188000 /uL (n=1; all normal: Yes)
- **Sub-window On treatment Platelets:** 188000–188000 /uL (n=1; all normal: Yes)

### Potassium (mmol/L) — 2 merged series

- **Full-year 2026 Potassium:** 4.1–6.1 mmol/L (n=9; all normal: No)
- **Sub-window Aug-Dec 2026 Potassium:** 4.2–6.1 mmol/L (n=5; all normal: No)
- **Sub-window Jan-Jul 2026 Potassium:** 4.1–5.9 mmol/L (n=4; all normal: No)
- **Sub-window On treatment Potassium:** 4.1–6.1 mmol/L (n=9; all normal: No)
- **Analytical Lab Offset Flagged:** Cross-laboratory assay oscillation detected.
  - Pre-analytical hemolysis-associated pseudohyperkalemia offset detected across distinct labs (Hospital Lab B, Outpatient Lab A): 5 elevated Potassium draws (5.6-6.1 mmol/L) occurred with documented Hemolysis Index >=2+/abnormal, whereas 4 paired hemolysis-free (grade 0) draws confirmed normokalemia (4.1-4.3 mmol/L; max paired delta 1.8 mmol/L within <=7d). Standardize routine chemistry to promptly processed non-hemolyzed plasma rather than reacting to hemolyzed serum spikes.

### TSH (mIU/L) — 1 merged series

- **Full-year 2026 TSH:** 0.18–9.8 mIU/L (n=4; all normal: No)
- **Sub-window Aug-Dec 2026 TSH:** 0.18–9.8 mIU/L (n=3; all normal: No)
- **Sub-window Jan-Jul 2026 TSH:** 2.1–2.1 mIU/L (n=1; all normal: Yes)
- **Sub-window On treatment TSH:** 0.18–9.8 mIU/L (n=4; all normal: No)

### Total Bilirubin (mg/dL) — 1 merged series

- **Full-year 2025 Total Bilirubin:** 0.6–0.6 mg/dL (n=1; all normal: Yes)
- **Full-year 2026 Total Bilirubin:** 0.7–0.9 mg/dL (n=5; all normal: Yes)
- **Sub-window Aug-Dec 2026 Total Bilirubin:** 0.8–0.9 mg/dL (n=3; all normal: Yes)
- **Sub-window Jan-Jul 2026 Total Bilirubin:** 0.7–0.7 mg/dL (n=2; all normal: Yes)
- **Sub-window All time Total Bilirubin:** 0.6–0.9 mg/dL (n=6; all normal: Yes)
- **Sub-window On treatment Total Bilirubin:** 0.6–0.9 mg/dL (n=6; all normal: Yes)

### Vitamin B12 (pg/mL) — 1 merged series

- **Full-year 2026 Vitamin B12:** 198–198 pg/mL (n=1; all normal: No)
- **Sub-window On treatment Vitamin B12:** 198–198 pg/mL (n=1; all normal: No)

### WBC (K/uL) — 1 merged series

- **Full-year 2026 WBC:** 4.8–4.8 K/uL (n=1; all normal: Yes)
- **Sub-window On treatment WBC:** 4.8–4.8 K/uL (n=1; all normal: Yes)

### eGFR (mL/min/1.73m2) — 1 merged series

- **Full-year 2026 eGFR:** 78–86 mL/min/1.73m2 (n=9; all normal: Yes)
- **Sub-window Aug-Dec 2026 eGFR:** 78–81 mL/min/1.73m2 (n=5; all normal: Yes)
- **Sub-window Jan-Jul 2026 eGFR:** 81–86 mL/min/1.73m2 (n=4; all normal: Yes)
- **Sub-window On treatment eGFR:** 78–86 mL/min/1.73m2 (n=9; all normal: Yes)




---

## Ruled Out — Clinical & Forensic Negative-Audit Ledger

- **Lynch syndrome / dMMR / MSI-H classification (PMS2 chr7:5977629, MSH6 c.3261del, POLE p.Pro286Arg):** All three putative immunotherapy/hypermutator flags are disproven by raw BAM/RNA forensics: PMS2 has 0 alt reads at MQ>=60 (paralog cross-mapping), MSH6 c.3261del is a single BQ14 homopolymer read with 0/95 RNA reads, and POLE p.Pro286Arg has 0/184 tumor DNA reads. Concordant with clinical pMMR intact IHC [S4], MSS 0.4%, TMB 2.4 mut/Mb, and PD-L1 CPS 1 [S5].
- **MTA-cooperative PRMT5 or MAT2A inhibitors based on 9p21 CN=1:** 9p21 CN=1 represents hemizygous loss only; MTAP retains all 8 coding exons (GC-normalized T/N 0.78-0.92 at 34% purity) with intact tumor RNA expression (68-94x across exons 2-7 and 164 canonical splice-junction reads across all 7 introns), ruling out synthetic-lethal homozygous MTAP deficiency (PMID:41731281 [S4]).
- **HER2-targeted ADCs and TKIs (ERBB2 CN=3 / HER2 IHC 0):** Low-level ERBB2 CN=3 copy gain [S5] is silent without protein overexpression (HER2 IHC 0 on archival pathology [S4]), and clinvar:5040303 (ERBB2 p.Gly449=) is a Likely benign synonymous variant.
- **True hyperkalemia / potassium-lowering therapy:** All 5 potassium values of 5.6-6.1 mmol/L had Hemolysis Index >=2+/abnormal across Hospital Lab B and Outpatient Lab A, while 4 paired hemolysis-free (grade 0) draws within <=7 days confirmed normokalemia (4.1-4.3 mmol/L, max delta 1.8 mmol/L). Standardize future draws to promptly processed non-hemolyzed plasma rather than treating hemolyzed spikes.
- **Olaparib CYP2B6 clinical DDI restriction:** CYP2B6 is documented solely as an in-vitro interaction in FDA olaparib label and is not a clinical PK contraindication, unlike the clinically significant moderate CYP3A4 inhibitor interaction with active diltiazem ER.
- **NCT04858334 (APOLLO) adjuvant olaparib trial:** Ineligible because APOLLO restricts enrollment to localized/resectable PDAC following curative-intent resection, conflicting with Stage IV oligometastatic liver disease [S1] and ongoing maintenance olaparib.
- **NCT07024615 (ASP2138) and NCT04858334 (APOLLO):** Both trials restrict enrollment to localized/resectable PDAC (and NCT07024615 additionally requires treatment-naive status), conflicting with Stage IV hepatic oligometastatic disease and prior systemic therapies (clinical_timeline [S1], [S3]).
- **NCT07269626 (PULSAR adaptive radiotherapy) as primary US contingency:** Although RECRUITING as a conditional progression trial, NCT07269626 lists 0 US sites; US-recruiting NCT06593431 (EXPAND, 4 US sites) is the practical oligometastatic radiotherapy contingency if MRI confirms oligoprogression (after ruling out metastatic effusion/leptomeningeal disease).
- **Immediate empiric switch away from maintenance olaparib to cytotoxic chemotherapy:** Overall disease is RECIST 1.1 stable [S17] on biologically validated germline PALB2 p.Trp1038Ter LOH PARP maintenance (PMID:42077604). Switching based on an uncharacterized 9 mm liver focus and cholestasis-confoundable CA 19-9 rise (28 to 56 U/mL) [S18] before liver MRI/ctDNA confirmation risks premature loss of PARP control and severe toxicity given homozygous UGT1A1*28/*28 [S3].
- **ClinVar benign/VUS/unmatched cards (KRAS synonymous 5023410/5023411/5023412, CLDN18 VUS 4654139, ERBIN VUS 4999196/5000136, 3q dup 4682580/5002655, BMPR1A 5042307):** Benign synonymous KRAS polymorphisms and single-submitter CLDN18/ERBIN VUSs are clinically non-actionable, and 3q duplication / BMPR1A database records are not present in this patient's genomic data [S5].
- **MSH6 c.3261del (p.Phe1088fs) (dMMR / MSI-H claim):** Single low-BQ (bq=14) F1R2 read (1/210, 0.48% VAF) in a (C)8 homopolymer with 0/198 normal DNA and 0/95 tumor RNA reads; tumor is pMMR intact and MSS (0.4%) [S4, S5].
- **dMMR / MSI-H / POLE-ultramutated phenotype and rationale for off-label pembrolizumab:** Outside research-pipeline dMMR_predicted: true and POLE p.Pro286Arg calls are completely falsified by raw BAM metrics (PMS2 chr7:5977629 G>A has 0 MQ>=60 alt reads vs 14 normal/12 tumor MQ<60 paralog reads; MSH6 c.3261del has 1/210 tumor read at BQ=14 F1R2 in a C8 homopolymer and 0/95 RNA reads; POLE p.Pro286Arg has 0/184 tumor DNA and 0/64 RNA reads) and contradicted by institutional pMMR IHC (all 4 proteins intact), MSS 0.4%, TMB 2.4 mut/Mb, and PD-L1 CPS 1 (doc-path-2024-08 [S4, S6]; clinical_timeline [S5]; PMID:42662135 [S3]).
- **FGFR2-fusion targeted therapy:** FGFR2 is diploid with 0 interchromosomal or >500 kb chimeric fusion fragments and baseline RNA depth 34.2x.
- **UGT1A1*6 (rs4148323) variant carrier status:** Wild-type G/G (0/286 alt reads at MQ=60); only UGT1A1*28/*28 is present.
- **Premature empiric switch to irinotecan/nal-IRI or second-line chemotherapy:** Latest CT shows overall RECIST 1.1 stable disease with only an indeterminate 9 mm liver focus [S17]; premature escalation would sacrifice validated biallelic PALB2 PARP-inhibitor maintenance (PMID:42077604) and expose a homozygous UGT1A1*28/*28 host with prior Grade 4 neutropenia/Grade 3 diarrhea [S3] to unwarranted toxicity.
- **Premature discontinuation of maintenance olaparib or immediate salvage cytotoxic escalation:** Dec 1, 2026 CT shows RECIST 1.1 stable disease with only a 9 mm indeterminate subcapsular segment VI focus and unchanged mild distal CBD stent sludge that can confound mild CA 19-9 drift (28 to 56) (doc-rad-2026-12 [S3, S4, S6]); premature escalation would forfeit effective PALB2 16p-LOH maintenance and risk severe UGT1A1*28/*28 irinotecan toxicity.
- **Unadjusted concurrent full-dose olaparib 300 mg BID with moderate CYP3A4 inhibitor diltiazem 180 mg daily:** FDA Lynparza Section 7.2 advises avoiding strong or moderate CYP3A inhibitors (FDA olaparib label; FDA diltiazem label); care-team pharmacy/cardiology reconciliation is required rather than continuing unadjusted co-administration.
- **Premature discontinuation of maintenance olaparib without orthogonal progression confirmation:** Germline PALB2 p.Trp1038Ter with confirmed 16p LOH (tumor VAF 60.6%, CN=1,0; clinical_timeline [S5]) strongly supports maintenance PARP inhibition (PMID:42077604 [S6]), while the 9 mm CT lesion is indeterminate (donor_qa_5 [S2]) and mild CA 19-9 drift (28 to 56 U/mL) may reflect cholestatic/ICI inflammation (clinical_timeline [S18]).

---

## Coverage Manifest Summary

- **Documents Extracted:** 6 of 6 (OCR fallback: 0)
- **Tables Downloaded:** 7 of 7

- **Modalities Present:** Analysis tables, Clinical documents, Genetic results, Lab results, Labs, Medications, Raw BAM sequencing metrics
