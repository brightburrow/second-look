# Changelog

All notable changes to Second Look are listed here. Version numbers follow [Semantic Versioning](https://semver.org/).

## [0.3.0] — 2026-12-29 (NCI Comprehensive Cancer Center Edition)

### Added

- **Wave 1 — Deterministic Clinical Forensics, Oncology Pharmacy & Trial Eligibility:**
  - **Structured trial eligibility & access pathways:** ClinicalTrials.gov v2 per-site US recruiting status (`global_recruiting_zero_us_sites`), structured age/sex enforcement, quantitative eligibility matching (ANC, platelets, hemoglobin, total bilirubin, AST/ALT, CrCl/eGFR, QTcF, ECOG PS, prior systemic lines, washout windows, active CNS metastases, and leptomeningeal disease), and non-directive FDA Expanded Access, NCI ComboMATCH / MyeloMATCH, and ASCO TAPUR cues when no eligible local recruiting trial is available.
  - **Expanded FDA drug labels & DDI separation:** Full Boxed Warnings plus Sections 1 (Indications), 4 (Contraindications), and 8 (Specific Populations) from openFDA, separating gastric-pH / acid-reducing agent absorption interactions from CYP/UGT interactions.
  - **14-analyte CTCAE v5.0/v6.0 lab grading & verified clinical calculators:** Automatic deterministic grading across 14 oncology analytes (`ANC`, `Platelets`, `Hemoglobin`, `ALT`, `AST`, `ALP`, `Total Bilirubin`, `Creatinine`, `Potassium`, `Sodium`, `Calcium`, `Magnesium`, `Glucose`, `TSH`) and deterministic calculators (Albumin-corrected Calcium, Cockcroft-Gault CrCl, Mosteller BSA, Carboplatin Calvert AUC, NCI-ODWG Hepatic Group, Child-Pugh, ALP bone-vs-hepatic fractionation, and steroid-induced lab effects), independently re-verified in Stage 6B clean room (`<= 0.1%` tolerance, fail-closed on drift).
  - **Oncology clinical pharmacy safety detectors:** PPI–TKI gastric-pH interactions, cumulative QTc burden paired with electrolyte abnormalities, herbal/OTC/high-dose biotin interferences, and ASCO/NCCN/CPIC Level A baseline screening audits (HBV/HCV/HIV serology, cardiac LVEF/ECG, ILD/pulmonary, endocrine/glucose, `DPYD`/`UGT1A1`/`TPMT`/`NUDT15`/`G6PD`).
  - **Somatic, germline & pre-analytical omics forensics:** Clonal hematopoiesis (CHIP) detector, ESMO PMWG tumor-only somatic-to-germline conversion triage, 5-point pre-analytical tissue & assay adequacy audit, and a 9-marker pan-tumor biomarker completeness matrix (`MSI-H/dMMR`, `TMB-H`, `HER2 IHC 3+`, `NTRK1/2/3`, `RET`, `BRAF V600E`, `NRG1`, `HRD/BRCA1/2`, `POLE/POLD1`).
- **Wave 2 — 19 Read-Only Precision-Oncology Live APIs:**
  - Expanded read-only biomedical grounding from 11 to **19 allowlisted sources** (**17 open-access databases** plus **2 optional non-commercial extras**: Google DeepMind AlphaGenome 2 and opt-in MSKCC OncoKB).
  - Added `civic` (CC0 1.0), `cpic`, `clinpgx`, `ensembl_vep` (including genome-wide GRCh37 ↔ GRCh38 coordinate liftover fallback), `cbioportal`, `dailymed`, `nci_trials` (optional `NCI_TRIALS_API_KEY`), and opt-in `oncokb` (strictly gated by `ONCOKB_API_KEY` with mandatory `https://www.oncokb.org/terms` attribution enforced by Stage 6A).
- **Wave 3 — 7-Domain NCI-CCC MDTB, Real-World Ingestion & Oncologist UX:**
  - **7-domain NCI-CCC multidisciplinary tumor board coverage:** Expanded Stage 4 ideation and Stage 6C Check #7 from 5 to 7 domains, adding **Locoregional / Staging MDTB** and **Supportive / Whole-Patient Care**, backed by 6 new typed `CaseLedger` collections and 12 optional `PatientSafetyProfile` fields (preserving `schema_version = "2.0.0"` and 5-domain backwards compatibility).
  - **Deterministic serial scan response calculators:** Independent RECIST 1.1, iRECIST (`iUPD`/`iCPD` + pseudoprogression reset), RANO 2.0, and Lugano 2014 response engines, independently re-verified in Stage 6B clean room (`<= 0.1%` tolerance, fail-closed on numeric drift or call mismatch).
  - **Zero-dependency real-world record ingestion:** Pure Python standard-library parsers for HL7 C-CDA XML, `.docx` notes, `.xlsx` workbooks, **metadata-only DICOM headers** (`StudyDate`, `Modality`, `BodyPartExamined`, `SliceThickness`, `Contrast` — never raw image pixels), and vendor-agnostic NGS PDF metadata.
  - **Oncologist-ready deliverables & upgraded loopback UI:** Page-1 **Tumor Board Executive Summary** in Channel A (Executive One-Liner, chronological Lines-of-Therapy table, Pan-Tumor Biomarker & Workup Completeness Scorecard, CTCAE/Organ-Function snapshot), plain-language **"Records & Tests to Request"** checklist in Channel C, **300-DPI Master Oncology Swimmer Plot** (`figures/swimmer_timeline.png`), and upgraded `127.0.0.1` browser UI surfacing multi-format ingestion counts, imaging comparability hints, workup completeness gaps, and inline Swimmer Plot preview/download.
- **Wave 4 — Pan-Oncology Synthetic Holdout Benchmarks:**
  - Expanded `benchmarks/synthetic_holdout/` from 6 to **9** 100% synthetic generalization cases, adding relapsed/refractory CLL/DLBCL (`birch_hollow_flint`), Multiple Myeloma (`iron_creek_quartz`), and Sarcoma/CUP + Oligoprogressive Solid Tumor (`cedar_bluff_shale`).

### Changed

- Maintained **zero new mandatory core dependencies** in `pyproject.toml` (all 10 core packages unchanged).

## [0.2.0] — 2026-12-28

### Added

- **Browser app (`second-look ui`).** It runs only on `127.0.0.1` and loads nothing from external CDNs. You can drop in a folder or `.zip` of records, or paste a URL or `join.txt`. "Check My Files First" shows what was read before any AI is called. You can then run a review and read or download all three PDF reports.
- **Direct AI provider API keys (`--direct-api`).** Second Look can now call `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), or `MOONSHOT_API_KEY` directly. The `agy` or `kimi` CLI is no longer required.
- **Automatic OCR for scanned PDFs (Stage 1B).** Image-only PDFs are detected, and their text is extracted locally with `tesseract` when it's installed. Use `--no-ocr` to turn this off.
- **Raw sequencing checks and cloud compute (Stage 2C).** Raw `BAM`/`CRAM`/`FASTQ` files can be inspected with `samtools`/`bcftools` on your own computer, or heavy jobs can be sent to Google Colab or Google Cloud Batch (`--compute local|colab|gcp-batch`).
- **Independent recomputation of numbers (Stage 6B).** Lab statistics, pharmacology ratios, and FDA adverse-event statistics are recomputed from scratch before the reports are finalized. The run stops if any number differs by more than 0.1%.
- **Optional AlphaGenome 2 screen for regulatory and splice variants of uncertain significance (Stage 3A).** A three-step screen of non-coding and splice variants, with routing to a suitable lab test and checks for antisense oligonucleotides that could block the variant. For non-commercial research use only.
- **Triangle publishing with human approval (Stage 7D).** This is a dry run by default. Live posting requires `OPEN_BOARD_CASE`, passing every verification check, and an explicit human approval token.
- **`oncology_verifiers` multi-provider sweep runner.** It includes 12 A/B verifier configs across 6 providers (OpenAI, Anthropic, Gemini, Kimi, Prime Inference, Local) and supports `--dry-run`, `--mock-replay`, and `--live` sweeps.

### Documentation

- Restructured the README: Quick start comes first, new sections were added (choosing an AI model, troubleshooting, glossary, example output), and detailed material moved into `docs/`.

## [0.1.0] — 2026-12-27

- First public release, including the `amber-cove-cedar` synthetic pancreatic cancer benchmark.
