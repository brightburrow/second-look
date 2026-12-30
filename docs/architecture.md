# Architecture

[← Back to README](../README.md)

## Design principles

- **Code owns the facts; the AI model owns the reasoning.** All patient data, lab values, and verification results are kept in one structured, validated record called the `CaseLedger`. The model proposes ideas, and ordinary deterministic code checks them.
- **Fail closed.** If the checks in Stage 6A, 6B, or 6C still fail after the allowed revision cycles, the run stops and no `final/` folder is written. A report that can't be verified is never produced.
- **No silent model downgrades.** If an AI service runs out of quota, the run pauses (`PAUSED_QUOTA`) and can be continued later with `--resume`. It never switches to a weaker model on its own.
- **Read-only by default.** Web input only uses `GET` requests and is protected against server-side request forgery (SSRF): local and private network addresses are refused, including after redirects. Commands written inside `join.txt` are treated as plain text and never run. Publishing anywhere requires explicit human approval.
- **Works offline for development.** The full test suite and the mutation tests run with `NO_NETWORK=1` and need no API keys or AI CLIs.

## Pipeline

```mermaid
flowchart TD
    S1["Stage 1: Read records<br/>folders, ZIPs, PDFs + OCR, CSV/TSV/XLSX, DOCX,<br/>FHIR, C-CDA, NGS PDFs, DICOM headers, VCF, URL, join.txt"]
    S2["Stage 2: Rule-based data checks<br/>2A labs, grading, calculators, pharmacy; 2B VCF/omics;<br/>2C raw BAM/CRAM/FASTQ (optional)"]
    S3["Stage 3: Evidence lookup (with --live-bio-pull)<br/>19 read-only sources"]
    S4["Stage 4: Single-model review<br/>7 tumor-board areas + trap audit"]
    S5["Stage 5: Pharmacology checks and draft reports<br/>5A pharmacology, 5B draft build"]
    S6A["Stage 6A: Quote, number, and safety checks"]
    S6B["Stage 6B: Independent recomputation of numbers<br/>(any difference over 0.1% fails)"]
    S6C["Stage 6C: Fresh-session review of the draft and PDFs"]
    S7["Stage 7: Final output + SHA256SUMS.txt"]
    S7D["Stage 7D: Triangle publishing (optional, human-approved)"]
    STOP["Stop: no final/ folder"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6A --> S6B --> S6C
    S6C -->|pass| S7
    S6A -->|fail| REV["Revise draft<br/>(up to 3 cycles)"]
    S6B -->|fail| REV
    S6C -->|needs revision| REV
    REV --> S5
    REV -->|still failing| STOP
    S7 -.-> S7D
```

## Stages in detail

| Stage | What happens |
|---|---|
| **1 — Read records** | One loader detects what kind of input it has:<ul><li>local folders, ZIPs, or single files</li><li>PDFs, with local `tesseract` OCR when a PDF has little selectable text</li><li>CSV/TSV labs and medications</li><li>FHIR R4 Bundles and Triangle JSON</li><li>VCFs and raw BAM/CRAM/FASTQ archives</li><li>`question.txt`</li></ul>v0.3.0 adds parsers that use only the Python standard library for:<ul><li>HL7 C-CDA XML</li><li>`.docx` and `.xlsx`</li><li>vendor-agnostic NGS report PDFs</li><li>metadata-only DICOM headers (`StudyDate`, `Modality`, `BodyPartExamined`, `SliceThickness`, `Contrast`). Pixel data is never read.</li></ul>It also reads public website URLs (`GET` only, SSRF-guarded) and local or remote `join.txt` files. XML and Office files are parsed with safeguards against unsafe XML entities and archive tricks. ZIP extraction blocks files from escaping the target folder ("zip slip") and limits the total unpacked size. |
| **2A — Lab, calculator, and pharmacy checks** | Labs & acute triage:<ul><li>merges lab tests that have different names at different facilities</li><li>detects calibration shifts between labs and cross-audits medication hold/restart dates against raw lab peaks</li><li>flags sample-handling artifacts, such as a falsely high potassium caused by a damaged (hemolyzed) blood sample</li><li>runs acute red-flag triage across critical lab thresholds (such as Hy's Law liver injury, severe transaminitis, or critical electrolytes and cytopenias) and emergent radiology phrases (such as spinal cord compression, midline shift, herniation, or acute hemorrhage), surfacing an urgent care-team alert banner</li><li>grades 14 analytes on CTCAE v5.0/v6.0 and indexes serial CD4+/CD8+ T-cell stimulation assays</li></ul>Clinical calculators:<ul><li>albumin-corrected calcium</li><li>Cockcroft-Gault CrCl</li><li>Mosteller BSA</li><li>carboplatin Calvert AUC</li><li>NCI-ODWG hepatic group and Child-Pugh</li><li>ALP bone-vs-liver fractionation</li><li>steroid-induced lab effects</li></ul>Oncology pharmacy checks:<ul><li>interactions between stomach-acid medicines (PPIs) and TKIs</li><li>cumulative QTc burden together with electrolyte levels</li><li>herbal, over-the-counter, and biotin interference</li><li>missing ASCO/NCCN/CPIC baseline screenings: hepatitis B and C and HIV, heart function (LVEF/ECG), lung, endocrine, and `DPYD`/`UGT1A1`/`TPMT`/`NUDT15`/`G6PD`</li></ul> |
| **2B — VCF and omics checks** | Flags:<ul><li>variant calls that are known false alarms from processing software, reference-minor allele artifacts, and calls overridden by ClinVar Expert Panel Benign adjudications</li><li>look-alike gene copies (pseudogenes, retrocopies, or low-MAPQ paralog cross-mapping) that can be confused with the real gene</li><li>copy-number problems, including gene amplifications that are transcriptionally silent in paired RNA expression and isoform-specific exon depth drops</li><li>clonal hematopoiesis (CHIP)</li><li>possible germline findings in tumor-only tests (ESMO PMWG triage)</li><li>tissue or assay quality problems (a 5-point pre-analytical audit, including DNA-only panels that miss RNA fusions)</li><li>gaps in a 9-marker pan-tumor biomarker matrix: MSI-H/dMMR, TMB-H, HER2, NTRK, RET, BRAF V600E, NRG1, HRD/BRCA, POLE/POLD1</li><li>sequence mismatches between personalized vaccine peptide reports and canonical UniProt proteins</li></ul> |
| **2A (continued) — Scan response** | Also part of Stage 2A. Applies RECIST 1.1, iRECIST (including pseudoprogression), RANO 2.0, and Lugano 2014 to structured lesion measurements taken across serial scans. |
| **2C — Raw sequencing checks** *(optional)* | Inspects raw BAM/CRAM/FASTQ alignments. With `--compute local`, it first checks for at least max(20 GiB, 3.5× input size) of free disk. `--compute colab` uses Google Colab (choose a GPU with `--colab-gpu`). `--compute gcp-batch` uses a Google Cloud Batch Spot VM, retries if the VM is preempted, and confirms teardown afterwards. The stage is skipped when there are no raw files. |
| **3A — Molecular evidence** | Looks up ClinVar, gnomAD, UniProt, GTEx, CIViC, CPIC, ClinPGx, Ensembl VEP (with GRCh37 ↔ GRCh38 liftover), cBioPortal, and optional OncoKB (non-commercial use only; requires `ONCOKB_API_KEY`, and Stage 6A enforces its attribution). It also runs the optional **AlphaGenome 2** screen for non-coding and splice variants of uncertain significance (VUS), which has three steps: (1) GRCh38 SNVs with rarity checked across all ancestries; (2) a guard against conservation confounding, and separating patient tissue from lymphoblastoid cell line (LCL) signal; (3) routing to a suitable lab test and tiling antisense oligonucleotides (ASOs) designed to physically block the variant. AlphaGenome 2 is for non-commercial use only ([terms](https://alphagenome.google/terms)). |
| **3B — Literature, labels, and trials** | Searches PubMed, Europe PMC, and OpenAlex. Pulls openFDA and DailyMed drug labels, including Boxed Warnings and Sections 1, 4, and 8. Builds structured eligibility cards from ClinicalTrials.gov v2 and the NCI Clinical Trials Search API. These keep both inclusion and exclusion criteria and are checked against:<ul><li>per-site US recruiting status</li><li>age and sex</li><li>quantitative lab, ECOG, and washout criteria</li><li>CNS and leptomeningeal criteria</li></ul>When no eligible recruiting trial is available, it adds non-directive cues about FDA Expanded Access, NCI ComboMATCH/MyeloMATCH, and ASCO TAPUR. |
| **4 — Review** | A single AI model, called either directly through a provider API or through the `agy`/`kimi` CLI, reviews 7 tumor-board areas:<ol><li>imaging response</li><li>pathology and molecular classification</li><li>safety of active treatment</li><li>whether biomarkers make a trial possible</li><li>inherited (germline) and medication safety</li><li>locoregional treatment and staging</li><li>supportive and whole-patient care</li></ol>It also audits known traps. Areas 6 and 7 are new in v0.3.0. `CaseLedger` stays at `schema_version = "2.0.0"` and remains compatible with 5-area cases. |
| **5A — Pharmacology & artifact gates** | Modality-specific quantitative checks (small-molecule unbound plasma exposure `Cmax,u` vs. potency, Cheng–Prusoff intracellular ATP shift, 0-ATP occupancy upper bounds, CNS `Kp,uu,brain` penetration and P-gp/BCRP efflux; biologics/mAbs/ADCs blocking silent CNAs; steric-blocking ASOs; vaccines/cell therapies; combinations), patient organ/germline/allergy/DDI collision audits, and 5 public-screen bioactivity artifact detectors (MIPE potency drift, NCATS negative baselines, ALMANAC shared-control offsets, efflux cliffs, and ChEMBL 35 `10^6×` unit/target/PAINS traps, plus exact Clopper–Pearson upper bounds on `0/N` adverse-event claims). |
| **5B — Draft build** | Builds the three reports and the charts from templates, enforcing epistemic quarantine (`TIER_1`/`TIER_2` only in Channel A; `TIER_3`/`TIER_4` quarantined to Channel B with Day-1 falsification plans) and compiling verified `refs.bib` citations. Includes the one-page Tumor Board Executive Summary in the Clinical Brief, the "Records & Tests to Request" checklist in the Patient Guide, and the treatment timeline chart (`figures/swimmer_timeline.png`, created when dated events exist). |
| **6A — Pre-flight checks** | Confirms every quote word for word against its source, verifies `refs.bib` titles/DOIs/co-authors against API metadata, checks every cited number and lab date range, enforces Channel A epistemic quarantine and non-commercial attribution banners (AlphaGenome 2 and OncoKB), audits untrusted third-party comments against prompt injection, scans rendered PDFs for encoding corruption (mojibake) and leaked secrets or local file paths, and blocks any wording that tells the patient to start, stop, or change a treatment. |
| **6B — Independent recomputation** | Recomputes from scratch:<ul><li>lab minimums, maximums, and offsets</li><li>CTCAE grades and the clinical calculators</li><li>pharmacology ratios and FAERS statistics</li><li>scan response measurements and response categories</li></ul> Any relative difference over **0.1%** fails the check. |
| **6C — Fresh-session review** | The model reviews the finished draft and rendered PDFs in a new session that can't see its earlier working notes. It looks for errors, unsupported claims, missed clinical gaps, and layout problems. |
| **7 — Final output** | Writes `final/` and `SHA256SUMS.txt`. |
| **7D — Triangle publishing** *(optional)* | Does a dry run by default. Live publishing (`--publish-triangle --human-approved-token <TOKEN>`) is blocked for `PRIVATE_CASE`. It also requires Stage 6A, 6B, and 6C to pass and a token that matches `HARNESS_HUMAN_APPROVAL_TOKEN`. It saves receipts (`state/submission_state.json`) so the same submission is never sent twice, and it limits the request rate. |

## Mistake tracking

Every error the checks catch is logged by type and by model. Example types are a misquoted source, a numeric difference, a wrong date range, or trusting a lab artifact. Use `second-look mistakes --by-model` to review them, and `second-look export-vf-fixture` to turn one into a regression test.

## Source layout

| Path | Contents |
|---|---|
| `src/patient_harness/ingest/` | Stage 1 loaders and OCR |
| `src/patient_harness/forensics/` | Stage 2 lab, VCF, and sequencing checks |
| `src/patient_harness/compute/` | Local, Colab, and Cloud Batch compute backends |
| `src/patient_harness/bio_apis/`, `grounding/` | Clients for the evidence sources and the grounding logic |
| `src/patient_harness/ideation/` | Stage 4 review and patching |
| `src/patient_harness/gates/`, `verifiers/` | Stage 5A–6C checks |
| `src/patient_harness/builders/` | Report and chart builders |
| `src/patient_harness/models/` | AI model routing (direct APIs and CLIs) |
| `src/patient_harness/submitter/` | Stage 7D Triangle publishing |
| `src/patient_harness/ui/` | The local browser app |
| `config/` | Model routing (`models.yaml`), case configs, calibration thresholds |
| `templates/` | Report and prompt templates |
