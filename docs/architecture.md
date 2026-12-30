# Architecture

[← Back to README](../README.md)

## Design principles

- **Code owns the facts; the AI model owns the reasoning.** All patient data, lab values, and verification results are kept in one structured, validated record called the `CaseLedger`. Models propose ideas, and deterministic code checks them.
- **Fail closed.** If the checks in Stage 6A, 6B, or 6C still fail after the allowed revision cycles, the run stops and no `final/` folder is written. A report that cannot be verified is never produced. If Stage 7D live/dry-run publishing fails after Stage 7 sealing, the pipeline surfaces a distinct `SEALED_PUBLISH_FAILED` failure state.
- **HIPAA Safe Harbor & `PRIVATE_CASE` isolation.** Under `PRIVATE_CASE`, remote consumer Colab (`--compute colab`) and Stage 7D Triangle publishing are hard-disabled, external cloud transmissions (cloud LLM APIs, `--compute gcp-batch`, and `--live-bio-pull`) require `--hipaa-baa-confirmed` or 18-identifier HIPAA Safe Harbor PHI redaction with interval-preserving date shifting, outgoing `--live-bio-pull` queries are restricted to structured gene/variant/condition/drug tokens, and `MistakeEvent` logs stay isolated inside the per-case run directory (never written to workspace-global `telemetry/mistakes.jsonl`).
- **Multi-family diversity when available, no silent model downgrades.** When two or more model families are authenticated, Stage 4 defaults to multi-family tumor-board review and Stage 6C enforces cross-family blind critique (`allow_same_family=False`) unless `--single-model` is explicitly passed. If an AI service runs out of quota, the run pauses (`PAUSED_QUOTA`) and resumes cleanly via `--resume` (restoring `CaseLedger`, `SentenceIndex`, and normalized labs) without downgrading to a weaker model.
- **Read-only by default & offline-verifiable.** Web input uses SSRF-guarded `GET` requests only; commands written inside `join.txt` are treated as plain text and never executed. The full test suite and M01–M12 negative-control mutation suite run deterministically offline under `NO_NETWORK=1 PYTHONHASHSEED=0`.

## Pipeline

```mermaid
flowchart TD
    S1["Stage 1: Read records & PHI boundary<br/>folders, ZIPs, hybrid per-page PDF OCR, CSV/TSV/XLSX, DOCX,<br/>FHIR R4, C-CDA, NGS PDFs, DICOM headers, VCF/CNV, URL, join.txt"]
    S2A["Stage 2A: Lab, radiology, calculator & pharmacy forensics<br/>unit harmonization, emergent radiology red flags, CTCAE v5.0,<br/>Winter-2012 Cockcroft-Gault, Calvert, Child-Pugh/ODWG, RECIST/iRECIST/RANO/Lugano"]
    S2C["Stage 2C: Raw BAM/CRAM/FASTQ forensics (optional)<br/>runs before 2B when raw alignments exist; auto-generates VCF + paralog loci"]
    S2B["Stage 2B: Multi-omic & non-VCF clinical variant forensics<br/>VCF + Tier-1 non-VCF promotion, CNV-RNA pairing, CHIP, ESMO PMWG, 9-marker matrix"]
    S3["Stage 3: Evidence grounding (with --live-bio-pull)<br/>3A ClinVar/gnomAD/GTEx/VEP/CPIC/CIViC/OncoKB/AlphaGenome 2;<br/>3B PubMed/Europe PMC/OpenAlex/openFDA/DailyMed/CT.gov/NCI"]
    S4["Stage 4: 7-Domain Tumor Board Review<br/>multi-family default when >=2 families authenticated (or --single-model)"]
    S5["Stage 5: Auto-wired PK/PD gates & 3-channel drafts<br/>5A safety + stratified ungrounded-PK gates; 5B Channels A/B/C + plain-language C"]
    S6A["Stage 6A: Deterministic pre-flight gate<br/>verbatim quotes, external-truth number audit, non-placeholder BibTeX, readability"]
    S6B["Stage 6B: Clean-room first-principles recomputation<br/>zero forensics/gates imports; any difference > 0.1% fails"]
    S6C["Stage 6C: Blind fresh-context / cross-family critic<br/>multimodal PDF + full SentenceIndex patient fact sheet"]
    S7["Stage 7: Sealed delivery<br/>final/ + SHA256SUMS.txt"]
    S7D["Stage 7D: Triangle publishing (OPEN_BOARD_CASE only, human-approved)"]
    STOP["Stop: no final/ folder"]

    S1 --> S2A --> S2C --> S2B --> S3 --> S4 --> S5 --> S6A --> S6B --> S6C
    S6C -->|pass| S7
    S6A -->|fail| REV["Surgical JSON-patch repair<br/>(semantic-anchor locked, max 3 cycles)"]
    S6B -->|fail| STOP
    S6C -->|revise| REV
    REV --> S5
    REV -->|still failing| STOP
    S7 -.-> S7D
```

## Stages in detail

| Stage | What happens |
|---|---|
| **1 — Read records** | Universal loader detects local folders, ZIPs, PDFs (with 300-DPI hybrid per-page `tesseract` `--psm 3` TSV-confidence OCR on sparse pages only, failing closed on checksum mismatches), CSV/TSV/XLSX labs and medications, `.docx`, HL7 C-CDA XML (with narrative fallback and HIPAA age-90+ cap), FHIR R4 Bundles, vendor-agnostic NGS PDFs (variants, sub-1% ctDNA VAFs, fusions, CNAs, PD-L1), metadata-only DICOM headers, VCF 4.2 + `.cnv.tsv`/`.cnv.csv` tables, SSRF-guarded URLs, and `join.txt`. |
| **2A — Lab, radiology, calculator, pharmacy & response checks** | Runs emergent radiology red-flag triage across ingested imaging reports even when structured labs are absent; merges cross-facility lab series; audits medication hold/restart dates against lab peaks; auto-extracts CD4+/CD8+ ELISPOT `SI` assays, HBV serology, Fridericia `QTcF` from paired ECG `QT`+`HR`, and timeline milestones; grades CTCAE v5.0 (with abnormal-baseline hepatic rules and hemolysis/TSH guards); computes corrected calcium, Winter et al. 2012 weight-selected Cockcroft-Gault `CrCl` + CKD-EPI 2021, Mosteller BSA, carboplatin Calvert AUC, NCI-ODWG, and Child-Pugh; checks pH-dependent TKI/PPI overlap, QTc+CYP3A4 dual risk, biotin/cannabinoid/NSAID interactions, and ASCO/NCCN/CPIC baseline screenings; and evaluates RECIST 1.1, iRECIST (`>=28-day` confirmation), RANO 2.0 (84-day post-RT pseudoprogression + steroid/neurologic gating), Lugano 2014, and PCWG3. Lab subtype collision filtering runs *after* Stage 2A forensics and preserves clinical subtypes (`Ionized`, `Direct`, `Fasting`, `Free`, `Urine`). |
| **2C — Raw sequencing checks** *(optional, runs before 2B)* | Inspects raw BAM/CRAM/FASTQ alignments before Stage 2B when raw files exist, auto-generating `BamLocusQuery` specs from Stage 1 VCF coordinates and `CLINICAL_PARALOG_WATCHLIST` when unset so neutral MAPQ/junction/GC-depth metrics feed directly into Stage 2B. Supports `local` (20 GiB / 3.5× disk preflight + FASTQ sanity preflight), `colab` (`OPEN_BOARD_CASE` only), and `gcp-batch` (Spot VM with `noExternalIpAddress`, optional mini-BAM PHI header scrubbing, and verified GCS teardown; requires `--hipaa-baa-confirmed` on `PRIVATE_CASE`). |
| **2B — Multi-omic & non-VCF clinical variant checks** | Audits VCF records (splitting multi-allelic ALTs and failing closed on unverified GRCh37→GRCh38 liftover `REF` bases unless target sequence is verified), promotes Tier-1 non-VCF clinical variants from NGS PDFs, EHR/FHIR/C-CDA genetics, and molecular pathology rows, pairs `.cnv.tsv`/`.cnv.csv` records with RNA expression, detects reference-minor alleles (`global AF > 0.80`), retrocopy PSVs (`AF > 0.05, hom=0, AN >= 10,000`), low-MAPQ paralog cross-mapping, silent CNAs, intragenic exon drops, CHIP, ESMO PMWG germline triage, 5-point pre-analytical adequacy, UniProt vaccine peptide alignment, and the 9-marker pan-tumor matrix (reconciling structured MSS/TMB against free-text notes, flagging multi-report TMB discordance, and gating epithelial tissue-consuming gaps on primary CNS gliomas). |
| **3A — Molecular evidence** | Queries openFDA labels & FAERS (one-sided Fisher exact positive-enrichment disproportionality across active oncology drugs with Primary Suspect deduplication, indication-confounder tagging, and Weber-effect non-causality caveats), ClinVar, gnomAD v4 (`AN >= 2,000` subpop floor + CHIP exemption), GTEx (`5.0 TPM` calibrated LCL RT-PCR threshold + vital-organ baselines), UniProt, DailyMed SPL (Boxed Warnings + Sections 1, 4, 5, 7, 8), CPIC & ClinPGx (diplotype→phenotype translation + CYP2D6 phenoconversion, never blind `recs[0]`), Ensembl VEP, CIViC, cBioPortal, and opt-in OncoKB (with OncoTree tumor-type mapping and `oncokb_resistance_level`), re-adjudicating variant verdicts post-enrichment before running **AlphaGenome 2** with diagnosis-matched UBERON tissue tracks (never hardcoded brain tracks on non-CNS tumors) and non-RNase-H steric-blocking `5-mC` ASO tiling. |
| **3B — Literature, labels & trials** | Preserves diagnostic molecular/grade parentheticals (`IDH`, `WHO`, `HER2`, `HR+`, `MSI`) and protein short alleles (`var.hgvs_p`) across PubMed, Europe PMC, and OpenAlex; excludes retracted publications (`is_retracted=True`) and tags preprints (`is_preprint=True`) so preprints cannot ground Channel A; indexes openFDA/DailyMed clinical DDI victim/perpetrator/transporter separations; and builds ClinicalTrials.gov v2 + NCI trial eligibility cards with `prior_therapies` filtered strictly to antineoplastic agents, response-derived `disease_status`, 3-tier CNS status, quantitative organ/washout checks, US recruiting site sorting, and lineage-matched cohort non-trial access cues persisted on `CaseLedger`. |
| **4 — 7-Domain Tumor Board Review** | Reviews all 7 NCI-CCC tumor-board coverage domains (multi-family parallel review by default when `>=2` families are authenticated, or `--single-model`), receiving enriched `patient_safety_snapshot` (`acute_red_flags`, allergies, germline hazards, `eGFR`, `QTc`, `HBV`) and Stage 2A calculator/pharmacy outputs across all 4 ideation lanes, while hard-blocking untrusted-comment-only entity prompt injections in `reconciler.py`. |
| **5A — Auto-wired pharmacology & artifact gates** | Auto-constructs Stage 5A candidate gates for all Stage 4 drug and combination proposals even when `pharmacology_candidates` is absent: runs CPIC Level A PGx, INN allergy cross-reactivity, ADC payload, organ, and pairwise combination DLT/DDI collision checks unconditionally; joins unit-normalized `transcriptome_targets` + GTEx vital-organ ceilings for biologics/ADCs; enforces Cheng–Prusoff shifted bounds and parenchymal `Cmax,u * Kp,uu,brain` CNS penetration; applies the stratified ungrounded-PK policy (`PASS_WITH_CAVEATS` + Channel B quarantine for `T1`–`T3` clinical agents lacking `fu,p`/`Cmax`, hard `REJECT_UNGROUNDED_PK` for `T4`/`E3` tool compounds); and runs all 5 public-screen bioactivity artifact detectors + exact Clopper–Pearson `0/N` AE upper bounds. |
| **5B — 3-Channel draft build & plain-language translator** | Renders Channel A (Oncologist Brief), Channel B (Frontier Quarantine + Day-1 falsification plans + non-trial access cues), Channel C (Patient Guide via constrained `channel_c_translator_prompt.txt` pass over a safe pre-filtered struct with deterministic Grade 6–8 offline fallback), `refs.bib` (zero synthetic placeholder authors), `figures/lab_trajectory.png`, `figures/faers_audit.png`, and `figures/swimmer_timeline.png`. |
| **6A — Pre-flight checks** | Verifies verbatim `[S#]` quotes, external-truth prose numbers (`exclude_hypothesis_self_whitelist=True`), `refs.bib` co-author/title/DOI parity (blocking synthetic placeholders), Channel A epistemic/preprint/ungrounded-PK quarantine, 0-ATP / study-design / in-vitro-vs-clinical DDI / `0/N` AE guards, HIPAA Safe Harbor PHI & secret/path zero-leak scans, non-directive wording, and PDF visual/mojibake integrity. |
| **6B — Clean-room independent recomputation** | Recomputes from first principles (with zero imports from `patient_harness.forensics` or `patient_harness.gates`): lab min/max/offsets, CTCAE v5.0 grades, clinical calculators (including Winter-2012 IBW/AdjBW_0.4 CrCl), molar `Cmax,u` & occupancy pharmacology ratios, one-sided Fisher exact + BH-FDR + Clopper–Pearson statistics, and serial RECIST 1.1 / iRECIST / RANO 2.0 / Lugano 2014 responses. Any relative difference over **0.1%** fails closed. |
| **6C — Blind critic & surgical repair** | Cross-family blind critic (`allow_same_family=False` whenever `>=2` model families exist) inspects rendered PDFs/PNGs and `patient_fact_sheet.json` (embedding Stage 1 `SentenceIndex` clinical sentences). Any Stage 6A/6C revision uses `SurgicalPatchEngine` with per-hypothesis semantic-anchor locking (blocking `TOPIC_CANNIBALIZATION`), dynamic `disagreement_map` channel sync, and controlled `LANE1_SOC_AUDIT` / `ruled_out` tail append on coverage gaps. |
| **7 & 7D — Sealed output & human-gated Triangle publish** | Stage 7 writes `final/` and `SHA256SUMS.txt`. Stage 7D runs a HIPAA-PHI-scanned Triangle dry-run on `OPEN_BOARD_CASE` (hard-disabled on `PRIVATE_CASE`); live POST publishing requires `--publish-triangle --human-approved-token <TOKEN>` after Stage 6A/6B/6C `PASS`. |

## Mistake tracking

Every error caught by Stages 4–6C is logged by taxonomy code and model family in per-case `runs/<case_id>/mistakes.jsonl` (and workspace `telemetry/mistakes.jsonl` strictly for `OPEN_BOARD_CASE` runs). Use `second-look mistakes --by-model` to inspect trends, and `second-look export-vf-fixture` (`--allow-deidentified-private-export` required for PHI-scrubbed `PRIVATE_CASE` events) to export regression fixtures.

## Source layout

| Path | Contents |
|---|---|
| `src/patient_harness/core/` | Policy gates (`policy.py`), 18-category HIPAA Safe Harbor redactor (`phi_redactor.py`), secret/path redactor (`log_redactor.py`), credentials, run state |
| `src/patient_harness/ingest/` | Universal loader, hybrid per-page PDF OCR, FHIR R4 / C-CDA / DOCX / XLSX / DICOM / NGS-PDF parsers, VCF 4.2 + CNV archive scanner |
| `src/patient_harness/forensics/` | Stage 2A lab/radiology/calculator/pharmacy forensics, RECIST/iRECIST/RANO/Lugano response criteria, Stage 2B multi-omic forensics, AlphaGenome 2 runner |
| `src/patient_harness/compute/` | Stage 2C `local`, `colab`, and `gcp-batch` BAM/CRAM/FASTQ backends |
| `src/patient_harness/bio_apis/`, `grounding/` | 19 read-only evidence clients, ontology/OncoTree/paralog tables, `[S#]` `SentenceIndex`, `BibTeXBuilder` |
| `src/patient_harness/ideation/` | Stage 4 7-domain divergent ideation, prompt-injection-guarded reconciler, semantic-anchor-locked surgical JSON-patch engine |
| `src/patient_harness/gates/`, `verifiers/` | Stage 5A PK/PD + ungrounded-PK + artifact gates, Stage 6A pre-flight gate, Stage 6B zero-shared-import clean-room recomputator, Stage 6C blind critic |
| `src/patient_harness/builders/` | 3-channel report renderer, constrained Channel C plain-language translator, lab/FAERS/swimmer chart builders |
| `src/patient_harness/models/` | Multi-family & single-model routing across direct APIs and local CLIs |
| `src/patient_harness/submitter/` | Stage 7D PHI-guarded transactional Triangle publisher |
| `src/patient_harness/ui/` | Loopback-only browser UI |
| `config/`, `templates/` | `models.yaml`, `oncology_multiomic.yaml`, `calibration_thresholds.json`, Jinja2 report & prompt templates |
