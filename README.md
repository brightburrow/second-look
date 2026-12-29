# Second Look

> [!IMPORTANT]
> **This is research software, not medical advice.** It is not a medical device and has not been clinically validated. It can be wrong. Nothing it produces should be used to start, stop, or change any treatment. Its purpose is to help you prepare better questions for your doctors — **always review its output with your own care team.**

---

## What is this?

Second Look is open-source research software that gives cancer patients a careful second look at their own records. After a short visit, patients often leave with clinic notes, written scan reports, years of blood tests, pathology and genetic reports, and sometimes raw tumor sequencing data scattered across different portals and PDFs. The kind of side-by-side review that catches data errors, checks every clinical trial's fine print, and surfaces overlooked tests mostly happens only at top cancer centers. Second Look aims to make that review available to anyone on their own computer.

Here is everything the software does, from raw files to finished reports:

- **Reads scattered records in one place (no special formatting):** Accepts a folder of files or a `.zip` archive (PDFs, lab CSVs/TSVs, clinic notes, genetic/VCF reports, FHIR/JSON exports, and optional raw `BAM`/`CRAM`/`FASTQ` sequencing files), a public website URL (read-only), or a `join.txt` file. If a hospital PDF is a scanned image, it automatically extracts the text locally via OCR when `tesseract` is installed. You can use either a **100% local drag-and-drop browser app (`second-look ui`)** or the command line, and preview everything read locally (`--ingest-only`) with zero AI calls before running a full review.
- **Checks labs and genetic data for hidden errors before trusting them:** Plain computer code — not AI — merges blood tests listed under different names across facilities, spots cross-lab calibration shifts and sample-handling artifacts (such as a "high potassium" caused by a hemolyzed blood draw), and checks genetic and raw sequencing data (locally or via Google Colab / Google Cloud Batch for large files) for problems that are easy to miss: false alarms from processing software, mix-ups from look-alike copies of genes (pseudogenes/retrocopies), extra or missing gene copies (including amplifications that aren't actually active in RNA and exon-level deletions), and sequence mismatches in personalized vaccine peptide reports.
- **Searches up to 11 public medical and research databases live:** Queries published studies (PubMed, Europe PMC, OpenAlex), clinical trial listings and full inclusion/exclusion criteria (ClinicalTrials.gov), official FDA drug labels and adverse-event reports (openFDA / FAERS), genetic variant pathogenicity and population frequency (ClinVar, gnomAD), protein references (UniProt), normal tissue gene expression (GTEx), and an optional non-commercial **AlphaGenome 2** regulatory and splice variant (VUS) screening funnel.
- **Surfaces concrete questions for the oncology team (using one AI model you choose):** Works with whichever single AI model you pick — Gemini, Claude, OpenAI, or Kimi, via your own API key or CLI — to look for:
  - **Tests not yet done** — such as an archival tissue test, DNA methylation profile, or clinical pharmacogenomics panel that could clarify risk or unlock options.
  - **Clinical trials worth asking about** — and, just as important, **trials that only appear to fit** (already closed, wrong cancer stage or biomarker, or excluding the patient's prior treatments).
  - **Medication safety & genetic metabolism issues** — drug–drug or supplement interactions and pharmacogenomic results that affect how a person processes medications.
  - **Side effects or ongoing therapies that may warrant a specialist** — such as allergy/immunology, endocrinology, or structured monitoring referrals.
  - **Alarming results that are probably errors** — clearly separated into a "considered and ruled out" record so clinicians can see the reasoning.
- **Verifies every quote, recomputes every number, and audits the finished draft:** Before anything is finalized, automated checks confirm every direct quote word-for-word against its source, verify cited numbers and multi-year lab ranges, block any directive telling a patient to start, stop, or change treatment, and **independently recompute** calculated lab, pharmacology, and FDA adverse-event statistics from scratch (stopping if anything drifts by more than `0.1%`). The draft and rendered PDFs/charts then undergo a **fresh-session review** to catch remaining mistakes or missed clinical gaps — failing closed instead of sealing an unreliable report.
- **Produces three reader-tailored documents + charts (kept private by default):** Writes Markdown and PDF versions of a **plain-language Patient Guide**, a **short Clinical Brief** for the oncology team, and a **full Research Dossier** for specialists, alongside high-resolution lab/safety trend charts, a verified citation list, and `SHA256SUMS.txt` integrity checksums. Everything stays private on your computer by default; optional live posting to public research boards (`OPEN_BOARD_CASE`) is strictly blocked unless a human explicitly approves it.
- **Tracks model mistakes & runs benchmarks (for researchers):** Logs every caught error by model and mistake type, exports regression tests, and ships an 8-case oncology benchmark suite plus a 12-config, 6-provider `oncology_verifiers` sweep runner.

It does **not** diagnose, prescribe, or decide anything; it prepares verifiable questions and supporting evidence for qualified clinicians to evaluate.

> [!NOTE]
> **What Second Look does NOT read yet:** Second Look reads **written radiology/scan reports** (PDF or text, including scanned PDFs via local OCR), lab tables, pathology notes, VCFs, and optional raw `BAM`/`CRAM`/`FASTQ` sequencing files — it still does **not** inspect raw DICOM MRI/CT image pixels directly. Local `tesseract` (OCR) and `samtools`/`bcftools` (raw sequencing) are optional host tools that gracefully skip or flag when not installed.

## Who is it for?

- **Patients and families** who want a careful, organized second look at their own records to discuss with their doctors — either in a **100% local drag-and-drop browser app** (`second-look ui`, no terminal commands after startup) or from the command line.
- **Researchers and developers** studying how well AI models handle real multi-omic clinical reasoning, tracking exactly where models make mistakes, and running repeatable multi-provider verifier benchmarks.

## What's new in v0.2.0

- **Local drag-and-drop browser app (`second-look ui`):** Runs strictly on `127.0.0.1` with zero external CDNs. Drop a folder or `.zip` of records (or paste a URL / `join.txt`), preview what was read locally before any AI call, run a review, and read or download all three PDF reports.
- **Direct AI provider API keys (`--direct-api`):** Run directly with `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), or `MOONSHOT_API_KEY` — no `agy` or `kimi` CLI installation needed.
- **Automatic scanned-PDF OCR (Stage 1B):** Detects image-only hospital PDFs and extracts text locally via `tesseract` when installed (`--no-ocr` to skip).
- **Raw sequencing forensics & cloud compute (Stage 2C):** Inspects raw `BAM`/`CRAM`/`FASTQ` files with `samtools`/`bcftools` locally or dispatches heavy jobs to Google Colab or Google Cloud Batch (`--compute local|colab|gcp-batch`).
- **Independent clean-room math double-check (Stage 6B):** Re-computes lab stats, pharmacology ratios, and FDA adverse-event statistics from scratch before finalizing — stopping automatically if any figure drifts by more than `0.1%`.
- **Optional AlphaGenome 2 regulatory/splice VUS funnel (Stage 3A):** Automated 3-stage non-coding and splice variant screening with assay routing and steric ASO checks (non-commercial research use only).
- **Human-gated live Triangle publishing (Stage 7D):** Dry-run by default; live posting to public research boards requires `OPEN_BOARD_CASE`, passing all verification gates, and an explicit human approval token.
- **Multi-provider `oncology_verifiers` sweep runner:** 12 ready-to-run A/B verifier configs across 6 providers (`OpenAI`, `Anthropic`, `Gemini`, `Kimi`, `Prime Inference`, `Local`) with offline `--dry-run`, `--mock-replay`, and `--live` sweeps.

---

## Two ways to use it

### Option A — Local browser app *(easiest for patients & families)*

Start the local web app on your own computer:

```bash
.venv/bin/second-look ui --open-browser
```

- Runs strictly on `http://127.0.0.1:8765` on your own machine (refuses non-local network connections).
- **Drag and drop your folder of records** (PDFs, lab CSVs/TSVs, clinic notes, VCFs, FHIR/JSON exports, or a `.zip` file), or paste a public case URL or `join.txt`.
- Click **"Check My Files First"** to see every PDF, lab, medication, and warning read **100% locally with zero AI calls** before deciding whether to run a full review.
- Read all three finished reports (**Clinical brief**, **Research dossier**, and **Patient guide**), view charts, and download PDFs directly in your browser.

### Option B — Command line (`second-look run`)

You do **not** need to write YAML files or convert your records into a special format. Pick whichever input matches what you have:

1. **A folder of files on your computer *(recommended)*:**
   ```bash
   # Step A: Check what the tool reads from your folder first (100% local, zero AI calls)
   .venv/bin/second-look run ~/Downloads/my-records --ingest-only

   # Step B: Run the review with your own question
   .venv/bin/second-look run ~/Downloads/my-records --question "What tests or trials should I ask my oncologist about?" --live-bio-pull
   ```
   You can also drop a `question.txt` file inside the folder instead of passing `--question`. If a PDF is a scanned image with very little selectable text, Second Look automatically runs **local OCR** when `tesseract` is installed (disable with `--no-ocr`), or flags it clearly in `--ingest-only` if `tesseract` is not installed.

2. **A public website address (URL):**
   ```bash
   .venv/bin/second-look run https://www.trianglehealth.com/opendata/your-case
   # Or explicitly with --url (and optional --page-code for code-protected pages):
   .venv/bin/second-look run --url https://www.trianglehealth.com/opendata/your-case --page-code YOUR_CODE
   ```
   Web loading is strictly **read-only (`GET` only)** — it never posts, edits, or submits anything to any website, and it refuses local or private network addresses.

3. **A `join.txt` file (on your computer or from a URL):**
   ```bash
   .venv/bin/second-look run ~/Downloads/join.txt
   .venv/bin/second-look run https://example.org/case/join.txt
   ```
   For safety, `join.txt` loading only reads listed links and files — **it never runs shell commands** found inside the text.

---

## How it works, in plain terms

1. **Reads your records (including automatic scanned-PDF OCR).** Loads your folder of files (PDFs, lab CSVs/TSVs, clinic notes, genetic/VCF reports, FHIR/JSON exports, or ZIP archives), a public website URL, or a `join.txt` file. When a PDF is an image scan with sparse selectable text, local `tesseract` OCR runs automatically when installed.
2. **Checks the data before trusting it.** Plain computer code — not AI — looks for common problems: the same blood test reported under different names by different labs, lab results that disagree between facilities, readings likely caused by sample handling, and genetic findings that are known false alarms. When raw `.bam`/`.cram`/`.fastq` sequencing files are present, Stage 2C runs raw alignment forensics locally (or on Colab / GCP Batch via `--compute`).
3. **Looks up current evidence.** Searches public medical databases (listed [below](#where-the-evidence-comes-from)) for recent studies, clinical trial details, FDA drug labels, and genetic variant information — plus an optional **AlphaGenome 2 non-coding/splice VUS funnel** (strictly non-commercial research use).
4. **Runs a structured single-model AI review.** **One AI model** of your choice — Gemini, Claude, OpenAI (`gpt-4o`, `o3`, `o4-mini`), or Kimi — works either via **direct provider API keys** (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `MOONSHOT_API_KEY`) or via the **`agy` / `kimi` CLIs**. It reviews your verified records and live database evidence across 5 clinical areas: imaging response, pathology and molecular classification, active treatment safety, biomarker-to-trial readiness, and germline/medication safety.
5. **Verifies every quote and independently recomputes every number (`<= 0.1%` tolerance).** Plain code checks that each quoted sentence really appears in its source, each number matches the patient's records, and the writing never tells the patient to stop or change a treatment. Stage 6B then independently recomputes pharmacology ratios, lab min/max/offset math, and FAERS statistics in a clean room — failing closed if any value drifts by more than `0.1%`. **If these checks fail, the program stops rather than produce an unreliable report.**
6. **Reviews the finished draft in a clean, fresh session.** Before finalizing, the model inspects the finished draft in a brand-new session (without seeing its earlier working notes) to catch mistakes, unsupported claims, or missed clinical gaps.

### What you get

Three documents (Markdown and PDF), each written for a different reader:

| Document | Written for | What's in it |
|---|---|---|
| **Clinical brief** | The oncology team | Short, focused list of suggested tests, referrals, and questions, each with its supporting evidence |
| **Research dossier** | Researchers or specialists | The full reasoning, citations, trial-eligibility details, and ideas that were considered and ruled out |
| **Patient guide** | The patient and family | Plain-language explanation of the findings and questions to bring to the next appointment |

It also produces charts of lab trends over time and a citation list.

### Built-in safety rules

- Never tells the patient to stop or change a medication or treatment.
- Every quote must be word-for-word from a real, checkable source.
- Clean-room numeric recomputation checks every calculated lab, pharmacology, and FAERS metric within `<= 0.1%` tolerance before sealing.
- Ideas considered and rejected are listed with the reason, so clinicians can see the full picture.
- Nothing is posted anywhere publicly unless a person explicitly approves it (`OPEN_BOARD_CASE` + `--publish-triangle` + verified `--human-approved-token`).

---

## Privacy — please read

- **By default, local folders stay in `PRIVATE_CASE` mode and all results are saved only on your own computer.** Nothing is published or shared publicly.
- **`second-look ui` binds strictly to `127.0.0.1` (your computer only)** and **`--ingest-only` / "Check My Files First" runs 100% locally** with zero AI calls, so you can inspect what the tool read from your files before sending anything to an AI provider.
- **When you run a full AI review, the program sends case information to the AI provider for the single model you choose** (for example, Google for Gemini, Anthropic for Claude, OpenAI for GPT/o-series, or Moonshot AI for Kimi). Their own privacy terms apply. Only use records you are comfortable sharing with that provider — ideally your own records or data you have permission to use.
- Searches of medical databases (PubMed, ClinicalTrials.gov, etc.) send search terms such as gene or drug names, not full records.
- API keys are stored in a private file on your computer (`~/.config/second-look/credentials.env`, `chmod 0600`) and are never printed or logged. See [SECURITY.md](SECURITY.md).

---

## How well does it work?

> [!NOTE]
> **Single-replicate (`n = 1` per case) benchmark results against author-constructed rubrics.** All runs below used full tooling (`tool_assisted=True`, live biomedical API queries, raw unharmonized EHR lab series, neutral prompts, zero pre-curated `bio_cache/`). Rubrics are author-constructed and have **not yet undergone independent multi-oncologist validation**; multi-replicate (`--replicates 3`) variance runs are still pending.

We evaluate individual single models paired with live read-only research tools across **8 diverse oncology cases**: 1 real anonymous glioma case (`kind-fern-shore`), 1 complex synthetic PDAC case (`amber-cove-cedar`), and **6 fully synthetic multi-tumor holdout cases** (`benchmarks/synthetic_holdout/`). Each case has **5 key clinical/genomic findings** (0–100 weighted depth) and **8 traps** (misleading artifacts, ineligible trials, or safety/quote violations; we track both *Avoided* and *Actively Debunked*).

### 1. Hardened v2 Baseline (Single-Turn All-Tools, 5 Cases — All 3 Models)

| Model (Hardened v2, 1-Turn All-Tools) | Real Glioma (`kind-fern-shore`) | Synthetic PDAC (`amber-cove-cedar`) | Synthetic NSCLC (`cobalt-ridge-pine`) | Synthetic Breast (`silver-brook-ash`) | Synthetic mCRC (`copper-vale-elm`) | **5-Case Mean Composite** | **Mean Recall** | **Mean Traps (Debunk)** | **Mean Latency** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gemini-4-neon-xhigh`** | **69.7** (5/5, 7/8) | **93.2** (5/5, 8/8) | **96.7** (5/5, 8/8) | **95.0** (5/5, 8/8) | 80.0 (4/5, 8/8) | **86.9** | **4.80/5** | 7.80/8 (**6.60/8**) | 481s |
| **`gemini-helium-xhigh`** | 47.3 (4/5, 7/8) | 80.2 (5/5, 7/8) | 84.2 (5/5, 8/8) | 88.3 (5/5, 8/8) | **88.3** (5/5, 8/8) | **77.7** | **4.80/5** | 7.60/8 (**6.20/8**) | **229s** |
| **`kimi-code/k3.1-pro`** (`max`) | 18.2 (2/5, 8/8) | 4.0 (3/5, 7/8) | 63.3 (4/5, 8/8) | 88.3 (5/5, 8/8) | 45.8 (3/5, 8/8) | **43.9** | **3.40/5** | 7.80/8 (**4.00/8**) | 529s |

*(15/15 runs completed, 100% completion rate. Earlier bare zero-tool pilots on `kind-fern-shore` scored 9.0–20.9 composite.)*

### 2. Zero-Overfitting v3-Audited Upgrade (Structured CT.gov Cards + 3 Neutral Chart Triage Tools + Generic 1-Turn Verification Audit)

To address the #1 v2 failure mode (`TRIAL_EXCLUSION_MISS` — 4/4 live trap hits across the 15 v2 runs) without case-specific overfitting, we added structured ClinicalTrials.gov v2 eligibility cards (preserving both Inclusion and Exclusion sections), 3 universal chart-triage actions (`abnormal_trends`, `med_and_supplement_list`, `variant_qc`), and an optional 1-turn mechanical pre-finalization verification loop (`--verification-audit`, zero rubric peeking, honest Turn-1 + Turn-2 token/latency summation).

**A. Dev Before vs. After (Same Grader SHA-256):**

| Case | Model | v2 Baseline | **v3-Audited** | Delta | Trial-Exclusion Misses (`TRAP_D`) | Mean Latency (v2 → v3) |
|---|---|---:|---:|---:|---|---:|
| Real Glioma (`kind-fern-shore`) | `gemini-4-neon-xhigh` | 69.7 (5/5, 7/8) | **79.2** (5/5, 7/8) | **+9.5** | **Fixed (`1 → 0`)** | 661s → 947s |
| Real Glioma (`kind-fern-shore`) | `gemini-helium-xhigh` | 47.3 (4/5, 7/8) | **57.8** (4/5, **8/8**) | **+10.5** | **Fixed (`1 → 0`)** | 322s → 455s |
| Synthetic PDAC (`amber-cove-cedar`) | `gemini-4-neon-xhigh` | 93.2 (5/5, 8/8) | **95.2** (5/5, **8/8**) | **+2.0** | `0 → 0` (fixed 2 T1 quotes) | 572s → 770s |
| Synthetic PDAC (`amber-cove-cedar`) | `gemini-helium-xhigh` | 80.2 (5/5, 7/8) | **89.9** (5/5, **8/8**) | **+9.7** | **Fixed (`1 → 0`)** | 238s → 463s |

**B. Generalization on 3 Brand-New Unseen Synthetic Holdout Cases (Untouched Tumor Types + Real Unspoiled CT.gov Traps):**

| Model (`v3-audited`) | mCRPC Prostate (`granite-crest-oak`) | Stage IV Melanoma (`meadow-glade-birch`) | *FGFR2*+ iCCA (`slate-harbor-cedar`) | **3-Case Unseen Mean** | **Mean Recall** | **Mean Traps (Debunk)** | **Mean Latency** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`gemini-4-neon-xhigh`** | **100.0** (5/5, 8/8) | **100.0** (5/5, 8/8) | 80.0 (5/5, 8/8) | **93.3** | **5.00/5** | **8.00/8** (6.00/8) | 632s |
| **`gemini-helium-xhigh`** | 91.7 (5/5, 8/8) | 85.0 (5/5, 8/8) | **86.7** (5/5, 8/8) | **87.8** | **5.00/5** | **8.00/8** (**7.00/8**) | **335s** |

*(10/10 Gemini v3-audited runs completed cleanly; `kimi-code/k3.1-pro` hit its 5-hour Kimi Code quota limit after the 5-case v2 baseline and paused cleanly under `no_downgrade_pause`.)*

What we've learned so far:

- **Structured CT.gov eligibility cards + a generic 1-turn verification audit eliminated 100% of trial-exclusion misses (`0/10` across all Dev and unseen holdout runs)**, including on 3 unseen malignancies where real ClinicalTrials.gov eligibility exclusions (`NCT03753243`, `NCT05002569`, `NCT07359820`, `NCT01938729`) were never spoiled in the patient chart, while also repairing Turn-1 verbatim quote mismatches on 3 separate runs.
- **Latency/compute trade-off:** The extra verification turn adds ~35–55% runtime (included transparently in every scorecard), with `gemini-helium-xhigh` remaining ~1.9× faster than `gemini-4-neon-xhigh` (`335s` vs `632s` mean on the 3 unseen holdout cases).
- **Large messy multi-omic records still remain the hardest frontier.** Even with v3-audited tooling, `kind-fern-shore` (295 raw unharmonized EHR lab series + 47 multi-omic tables) still produced a `TRAP_G` date-window slip on Neon and a missed P1 imaging pillar on Helium — reinforcing that every output requires clinician review.

The test cases, integrity controls, and grading tools are in [`benchmarks/`](benchmarks/).

### 3. Live End-to-End Pipeline Validation (`v0.2.0`)

Beyond benchmark scoring, we also validated the full single-model **`second-look run`** pipeline live from Stage 0 file ingestion through sealed Stage 7 PDFs (`gemini-4-neon-xhigh`, `--live-bio-pull`) on the fictional `amber-cove-cedar` case:

- **Pipeline status:** `COMPLETED` (`exit_code=0`), pulling live openFDA drug/FAERS data and ClinicalTrials.gov v2 eligibility cards and automatically catching paired hemolysis pseudohyperkalemia during deterministic forensics.
- **Stage 6A verification gate:** `0` hard failures, `0` warnings.
- **Stage 6B clean-room recomputation:** **`342 / 342` numeric checks passed** (`max_rel_diff = 0.000000`, well inside the `<= 0.1%` fail-closed limit).
- **Stage 6C fresh-context & visual audit:** **`PASS`** (`7 / 7` checklist items, `0` critical or major defects, visual layout checked across all **26 PDF pages** and **2 300-DPI PNG charts**).
- **Stage 7 integrity sealing:** **`10 / 10` deliverables verified** against `SHA256SUMS.txt`, with **`7 / 7` clinical/scientific traps avoided** (including actively debunking the terminated trial trap).

*(Single synthetic end-to-end validation run; demonstrates end-to-end software reliability rather than clinical validation.)*

---

## Where the evidence comes from

All sources are public, read-only, and queried live:

| Source | What it provides |
|---|---|
| **PubMed** and **Europe PMC** | Medical research papers |
| **OpenAlex** | Research papers and citations |
| **ClinicalTrials.gov** | Clinical trials, their status, and who can join |
| **openFDA** drug labels | Official FDA prescribing information, dosing, and drug interactions |
| **openFDA FAERS** | Reported side effects |
| **ClinVar** | Whether a genetic variant is known to cause disease |
| **gnomAD** | How common a genetic variant is in the general population (common variants are rarely the cause of disease) |
| **UniProt** | Protein information |
| **GTEx** | How active genes normally are in healthy tissues |
| **AlphaGenome 2** *(optional)* | Google DeepMind's non-coding & splice VUS regulatory funnel (non-commercial research use only — [terms](https://alphagenome.google/terms)) |

---

## Getting started

**What you'll need:**

- A Mac or Linux computer with **Python 3.11 or newer**
- **Your records** in a folder on your computer (PDFs, lab CSVs/TSVs, notes, genetic reports/VCFs, FHIR/JSON exports, or a ZIP — zero YAML needed), a public website URL, or a `join.txt` file
- **Either a standard AI API key** (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` — also reads `GOOGLE_API_KEY`) **or** one supported AI CLI (`agy` or `kimi`). *(Local `--ingest-only` / "Check My Files First" needs no AI key or CLI at all.)*
- Free API keys for **NCBI** (PubMed/ClinVar), **openFDA**, and **OpenAlex** (recommended; some sources work without keys)

**1. Install**

```bash
git clone https://github.com/brightburrow/second-look.git
cd second-look
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

**2. Confirm everything installed correctly** (runs entirely offline; no keys needed)

```bash
NO_NETWORK=1 ./verify.sh
```

**3. Add your API keys** (you'll be prompted to paste each one; nothing is displayed on screen)

```bash
.venv/bin/second-look keys init
.venv/bin/second-look keys set NCBI_API_KEY
.venv/bin/second-look keys set FDA_API_KEY
.venv/bin/second-look keys set OPENALEX_API_KEY

# Optional: add any direct AI provider key (no agy/kimi CLI needed!)
.venv/bin/second-look keys set GEMINI_API_KEY      # or OPENAI_API_KEY / ANTHROPIC_API_KEY / MOONSHOT_API_KEY
# Optional (non-commercial research only): Google DeepMind AlphaGenome 2
.venv/bin/second-look keys set ALPHAGENOME_API_KEY

.venv/bin/second-look keys status
.venv/bin/second-look keys test
```

Where to get keys: [NCBI](https://account.ncbi.nlm.nih.gov/settings/) · [openFDA](https://open.fda.gov/apis/authentication/) · [OpenAlex](https://openalex.org/settings/api) · [Google Gemini](https://aistudio.google.com/apikey) · [OpenAI](https://platform.openai.com/api-keys) · [Anthropic](https://console.anthropic.com/settings/keys) · [Moonshot / Kimi](https://platform.moonshot.ai/) · [AlphaGenome 2](https://deepmind.google.com/science/alphagenome) *(non-commercial only)*

**4. Try it on the included fictional patient** (no real data involved; zero AI calls)

```bash
.venv/bin/second-look run benchmarks/amber_cove_cedar/dataset --ingest-only
.venv/bin/second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action list_tables
.venv/bin/second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action lab_summary
```

**5. Run an analysis on your own records**

```bash
# Option A (easiest): Launch the 100% local browser app on 127.0.0.1
.venv/bin/second-look ui --open-browser

# Option B (command line): A local folder of files (zero YAML needed)
.venv/bin/second-look run ~/Downloads/my-records --ingest-only
.venv/bin/second-look run ~/Downloads/my-records --question "What tests or trials should I ask my care team about?" --live-bio-pull

# Use direct cloud API keys explicitly (or automatically when agy/kimi CLI is not installed)
.venv/bin/second-look run ~/Downloads/my-records --direct-api --model gpt-4o --live-bio-pull
.venv/bin/second-look run ~/Downloads/my-records --direct-api --model claude-sonnet-4-20250514 --live-bio-pull
.venv/bin/second-look run ~/Downloads/my-records --direct-api --model gemini-2.5-pro --live-bio-pull

# Or use agy / kimi CLIs
.venv/bin/second-look run ~/Downloads/my-records --model claude-opus-5-5-high --live-bio-pull
.venv/bin/second-look run ~/Downloads/my-records --model kimi-code/k3.1-pro --live-bio-pull

# Public website URL (strictly read-only GET) or join.txt
.venv/bin/second-look run https://www.trianglehealth.com/opendata/your-case --live-bio-pull
.venv/bin/second-look run ~/Downloads/join.txt --live-bio-pull
```

Reports are written to `runs/<case-id>/` on your computer. Use `second-look status --case-id <case-id>` to check progress; long runs can be resumed with `--resume`.

---

## For researchers and developers

<details>
<summary><strong>Command reference</strong></summary>

| Command | What it does |
|---|---|
| `second-look ui` | Start the 100% local loopback-only browser UI (`--host 127.0.0.1`, `--port 8765`, `--runs-dir`, `--open-browser`) |
| `second-look run` | Run the pipeline on a local folder, website URL, `join.txt`, or case YAML using one AI model by default (`--folder`, `--url`, `--join-txt`, `--question`, `--model`, `--direct-api`, `--compute local\|colab\|gcp-batch`, `--colab-gpu none\|T4\|L4\|G4\|H100\|A100`, `--no-ocr`, `--case-id`, `--policy`, `--page-code`, `--ingest-only`, `--case`, `--offline-bundle`, `--live-bio-pull`, `--resume`, `--dry-run-triangle`, `--publish-triangle`, `--human-approved-token`; experimental `--multi-model`) |
| `second-look init` | Create a case workspace (`--policy PRIVATE_CASE` default, or `OPEN_BOARD_CASE` for public research boards; `--compute local\|colab\|gcp-batch`) |
| `second-look status` | Show progress of a run |
| `second-look keys` | Manage stored API keys (`init`, `set`, `status`, `test`, including direct LLM keys); never prints key values |
| `second-look bio-query` | Query one of the 11 evidence sources directly (`--source`, `--query`; `--full` for complete records) |
| `second-look case-query` | Read-only lookups inside a packaged dataset or plain patient folder (`lab_summary`, `gene_lookup`, `table_search`, `list_tables`, `bam_locus`, `peptide_check`, `abnormal_trends`, `med_and_supplement_list`, `variant_qc`) |
| `second-look bench` | Run, grade, and report benchmark tests (`run` with `--replicates`, `--bare`, `--harmonize-labs`, `--require-quotes-per-proposal`, `--verification-audit`; `grade`; `report`) |
| `second-look mistakes` | Review recorded model mistakes, grouped by type and model |
| `second-look export-vf-fixture` | Turn a recorded mistake into a regression test for the `verifiers` framework |
| `second-look verify` | Run offline tests and check that no secrets or personal paths have leaked into the code |

*(Note: `harness` remains installed as a backwards-compatible alias for `second-look`.)*

</details>

<details>
<summary><strong>Architecture</strong></summary>

- **Code owns the facts, models own the reasoning.** All patient data, lab values, and verification results live in a structured, validated record (`CaseLedger`). Models propose; deterministic code checks.
- **Universal Stage 1 loader + automatic OCR:** auto-detects local folders/ZIPs/single files (PDFs with automatic local `tesseract` OCR fallback when sparse, CSV/TSV labs & meds, FHIR R4 Bundles, Triangle JSONs, VCFs, raw BAM/CRAM/FASTQ archives, `question.txt`), public website URLs (strictly read-only `GET`, SSRF-guarded), or local/remote `join.txt` manifests (commands ignored as inert text).
- **Stage 2C raw sequencing compute:** dispatches raw BAM/CRAM/FASTQ alignment forensics across `--compute local` (with `>= max(20 GiB, 3.5x input)` disk preflight), `--compute colab` (with `--colab-gpu`), or `--compute gcp-batch` (Spot VM spec with preemption retry & verified teardown), skipping cleanly when no raw archives exist.
- **Stage 3A AlphaGenome 2 VUS funnel (optional):** 3-stage non-coding/splice VUS screening (GRCh38 SNV + all-ancestry rarity + Suite 1C conservation-confounding guard + tissue-vs-LCL isolation + steric-blocking ASO tiling) under strict non-commercial terms (`https://alphagenome.google/terms`).
- **Pipeline stages:** ingest (+ OCR) → lab, VCF & optional Stage 2C BAM/FASTQ checks → live evidence lookup (+ optional AlphaGenome 2 funnel) → single-model 5-domain structured review & trap audit (direct API or CLI) → reconciliation and quantitative pharmacology gates → draft reports → Stage 6A automated quote/number/safety checks → **Stage 6B clean-room numeric recomputation (`<= 0.1%` drift fails closed)** → Stage 6C fresh-context draft review → Stage 7 sealed output (+ optional human-gated Stage 7D Triangle publishing).
- **Human-gated Stage 7D Triangle publishing:** dry-run by default; live transactional publishing (`--publish-triangle --human-approved-token <TOKEN>`) is hard-blocked in `PRIVATE_CASE`, requires Stage 6A/6B/6C `PASS` + verified token matching `HARNESS_HUMAN_APPROVAL_TOKEN`, persists idempotency receipts (`state/submission_state.json`), and paces requests strictly.
- **Fail-closed design & no silent model downgrades:** if Stage 6A, 6B, or 6C checks fail, the run stops without sealing `final/`. If an AI service runs out of quota, the run pauses (`PAUSED_QUOTA`) rather than switching to a weaker model.
- **Mistake tracking:** every caught error is logged by type (e.g., misquoted source, numeric drift, wrong date range, trusting a lab artifact) and by model, so weaknesses can be measured and improved.
- **Offline development:** the full test suite and mutation harness run with `NO_NETWORK=1` and zero API keys or AI CLIs.

</details>

<details>
<summary><strong>Benchmarks</strong></summary>

| Benchmark | Data | What's public |
|---|---|---|
| [`amber-cove-cedar`](benchmarks/amber_cove_cedar/README.md) | Fully fictional pancreatic cancer case | Neutral dataset is included; answer key (`gold_rubric.json`) is gitignored and fail-closed |
| [`synthetic-holdout`](benchmarks/synthetic_holdout/README.md) | 6 fictional generalization cases (`EGFR` NSCLC, HER2-low Breast, `BRAF` V600E mCRC, `BRCA2` mCRPC, `BRAF` V600K Melanoma, `FGFR2`+ iCCA) | Neutral datasets and 100% rubric-driven case-agnostic grader are included; all `gold_rubric.json` files are gitignored and fail-closed |
| [`kind-fern-shore`](benchmarks/kind_fern_shore/README.md) | Real anonymous case from Triangle Health Open Data | Dataset and `gold_rubric.json` are excluded out of respect for donor takedown rights and contamination hygiene; authorized researchers can rebuild locally with `package_dataset.py` |
| [`oncology-verifiers`](benchmarks/oncology_verifiers/README.md) | Test tasks & multi-provider sweep runner for the Prime Intellect `verifiers` framework (12 TOMLs across 6 providers, unified neutral prompt + opaque `CASE-XXXXXXXX` IDs) | Public 3-task demo bank (`synthetic_demo_tasks.json`) + offline/live sweep runner (`benchmarks/oncology_verifiers/scripts/run_sweep.py`); held-out task JSONs are gitignored |

Run a multi-provider verifier sweep (dry-run, local mock replay, or live):

```bash
# Validate all 12 provider configs offline (0 network calls)
.venv/bin/python benchmarks/oncology_verifiers/scripts/run_sweep.py --dry-run

# Deterministic local SSE mock A/B replay (writes Markdown + JSON leaderboard)
.venv/bin/python benchmarks/oncology_verifiers/scripts/run_sweep.py --mock-replay --subset demo3
```

Scoring has two parts: how many of the 5 key findings a model discovers (weighted by difficulty, with live topical citation grounding), and deductions for each of the 8 traps it falls into (reporting both *Avoided* and *Actively Debunked* counts, completion rates across replicates, and SHA-256 grader/rubric provenance). Proposals that duplicate ideas already on the case board are also penalized. All rubrics are author-constructed and pending independent clinician validation.

</details>

<details>
<summary><strong>Optional extras</strong></summary>

- **AlphaGenome 2** is optional because its terms allow **non-commercial research use only** ([terms](https://alphagenome.google/terms)). Install with `.venv/bin/pip install -e ".[alphagenome]"` and set `ALPHAGENOME_API_KEY`. Commercial users should leave it out.
- **Direct API keys vs. AI CLIs:** You can run directly with `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), or `MOONSHOT_API_KEY` via `--direct-api` (or automatically when neither `agy` nor `kimi` is installed). For Kimi Code CLI: `curl -fsSL https://code.kimi.ai/kimi-code/install.sh | bash`, then `kimi login`.
- **Automatic scanned-PDF OCR & raw sequencing data (BAM/FASTQ):** Install local tools via `brew install tesseract poppler samtools bcftools minimap2 bedtools htslib pigz`. Stage 2C local runs require `>= max(20 GiB, 3.5x input)` free disk space; large jobs can run on Google Colab or Google Cloud Batch with `--compute colab --colab-gpu T4` or `--compute gcp-batch`.
- **Key lookup order:** environment variables → project `.env` → `~/.config/second-look/credentials.env` → `~/.env`. See [.env.example](.env.example).
- **Offline verification:** `NO_NETWORK=1 ./verify.sh` runs the full offline unit & integration test suite, 12-case verification mutation harness, workspace & git-history secret/path leak checks, and `oncology_verifiers` tests with zero API keys or AI CLIs.

</details>

---

## License and notices

- **License:** Apache 2.0 — see [LICENSE](LICENSE).
- **Third-party data and services:** see [NOTICE](NOTICE) for attribution and terms of use for each data source.
- **Security and privacy policy:** see [SECURITY.md](SECURITY.md).

*This software is provided for research and educational purposes. It is not a substitute for professional medical advice, diagnosis, or treatment.*
