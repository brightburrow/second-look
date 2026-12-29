# Second Look

**A careful, checkable second look at your own cancer records. It runs on your own computer.**

[![CI](https://github.com/brightburrow/second-look/actions/workflows/ci.yml/badge.svg)](https://github.com/brightburrow/second-look/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Version 0.3.0](https://img.shields.io/badge/version-0.3.0-informational.svg)

> [!IMPORTANT]
> **This is research software, not medical advice.** It is not a medical device and has not been clinically validated. It can be wrong. Nothing it produces should be used to start, stop, or change any treatment. Its purpose is to help you prepare better questions for your doctors. **Always review its output with your own care team.**

## Contents

- [What it does](#what-it-does)
- [What's new in v0.3.0 (NCI Comprehensive Cancer Center Edition)](#whats-new-in-v030-nci-comprehensive-cancer-center-edition)
- [Example output](#example-output)
- [Who it's for](#whos-it-for)
- [Privacy at a glance](#privacy-at-a-glance)
- [Quick start](#quick-start)
- [Choosing an AI model](#choosing-an-ai-model)
- [What you get](#what-you-get)
- [How it works](#how-it-works)
- [How well does it work?](#how-well-does-it-work)
- [Where the evidence comes from](#where-the-evidence-comes-from)
- [Troubleshooting and FAQ](#troubleshooting-and-faq)
- [Glossary](#glossary)
- [For researchers and developers](#for-researchers-and-developers)
- [Contributing, citing, and license](#contributing-citing-and-license)

---

## What it does

After a short appointment, many patients leave with records scattered across portals and PDFs: clinic notes, scan reports, years of blood tests, pathology and genetic reports, and sometimes raw tumor sequencing files. A careful side-by-side review of all of it catches data errors, reads every clinical trial's fine print, and notices tests that haven't been done. That kind of review mostly happens at large cancer centers. Second Look tries to make it available to anyone.

1. **It reads your records as they are.** Give it a folder or ZIP file of PDFs (scanned PDFs and vendor-agnostic NGS reports too), spreadsheets (`.csv`, `.xlsx`), clinic notes (`.docx`, `.txt`), genetic sequencing files, hospital health-record exports (FHIR and HL7 C-CDA XML), or **metadata-only DICOM headers** (scan dates, modality, body part, slice thickness, and contrast protocol — never raw image pixels). You don't need to reformat anything.
2. **It checks the data before trusting it.** Ordinary code, not AI, catches:
   - the same blood test listed under different names at different labs, results that shift between labs, and readings caused by how a sample was handled
   - 14-analyte CTCAE v5/v6 lab grades, clinical dosing/organ-function calculators (corrected calcium, CrCl, BSA, Carboplatin AUC, hepatic function), and oncology pharmacy risks (PPI–TKI absorption, QTc + electrolytes, herbal/OTC/biotin, missing ASCO/NCCN/CPIC baseline screenings)
   - genetic false alarms, suspected clonal hematopoiesis (CHIP), tumor-only germline conversion flags (ESMO PMWG), 5-point tissue/assay adequacy blind spots, and 9-marker pan-tumor biomarker gaps
   - serial scan response calculations (RECIST 1.1, iRECIST, RANO 2.0, Lugano) from structured lesion measurements
3. **It looks up current evidence** (optional) across **19 read-only sources** — 17 open public databases plus 2 optional non-commercial extras (AlphaGenome 2 and MSKCC OncoKB) — including PubMed, ClinicalTrials.gov, NCI Clinical Trials, CIViC, CPIC, ClinPGx, openFDA & NLM DailyMed drug labels, Ensembl VEP, cBioPortal, and ClinVar.
4. **It uses one AI model you choose** (Gemini, Claude, OpenAI, or Kimi) to review **7 NCI-CCC multidisciplinary tumor-board areas**, looking for:
   - **tests not yet done** that could clarify risk, staging, or biomarker options
   - **clinical trials worth asking about** (checked for per-site US recruiting status, age/sex, lab/ECOG/washout/CNS criteria, plus FDA Expanded Access, ComboMATCH, MyeloMATCH, and TAPUR cues), alongside trials that only *appear* to fit
   - **medication interactions** (gastric-pH vs. CYP/UGT), herbal/OTC interferences, and inherited differences in how your body processes drugs
   - **side effects, locoregional/staging options, and supportive whole-patient care** that may merit a specialist or tumor-board discussion
   - **alarming results that are probably errors**, listed separately with the reasoning
5. **It checks its own work.**
   - Every quote is matched word for word against its source.
   - Every number — including lab stats, clinical calculators, pharmacology ratios, FDA side-effect statistics, and serial scan response measurements — is recomputed independently; a difference of more than 0.1% stops the run.
   - Any wording that tells you to start, stop, or change a treatment is blocked.
   - A fresh AI session then reviews the finished draft.
6. **It writes three reports:** a plain-language **Patient Guide** (with a tailored **"Records & Tests to Request"** checklist), an oncologist-ready **Clinical Brief** (with a Page-1 **Tumor Board Executive Summary**), and a detailed **Research Dossier**. A 300-DPI **Master Oncology Swimmer Plot**, lab and FDA charts, and a citation list come with them, and everything is saved only on your computer.

Second Look does **not** diagnose, prescribe, or decide anything. It prepares questions and evidence for your clinicians to evaluate.

> [!NOTE]
> **Not supported yet:**
> - **Raw scan image pixels.** Second Look reads written radiology *reports* and **metadata-only DICOM headers** (`StudyDate`, `Modality`, `BodyPartExamined`, `SliceThickness`, `Contrast`) to build an imaging timeline and flag scan comparability differences — it **never** inspects or interprets raw MRI/CT/PET image pixels.
> - **Windows.** It is not tested on Windows (see the [FAQ](#troubleshooting-and-faq)).

---

## What's new in v0.3.0 (NCI Comprehensive Cancer Center Edition)

Version `0.3.0` brings comprehensive cancer-center tumor-board workflows to Second Look with **zero new mandatory core dependencies**:

- **Deterministic Clinical Forensics & Trials (Wave 1):**
  - **Trial eligibility & non-trial access cues:** Per-site US recruiting status (`global_recruiting_zero_us_sites`), structured age/sex checks, quantitative eligibility matching (ANC, platelets, hemoglobin, bilirubin, AST/ALT, CrCl/eGFR, QTcF, ECOG PS, prior lines, washout windows, active CNS metastases, and leptomeningeal disease), plus non-directive FDA Expanded Access, NCI ComboMATCH / MyeloMATCH, and ASCO TAPUR cues when no eligible local recruiting trial is open.
  - **Expanded FDA labels & DDI separation:** Pulls full FDA Boxed Warnings and Sections 1, 4, and 8, separating gastric-pH / acid-reducing agent interactions from CYP/UGT drug–drug interactions.
  - **14-analyte CTCAE v5.0/v6.0 lab grading & verified clinical calculators:** Automatic deterministic grading (`ANC`, `Platelets`, `Hemoglobin`, `ALT`, `AST`, `ALP`, `Total Bilirubin`, `Creatinine`, `Potassium`, `Sodium`, `Calcium`, `Magnesium`, `Glucose`, `TSH`) and clinical calculators (**Albumin-corrected Calcium, Cockcroft-Gault CrCl, Mosteller BSA, Carboplatin Calvert AUC, NCI-ODWG Hepatic Group, Child-Pugh, ALP bone-vs-hepatic fractionation, steroid-induced lab effects**) independently re-verified in Stage 6B clean room (`<= 0.1%` tolerance).
  - **Oncology pharmacy & omics forensics:** PPI–TKI absorption interactions, cumulative QTc burden with electrolyte pairing, herbal/OTC/biotin interference, ASCO/NCCN/CPIC baseline screening checks, clonal hematopoiesis (**CHIP**) detection, **ESMO PMWG** tumor-only germline conversion triage, a **5-point pre-analytical tissue & assay adequacy audit**, and a **9-marker pan-tumor biomarker completeness matrix** (`MSI-H/dMMR`, `TMB-H`, `HER2 IHC 3+`, `NTRK1/2/3`, `RET`, `BRAF V600E`, `NRG1`, `HRD/BRCA1/2`, `POLE/POLD1`).
- **19 Read-Only Precision-Oncology Live APIs (Wave 2):**
  - **17 open-access databases** plus **2 optional non-commercial research extras** (**AlphaGenome 2** and **MSKCC OncoKB**, the latter strictly opt-in via `ONCOKB_API_KEY` with mandatory [`https://www.oncokb.org/terms`](https://www.oncokb.org/terms) provenance attribution).
  - Adds `civic` (CC0 1.0), `cpic`, `clinpgx`, `ensembl_vep` (with genome-wide GRCh37 ↔ GRCh38 coordinate liftover), `cbioportal`, `dailymed`, `nci_trials`, and opt-in `oncokb`.
- **7-Domain MDTB, Real-World Ingestion & Oncologist UX (Wave 3):**
  - Expanded coverage from **5 to 7 NCI-CCC domains**, adding **Locoregional / Staging MDTB** and **Supportive / Whole-Patient Care**.
  - Deterministic serial scan response calculators for **RECIST 1.1, iRECIST, RANO 2.0, and Lugano 2014**, independently re-verified in Stage 6B clean room (`<= 0.1%` tolerance).
  - Zero-dependency (Python stdlib-only) ingestion for **HL7 C-CDA XML**, **`.docx`**, **`.xlsx`**, **metadata-only DICOM headers** (`StudyDate`, `Modality`, `BodyPartExamined`, `SliceThickness`, `Contrast` — never pixel data), and **vendor-agnostic NGS PDF metadata**.
  - Oncologist-ready **Page-1 Tumor Board Executive Summary** in Channel A (Executive One-Liner, chronological Lines-of-Therapy table, Pan-Tumor Biomarker & Workup Completeness Scorecard, CTCAE/Organ-Function snapshot), plain-language **"Records & Tests to Request"** checklist in Channel C, **300-DPI Master Oncology Swimmer Plot**, and upgraded local `127.0.0.1` browser UI showing multi-format ingestion counts, imaging comparability hints, workup gaps, and the Swimmer Plot.
- **Pan-Oncology Synthetic Holdout Benchmarks (Wave 4):**
  - `benchmarks/synthetic_holdout/` now includes **9** 100% synthetic generalization cases — adding relapsed/refractory CLL/DLBCL (`birch_hollow_flint`), Multiple Myeloma (`iron_creek_quartz`), and Sarcoma/CUP + Oligoprogressive Solid Tumor (`cedar_bluff_shale`) alongside the 6 solid-tumor cases.

---

## Example output

These excerpts come from a full run on `amber-cove-cedar`, a **fully fictional** pancreatic cancer patient included in this repository. All the output files are in [docs/examples/amber-cove-cedar/](docs/examples/amber-cove-cedar/).

**From the Patient Guide:**

> **Prioritized Questions for Your Next Oncology Appointment**
>
> 3. Could variations in Hemolysis Index, Potassium reflect assay or specimen-handling differences between outside laboratories rather than a true biological change, and should repeat testing be standardized at one hospital lab?
>
> 4. For future contingency planning if imaging ever changes, are studies such as NCT06593431 worth keeping on file for tumor-board review?

**Lab trend chart.** In this example, the high potassium readings came from one lab and from damaged (hemolyzed) blood samples. Second Look flagged them as a probable artifact rather than a real problem:

<img src="docs/examples/amber-cove-cedar/figures/lab_trajectory.png" alt="Lab trend chart for the fictional amber-cove-cedar case, showing potassium from two labs with an analytical offset flag, and rising ALT, ALP and GGT" width="600">

---

## Who it's for

- **Patients and families** who want an organized second look at their own records to discuss with their doctors. Installing it takes a few commands in a terminal, which someone can help you with. After that, the browser app needs no commands.
- **Researchers and developers** studying how well AI models handle real clinical reasoning across many data types. It records exactly where models make mistakes and includes repeatable multi-provider benchmarks.

**It is not for:**

- making or changing treatment decisions
- urgent or emergency questions (contact your care team)
- clinical use in place of a qualified professional
- commercial use of the optional AlphaGenome 2 or MSKCC OncoKB components, which are licensed for non-commercial research use only

---

## Privacy at a glance

- **By default, everything stays on your computer.** Local folders run in `PRIVATE_CASE` mode, and reports are saved only in `runs/<case-id>/`.
- **Checking your files is fully local.** "Check My Files First" in the browser app (or `--ingest-only` on the command line) reads your files without calling any AI.
- **A full review sends your case information to the AI provider you choose.** That means Google for Gemini, Anthropic for Claude, OpenAI for GPT models, or Moonshot AI for Kimi, and their privacy terms apply. **Second Look does not remove names or other identifiers before sending.** If that matters to you, remove them from your files first.
- **Database searches send only search terms**, such as gene or drug names, never your full records.
- **Nothing is ever posted publicly without a person's explicit approval.**

The full details are in [Privacy and security](#privacy-and-security) and [SECURITY.md](SECURITY.md).

---

## Quick start

### 1. What you'll need

- **A Mac or Linux computer** with **Python 3.11 or newer** and **git**
- **For a full AI review:** an account with **one** AI provider. You can use either:
  - an API key: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), or `MOONSHOT_API_KEY`
  - an installed AI CLI: `agy` or `kimi`

  You don't need either one to check your files or try the demo.
- **Recommended for live evidence lookups:** free API keys for NCBI (PubMed/ClinVar), openFDA, and OpenAlex. Some sources work without keys.
- **Optional tools:**
  - `tesseract`, to read scanned PDFs
  - `samtools`/`bcftools`, to inspect raw sequencing files. These need free disk space of at least 20 GiB or 3.5× the file size, whichever is larger.

### 2. Install

```bash
git clone https://github.com/brightburrow/second-look.git
cd second-look
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"     # [dev] adds the test tools used in step 3
```

Second Look currently runs from this downloaded copy because it reads the `config/` and `templates/` folders inside it. It is not yet on PyPI.

> [!TIP]
> The commands below assume the virtual environment is active. If you open a new terminal, run `source .venv/bin/activate` again from the `second-look` folder, or start each command with `.venv/bin/`.

**Optional tools** for scanned PDFs and raw sequencing data:

```bash
# macOS (Homebrew)
brew install tesseract poppler samtools bcftools minimap2 bedtools htslib pigz

# Debian / Ubuntu
sudo apt install tesseract-ocr poppler-utils samtools bcftools minimap2 bedtools tabix pigz
```

If these tools aren't installed, Second Look skips or flags the affected files instead of failing.

### 3. Check that it installed correctly

This runs entirely offline and needs no keys:

```bash
NO_NETWORK=1 ./verify.sh
```

### 4. Try it on the fictional demo patient

These commands don't need keys and make no AI calls:

```bash
second-look run benchmarks/amber_cove_cedar/dataset --ingest-only
second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action list_tables
second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action lab_summary
```

To see what a finished review looks like without spending any AI credits, open [docs/examples/amber-cove-cedar/](docs/examples/amber-cove-cedar/).

### 5. Add your API keys

You'll be asked to paste each key, and nothing is shown on screen:

```bash
second-look keys init
second-look keys set GEMINI_API_KEY      # or OPENAI_API_KEY / ANTHROPIC_API_KEY / MOONSHOT_API_KEY
second-look keys set NCBI_API_KEY
second-look keys set FDA_API_KEY
second-look keys set OPENALEX_API_KEY
second-look keys status
second-look keys test
```

| Key | Needed for | Get one |
|---|---|---|
| One of `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `MOONSHOT_API_KEY` | The AI review. Not needed if you use the `agy` or `kimi` CLI. | [Gemini](https://aistudio.google.com/apikey) · [Anthropic](https://console.anthropic.com/settings/keys) · [OpenAI](https://platform.openai.com/api-keys) · [Moonshot / Kimi](https://platform.moonshot.ai/) |
| `NCBI_API_KEY` | PubMed and ClinVar (works without a key, but with lower rate limits) | [NCBI](https://account.ncbi.nlm.nih.gov/settings/) |
| `FDA_API_KEY` | FDA drug labels and FAERS side-effect reports | [openFDA](https://open.fda.gov/apis/authentication/) |
| `OPENALEX_API_KEY` | Research paper search | [OpenAlex](https://openalex.org/settings/api) |
| `ALPHAGENOME_API_KEY` *(optional)* | AlphaGenome 2 variant screening. **Non-commercial use only.** | [AlphaGenome](https://deepmind.google.com/science/alphagenome) |
| `NCI_TRIALS_API_KEY` *(optional)* | Higher rate limits for the NCI Clinical Trials Search API (public queries also work without a key) | [NCI CTS API](https://clinicaltrialsapi.cancer.gov/) |
| `ONCOKB_API_KEY` *(optional)* | MSKCC OncoKB therapeutic & resistance evidence levels. **Non-commercial research use only.** | [OncoKB](https://www.oncokb.org/apiAccess) |

### 6. Run it on your own records

#### In the browser app (easiest)

```bash
second-look ui --open-browser
```

1. The app opens at `http://127.0.0.1:8765` and only accepts connections from your own computer.
2. **Drag in a folder or ZIP file** of records, or paste a public case URL or a `join.txt` file.
3. Click **Check My Files First** to see every PDF, C-CDA XML, `.docx`/`.xlsx`, metadata-only DICOM header, NGS report, lab result, medication, imaging comparability hint, and workup gap that was read. This step runs entirely on your computer and makes no AI calls.
4. Choose a model and click **Run Second Look**. You can then read the three reports, view the Master Oncology Swimmer Plot and lab/FDA charts, and download the PDFs.

> [!NOTE]
> The browser app doesn't look up live database evidence yet. To include trial status, FDA labels, and variant lookups, use the command line with `--live-bio-pull`.

#### On the command line

```bash
# First, see what Second Look reads from your folder (local only, no AI calls)
second-look run ~/Downloads/my-records --ingest-only

# Then run the full review with your own question and live evidence lookups
second-look run ~/Downloads/my-records \
  --question "What tests or trials should I ask my oncologist about?" \
  --live-bio-pull
```

Some tips:

- Instead of `--question`, you can put a `question.txt` file in the folder.
- Scanned PDFs are read automatically with `tesseract` if it's installed. Use `--no-ocr` to turn this off. Without `tesseract`, `--ingest-only` lists which PDFs couldn't be read.

**Other ways to provide records:**

```bash
# A public case web page. Pages are only read, never posted to, and local
# or private network addresses are refused.
second-look run https://www.trianglehealth.com/opendata/your-case
second-look run --url https://www.trianglehealth.com/opendata/your-case --page-code YOUR_CODE

# A join.txt file (see the Glossary). Any commands inside it are never run.
second-look run ~/Downloads/join.txt
second-look run https://example.org/case/join.txt
```

**Check progress and resume a run:**

```bash
second-look status --case-id <case-id>
second-look run ~/Downloads/my-records --resume   # continue a paused or interrupted run
```

---

## Choosing an AI model

Second Look uses **one AI model per run**. This table shows which model is used:

| How you run it | Model used |
|---|---|
| No `--model`, with the `agy` CLI installed | **`gemini-4-neon-xhigh`**, through `agy` (the default) |
| `--model <name>` | That model. Gemini and Claude models go through `agy` if it's installed, and through the provider's API otherwise. OpenAI models always use the API. |
| `--direct-api` without `--model`, or no `agy` CLI installed | The first provider you have a key for, checked in this order: Gemini → Anthropic → OpenAI → Moonshot. Each provider's default model is set in [`config/models.yaml`](config/models.yaml) (currently `gemini-4-neon`, `claude-opus-5-6`, `gpt-6.3-astra`, and `kimi-k3.1-pro`). |

Examples:

```bash
# Direct provider APIs (no CLI needed)
second-look run ~/Downloads/my-records --direct-api --model gpt-6.3-astra --live-bio-pull
second-look run ~/Downloads/my-records --direct-api --model claude-opus-5-6 --live-bio-pull
second-look run ~/Downloads/my-records --direct-api --model gemini-4-neon --live-bio-pull

# Through the agy or kimi CLI
second-look run ~/Downloads/my-records --model claude-opus-5-5-high --live-bio-pull
second-look run ~/Downloads/my-records --model kimi-code/k3.1-pro --live-bio-pull
```

With direct APIs, you can use any model name your provider accepts. [`config/models.yaml`](config/models.yaml) lists the models available through the CLIs. Names like `gemini-4-neon-*` and `gemini-helium-*` are Gemini model tiers offered through the `agy` (Antigravity) CLI.

> [!IMPORTANT]
> **Only some models have been benchmarked so far:** `gemini-4-neon-xhigh`, `gemini-helium-xhigh`, and `kimi-code/k3.1-pro`. Claude and OpenAI models are supported but have no benchmark results yet. See [How well does it work?](#how-well-does-it-work).

### Live evidence lookups (`--live-bio-pull`)

Live database lookups are **off by default**. Without `--live-bio-pull`, Second Look doesn't contact any outside databases and the review relies on your records alone. That means trial status, FDA labels, and genetic variant information are **not** checked against current sources. For a real review, we recommend turning it on.

### How long it takes and what it costs

- **Time.** A full run on the demo case took about **80 minutes**, including three rounds of verify-and-revise. A single benchmark-style review without the full verification loop takes about 4–16 minutes.
- **AI usage.** The same demo run used about **108,000 input tokens and 224,000 output tokens**. Your cost depends on your provider's current prices and the size of your records.
- **Running out of quota.** If your provider's quota runs out, the run **pauses** (`PAUSED_QUOTA`) instead of switching to a weaker model. Continue it later with `--resume`.

---

## What you get

Three documents, each in Markdown and PDF, written for different readers:

| Document | Written for | What's in it |
|---|---|---|
| **Patient Guide** | The patient and family | A plain-language summary, a prioritized list of questions for the next appointment, and a tailored **"Records & Tests to Request"** checklist |
| **Clinical Brief** | The oncology team | A Page-1 **Tumor Board Executive Summary** (lines of therapy, pan-tumor biomarker/workup scorecard, CTCAE/organ-function snapshot) followed by evidence-linked tests, referrals, and questions |
| **Research Dossier** | Researchers and specialists | The full reasoning, citations, trial-eligibility details, and the ideas that were considered and ruled out |

You also get a 300-DPI **Master Oncology Swimmer Plot** (treatments, radiation, procedures, scan responses, and key biomarkers on one aligned timeline), lab trend charts, an FDA side-effect report chart, a citation list, and a checksum file for confirming that nothing was changed.

### Where your results are saved

```text
runs/<case-id>/
├── final/                      ← only created if every check passes
│   ├── channel_c_patient_guide.md / .pdf
│   ├── channel_a_clinical_brief.md / .pdf
│   ├── channel_b_frontier_dossier.md / .pdf
│   ├── figures/                (Master Swimmer Plot, lab trends, FDA side-effect chart)
│   ├── refs.bib                (citations)
│   ├── case_ledger.json        (structured record of everything found)
│   └── SHA256SUMS.txt          (checksums for every file above)
├── drafts/                     working drafts (not verified)
├── state/                      progress, check results, and run details
├── bio_cache/                  cached database responses
└── mistakes.jsonl              errors the checks caught
```

### What happens if a check fails?

Second Look revises the draft and checks it again, up to three times. If the checks still fail, or the final review asks for a human to look, the run **stops without creating `final/`**. Instead of an unreliable report, you get:

- the run status (for example, `HALTED_ESCALATION`), shown by `second-look status --case-id <case-id>`
- the reasons, in `state/` and `mistakes.jsonl`
- the unverified drafts in `drafts/`. Treat these as unchecked and don't rely on them.

---

## How it works

```mermaid
flowchart LR
    A["Read records<br/>(PDFs, C-CDA, DOCX/XLSX,<br/>DICOM headers, NGS, OCR)"] --> B["Check the data<br/>(plain code, no AI)"]
    B --> C["Look up evidence<br/>(optional, 19 sources)"]
    C --> D["AI review<br/>(one model, 7 domains)"]
    D --> E["Verify quotes,<br/>recompute numbers"]
    E --> F["Fresh-session<br/>review"]
    F -->|pass| G["Three reports<br/>+ Swimmer Plot"]
    E -->|fail| R["Revise draft<br/>(up to 3 times)"]
    F -->|fail| R
    R --> E
    R -->|still failing| S["Stop:<br/>no final reports"]
```

1. **Read your records.** Second Look loads your folder, ZIP file, web page, or `join.txt` — including HL7 C-CDA XML, `.docx`, `.xlsx`, vendor-agnostic NGS PDFs, and **metadata-only DICOM headers** (never raw image pixels). Scanned PDFs are read with local OCR if `tesseract` is installed.
2. **Check the data before trusting it.** Ordinary code catches tests listed under different names, cross-lab offsets, sample-handling artifacts, 14-analyte CTCAE v5/v6 lab grades, clinical dosing/organ-function calculators, oncology pharmacy interactions and baseline screening gaps, genetic false alarms, CHIP, germline conversion triage, 5-point tissue/assay adequacy blind spots, 9-marker pan-tumor biomarker gaps, and serial scan response calculations (RECIST 1.1 / iRECIST / RANO 2.0 / Lugano). If you provide raw sequencing files, they can be checked on your computer or in the cloud (`--compute`).
3. **Look up current evidence** (with `--live-bio-pull`). Second Look searches the [17 open public databases below](#where-the-evidence-comes-from), plus optional non-commercial AlphaGenome 2 and MSKCC OncoKB when configured (19 read-only sources total).
4. **AI review.** One AI model reviews your checked records and the evidence across **seven NCI-CCC multidisciplinary areas**:
   - response on imaging (RECIST 1.1 / iRECIST / RANO 2.0 / Lugano)
   - pathology, molecular classification, and pre-analytical assay adequacy
   - safety of current treatment (CTCAE labs, organ function, oncology pharmacy safety)
   - whether biomarkers and quantitative lab/organ criteria make you eligible for trials (or expanded-access / NCI-MATCH pathways)
   - inherited genetics (ESMO PMWG germline triage) and medication safety (pharmacogenomics)
   - locoregional control, staging, and multidisciplinary tumor board (surgery / radiation)
   - supportive, symptom, and whole-patient care
5. **Verify quotes and recompute numbers.** Code checks that every quote really appears in its source and that every number matches your records. It also recomputes lab statistics, clinical calculators, pharmacology ratios, FDA side-effect statistics, and serial scan response measurements from scratch; a difference of more than 0.1% fails the check.
6. **Fresh-session review.** The model rereads the finished draft and PDFs in a new session that can't see its earlier working notes, looking for errors and gaps.

### Built-in safety rules

- It never tells the patient to start, stop, or change a medication or treatment.
- Every quote must come word for word from a real source you can check.
- Every calculated number is independently recomputed before the reports are finalized.
- Ideas that were considered and rejected are listed with the reason, so clinicians see the full picture.
- Nothing is posted publicly unless a person explicitly approves it. That requires `OPEN_BOARD_CASE`, `--publish-triangle`, and a verified `--human-approved-token`.

The full technical details are in [docs/architecture.md](docs/architecture.md).

---

## How well does it work?

> [!NOTE]
> These are early results. Each case was run once per model, and the scores come from rubrics written by the project authors that independent oncologists have **not** yet validated. They show how the software behaves on test cases, not that it is clinically accurate.

The benchmark suite now covers **11 oncology cases** (including **9** 100% synthetic generalization cases in `benchmarks/synthetic_holdout/`):

- 1 real anonymous glioma case
- 1 synthetic pancreatic cancer case (`amber_cove_cedar`)
- 9 synthetic holdout cases across solid tumors and hematologic malignancies — the original 6 solid-tumor holdouts plus 3 new v0.3.0 pan-oncology holdouts: relapsed/refractory CLL/DLBCL (`birch_hollow_flint`), Multiple Myeloma (`iron_creek_quartz`), and Sarcoma/CUP + Oligoprogressive Solid Tumor (`cedar_bluff_shale`)

Each case has **5 key findings** a careful reviewer should raise and **8 traps**, such as lab artifacts, trials that only look eligible, and quoting or safety violations. The table below reports the earlier **8-case** live-model runs (the 3 new v0.3.0 holdouts are offline-verified and ready for live model sweeps):

| Setup | Model | Cases | Mean score (0–100) | Findings found | Traps avoided |
|---|---|---:|---:|---:|---:|
| Baseline (v2) | `gemini-4-neon-xhigh` | 5 | 86.9 | 4.8 / 5 | 7.8 / 8 |
| Baseline (v2) | `gemini-helium-xhigh` | 5 | 77.7 | 4.8 / 5 | 7.6 / 8 |
| Baseline (v2) | `kimi-code/k3.1-pro` | 5 | 43.9 | 3.4 / 5 | 7.8 / 8 |
| Improved (v3), unseen cases | `gemini-4-neon-xhigh` | 3 | 93.3 | 5.0 / 5 | 8.0 / 8 |
| Improved (v3), unseen cases | `gemini-helium-xhigh` | 3 | 87.8 | 5.0 / 5 | 8.0 / 8 |

What we've learned so far:

- **Checking trial eligibility criteria directly helped.** The v3 setup adds structured eligibility cards from ClinicalTrials.gov and a verification pass. In these runs it removed suggestions of trials the patient was excluded from: there were 0 such suggestions in 10 v3 runs, compared with 4 in 15 baseline runs. The cost is about 35–55% more run time.
- **Large, messy, real records are still the hardest.** Even with v3, the real glioma case still produced a date error and a missed imaging finding, so every output needs clinician review.
- **The full pipeline works from start to finish on the demo case.** All 342 recomputed numbers matched, and every verification check passed.

The full tables, per-case results, and method are in [docs/benchmarks.md](docs/benchmarks.md).

---

## Where the evidence comes from

All sources are public and read-only. They are queried live when you use `--live-bio-pull`. There are **19 read-only sources** in total: **17 open public databases** plus **2 optional non-commercial research sources** (AlphaGenome 2 and MSKCC OncoKB).

| Source | What it provides |
|---|---|
| **PubMed** | Medical research papers |
| **Europe PMC** | Medical research papers, including full texts |
| **OpenAlex** | Research papers and citations |
| **ClinicalTrials.gov** | Clinical trials, their status, and who can join |
| **NCI Clinical Trials Search API** | NCI cooperative-group and NCI-CCC trials (e.g., ComboMATCH, MyeloMATCH, TAPUR) with per-site recruiting status |
| **openFDA drug labels** | Official FDA prescribing information, dosing, and drug interactions |
| **NLM DailyMed** | Official Structured Product Labeling (SPL) XML drug labels (Boxed Warnings, Contraindications, Dosage, Drug Interactions) |
| **openFDA FAERS** | Reported side effects |
| **ClinVar** | Whether a genetic variant is known to cause disease |
| **CIViC** | Community-curated cancer variant sensitivity, resistance, and AMP/ASCO/CAP assertions (CC0 1.0 public domain) |
| **CPIC** | Pharmacogenomics gene–drug dosing guidelines and allele functions (with built-in offline Level A fallback) |
| **ClinPGx** | Pharmacogenomics clinical annotations, dosing guidelines, and drug label links (successor to PharmGKB API) |
| **Ensembl REST VEP & Assembly Map** | MANE Select transcript consequences, SIFT/PolyPhen predictions, and genome-wide GRCh37 ↔ GRCh38 coordinate liftover |
| **cBioPortal** | Tumor mutation prevalence, hotspot breakdown, and co-mutation context across TCGA, AACR GENIE, and MSK cohorts |
| **gnomAD** | How common a genetic variant is in the general population (common variants rarely cause disease) |
| **UniProt** | Protein information |
| **GTEx** | How active genes normally are in healthy tissues |
| **AlphaGenome 2** *(optional)* | Google DeepMind's screen for non-coding and splice variants of uncertain significance (VUS). Non-commercial research use only ([terms](https://alphagenome.google/terms)). |
| **MSKCC OncoKB** *(optional)* | Opt-in precision-oncology therapeutic (Levels 1–4) and resistance (R1–R2) variant annotations when `ONCOKB_API_KEY` is configured. Non-commercial research use only ([terms](https://www.oncokb.org/terms)). |

---

## Troubleshooting and FAQ

<details>
<summary><strong>A scanned PDF shows up empty or flagged</strong></summary>

Install `tesseract` (see [Install](#2-install)) and run `--ingest-only` again. Without it, Second Look flags image-only PDFs instead of reading them.
</details>

<details>
<summary><strong>The run says <code>PAUSED_QUOTA</code></strong></summary>

Your AI provider's usage limit was reached. Second Look saved its progress and deliberately did not switch to a weaker model. Wait for the limit to reset (`second-look status --case-id <case-id>` shows a hint when one is available), then run the same command again with `--resume`.
</details>

<details>
<summary><strong>The run finished but there is no <code>final/</code> folder</strong></summary>

A verification check failed after three revision attempts, or the final review asked for a human to look. See [What happens if a check fails?](#what-happens-if-a-check-fails) The drafts in `drafts/` are unverified.
</details>

<details>
<summary><strong>Which model should I pick?</strong></summary>

Use a model you have access to and whose provider's privacy terms you're comfortable with. Of the benchmarked models, `gemini-4-neon-xhigh` scored highest and `gemini-helium-xhigh` was about twice as fast. Claude and OpenAI models work but haven't been benchmarked yet.
</details>

<details>
<summary><strong>Can I use it on Windows?</strong></summary>

It hasn't been tested on Windows. Windows Subsystem for Linux (WSL2) may work, but we haven't tested it either.
</details>

<details>
<summary><strong>Should I remove my name and other identifiers first?</strong></summary>

Second Look doesn't remove identifiers before sending case information to your chosen AI provider. If you don't want the provider to see them, remove them from your files first. The local file check (`--ingest-only`) never sends anything.
</details>

<details>
<summary><strong>Will my AI provider train on my records?</strong></summary>

That depends on your provider and account type. API terms often differ from consumer app terms. Check your provider's data-use policy before running a full review.
</details>

<details>
<summary><strong>Can I share the reports with my doctor?</strong></summary>

Yes. The Clinical Brief is written for that. Read it first, since it contains your health information, and remember that it lists questions to discuss, not recommendations.
</details>

<details>
<summary><strong>Can I run it on someone else's records?</strong></summary>

Only with their permission, or if you are legally authorized to act for them.
</details>

---

## Glossary

| Term | Meaning |
|---|---|
| **OCR** | Optical character recognition: turning a scanned image of text into actual text |
| **VCF** | A standard file format that lists genetic variants found by sequencing |
| **BAM / CRAM / FASTQ** | File formats for raw DNA sequencing data |
| **FHIR / HL7 C-CDA** | Standard formats that hospital portals use to export health records (Second Look reads both natively) |
| **DICOM** | The file format for medical scans such as MRI and CT. Second Look reads **metadata-only DICOM headers** (`StudyDate`, `Modality`, `BodyPartExamined`, `SliceThickness`, `Contrast`) to build imaging timelines and flag comparability differences — it **never** inspects raw image pixels |
| **CTCAE** | Common Terminology Criteria for Adverse Events: the NCI's 1–5 grading scale for lab abnormalities and treatment side effects |
| **CHIP** | Clonal hematopoiesis of indeterminate potential: age-related blood-cell mutations (such as `DNMT3A`, `TET2`, `ASXL1`) that can appear on liquid biopsies and be mistaken for tumor mutations |
| **RECIST 1.1 / iRECIST / RANO 2.0 / Lugano** | Standard oncology rules for measuring whether solid tumors, brain tumors, or lymphomas shrank, stayed stable, or grew across serial scans |
| **VUS** | Variant of uncertain significance: a genetic change whose effect on disease isn't yet known |
| **Pharmacogenomics** | How your inherited genes affect the way your body processes medications |
| **Pseudogene** | A non-working "look-alike" copy of a gene that can be confused with the real gene in sequencing data |
| **Hemolysis** | Damage to red blood cells in a blood sample, which can make some results (such as potassium) look falsely high |
| **FAERS** | The FDA Adverse Event Reporting System: a public database of reported side effects |
| **Triangle Health Open Data** | A [public platform](https://www.trianglehealth.com) where patients can share anonymized case records so researchers can propose ideas. Second Look can read these case pages and, with explicit human approval, post findings back. |
| **`join.txt`** | A short text file, used by Triangle Health case pages, that lists a case's ID, the patient's question, and links or files to load |
| **`PRIVATE_CASE` / `OPEN_BOARD_CASE`** | Privacy modes. `PRIVATE_CASE` (the default for local folders) never publishes anything. `OPEN_BOARD_CASE` is for public research boards. |

---

## For researchers and developers

- **[Command reference](docs/cli.md):** every command and option
- **[Architecture](docs/architecture.md):** the pipeline stages, design principles, and code layout
- **[Benchmarks](docs/benchmarks.md):** cases, scoring, full results, and how to run them
- **[Changelog](CHANGELOG.md):** what's new in each version

| Command | What it does |
|---|---|
| `second-look ui` | The browser app, available only on this computer |
| `second-look run` | Runs a review |
| `second-look status` | Shows the progress of a run |
| `second-look keys` | Manages stored API keys |
| `second-look bio-query` | Queries one evidence source directly |
| `second-look case-query` | Runs read-only lookups inside a dataset or patient folder |
| `second-look bench` | Runs, grades, and reports benchmarks |
| `second-look mistakes` | Lists recorded model mistakes by type and model |
| `second-look export-vf-fixture` | Turns a mistake into a `verifiers` regression test |
| `second-look verify` | Runs the offline tests and the scan for leaked secrets and paths |

<details>
<summary><strong>Optional extras</strong></summary>

- **AlphaGenome 2.** This is optional because its terms allow **non-commercial research use only** ([terms](https://alphagenome.google/terms)). Install it with `pip install -e ".[alphagenome]"` and set `ALPHAGENOME_API_KEY`. Commercial users should leave it out.
- **MSKCC OncoKB.** Opt-in therapeutic and resistance level annotations enabled only when `ONCOKB_API_KEY` is configured; cleanly skipped when unset. Governed strictly by **non-commercial research use only** terms ([terms](https://www.oncokb.org/terms)). Commercial users should leave `ONCOKB_API_KEY` unset.
- **Raw sequencing in the cloud.** Large BAM/CRAM/FASTQ jobs can run on Google Colab (`--compute colab --colab-gpu T4`) or Google Cloud Batch (`--compute gcp-batch`) instead of locally (`--compute local`).
- **Kimi Code CLI.** Install it with `curl -fsSL https://code.kimi.ai/kimi-code/install.sh | bash`, then run `kimi login`.
- **Multi-provider verifier sweep.** Check all 12 provider configs offline with `python benchmarks/oncology_verifiers/scripts/run_sweep.py --dry-run`. See [docs/benchmarks.md](docs/benchmarks.md#running-the-benchmarks-yourself).
- **Publishing to Triangle.** `--dry-run-triangle` formats a submission without sending anything. Live posting with `--publish-triangle` requires `OPEN_BOARD_CASE`, every verification check passing, and a `--human-approved-token` that matches `HARNESS_HUMAN_APPROVAL_TOKEN`.
- **Offline verification.** `NO_NETWORK=1 ./verify.sh` runs the full test suite, the 12-case mutation tests, the scan of the workspace and git history for leaked secrets and paths, and the `oncology_verifiers` tests. It needs no API keys or AI CLIs.

</details>

### Privacy and security

- `second-look ui` only listens on `127.0.0.1` and refuses connections from other machines. It loads nothing from external CDNs.
- Web input only reads pages (`GET` requests) and refuses local or private network addresses, including after redirects. Any commands written inside `join.txt` are treated as plain text and never run.
- API keys are stored in `~/.config/second-look/credentials.env` (`chmod 0600`) and are never printed or logged. Keys are looked up in this order: environment variables, then a project `.env` file, then `~/.config/second-look/credentials.env`, then `~/.env`. See [.env.example](.env.example).
- To report a vulnerability, see [SECURITY.md](SECURITY.md).

---

## Contributing, citing, and license

- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md). Report bugs and request features in [GitHub Issues](https://github.com/brightburrow/second-look/issues), and never include real medical records or API keys.
- **Citing:** if you use Second Look in research, please cite it using [CITATION.cff](CITATION.cff). GitHub's "Cite this repository" button reads this file.
- **License:** Apache 2.0. See [LICENSE](LICENSE).
- **Third-party data and services:** see [NOTICE](NOTICE) for attribution and terms of use for each data source.
- **Acknowledgments:** thank you to the anonymous patient who shared the `kind-fern-shore` case through Triangle Health Open Data, and to the teams who maintain the public databases listed above.

*This software is provided for research and educational purposes. It is not a substitute for professional medical advice, diagnosis, or treatment.*
