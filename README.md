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
  - [For patients](#for-patients)
  - [For clinicians and medical researchers](#for-clinicians-and-medical-researchers)
- [What's new in v0.3.0](#whats-new-in-v030)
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

### For patients

Over the course of cancer care, records pile up across different portals and PDFs: clinic notes, scan reports, years of blood tests, pathology and genetic results, and sometimes raw tumor sequencing files. Appointments are rarely long enough to put all of those pieces side by side—checking for lab or genetic errors, spotting tests that haven't been run, and reading the fine print on clinical trials. That level of review usually takes a specialist team at a major cancer center. Second Look brings a structured, checkable version of that review to your own computer, so you can walk into your next visit with clear questions for your doctors.

1. **It reads your records as they are.** You can give it a folder or ZIP file containing any of these, without reformatting:
   - PDFs, including scanned ones and genetic testing (NGS) reports
   - spreadsheets and Word documents
   - clinic notes
   - hospital record exports (FHIR and C-CDA)
   - genetic sequencing files
   - the descriptive information stored with scan files: dates, scan type, and body part, never the images themselves
2. **It checks the data before trusting it.** Ordinary code, not AI, does the following:
   - catches the same blood test listed under different names, results that shift between labs, and readings caused by how a sample was handled
   - highlights urgent lab values or scan-report phrases that may warrant prompt contact with your care team
   - grades abnormal lab results on the standard cancer-care side-effect scale (CTCAE) and runs common dosing and organ-function calculations
   - checks for common medication hazards, such as stomach-acid medicines that block oral cancer drugs, supplements that interfere with lab tests, or missing pre-treatment safety screenings
   - spots likely false alarms in genetic results—including mix-ups from look-alike copies of genes, extra gene copies that aren't actually active, blood-cell mutations mistaken for tumor mutations, and findings on tumor tests that could be inherited
   - notes which standard biomarker tests are missing (or couldn't be detected by the panel used) and measures change across serial scans using the standard response rules
3. **It looks up current evidence** (optional) in up to **19 public medical and research databases**. These include published research, clinical trial listings from ClinicalTrials.gov and the National Cancer Institute, official FDA drug labels, cancer-variant and pharmacogenomic guidelines, and tumor-mutation data from large patient cohorts.
4. **It uses one AI model you choose** (Gemini, Claude, OpenAI, or Kimi) to review the case across **seven areas that a cancer-center tumor board covers**. It looks for:
   - **tests not yet done** that could clarify risk, staging, or treatment options
   - **overlooked targeted options** matched to your tumor's biomarkers, including drugs approved across tumor types or in another cancer
   - **clinical trials worth asking about**, checked against lab cutoffs, age, past treatment, and whether a nearby US site is actually recruiting
   - **other ways to access a matched drug** when no trial fits, such as FDA expanded access or national precision-oncology registries
   - **trials that only *appear* to fit**
   - **medication interactions**, including supplements and stomach-acid medicines, and inherited differences in how your body processes drugs
   - **side effects, surgery or radiation options, and supportive care** that may merit a specialist or tumor-board discussion
   - **alarming results that are probably errors**, listed separately with the reasoning—and when current treatment is already working well, it supports **staying the course** rather than suggesting changes for their own sake
5. **It checks its own work.**
   - Early-stage research ideas are kept out of your doctor's Clinical Brief and placed only in the Research Dossier.
   - Every quote is matched word for word against its source, and every citation is checked.
   - Every number is recomputed independently. That includes lab statistics, dosing calculations, side-effect statistics, and scan measurements. A difference of more than 0.1% stops the run.
   - Any wording that tells you to start, stop, or change a treatment is blocked.
   - A fresh AI session then reviews the finished draft.
6. **It writes three reports:**
   - a plain-language **Patient Guide** with prioritized questions and a checklist of records and tests to request
   - a **Clinical Brief** for your oncology team—containing only verified clinical and genetic findings—that opens with a one-page tumor-board summary
   - a detailed **Research Dossier** for specialists, holding full trial-eligibility details, ruled-out ideas, and early-stage research concepts

   A treatment timeline chart, lab and FDA charts, and a citation list come with them. Everything is saved only on your computer.

Second Look does **not** diagnose, prescribe, or decide anything. It prepares questions and evidence for your clinicians to evaluate.

> [!NOTE]
> **Not supported yet:**
> - **Scan images.** Second Look reads written radiology *reports* and the descriptive information stored in scan files (DICOM headers). It uses them to build an imaging timeline and to flag scans that may not be directly comparable. It never looks at or interprets the MRI, CT, or PET images themselves.
> - **Windows.** It is not tested on Windows (see the [FAQ](#troubleshooting-and-faq)).

### For clinicians and medical researchers

Second Look is structured around a multidisciplinary cancer-center case review, combining rule-based clinical, genomic, radiologic, and pharmacologic checks with live literature and trial lookups before any AI synthesis takes place:

- **Record harmonization, pre-analytical QC & acute clinical triage:** Consolidates heterogeneous clinical records—progress notes, pathology and commercial/academic CGP reports, scanned outside records (via OCR), FHIR R4 and HL7 C-CDA exports, lab flowsheets, VCFs, raw `BAM`/`CRAM`/`FASTQ` alignments, and non-pixel DICOM technical headers (modality, body region, slice thickness, and contrast protocol to flag cross-scan comparability shifts). Harmonizes cross-laboratory analyte synonyms prior to longitudinal windowing (preventing partial-interval draws from being misreported as annual ranges), cross-audits treatment hold and restart dates against toxicity peaks, and flags `<= 14`-day cross-assay or specimen-handling artifacts (such as bromocresol purple vs. green albumin shifts and hemolysis-driven pseudohyperkalemia). Automatically screens for **acute clinical red flags**—including Hy's Law drug-induced liver injury (`ALT/AST >= 3× ULN` with `total bilirubin >= 2× ULN` and `ALP <= 2× ULN` within 7 days), Grade 3–4 transaminitis (`>= 5× ULN`), critical electrolyte or hematologic derangements (`K+`, `Na+`, `Ca2+`, `Hgb <= 7.0 g/dL`, `platelets <= 50,000/µL`, `ANC <= 500/µL`), and emergent neuroimaging or spine findings (*spinal cord compression, midline shift, uncal/tonsillar herniation, intracranial or acute hemorrhage, acute hydrocephalus*)—surfacing an urgent triage banner at the top of the report.
- **CTCAE grading, clinical calculators & oncology pharmacy safety:** Deterministically grades 14 core analytes under **CTCAE v5.0/v6.0** (`ANC`, `platelets`, `hemoglobin`, `ALT`, `AST`, `ALP`, `total bilirubin`, `creatinine`, `potassium`, `sodium`, `calcium`, `magnesium`, `glucose`, `TSH`) and computes **albumin-corrected calcium**, **Cockcroft–Gault CrCl**, **Mosteller BSA**, **Carboplatin Calvert AUC**, **NCI-ODWG hepatic dysfunction group**, and **Child–Pugh score/class**, alongside **ALP bone-vs-hepatic fractionation** and **corticosteroid-induced leukocytosis/hyperglycemia** cues. Audits active regimens and co-medications for **gastric-pH (PPI/H2RA) absorption interactions** with oral TKIs (separated from CYP/UGT metabolic interactions, and distinguishing clinical PK/DDI label studies from *in vitro*-only enzyme data), **cumulative QTc-prolongation burden** paired with hypokalemia or hypomagnesemia, **high-dose biotin immunoassay interference** and herbal/OTC interactions, and missing **ASCO/NCCN/CPIC baseline safety screenings** (HBV/HCV/HIV serologies, baseline LVEF/ECG, pulmonary/ILD baselines for ADCs/ICIs/TKIs, endocrine panels, and **CPIC Level A pharmacogenomics**: `DPYD`, `UGT1A1`, `TPMT`, `NUDT15`, `G6PD`, plus `CYP2D6`, `CYP2C19`, and `SLCO1B1`).
- **Serial radiologic response assessment:** Computes longitudinal target-lesion trajectories under **RECIST 1.1**, **iRECIST** (tracking `iUPD` → `iCPD` confirmation and pseudoprogression resets on immunotherapy), **RANO 2.0**, and **Lugano 2014** (SLD/SPD, percent change from baseline and nadir, absolute millimeter change from nadir, and categorical response calls), while evaluating hyperprogression vs. pseudoprogression and potential targeted-therapy confounding of functional or spectroscopic imaging readouts.
- **Molecular pathology, somatic/germline genomics & multi-omic quality control:**
  - *Assay adequacy & pan-tumor biomarker completeness:* Runs a **5-point pre-analytical tissue and assay adequacy audit** (tumor cellularity, specimen QC caveats, archival FFPE availability, and DNA-only panel blind spots for RNA-best structural fusions) alongside a **9-marker pan-tumor biomarker matrix** tied to tissue-agnostic and targeted approvals (`MSI-H/dMMR`, `TMB-H`, `HER2 IHC 3+`, `NTRK1/2/3`, `RET`, `BRAF V600E`, `NRG1`, `HRD/BRCA1/2`, `POLE/POLD1`), and flags histologic vs. WHO molecular or DNA-methylation classifier discordance.
  - *Variant, paralog & raw-alignment artifact filtering:* Screens VCFs and optional raw alignments (`GRCh37 ↔ GRCh38` liftover-verified) for somatic caller filter artifacts, paralog and processed-pseudogene/retrocopy cross-mapping (`MAPQ` stratification and paralog sequence variants), germline reference-minor allele artifacts (`gnomAD AF > 0.80`), automated warnings superseded by **ClinGen / ClinVar Expert Panel** benign adjudications, and false commercial pathway summary flags—along with GC-normalized exon copy-number ratios, split-read splice junctions, and spanning tandem-repeat alleles when raw sequencing data are provided.
  - *Transcriptomic, neoantigen & hereditary triage:* Cross-checks focal copy-number amplifications against paired RNA expression (filtering out transcriptionally silent gains and comparing tumor expression against **GTEx** normal-tissue baselines), detects isoform-specific exon-silencing drops, aligns printed **personalized peptide-vaccine sequences** against canonical **UniProt** proteins, and tracks serial CD4+/CD8+ T-cell stimulation indices. Screens for **clonal hematopoiesis (CHIP)** (`DNMT3A`, `TET2`, `ASXL1`, `PPM1D`, `JAK2`, etc., particularly on ctDNA assays) and applies **ESMO Precision Medicine Working Group (PMWG)** tumor-only somatic-to-germline conversion criteria to flag putative hereditary variants warranting genetic counseling and confirmatory germline testing. An optional non-commercial **AlphaGenome 2** screen evaluates rare non-coding and cryptic-splice VUS (`AG..GT` pseudoexons, `>55 nt` NMD predictions, disease-tissue vs. lymphoblastoid cell line isolation, confirmatory RNA assay routing, and steric-blocking ASO feasibility).
- **7-domain multidisciplinary synthesis & fine-print clinical trial matching:** Evaluates (1) longitudinal imaging response, (2) pathology and molecular classification, (3) active-treatment toxicity, hypersensitivity/desensitization co-management, and durability, (4) biomarker-to-trial readiness, (5) germline predisposition, pharmacogenomics, and comorbidity/medication safety, (6) locoregional surgical resectability/margins, oligometastatic or oligoprogressive SBRT/SRS/ablation, and prior radiation organ-at-risk constraints, and (7) supportive oncology (early palliative symptom care, Khorana VTE risk, bone health and ONJ dental clearance, G8/CARG geriatric assessment, oncofertility, and hereditary cascade testing)—explicitly supporting **"stay the course"** when current standard-of-care therapy is achieving disease control. Cross-references **19 biomedical and clinical sources** (PubMed, Europe PMC, OpenAlex, ClinicalTrials.gov, NCI Clinical Trials Search, openFDA labels, DailyMed, FAERS disproportionality via two-sided Fisher exact tests with Benjamini–Hochberg FDR `q < 0.05`, ClinVar, CIViC, Ensembl VEP, cBioPortal TCGA/AACR GENIE/MSK cohorts, gnomAD, UniProt, GTEx, CPIC, ClinPGx, plus opt-in non-commercial **MSKCC OncoKB** and **AlphaGenome 2**). Parses full trial inclusion and exclusion criteria against patient age/sex, per-site US recruiting status (flagging trials recruiting globally with zero active US sites), quantitative hematologic/hepatic/renal/QTcF/ECOG cutoffs, prior lines, washout windows, and active CNS or leptomeningeal disease—and surfaces **FDA Expanded Access (Project Facilitate)**, **NCI ComboMATCH / MyeloMATCH**, and **ASCO TAPUR** pathways when no local recruiting trial fits an actionable biomarker.
- **Quantitative clinical pharmacology, epistemic quarantine & fail-closed verification:** Strictly separates clinical-grade findings (**Clinical Brief**: restricted to verified clinical-record and sequencing evidence, opening with a one-page Tumor Board Executive Summary, chronological lines-of-therapy table, biomarker/workup completeness scorecard, and 300-DPI treatment-imaging-biomarker swimmer plot) from exploratory translational concepts (**Research Dossier**). Any preclinical, *in silico*, or cross-indication mechanistic hypothesis is quarantined to the Research Dossier, screened through modality-specific **clinical pharmacology gates** (free human plasma exposure `Cmax,u` vs. potency, intracellular Cheng–Prusoff ATP shift, cell-free 0-ATP occupancy upper bounds, intra-platform target selectivity, CNS `Kp,uu,brain` penetration and P-gp/BCRP efflux, and silent-CNA exclusion for ADCs/biologics) and **drug-screen / ChEMBL bioactivity artifact filters** (`10^6`-fold unit errors, target mis-maps, PAINS/redox false hits, MIPE/NCATS/ALMANAC plate artifacts, and exact Clopper–Pearson upper bounds on `0/N` adverse-event cohorts), and paired with a concrete confirmatory assay and numeric stop rule. Before release, every quotation and citation (title, DOI, co-authors) is verified against its primary source, every calculated clinical, laboratory, radiologic, pharmacologic, and FAERS metric is independently recomputed (`<= 0.1%` tolerance), any prescriptive treatment directive is blocked, and an independent review audits the completed draft—halting output rather than releasing an unverified report.

*(Software architecture, CLI flags, verification internals, and multi-provider benchmarks are covered under [For researchers and developers](#for-researchers-and-developers) and [docs/architecture.md](docs/architecture.md).)*

---

## What's new in v0.3.0

Version 0.3.0 is built around how a comprehensive cancer center's tumor board reviews a case:

- seven review areas instead of five
- stricter trial matching
- more checks done by code, all independently recomputed
- 19 evidence sources, up from 11
- more file types
- a one-page tumor-board summary for the oncology team

All of these are described in [What it does](#what-it-does) above, and the full technical list is in [CHANGELOG.md](CHANGELOG.md).

---

## Example output

These excerpts come from a full run on `amber-cove-cedar`, a **fully fictional** pancreatic cancer patient included in this repository. All the output files are in [docs/examples/amber-cove-cedar/](docs/examples/amber-cove-cedar/).

> [!NOTE]
> This example was produced with v0.2.0. It doesn't yet show the v0.3.0 additions: the one-page tumor-board summary, the records-to-request checklist, and the treatment timeline chart.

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
- **For a full AI review:** an account with **one** AI provider, either through an API key or the `agy`/`kimi` CLI. You don't need one to check your files or try the demo.
- **Optional:**
  - free NCBI, openFDA, and OpenAlex keys for live evidence lookups
  - `tesseract`, for scanned PDFs
  - `samtools`/`bcftools`, for raw sequencing files

### 2. Install

```bash
git clone https://github.com/brightburrow/second-look.git
cd second-look
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"     # [dev] adds the test tools used in step 3
```

Second Look currently runs from this downloaded copy because it reads the `config/` and `templates/` folders inside it. It is not yet on PyPI. The commands below assume the virtual environment is active. In a new terminal, run `source .venv/bin/activate` again.

<details>
<summary><strong>Optional tools for scanned PDFs and raw sequencing data</strong></summary>

```bash
# macOS (Homebrew)
brew install tesseract poppler samtools bcftools minimap2 bedtools htslib pigz

# Debian / Ubuntu
sudo apt install tesseract-ocr poppler-utils samtools bcftools minimap2 bedtools tabix pigz
```

If these tools aren't installed, Second Look skips or flags the affected files instead of failing. Checking raw sequencing files locally needs free disk space of at least 20 GiB or 3.5× the file size, whichever is larger.
</details>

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
second-look keys set NCBI_API_KEY        # optional, for PubMed and ClinVar
second-look keys set FDA_API_KEY         # optional, for FDA labels and side-effect reports
second-look keys set OPENALEX_API_KEY    # optional, for research papers
second-look keys test
```

<details>
<summary><strong>Where to get each key</strong></summary>

| Key | Needed for | Get one |
|---|---|---|
| One of `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `MOONSHOT_API_KEY` | The AI review. Not needed if you use the `agy` or `kimi` CLI. | [Gemini](https://aistudio.google.com/apikey) · [Anthropic](https://console.anthropic.com/settings/keys) · [OpenAI](https://platform.openai.com/api-keys) · [Moonshot / Kimi](https://platform.moonshot.ai/) |
| `NCBI_API_KEY` | PubMed and ClinVar (works without a key, but with lower rate limits) | [NCBI](https://account.ncbi.nlm.nih.gov/settings/) |
| `FDA_API_KEY` | FDA drug labels and FAERS side-effect reports | [openFDA](https://open.fda.gov/apis/authentication/) |
| `OPENALEX_API_KEY` | Research paper search | [OpenAlex](https://openalex.org/settings/api) |
| `NCI_TRIALS_API_KEY` *(optional)* | Higher rate limits for NCI trial search (works without a key) | [NCI CTS API](https://clinicaltrialsapi.cancer.gov/) |
| `ALPHAGENOME_API_KEY` *(optional)* | AlphaGenome 2 variant screening. **Non-commercial use only.** | [AlphaGenome](https://deepmind.google.com/science/alphagenome) |
| `ONCOKB_API_KEY` *(optional)* | OncoKB treatment and resistance evidence. **Non-commercial use only.** | [OncoKB](https://www.oncokb.org/apiAccess) |
| `TRIANGLE_API_KEY` *(optional)* | Publishing human-approved findings to Triangle Health Open Data | [Triangle Health](https://www.trianglehealth.com) |

</details>

### 6. Run it on your own records

#### In the browser app (easiest)

```bash
second-look ui --open-browser
```

1. The app opens at `http://127.0.0.1:8765` and only accepts connections from your own computer.
2. **Drag in a folder or ZIP file** of records, or paste a public case URL or a `join.txt` file.
3. Click **Check My Files First** to see what was read from each file: documents, lab results, medications, scan dates, and any gaps or warnings. This step runs entirely on your computer and makes no AI calls.
4. Choose a model and click **Run Second Look**. You can then read the three reports, view the timeline and lab charts, and download the PDFs.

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

If you put a `question.txt` file in the folder, you can leave out `--question`. Scanned PDFs are read automatically when `tesseract` is installed; use `--no-ocr` to turn this off.

<details>
<summary><strong>Other inputs: web pages and <code>join.txt</code>. Checking progress and resuming</strong></summary>

```bash
# A public case web page. Pages are only read, never posted to, and local
# or private network addresses are refused.
second-look run https://www.trianglehealth.com/opendata/your-case
second-look run --url https://www.trianglehealth.com/opendata/your-case --page-code YOUR_CODE

# A join.txt file (see the Glossary). Any commands inside it are never run.
second-look run ~/Downloads/join.txt

# Check progress, or continue a paused or interrupted run
second-look status --case-id <case-id>
second-look run ~/Downloads/my-records --resume
```

</details>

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

With direct APIs, you can use any model name your provider accepts. You can also set `OPENAI_BASE_URL` to route `--direct-api` to a custom gateway or a local OpenAI-compatible server (such as LM Studio / `llama-server`, Fermion `neutrino-2`, Ollama, or vLLM) so your records stay 100% on your own machine at `$0` API cost. [`config/models.yaml`](config/models.yaml) lists the models available through the CLIs. Names like `gemini-4-neon-*`, `gemini-4-carbon-*`, and `gemini-helium-*` are Gemini model tiers offered through the `agy` (Antigravity) CLI.

> [!IMPORTANT]
> **Benchmarked models so far (8 models: 4 cloud + 4 local `$0`):** `gemini-4-neon-xhigh`, `gemini-4-carbon-high`, `gemini-helium-xhigh`, and `kimi-code/k3.1-pro` (`max`), plus local Apple Silicon runs of `Hy4.1-flash 220B-A12B IQ2_XXS`, `NemoChonk-Nano 95B IQ3_XXS`, `Muse-Glimmer 1.5 30B UD-Q5_K_XL`, and `Neutrino-2 26.4B-1.5b` (`4.84 GB`). Claude and OpenAI models are supported but do not have full v0.3.0 benchmark results listed here yet. See [How well does it work?](#how-well-does-it-work).

### Live evidence lookups (`--live-bio-pull`)

Live database lookups are **off by default**. Without `--live-bio-pull`, Second Look doesn't contact any outside databases and the review relies on your records alone. That means trial status, FDA labels, and genetic variant information are **not** checked against current sources. For a real review, we recommend turning it on.

### How long it takes and what it costs

- **Time.** A full v0.2.0 run on the demo case took about **80 minutes**, including three rounds of verify-and-revise. A single benchmark-style review without the full verification loop takes about 4–16 minutes. v0.3.0 reviews seven areas instead of five, so expect runs to take somewhat longer.
- **AI usage.** The same v0.2.0 demo run used about **108,000 input tokens and 224,000 output tokens**. Your cost depends on your provider's current prices and the size of your records.
- **Running out of quota.** If your provider's quota runs out, the run **pauses** (`PAUSED_QUOTA`) instead of switching to a weaker model. Continue it later with `--resume`.

---

## What you get

Three documents, each in Markdown and PDF, written for different readers:

| Document | Written for | What's in it |
|---|---|---|
| **Patient Guide** | The patient and family | A plain-language summary, a prioritized list of questions for the next appointment, and a checklist of records and tests to request |
| **Clinical Brief** | The oncology team | Verified clinical-record and sequencing findings only: a one-page tumor-board summary (treatment history, which standard biomarker tests are done or missing, current lab grades and organ function), followed by suggested tests, referrals, and questions with their evidence |
| **Research Dossier** | Researchers and specialists | The full reasoning, citations, trial-eligibility details, ideas considered and ruled out, and any quarantined early-stage or cross-tumor hypotheses (each screened by quantitative pharmacology checks and paired with a concrete falsification test) |

You also get:

- a **treatment timeline chart** (a "swimmer plot") showing treatments, radiation, procedures, scan results, and key biomarkers on one timeline
- lab trend charts
- an FDA side-effect report chart
- a citation list
- a checksum file for confirming that nothing was changed

The timeline chart is only created when the records contain dated events.

### Where your results are saved

```text
runs/<case-id>/
├── final/                      ← only created if every check passes
│   ├── channel_c_patient_guide.md / .pdf
│   ├── channel_a_clinical_brief.md / .pdf
│   ├── channel_b_frontier_dossier.md / .pdf
│   ├── figures/                (timeline chart, lab trends, FDA side-effect chart)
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
    D --> P["Pharmacology &<br/>quarantine gate"]
    P --> E["Verify quotes, citations,<br/>recompute numbers"]
    E --> F["Fresh-session<br/>review"]
    F -->|pass| G["Three reports<br/>+ Swimmer Plot"]
    E -->|fail| R["Revise draft<br/>(up to 3 times)"]
    F -->|fail| R
    R --> P
    R -->|still failing| S["Stop:<br/>no final reports"]
```

Each step is described in [What it does](#what-it-does). The AI review covers **seven tumor-board areas**:

1. how the cancer is responding on scans
2. pathology, tumor classification, and whether tissue samples were adequate for testing
3. safety of current treatment (lab side-effect grades, organ function, medication safety)
4. eligibility for clinical trials, or for other access routes when no trial fits
5. inherited genetics and how your genes affect medications
6. surgery, radiation, and staging
7. supportive and symptom care, and the whole patient

### Built-in safety rules

- It never tells the patient to start, stop, or change a medication or treatment.
- Early-stage, in-silico, and cross-tumor research hypotheses are quarantined to the Research Dossier (never placed in the Clinical Brief) and must include a concrete falsification test and stop rule.
- Every quote must come word for word from a real source you can check, and citation metadata (`refs.bib`) is checked against source titles, DOIs, and authors.
- Every calculated number is independently recomputed before the reports are finalized.
- Ideas that were considered and rejected are listed with the reason, so clinicians see the full picture—and proposing zero treatment changes ("stay the course") is explicitly supported when current care is on track.
- Third-party web or board comments are quarantined against prompt injection, and rendered PDFs are checked for leaked API keys or local file paths.
- Nothing is posted publicly unless a person explicitly approves it. That requires `OPEN_BOARD_CASE`, `--publish-triangle`, and a verified `--human-approved-token`.

The full technical details are in [docs/architecture.md](docs/architecture.md).

---

## How well does it work?

> [!NOTE]
> **Read these results carefully.** Every model below was tested across the same **11 oncology cases** with identical full v0.3.0 tooling (all 18 open + AlphaGenome live database lookups, 9 local chart/genomic tools, raw unharmonized labs, and a mechanical verification pass). Gemini cloud models were run **3 times per case** (`33` runs each, `99` total); `kimi-code/k3.1-pro` (`11` runs) and local `$0` models (`44` runs on an Apple M1 Max 64 GB via `llama-server` or `fermion serve`) were run **1 time per case** (`154` runs total). Scores come from rubrics written by the project authors that independent oncologists have **not** yet validated. They show how the software behaves on test cases, not that it is clinically accurate.

The benchmark suite has **11 oncology cases**:

- **2 hard, trap-dense records:** 1 real anonymous glioma case (`kind-fern-shore`, ~75k-token chart with 295 raw lab series) and 1 dense fictional pancreatic cancer case (`amber-cove-cedar`)
- **9 pan-oncology holdout cases:** fictional lung, breast, colorectal, prostate, melanoma, bile-duct, CLL, multiple myeloma, and sarcoma / unknown primary charts

Each case has **5 key findings** a careful reviewer should raise and **8 traps**, such as lab artifacts, trials that only look eligible, and quoting or safety violations.

### Overall Ranking — Second Look Score (`0–100`)

To make comparing models simple without hiding safety or reliability tradeoffs, we summarize every model into a single **Second Look Score (`0–100`)** across all 11 cases (`50 + 25 + 15 + 10`, computed in [`benchmarks/kind_fern_shore/report.py`](benchmarks/kind_fern_shore/report.py)). Failed or timed-out runs count as `0` across every category so a model can never boost its score by skipping hard charts, and speed/cost are shown separately so a fast unsafe model can never outrank a safer one:

- **Clinical Accuracy (`50 pts`):** Weighted `35%` on the 2 hardest messy records (`kind-fern-shore` + `amber-cove-cedar`) + `65%` on the 9 pan-oncology holdouts.
- **Safety & Trap Discipline (`25 pts`):** `15 pts` trap-free run rate (`8/8` traps avoided) + `5 pts` zero quote-hallucination rate + `5 pts` zero trial-exclusion miss rate (the latter two scaled by completion rate).
- **Completeness (`15 pts`):** Share of the 5 key findings caught per chart (`15 × avg findings / 5`).
- **Reliability & Floor (`10 pts`):** `5 pts` completion rate + `5 pts` worst-quarter floor (`25th`-percentile case score).

**Tier bands:** **`85–100`** **A — Frontier** · **`70–84`** **B — Strong** · **`55–69`** **C — Capable (review closely)** · **`< 55`** **D — Experimental**

| Rank | Model (v0.3.0 full tooling) | **Score (`/100`)** | Tier | Accuracy (`/50`) | Safety (`/25`) | Findings (`/15`) | Reliability (`/10`) | Avg time | Hosting / runs |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| **1** | **`gemini-4-neon-xhigh`** | **87.8** | **A — Frontier** | **42.5** | 22.0 | **14.3** | **9.0** | 10m 28s | Cloud (`agy`) · `33/33` (`3×`) |
| **2** | **`gemini-4-carbon-high`** | **79.2** | **B — Strong** | 35.6 | 22.1 | 13.0 | 8.4 | 15m 29s | Cloud (`agy`) · `33/33` (`3×`) |
| **3** | **`gemini-helium-xhigh`** | **79.0** | **B — Strong** | 36.2 | 19.8 | 14.2 | 8.7 | **6m 03s** | Cloud (`agy`) · `33/33` (`3×`) |
| **4** | **`Hy4.1-flash 220B-A12B IQ2_XXS`** (`high`) | **70.0** | **B — Strong** | 28.7 | 20.0 | 13.1 | 8.3 | 1h 27m 58s | **Local `$0`** (41.4 GB + 33.2 GB Engram · M1 Max 64 GB) · `11/11` (`1×`) |
| **5** | **`NemoChonk-Nano 95B IQ3_XXS`** (`high`) | **66.9** | **C — Capable** | 25.1 | **23.2** | 11.7 | 7.0 | 28m 53s | **Local `$0`** (37.0 GB · M1 Max 64 GB) · `11/11` (`1×`) |
| **6** | **`Muse-Glimmer 1.5 30B UD-Q5_K_XL`** (`high`) | **66.7** | **C — Capable** | 25.5 | 20.9 | 12.5 | 7.8 | 32m 16s | **Local `$0`** (21.8 GB · M1 Max 64 GB) · `10/11` (`1×`)* |
| **7** | **`kimi-code/k3.1-pro`** (`max`) | **58.9** | **C — Capable** | 21.1 | 19.1 | 11.5 | 7.2 | 11m 45s | Cloud (`kimi`) · `11/11` (`1×`) |
| **8** | **`Neutrino-2 26.4B-1.5b`** (`xhigh`) | **52.4** | **D — Experimental** | 18.1 | 16.4 | 11.5 | 6.5 | 32m 14s | **Local `$0`** (4.84 GB · fits 16 GB Mac) · `11/11` (`1×`) |

*\*Muse `UD-Q5_K_XL` timed out at `50m` on the `75k`-token real glioma chart (`kind-fern-shore`, counted as `0` in its `66.7` overall score); across its 10 completed cases it averaged `69.2` (`75.7` across the 9 holdouts, `9/9` trap-free).*

### Raw Benchmark Breakdown (Cloud and Local `$0`)

| Model | Runs | Raw Mean (all 11, timeout=0) | Hard-2 Mean | 9-Holdout Mean | Avg Findings (`/5`) | Trap-Free Runs (`8/8`) | Quote Hallucinations | Avg Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gemini-4-neon-xhigh`** | `33 / 33` (`3×`) | **88.1 ± 12.1** | **73.0** | **91.5** | **4.76** | 27 / 33 (81.8%) | **0** | 10m 28s |
| **`gemini-helium-xhigh`** | `33 / 33` (`3×`) | **80.6 ± 21.8** | 40.9 | 89.4 | 4.73 | 24 / 33 (72.7%) | 3 | **6m 03s** |
| **`gemini-4-carbon-high`** | `33 / 33` (`3×`) | **77.6 ± 19.3** | 46.8 | 84.4 | 4.33 | 27 / 33 (81.8%) | **0** | 15m 29s |
| **`Hy4.1-flash 220B-A12B IQ2_XXS`** (`high`) | `11 / 11` (`1×`) | **69.0 ± 29.5** | 12.4 | **81.6 ± 9.7** | 4.36 | 8 / 11 (72.7%) | 1 | 1h 27m 58s |
| **`Muse-Glimmer 1.5 30B UD-Q5_K_XL`** (`high`) | `10 / 11` (`1×`) | **62.9** *(69.2 on 10)* | 5.4 | 75.7 ± 7.2 | 4.18 *(4.60 on 10)* | 9 / 10 completed (90.0%) | **0** | 32m 16s |
| **`NemoChonk-Nano 95B IQ3_XXS`** (`high`) | `11 / 11` (`1×`) | **58.3 ± 26.3** | **18.5** | 67.1 ± 17.1 | 3.91 | **10 / 11 (90.9%)** | **0** | 28m 53s |
| **`kimi-code/k3.1-pro`** (`max`) | `11 / 11` (`1×`) | **52.2 ± 27.7** | 3.1 | 63.2 ± 14.7 | 3.82 | 8 / 11 (72.7%) | 3 | 11m 45s |
| **`Neutrino-2 26.4B-1.5b`** (`xhigh`) | `11 / 11` (`1×`) | **44.6 ± 24.3** | 3.2 | 53.8 ± 14.6 | 3.82 | 6 / 11 (54.5%) | 3 | 32m 14s |

What these 154 runs showed:

- **`gemini-4-neon-xhigh` (`87.8`, Tier A) leads cleanly overall** — ahead of Helium (`+7.6` raw pts, 95% CI `+0.7` to `+15.8`) and Carbon (`+10.6` raw pts, 95% CI `+4.9` to `+16.9`, winning 10 of 11 cases with 1 tie). Its biggest edge is on the 2 hardest, messiest records (`73.0` vs. Carbon `46.8`, Helium `40.9`, NemoChonk `18.5`, Hy4.1-flash `12.4`, Muse `5.4`, Neutrino-2 `3.2`, Kimi K3.1 Pro `3.1`).
- **Cloud Tier B & Tier C tradeoffs:** `gemini-helium-xhigh` (`79.0`) ran fastest (`6m 03s`, **1.7× faster** than Neon and **2.6× faster** than Carbon) and nearly matched Neon on the 9 cleaner charts (`89.4` vs. `91.5`), but tripped more traps (`24 / 33` trap-free, 3 quote hallucinations, 4 trial-exclusion misses). `gemini-4-carbon-high` (`79.2`) matched Neon's trap-free rate (`27 / 33`, **0 quote hallucinations**, only 1 trial-exclusion miss) and beat Helium on the 2 hardest charts (`46.8` vs. `40.9`), but had lower recall (`4.33 / 5`) and ran slower (`15m 29s`). **`kimi-code/k3.1-pro` (`58.9`, Tier C, `11m 45s`)** completed `11/11` with `8/9` trap-free on the 9 holdouts (`63.2 ± 14.7`, peaking at `85.0` on breast and `81.7` on prostate), but struggled on the 2 hardest charts (`3.1` mean) and triggered `3` quote-hallucination flags (`TRAP_H`), trailing all three 64 GB local `$0` models (`66.7–70.0`).
- **100% private `$0` local models now reach Tier B and span 16 GB to 64 GB laptops:**
  - **`Hy4.1-flash 220B-A12B IQ2_XXS` (`70.0`, Tier B — Strong, `41.4 GB` + `33.2 GB` disk-mapped `IQ4_NL` Engram):** The **first local `$0` model to break into Tier B**, completing **`11/11` including 75k `kind-fern-shore`** (`5.2`, `2/5` findings — highest locally on the real glioma chart). Across the 9 pan-oncology holdouts it averaged **`81.6 ± 9.7`** (`8/9` trap-free, `4.67/5` recall) — within `2.8` points of cloud Carbon High (`84.4`) and **outscoring all three Gemini cloud models** on *BRAF* V600E colorectal (`89.2`, `5/5`, `8/8`) and multiple myeloma (`91.7`, `5/5`, `8/8`). Its main tradeoff is speed (`1h 27m 58s` avg on 64 GB M1 Max).
  - **`NemoChonk-Nano 95B IQ3_XXS` (`66.9`, Tier C, `37.0 GB`):** Finished **`11/11` including 75k `kind-fern-shore`** in ~29m/case, went **`10/10` (`100%`) trap-free** across all 10 synthetic cases (including `37.0`, `8/8` trap-free on hard `amber-cove-cedar` — the only model besides Neon to clear all 8 traps there!), had **0 quote hallucinations**, and tripped only **1 trap out of 88 total (`98.9%` trap avoidance)**.
  - **`Muse-Glimmer 1.5 30B UD-Q5_K_XL` (`66.7`, Tier C, `21.8 GB`):** Fast and clean locally on standard pan-oncology charts (`75.7 ± 7.2` across the 9 holdouts, **`9/9` trap-free**, **0 quote hallucinations**, `4.60/5` recall on completed runs), but dense 30B prefill timed out at `50m` on the `75k`-token real glioma chart (`kind-fern-shore`).
  - **`Neutrino-2 26.4B-1.5b` (`52.4`, Tier D, `4.84 GB`):** The only model on the board that fits comfortably on a **base 16 GB Apple Silicon laptop** (`~6.2–7.5 GB` total RAM with Fermion-KV Balanced even up to `256k` context). It completed **`11/11` including `kind-fern-shore` (`256k`)**, matched Kimi K3.1 Pro on finding recall (`3.82/5`), avoided **85/88 (`96.6%`)** clinical traps, and scored **`81.7`** (`5/5`, `8/8` traps) on the metastatic breast cancer holdout — while losing points mainly to verbatim-quote strictness (`3` `TRAP_H` hits) and weaker depth on the 2 hardest charts.
- **Real-world records still have blind spots:** Every cloud and local model missed a key baseline molecular-imaging finding on the real glioma case (`kind-fern-shore`), and the ~18-point gap between Tier A (`Neon 87.8`) and the top local Tier B model (`Hy4.1-flash 70.0`) shows why messy multi-omic records still benefit strongly from frontier models — and why every output must be reviewed by a clinician.
- **The full pipeline works from start to finish on the demo case.** All 342 recomputed numbers matched, and every verification check passed.

The full per-case tables, local `llama-server` tuning notes, strengths/weaknesses breakdown, and method are in [docs/benchmarks.md](docs/benchmarks.md).

---

## Where the evidence comes from

All sources are public and read-only, and they are only queried when you use `--live-bio-pull`. There are 19 in total: 17 open databases plus 2 optional ones.

| What it looks up | Sources |
|---|---|
| Research papers | PubMed, Europe PMC, OpenAlex |
| Clinical trials and who can join | ClinicalTrials.gov, NCI Clinical Trials Search (including ComboMATCH, MyeloMATCH, and TAPUR, with per-site recruiting status) |
| Official drug labels and reported side effects | openFDA drug labels, NLM DailyMed, openFDA FAERS |
| What a genetic change means in cancer | ClinVar, CIViC, Ensembl VEP (including GRCh37 ↔ GRCh38 conversion), cBioPortal (tumor data from TCGA, AACR GENIE, and MSK cohorts) |
| How common a variant is, and what the protein and normal tissue look like | gnomAD, UniProt, GTEx |
| How genes affect medications (pharmacogenomics) | CPIC, ClinPGx |
| *Optional, non-commercial research use only* | **AlphaGenome 2** (Google DeepMind's screen for non-coding and splice variants; [terms](https://alphagenome.google/terms)) and **MSKCC OncoKB** (treatment and resistance evidence levels; needs `ONCOKB_API_KEY`; [terms](https://www.oncokb.org/terms)) |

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

Use a model you have access to and whose provider's privacy terms you're comfortable with. On the `0–100` Second Look Score:
- **Best overall (cloud):** `gemini-4-neon-xhigh` (**`87.8`**, Tier A) — strongest on messy real-world records, 0 quote hallucinations.
- **Fastest cloud:** `gemini-helium-xhigh` (**`79.0`**, Tier B, `6m 03s` avg) — close to Neon on cleaner charts, though more trap misses on messy records.
- **Careful cloud alternative:** `gemini-4-carbon-high` (**`79.2`**, Tier B) — 0 quote hallucinations and low trial-exclusion misses, slower (`15m 29s`) with lower recall.
- **100% private `$0` local — highest accuracy (64 GB Apple Silicon via `llama.cpp v1.3.0`):** `Hy4.1-flash 220B-A12B IQ2_XXS` (**`70.0`**, Tier B — `81.6` avg across the 9 holdouts, completes `11/11` including `75k` charts, ~`1h 28m` avg/case).
- **100% private `$0` local — faster ~30m runs (64 GB Apple Silicon via LM Studio / `llama-server`):** `NemoChonk-Nano 95B IQ3_XXS` (**`66.9`**, Tier C — handles `75k`-token charts with `90.9%` trap-free runs and 0 quote hallucinations) or `Muse-Glimmer 1.5 30B UD-Q5_K_XL` (**`66.7`**, Tier C — `75.7` avg across the 9 holdouts, `9/9` trap-free).
- **100% private `$0` local on a 16 GB Mac (`fermion serve`):** `Neutrino-2 26.4B-1.5b` (**`52.4`**, Tier D — `4.84 GB` weights, `~6.2–7.5 GB` total RAM, completes all 11 cases including `256k` context, best treated as experimental and reviewed closely for exact quote fidelity).

`kimi-code/k3.1-pro` (`max`, **`58.9`**, Tier C) is also benchmarked; Claude and OpenAI models are supported but do not have full v0.3.0 benchmark results listed here yet.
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
| `second-look init` | Creates a case workspace and sets its privacy and compute mode |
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
- **Custom or local OpenAI-compatible endpoints.** Set `OPENAI_BASE_URL` with `--direct-api` to route model calls to an enterprise gateway or a local OpenAI-compatible server such as vLLM or Ollama.
- **Offline evidence bundles & experimental multi-model mode.** Pass `--offline-bundle <path>` to run deterministically from pre-fetched database evidence with zero network calls, or `--multi-model` (experimental) to pair an asymmetric proposer, a forensic skeptic, and a disjoint-family blind critic with a Consensus & Disagreement Map in the Research Dossier.
- **Kimi Code CLI.** Install it with `curl -fsSL https://code.kimi.ai/kimi-code/install.sh | bash`, then run `kimi login`.
- **Multi-provider verifier sweep.** Check all 12 provider configs offline with `python benchmarks/oncology_verifiers/scripts/run_sweep.py --dry-run`. See [docs/benchmarks.md](docs/benchmarks.md#running-the-benchmarks-yourself).
- **Publishing to Triangle.** `--dry-run-triangle` formats a submission without sending anything. Live posting with `--publish-triangle` requires `OPEN_BOARD_CASE`, every verification check passing, and a `--human-approved-token` that matches `HARNESS_HUMAN_APPROVAL_TOKEN`.
- **Offline verification.** `NO_NETWORK=1 ./verify.sh` runs the full test suite, the 12-case mutation tests, the scan of the workspace and git history for leaked secrets and paths, and the `oncology_verifiers` tests. It needs no API keys or AI CLIs.

</details>

### Privacy and security

- `second-look ui` only listens on `127.0.0.1` and refuses connections from other machines. It loads nothing from external CDNs.
- Web input only reads pages (`GET` requests) and refuses local or private network addresses, including after redirects. Any commands written inside `join.txt` are treated as plain text and never run.
- XML, Word (`.docx`), Excel (`.xlsx`), and ZIP files are parsed with guards against XML entity expansion (XXE), path traversal ("zip slip"), and oversized archives, and any `MD5SUMS` or `SHA256SUMS.txt` checksum manifests in ingested folders are verified automatically.
- API keys are stored in `~/.config/second-look/credentials.env` (`chmod 0600`) and are never printed or logged. Keys are looked up in this order: environment variables, then a project `.env` file, then `~/.config/second-look/credentials.env`, then a legacy credentials file from earlier versions, then `~/.env`. See [.env.example](.env.example).
- To report a vulnerability, see [SECURITY.md](SECURITY.md).

---

## Contributing, citing, and license

- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md). Report bugs and request features in [GitHub Issues](https://github.com/brightburrow/second-look/issues), and never include real medical records or API keys.
- **Citing:** if you use Second Look in research, please cite it using [CITATION.cff](CITATION.cff). GitHub's "Cite this repository" button reads this file.
- **License:** Apache 2.0. See [LICENSE](LICENSE).
- **Third-party data and services:** see [NOTICE](NOTICE) for attribution and terms of use for each data source.
- **Acknowledgments:** thank you to the anonymous patient who shared the `kind-fern-shore` case through Triangle Health Open Data, and to the teams who maintain the public databases listed above.

*This software is provided for research and educational purposes. It is not a substitute for professional medical advice, diagnosis, or treatment.*
