# Second Look

> [!IMPORTANT]
> **This is research software, not medical advice.** It is not a medical device and has not been clinically validated. It can be wrong. Nothing it produces should be used to start, stop, or change any treatment. Its purpose is to help you prepare better questions for your doctors — **always review its output with your own care team.**

---

## What is this?

When someone has cancer, their records pile up fast: pathology reports, scans, years of blood tests, genetic test results, and sometimes raw tumor sequencing data. Busy care teams rarely have time to read all of it side by side, look up the newest research, and check every clinical trial.

**Second Look reads a patient's records, checks them for errors, searches medical research and trial databases, and writes a list of evidence-backed questions and ideas the patient can bring to their oncology team.**

Examples of the kinds of things it looks for:

- **Tests that might help but haven't been done yet** — for example, a tissue test on a stored biopsy sample that could show whether the patient qualifies for a particular clinical trial.
- **Clinical trials worth knowing about** — and, just as important, trials that look like a match but actually aren't (closed, wrong cancer stage, or excluding people with the patient's history).
- **Medication safety issues** — such as two prescriptions from different doctors that interact, or genetic results that affect how a person processes certain drugs.
- **Side effects that may need a specialist** — for example, thyroid changes during immunotherapy that might call for an endocrinology referral.
- **Results that look alarming but are probably errors** — such as a "high potassium" reading caused by a blood sample sitting too long before testing, or a genetic "mutation" that is actually a lab or software artifact.

It does **not** diagnose, prescribe, or decide anything. It produces questions and supporting evidence for qualified clinicians to evaluate.

## Who is it for?

- **Patients and families** who want a thorough, organized second look at their own records to discuss with their doctors. *(Running it today requires some comfort with the command line — see [Getting started](#getting-started). A technically minded friend or family member can help.)*
- **Researchers** studying how well AI models handle real clinical reasoning — including where they make mistakes.

---

## Three ways to load your records

You do **not** need to write YAML files or convert your records into a special format. Pick whichever way matches what you have:

### 1. A folder of files on your computer *(recommended)*

Put your records in one folder (or point to a single file or `.zip` export): PDFs (pathology, scans, clinic letters), lab spreadsheets (CSV/TSV), medication lists, plain-text or Markdown notes, genetic reports / VCF files, or FHIR / Triangle Health JSON exports. **Zero configuration files needed.**

```bash
# Step A: Check what the tool reads from your folder first (100% local, zero AI calls)
.venv/bin/second-look run ~/Downloads/my-records --ingest-only

# Step B: Run the review with your own question
.venv/bin/second-look run ~/Downloads/my-records --question "What tests or trials should I ask my oncologist about?" --live-bio-pull
```

You can also drop a `question.txt` file inside the folder instead of passing `--question`. If a PDF is a scanned image with very little selectable text, `--ingest-only` flags it clearly so you know it may need OCR first.

### 2. A website address (URL)

Point the tool directly at a public case page (such as a [Triangle Health Open Data](https://www.trianglehealth.com) case) or a direct link to a public `.json`, `.csv`, `.pdf`, or `.zip` export:

```bash
.venv/bin/second-look run https://www.trianglehealth.com/opendata/your-case
# Or explicitly with --url (and optional --page-code for code-protected pages):
.venv/bin/second-look run --url https://www.trianglehealth.com/opendata/your-case --page-code YOUR_CODE
```

Web loading is strictly **read-only (`GET` only)** — it never posts, edits, or submits anything to any website, and it refuses local or private network addresses.

### 3. A `join.txt` file (on your computer or from a URL)

A `join.txt` file is a simple plain-text checklist (used by some open research boards and shared case packets) that lists where a case's folders, files, website links, or question live in one place:

```bash
.venv/bin/second-look run ~/Downloads/join.txt
.venv/bin/second-look run https://example.org/case/join.txt
# Or explicitly:
.venv/bin/second-look run --join-txt ~/Downloads/join.txt
```

For safety, `join.txt` loading only reads listed links and files — **it never runs shell commands** found inside the text.

---

## How it works, in plain terms

1. **Reads your records.** It loads your folder of files (PDFs, lab CSVs/TSVs, clinic notes, genetic/VCF reports, FHIR/JSON exports, or ZIP archives), a public website URL, or a `join.txt` file.
2. **Checks the data before trusting it.** Plain computer code — not AI — looks for common problems: the same blood test reported under different names by different labs, lab results that disagree between facilities, readings likely caused by sample handling, and genetic findings that are known false alarms.
3. **Looks up current evidence.** It searches public medical databases (listed [below](#where-the-evidence-comes-from)) for recent studies, clinical trial details, FDA drug labels, and genetic variant information.
4. **Runs a structured single-model AI review.** **One AI model** of your choice — Gemini, Claude, or Kimi (default: `gemini-4-neon-xhigh`) — reviews your verified records and live database evidence across 5 clinical areas: imaging response, pathology and molecular classification, active treatment safety, biomarker-to-trial readiness, and germline/medication safety. It proposes concrete questions and tests while actively flagging and ruling out likely lab, genomic, and trial traps.
5. **Verifies every quote and number automatically.** Plain code checks that each quoted sentence really appears in its source, each number matches the patient's records, and the writing never tells the patient to stop or change a treatment. **If these checks fail, the program stops rather than produce an unreliable report.**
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
- Ideas considered and rejected are listed with the reason, so clinicians can see the full picture.
- Nothing is posted anywhere publicly unless a person explicitly approves it.

---

## Privacy — please read

- **By default, local folders stay in `PRIVATE_CASE` mode and all results are saved only on your own computer.** Nothing is published or shared publicly.
- **`--ingest-only` runs 100% locally on your computer** with zero AI calls, so you can inspect what the tool read from your files before sending anything to an AI provider.
- **When you run a full AI review, the program sends case information to the AI provider for the single model you choose** (for example, Google for Gemini, Anthropic for Claude via `agy`, or Moonshot AI for Kimi). Their own privacy terms apply. Only use records you are comfortable sharing with that provider — ideally your own records or data you have permission to use.
- Searches of medical databases (PubMed, ClinicalTrials.gov, etc.) send search terms such as gene or drug names, not full records.
- API keys are stored in a private file on your computer with restricted permissions and are never printed or logged. See [SECURITY.md](SECURITY.md).

---

## How well does it work?

The tool runs **one AI model paired with live research tools**, and we test it the way you would test a student: give it a case where experts have already worked out the important findings, and see how many it finds — and how often it makes mistakes. Each test case has **5 key findings** to discover and **8 "traps"** (misleading data that would lead to a harmful or useless suggestion if taken at face value).

| Test case | Setup | Key findings discovered | Traps avoided | Notes |
|---|---|---|---|---|
| **Real patient case** (brain tumor, shared publicly with permission) | Single model (`Gemini Neon`) with research tools | 5 of 5 | 8 of 8 | Same model without research tools scored far lower — access to current databases matters a lot |
| **Synthetic case** (pancreatic cancer, fictional patient built for testing) | Single model (`Gemini Neon`) with research tools | 5 of 5 | 7 of 8 | Recommended one trial it should have excluded based on the trial's fine-print eligibility rules |

What we've learned so far:

- **Research tools make a big difference.** A single model that can look up current studies, trial rules, and the patient's raw data finds far more useful ideas than a model working from memory.
- **Mistakes still happen.** Missing fine print in clinical trial eligibility rules is a recurring weakness. This is exactly why every output must be reviewed by the patient's care team.

The test cases and grading tools are in [`benchmarks/`](benchmarks/).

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
| **AlphaGenome** *(optional)* | Google DeepMind's prediction of how a DNA change may affect gene activity (non-commercial research use only) |

---

## Getting started

**What you'll need:**

- A Mac or Linux computer with **Python 3.11 or newer**
- **Your records** in a folder on your computer (PDFs, lab CSVs/TSVs, notes, genetic reports/VCFs, FHIR/JSON exports, or a ZIP — zero YAML needed), a public website URL, or a `join.txt` file
- **One** supported AI CLI for full reviews: either the **Antigravity CLI** (`agy`, provides Gemini and Claude) **or** the **Kimi Code CLI** (`kimi`). *(Local `--ingest-only` checks need no AI CLI at all.)*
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
.venv/bin/second-look keys test
```

Where to get keys: [NCBI](https://account.ncbi.nlm.nih.gov/settings/) · [openFDA](https://open.fda.gov/apis/authentication/) · [OpenAlex](https://openalex.org/settings/api)

**4. Try it on the included fictional patient** (no real data involved; zero AI calls)

```bash
.venv/bin/second-look run benchmarks/amber_cove_cedar/dataset --ingest-only
.venv/bin/second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action list_tables
.venv/bin/second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action lab_summary
```

**5. Run an analysis on your own records**

```bash
# Option 1 (recommended): A local folder of files on your computer (zero YAML needed)
.venv/bin/second-look run ~/Downloads/my-records --ingest-only
.venv/bin/second-look run ~/Downloads/my-records --question "What tests or trials should I ask my care team about?" --live-bio-pull

# Pick a different single model if you prefer (default is gemini-4-neon-xhigh)
.venv/bin/second-look run ~/Downloads/my-records --model claude-opus-5-5-high --live-bio-pull
.venv/bin/second-look run ~/Downloads/my-records --model kimi-code/k3.1-pro --live-bio-pull

# Option 2: A public website URL (strictly read-only GET)
.venv/bin/second-look run https://www.trianglehealth.com/opendata/your-case --live-bio-pull

# Option 3: A join.txt file (local path or public URL)
.venv/bin/second-look run ~/Downloads/join.txt --live-bio-pull
```

Reports are written to `runs/<case-id>/` on your computer. Use `second-look status --case-id <case-id>` to check progress; long runs can be resumed with `--resume`.

---

## For researchers and developers

<details>
<summary><strong>Command reference</strong></summary>

| Command | What it does |
|---|---|
| `second-look run` | Run the pipeline on a local folder, website URL, `join.txt`, or case YAML using one AI model by default (`second-look run <source>`, or `--folder`, `--url`, `--join-txt`, `--question`, `--model`, `--case-id`, `--policy`, `--page-code`, `--ingest-only`, `--case`, `--offline-bundle`, `--live-bio-pull`, `--resume`, `--dry-run-triangle`; experimental `--multi-model`) |
| `second-look init` | Create a case workspace (`--policy PRIVATE_CASE` default, or `OPEN_BOARD_CASE` for public research boards; `--compute local\|colab\|gcp-batch`) |
| `second-look status` | Show progress of a run |
| `second-look keys` | Manage stored API keys (`init`, `set`, `status`, `test`); never prints key values |
| `second-look bio-query` | Query one of the 11 evidence sources directly (`--source`, `--query`; `--full` for complete records) |
| `second-look case-query` | Read-only lookups inside a packaged dataset or plain patient folder (`lab_summary`, `gene_lookup`, `table_search`, `list_tables`, `bam_locus`, `peptide_check`) |
| `second-look bench` | Run, grade, and report benchmark tests (`run`, `grade`, `report`) |
| `second-look mistakes` | Review recorded model mistakes, grouped by type and model |
| `second-look export-vf-fixture` | Turn a recorded mistake into a regression test for the `verifiers` framework |
| `second-look verify` | Run offline tests and check that no secrets or personal paths have leaked into the code |

*(Note: `harness` remains installed as a backwards-compatible alias for `second-look`.)*

</details>

<details>
<summary><strong>Architecture</strong></summary>

- **Code owns the facts, models own the reasoning.** All patient data, lab values, and verification results live in a structured, validated record (`CaseLedger`). Models propose; deterministic code checks.
- **Universal Stage 1 loader:** auto-detects local folders/ZIPs/single files (PDFs, CSV/TSV labs & meds, FHIR R4 Bundles, Triangle JSONs, VCFs, `question.txt`), public website URLs (strictly read-only `GET`, SSRF-guarded), or local/remote `join.txt` manifests (commands ignored as inert text).
- **Pipeline stages:** ingest → lab and genomic data checks → live evidence lookup → single-model 5-domain structured review & trap audit (default `gemini-4-neon-xhigh`, or any model via `--model`) → reconciliation and safety gates → draft reports → automated number/quote/safety checks → fresh-context draft review (same model in a clean session with zero earlier notes) → final sealed output.
- **Fail-closed design:** if automated checks fail after limited repair attempts, the run stops instead of producing output.
- **No silent model downgrades:** if an AI service runs out of quota, the run pauses rather than switching to a weaker model.
- **Mistake tracking:** every caught error is logged by type (e.g., misquoted source, wrong date range, trusting a lab artifact) and by model, so weaknesses can be measured and improved.
- **Two privacy modes:** `PRIVATE_CASE` (default for local folders; local outputs only) and `OPEN_BOARD_CASE` (default for public web cases/research boards; adds protections against instructions hidden in untrusted documents, and any posting requires explicit human approval).
- **Offline development:** the full test suite runs with `NO_NETWORK=1` and no API keys or AI CLIs.

</details>

<details>
<summary><strong>Benchmarks</strong></summary>

| Benchmark | Data | What's public |
|---|---|---|
| [`amber-cove-cedar`](benchmarks/amber_cove_cedar/README.md) | Fully fictional pancreatic cancer case | Dataset is included; answer key is kept private to prevent AI models from memorizing it |
| [`kind-fern-shore`](benchmarks/kind_fern_shore/README.md) | Real anonymous case from Triangle Health Open Data | Not included, out of respect for the donor's right to withdraw their data; authorized researchers can rebuild it locally with `package_dataset.py` |
| [`oncology-verifiers`](benchmarks/oncology_verifiers/README.md) | Test tasks for the Prime Intellect `verifiers` framework | A small fictional demo set is included |

Scoring has two parts: how many of the 5 key findings a model discovers (weighted by difficulty), and deductions for each of the 8 traps it falls into. Proposals that duplicate ideas already on the case board are also penalized.

</details>

<details>
<summary><strong>Optional extras</strong></summary>

- **AlphaGenome** is optional because its terms allow **non-commercial research use only** ([terms](https://alphagenome.google/terms)). Install with `.venv/bin/pip install -e ".[alphagenome]"` and set `ALPHAGENOME_API_KEY`. Commercial users should leave it out.
- **Kimi Code CLI:** `curl -fsSL https://code.kimi.ai/kimi-code/install.sh | bash`, then `kimi login`.
- **Raw sequencing data** (BAM/FASTQ files) needs extra tools: `brew install samtools bcftools minimap2 bedtools htslib pigz poppler tesseract`, plus plenty of free disk space. Large jobs can run on Google Colab or Google Cloud Batch with `--compute`.
- Key lookup order: environment variables → project `.env` → `~/.config/second-look/credentials.env` → `~/.env`. See [.env.example](.env.example).

</details>

---

## License and notices

- **License:** Apache 2.0 — see [LICENSE](LICENSE).
- **Third-party data and services:** see [NOTICE](NOTICE) for attribution and terms of use for each data source.
- **Security and privacy policy:** see [SECURITY.md](SECURITY.md).

*This software is provided for research and educational purposes. It is not a substitute for professional medical advice, diagnosis, or treatment.*
