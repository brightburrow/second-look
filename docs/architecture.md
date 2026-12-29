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
    S1["Stage 1: Read records<br/>folders, ZIPs, PDFs + OCR, CSV/TSV, FHIR, VCF, URL, join.txt"]
    S2["Stage 2: Rule-based data checks<br/>2A labs, 2B VCF, 2C raw BAM/CRAM/FASTQ (optional)"]
    S3["Stage 3: Evidence lookup (with --live-bio-pull)<br/>3A molecular + optional AlphaGenome 2, 3B literature and trials"]
    S4["Stage 4: Single-model review<br/>5 clinical areas + trap audit"]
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
| **1 — Read records** | One loader detects what kind of input it has: local folders, ZIPs, or single files; PDFs (with local `tesseract` OCR if a PDF has little selectable text); CSV/TSV labs and medications; FHIR R4 Bundles; Triangle JSON; VCFs; raw BAM/CRAM/FASTQ archives; and `question.txt`. It also reads public website URLs (`GET` only, SSRF-guarded) and local or remote `join.txt` files. ZIP extraction blocks files from escaping the target folder ("zip slip") and limits total unpacked size. |
| **2A — Lab checks** | Merges lab tests that have different names at different facilities, detects calibration shifts between labs, and flags sample-handling artifacts such as a falsely high potassium caused by a damaged (hemolyzed) blood sample. |
| **2B — VCF checks** | Flags variant calls that are known false alarms from processing software, look-alike gene copies (pseudogenes or retrocopies) that can be confused with the real gene, and copy-number problems. |
| **2C — Raw sequencing checks** *(optional)* | Inspects raw BAM/CRAM/FASTQ alignments. With `--compute local`, it first checks for at least max(20 GiB, 3.5× input size) of free disk. `--compute colab` uses Google Colab (choose a GPU with `--colab-gpu`). `--compute gcp-batch` uses a Google Cloud Batch Spot VM, retries if the VM is preempted, and confirms teardown afterwards. The stage is skipped when there are no raw files. |
| **3A — Molecular evidence** | Looks up ClinVar, gnomAD, UniProt, and GTEx. It also runs the optional **AlphaGenome 2** screen for non-coding and splice variants of uncertain significance (VUS), which has three steps: (1) GRCh38 SNVs with rarity checked across all ancestries; (2) a guard against conservation confounding, and separating patient tissue from lymphoblastoid cell line (LCL) signal; (3) routing to a suitable lab test and tiling antisense oligonucleotides (ASOs) designed to physically block the variant. AlphaGenome 2 is for non-commercial use only ([terms](https://alphagenome.google/terms)). |
| **3B — Literature and trials** | Searches PubMed, Europe PMC, and OpenAlex, and builds structured ClinicalTrials.gov v2 eligibility cards that keep both the inclusion and exclusion criteria. |
| **4 — Review** | A single AI model, called either directly through a provider API or through the `agy`/`kimi` CLI, reviews 5 clinical areas: imaging response; pathology and molecular classification; safety of active treatment; whether biomarkers make a trial possible; and inherited (germline) and medication safety. It also audits known traps. |
| **5A — Pharmacology** | Quantitative checks for drug–drug and drug–gene interactions. |
| **5B — Draft build** | Builds the three reports and the charts from templates. |
| **6A — Pre-flight checks** | Confirms every quote word for word against its source and checks every cited number and lab date range. It blocks any wording that tells the patient to start, stop, or change a treatment. |
| **6B — Independent recomputation** | Recomputes lab minimums, maximums, and offsets, pharmacology ratios, and FAERS statistics from scratch. Any relative difference over **0.1%** fails the check. |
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
