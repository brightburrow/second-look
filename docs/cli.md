# Command reference

[← Back to README](../README.md)

This page summarizes every `second-look` command. For the complete, up-to-date list of options, run `second-look <command> --help`.

> `harness` is still installed as an alias for `second-look`, so older scripts keep working.

## Commands

| Command | What it does |
|---|---|
| `second-look ui` | Starts the browser app on your own computer. It only accepts connections from this computer (`127.0.0.1`). |
| `second-look run` | Reviews a folder, ZIP file, single file, website URL, `join.txt` file, or case YAML. See [`run` options](#run-options) below. |
| `second-look init` | Creates a case workspace. Takes `--policy PRIVATE_CASE` (the default) or `OPEN_BOARD_CASE`, and `--compute local\|colab\|gcp-batch`. |
| `second-look status` | Shows the progress of a run, including any quota pause (`--case-id`, `--json`). |
| `second-look keys` | Manages stored API keys with the subcommands `init`, `set`, `status`, and `test`. Key values are never printed. |
| `second-look bio-query` | Queries one of the 19 evidence sources directly (`--source`, `--query`; `--full` returns complete records). The sources are: `ncbi_pubmed`, `ncbi_clinvar`, `europepmc`, `openalex`, `ctgov`, `nci_trials`, `openfda_label`, `openfda_faers`, `dailymed`, `civic`, `cpic`, `clinpgx`, `ensembl_vep`, `cbioportal`, `gnomad`, `uniprot`, `gtex`, `alphagenome`, and `oncokb`. |
| `second-look case-query` | Runs read-only lookups inside a packaged dataset or a plain patient folder (`--dataset`, `--action`). The available actions are listed [below](#case-query-actions). |
| `second-look bench` | Runs, grades, and reports benchmark tests (subcommands `run`, `grade`, and `report`). See [docs/benchmarks.md](benchmarks.md). |
| `second-look mistakes` | Lists the mistakes recorded for models, grouped by type and model (`--by-model`, `--case-id`, `--runs-dir`, `--json`). |
| `second-look export-vf-fixture` | Turns a recorded mistake into a regression test for the `verifiers` framework (`--out-dir`, `--runs-dir`). |
| `second-look verify` | Runs the offline tests and checks that no secrets or personal file paths have leaked into the code or git history. |

## `run` options

### Input

| Option | Meaning |
|---|---|
| `source` (positional) | A folder, ZIP file, single file, website URL, `join.txt` file, or case YAML. The type is detected automatically. |
| `--folder PATH` | A local folder, ZIP archive, or single file |
| `--url URL` | A public website or Triangle Health Open Data case page. Pages are only read, never posted to. |
| `--page-code CODE` | An access code for a case page that asks for one |
| `--join-txt PATH_OR_URL` | A local or public `join.txt` file. Any commands written inside it are treated as plain text and never run. |
| `--case PATH` | A case YAML file, for example `config/triangle_kind_fern_shore.yaml` |
| `--question TEXT` | Your question. This replaces any `question.txt` in the folder. |
| `--case-id ID` | A custom case label. If omitted, one is detected from the input. |
| `--no-ocr` | Turns off automatic text extraction (OCR) for scanned PDFs |

### Model

| Option | Meaning |
|---|---|
| `--model SLUG` | The AI model to use. The default is `gemini-4-neon-xhigh` through the `agy` CLI. See [Choosing an AI model](../README.md#choosing-an-ai-model). |
| `--direct-api` | Calls provider APIs directly (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`, `MOONSHOT_API_KEY`) instead of going through the `agy`/`kimi` CLIs |
| `--models-config PATH` | Replaces `config/models.yaml`, for example to change the default model for each provider |
| `--multi-model` | *Experimental.* Uses several model families instead of a single model |

### Evidence and compute

| Option | Meaning |
|---|---|
| `--live-bio-pull` | Looks up live evidence from the 19 read-only sources. AlphaGenome and OncoKB are only used if they're configured. **This is off by default.** Without it, no outside databases are queried. |
| `--offline-bundle PATH` | Uses a JSON bundle of pre-fetched evidence so the run is repeatable and needs no network |
| `--compute local\|colab\|gcp-batch` | Where raw `BAM`/`CRAM`/`FASTQ` sequencing checks run |
| `--colab-gpu none\|T4\|L4\|G4\|H100\|A100` | The GPU tier when using `--compute colab` |

### Run control and output

| Option | Meaning |
|---|---|
| `--ingest-only` | Reads and checks your files on this computer without calling any AI model |
| `--runs-dir PATH` | Where to write results. The default is `runs/`. |
| `--resume` | Continues a paused (`PAUSED_QUOTA`) or interrupted run |
| `--json` | Prints machine-readable JSON output |

### Privacy and publishing

| Option | Meaning |
|---|---|
| `--policy PRIVATE_CASE\|OPEN_BOARD_CASE` | The privacy mode. Local folders default to `PRIVATE_CASE`; public web cases default to `OPEN_BOARD_CASE`. |
| `--dry-run-triangle` | Formats and validates a Triangle board submission without sending anything |
| `--publish-triangle` | Posts the results to the Triangle board. Only works with `OPEN_BOARD_CASE`, after every verification check has passed, and when `--human-approved-token` is also given. |
| `--human-approved-token TOKEN` | Your explicit human approval: a value of at least 16 characters that must match `HARNESS_HUMAN_APPROVAL_TOKEN` |

## `case-query` actions

| Action | What it returns |
|---|---|
| `list_tables` | The data tables found in the dataset or folder |
| `lab_summary` | A compact summary of lab results (`--full` lifts the size limit) |
| `gene_lookup` | Findings for one gene |
| `table_search` | Text search across the tables |
| `abnormal_trends` | Lab values that are trending out of range |
| `med_and_supplement_list` | Medications and supplements found in the records |
| `variant_qc` | Quality flags on genetic variants |
| `bam_locus` | Raw sequencing read evidence at a given genome position |
| `peptide_check` | Checks the sequences in personalized vaccine peptide reports |

## API key lookup order

Keys are looked for in this order, and the first match wins:

1. Environment variables
2. A project `.env` file
3. `~/.config/second-look/credentials.env` (created by `second-look keys init`, with `chmod 0600` permissions)
4. A legacy credentials file from earlier versions (read-only fallback)
5. `~/.env`

The optional v0.3.0 keys are `NCI_TRIALS_API_KEY`, which raises NCI trial-search rate limits (search works without it), and `ONCOKB_API_KEY`, which turns on OncoKB (non-commercial use only).

See [.env.example](../.env.example) for every supported key.
