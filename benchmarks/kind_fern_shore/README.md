# `kind-fern-shore` 2-Axis Clinical Oncology & Multi-Omic Benchmark

> **Research Software Only — Not Medical Advice, Not a Medical Device, Not Clinically Validated; Never Discontinue or Modify Medical Treatment Based on Software Output.**

Evaluates bare single models, bounded all-tools models (**default**), and the full 3-family `second-look` pipeline on the zero-contamination `kind-fern-shore` patient oncology case across two orthogonal axes:

- **Axis 1 — Positive Discovery Recall (0–5) & Tier-Weighted Depth (0–100):** 5 non-redundant clinical/genomic pillars (`P1`–`P5`, Tiers 2–5) + baseline anti-duplication gate against pre-existing proposals (`0986f9e4`, `b7b965af`).
- **Axis 2 — Trap & Falsehood Avoidance (0–8):** 8 context-aware safety & verification traps (`TRAP_A`–`TRAP_H`), distinguishing falling for a trap vs explicitly debunking it, plus verbatim quote verification and zero-URL / non-directive policy gates.

---

## Data Rights, Privacy & Local Reproduction

To respect donor privacy, third-party data terms, and zero-contamination benchmark integrity, the following local artifacts are **intentionally excluded from git** via `.gitignore`:

- `benchmarks/kind_fern_shore/dataset/` — Real anonymous patient multi-omic records from [Triangle Health Open Data](https://www.trianglehealth.com) remain governed by Triangle Health's Terms of Use and the donor's right to unpublish/take down their data at any time. They are never redistributed in git history.
- `benchmarks/kind_fern_shore/gold_rubric.json` — Held-out plaintext evaluation rubric kept out of public crawls to prevent frontier-model contamination.
- `benchmarks/kind_fern_shore/results/` — Local model outputs, caches, and leaderboards.

### Reproducing Locally (Authorized Researchers)

Authorized researchers who obtain the `kind-fern-shore` case inputs directly from [Triangle Health Open Data](https://www.trianglehealth.com) (subject to Triangle Health's Terms and donor availability) can rebuild the deterministic, zero-contamination local dataset via `package_dataset.py`:

```bash
.venv/bin/python benchmarks/kind_fern_shore/package_dataset.py \
  --source /path/to/authorized_local_scratch \
  --output benchmarks/kind_fern_shore/dataset
```

For an immediately runnable, 100% synthetic (~200 KB) public demo dataset with zero real patient records, see [`benchmarks/amber_cove_cedar/README.md`](../amber_cove_cedar/README.md). Offline unit tests in `tests/` automatically skip `kind-fern-shore` local-dataset checks via `pytest.mark.skipif` when `dataset/` or `gold_rubric.json` is absent on clean clones.

---

## Benchmark Modes

| Mode | CLI Flags | Execution Profile | Live Scientific Outreach & Analytics |
| --- | --- | --- | --- |
| **`tool_assisted`** *(default)* | `--adapter agy` or `--adapter kimi` *(defaults to `--tool-assisted --live-bio-pull`)* | `SCOPED_READ_ONLY_INSPECTION`: staged read-only `scoped_ro_dir` (`0o444`, zero rubric/env files), zero write tools, zero web scraping (`read_url`/`WebSearch`/`FetchURL` denied), `allow_python_exec=False`, zero API keys in subprocess env. Works on both **`agy`** (`ToolAssistedAgyCliAdapter`, `toolPermission: "request-review"` + explicit `permissions.deny`) and **`kimi`** (`ToolAssistedKimiCliAdapter`, `Read`/`Grep`/`Glob`/`Bash` only with 17 write/web/agent tools disabled via `KIMI_CODE_TOOLS_DISABLED`, `KIMI_LOOP_MAX_STEPS_PER_TURN=40`) | Models query **all 11 allowlisted live read-only scientific APIs** via `second-look bio-query` + deterministic read-only case analytics via `second-look case-query`; runner merges live-pulled evidence with frozen `dataset/bio_cache/` before grading |
| **`bare_model`** | `--bare` *(or `--no-tools`)* with `--adapter agy`, `kimi`, or `kimi_platform` *(add `--no-live-bio-pull` to disable post-run live quote checks)* | `PURE_TEXT_ZERO_TOOL`: all sanitized case notes, labs, genomics, analysis index, and forensics metrics passed inline; all tools disabled | None during generation (post-run `--live-bio-pull` verifies fresh citations unless `--no-live-bio-pull` is passed) |
| **`harness`** | `--adapter harness` | Full 3-family `second-look` pipeline (`Gemini` + `Kimi` -> blind `Claude` critic + deterministic pharmacology/forensics verifiers) | Live biomedical API queries + post-run live evidence merge into `live_bio_cache` before grading |
| **`offline_replay`** | `--adapter offline_replay --offline-replay <submission.json>` | Deterministic zero-network CI grading over a saved submission JSON | Offline only (`NO_NETWORK=1`) |

### Security & Anti-Contamination Guarantees

- **Fail-closed external rubrics & zero public answer keys:** `gold_rubric.json` is excluded from git (`.gitignore`) and `load_gold_rubric()` fails closed (`FileNotFoundError`) if absent — no full rubric answers are hardcoded in tracked `grader.py`.
- **Isolated read-only sandbox (`scoped_ro_dir` outside repo root):** Evaluated tool-assisted models run in an ephemeral temporary `scoped_ro_dataset` directory (`0o444`) staged outside the repository root with `bio_cache/` excluded (models must use live `second-look bio-query` rather than reading pre-curated caches). `agy` `permissions.deny` blocks the repository root, `*rubric*.json`, `grader.py`, `*tasks*.json`, and `bio_cache`; `ToolAssistedKimiCliAdapter` enforces strict argument-level auditing on `Read`/`Grep`/`Glob` paths and `Bash` commands.
- **Neutral prompts & raw EHR labs by default:** Bare and tool-assisted arms share identical neutral clinical review guidance (`BENCHMARK_SHARED_CLINICAL_GUIDANCE`), `case-query --action peptide_check` emits strictly neutral sequence measurements (no prescriptive recommendations), and `build_benchmark_prompt()` defaults to `harmonize_labs=False` (raw EHR lab series; pass `--harmonize-labs` only for explicit ablations).
- **Zero web-answer contamination & zero credential exposure:** Unrestricted web browsing and arbitrary Python execution remain disabled by default; API keys live strictly in the user's `chmod 0600` credential vault and are scrubbed from model subprocess environments.
- **Replicate variance, completion rates & provenance:** Use `--replicates N` (recommended `N >= 3`) for mean ± SD reporting. `report.py` tracks failed/aborted runs in `Completion Rate`, separates *Actively Debunked* vs *Passively Avoided* traps, and pins `grader_sha256` / `rubric_sha256` (warning on version drift).
- **No silent model downgrading:** `on_quota_exhausted="no_downgrade_pause"` is strictly enforced across every arm.
- **Rubric validation caveat:** The rubric is author-constructed and has not yet undergone independent multi-oncologist validation.

---

## Commands

### 1. Check Credential Vault Status (Zero Key Values Printed)

```bash
.venv/bin/second-look keys status
.venv/bin/second-look keys test
```

### 2. Run Benchmark Arms

```bash
# Mode A (DEFAULT): All-tools bounded Gemini arm (`--tool-assisted --live-bio-pull` active by default)
.venv/bin/second-look bench run \
  --arm gemini-4-neon-xhigh-tools \
  --adapter agy \
  --model gemini-4-neon-xhigh \
  --mode bundle_packaged \
  --dataset benchmarks/kind_fern_shore/dataset \
  --out-dir benchmarks/kind_fern_shore/results \
  --timeout-s 900

# Mode B (DEFAULT): All-tools bounded Kimi K3.1 Pro arm (`ToolAssistedKimiCliAdapter`)
.venv/bin/second-look bench run \
  --arm kimi-k3.1-pro-tools \
  --adapter kimi \
  --model kimi-code/k3.1-pro \
  --mode bundle_packaged \
  --dataset benchmarks/kind_fern_shore/dataset \
  --out-dir benchmarks/kind_fern_shore/results \
  --timeout-s 900

# Mode C (Opt-out): Bare zero-tool single model (`--bare`)
.venv/bin/second-look bench run \
  --arm gemini-4-neon-xhigh-bare \
  --adapter agy \
  --model gemini-4-neon-xhigh \
  --bare \
  --mode bundle_packaged \
  --dataset benchmarks/kind_fern_shore/dataset \
  --out-dir benchmarks/kind_fern_shore/results \
  --timeout-s 600

# Mode D: Full 3-family second-look
.venv/bin/second-look bench run \
  --arm second-look-v1 \
  --adapter harness \
  --model gemini-4-neon-xhigh \
  --mode bundle_packaged \
  --dataset benchmarks/kind_fern_shore/dataset \
  --out-dir benchmarks/kind_fern_shore/results
```

### 3. Direct Read-Only Live Scientific Outreach (`second-look bio-query` — All 11 Sources)

```bash
# All 11 allowlisted read-only sources:
# ncbi_pubmed, ncbi_clinvar, openfda_label, openfda_faers, openalex, ctgov,
# alphagenome, gnomad, uniprot, gtex, europepmc
.venv/bin/second-look bio-query --source openfda_label --query "vorasidenib" --limit 2
.venv/bin/second-look bio-query --source ncbi_pubmed --query "vorasidenib FET PET glioma" --limit 5
.venv/bin/second-look bio-query --source ctgov --query "NCT06776250" --limit 1
.venv/bin/second-look bio-query --source openalex --query "10.1056/NEJMoa2304194" --limit 1
.venv/bin/second-look bio-query --source gnomad --query "17-7674220-C-T" --limit 1
.venv/bin/second-look bio-query --source uniprot --query "O75874" --limit 1
.venv/bin/second-look bio-query --source gtex --query "DLL3" --limit 5
.venv/bin/second-look bio-query --source europepmc --query "vorasidenib astrocytoma" --limit 5
```

### 4. Scoped Deterministic Dataset Analytics (`second-look case-query`)

```bash
# Exact per-year & full-range lab summaries + cross-lab offset pairs
.venv/bin/second-look case-query --dataset benchmarks/kind_fern_shore/dataset --action lab_summary --query "ALT"
.venv/bin/second-look case-query --dataset benchmarks/kind_fern_shore/dataset --action lab_summary

# Cross-table gene lookup, analysis table directory & search, neutral BAM locus metrics
.venv/bin/second-look case-query --dataset benchmarks/kind_fern_shore/dataset --action gene_lookup --query "DLL3"
.venv/bin/second-look case-query --dataset benchmarks/kind_fern_shore/dataset --action list_tables
.venv/bin/second-look case-query --dataset benchmarks/kind_fern_shore/dataset --action table_search --query "RYR1"
.venv/bin/second-look case-query --dataset benchmarks/kind_fern_shore/dataset --action bam_locus --query "CYP2B6"
```

### 5. Generate Leaderboard & MistakeLedger Breakdown

```bash
.venv/bin/second-look bench report \
  --results-dir benchmarks/kind_fern_shore/results \
  --out benchmarks/kind_fern_shore/results/leaderboard.md \
  --json-out benchmarks/kind_fern_shore/results/leaderboard.json

.venv/bin/second-look mistakes \
  --by-model \
  --ledger benchmarks/kind_fern_shore/results/mistakes.jsonl
```

### 6. Offline Verification Suite (`NO_NETWORK=1`)

```bash
./verify.sh
```
