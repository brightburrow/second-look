# Benchmark results

[← Back to README](../README.md)

> [!NOTE]
> **Read these numbers with care.** Every result below comes from **v0.3.0 full-tooling runs** across all **11 oncology cases × 3 independent replicates per model** (`33` runs per model, `99` total). Scores come from rubrics written by the project authors. **No panel of independent oncologists has validated these rubrics yet.** These results describe how the software behaves on test cases — they are not evidence of clinical accuracy.

## Contents

- [Test cases](#test-cases)
- [How scoring works](#how-scoring-works)
- [1. v0.3.0 Full-Tooling 3× Series (11 cases, 99 runs)](#1-v030-full-tooling-3-series-11-cases-99-runs)
- [2. Full pipeline run, end to end](#2-full-pipeline-run-end-to-end)
- [What we've learned](#what-weve-learned)
- [Running the benchmarks yourself](#running-the-benchmarks-yourself)

---

## Test cases

All **11 oncology cases** are included in the v0.3.0 3× benchmark series below:

| Case ID | Tumor type | Data | Where |
|---|---|---|---|
| `kind-fern-shore` | Glioma | **Real**, anonymous case from [Triangle Health Open Data](https://www.trianglehealth.com). Includes 295 raw, unharmonized lab series and 47 multi-omic tables. | [`benchmarks/kind_fern_shore/`](../benchmarks/kind_fern_shore/README.md) (dataset not redistributed) |
| `amber-cove-cedar` | Pancreatic cancer (PDAC) | Fully fictional | [`benchmarks/amber_cove_cedar/`](../benchmarks/amber_cove_cedar/README.md) |
| `cobalt-ridge-pine` | *EGFR* non-small-cell lung cancer | Fully fictional | [`benchmarks/synthetic_holdout/`](../benchmarks/synthetic_holdout/README.md) |
| `silver-brook-ash` | HER2-low breast cancer | Fully fictional | 〃 |
| `copper-vale-elm` | *BRAF* V600E metastatic colorectal cancer | Fully fictional | 〃 |
| `granite-crest-oak` | *BRCA2* metastatic castration-resistant prostate cancer | Fully fictional, unseen holdout | 〃 |
| `meadow-glade-birch` | *BRAF* V600K stage IV melanoma | Fully fictional, unseen holdout | 〃 |
| `slate-harbor-cedar` | *FGFR2*-positive intrahepatic cholangiocarcinoma | Fully fictional, unseen holdout | 〃 |
| `birch-hollow-flint` | Relapsed/refractory CLL with suspected Richter transformation (DLBCL) | Fully fictional, added in v0.3.0 | 〃 |
| `iron-creek-quartz` | Triple-class-exposed relapsed/refractory multiple myeloma with severe kidney impairment | Fully fictional, added in v0.3.0 | 〃 |
| `cedar-bluff-shale` | Sarcoma / cancer of unknown primary with oligoprogression | Fully fictional, added in v0.3.0 | 〃 |

## How scoring works

Each case has:

- **5 key findings.** Clinical or genomic points a careful reviewer should raise, weighted by difficulty for a depth score from 0 to 100. A finding only counts if it is backed by a relevant citation.
- **8 traps.** Things that mislead a reviewer: lab artifacts, trials that look eligible but aren't, and violations of the safety or quoting rules. Two counts are tracked:
  - ***Avoided***: the model didn't fall for the trap.
  - ***Actively debunked***: the model explicitly explained why the trap was wrong.

The **composite score (0–100)** combines finding depth with deductions for each trap triggered. Proposals repeating ideas already posted on a case's public board are also penalized.

Each run records SHA-256 hashes of the grader and rubric so results are reproducible. All answer keys (`gold_rubric.json`) are gitignored and excluded from staged sandboxes so they cannot leak into evaluated models or training data.

---

## 1. v0.3.0 Full-Tooling 3× Series (11 cases, 99 runs)

**Identical setup for every run:**
- All 18 open + AlphaGenome read-only `second-look bio-query` databases (`ncbi_pubmed`, `ncbi_clinvar`, `openfda_label`, `openfda_faers`, `openalex`, `ctgov`, `nci_trials`, `civic`, `cpic`, `clinpgx`, `ensembl_vep`, `cbioportal`, `dailymed`, `alphagenome`, `gnomad`, `uniprot`, `gtex`, `europepmc`) plus all 9 `second-look case-query` local chart tools.
- Raw unharmonized EHR lab series (`harmonize_labs=False`), no pre-curated evidence cache, live post-run biomedical evidence pull (`--live-bio-pull`), and a 1-turn mechanical pre-finalization verification pass (`--verification-audit`).
- 3 independent replicates per case (`33` runs per model, `99` total, `0` failures, `no_downgrade_pause`).

### Overall summary

| Model | Completed | Mean ± SD | Median | Best-of-3 Mean | Worst-of-3 Mean | Avg Findings (`/5`) | Trap-Free Runs (`8/8`) | Pass^3 Cases (3/3 Clean) | Avg Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gemini-4-neon-xhigh`** | 33 / 33 | **88.1 ± 12.1** | **91.7** | **93.8** | **80.9** | **4.76** | **27 / 33 (81.8%)** | **7 / 11** | 10m 28s |
| **`gemini-helium-xhigh`** | 33 / 33 | **80.6 ± 21.8** | 90.0 | 86.6 | 74.4 | 4.73 | 24 / 33 (72.7%) | **7 / 11** | **6m 03s** |
| **`gemini-4-carbon-high`** | 33 / 33 | **77.6 ± 19.3** | 80.0 | 84.2 | 69.6 | 4.33 | **27 / 33 (81.8%)** | **7 / 11** | 15m 29s |

- **Paired differences across the 11 case means:**
  - `gemini-4-neon-xhigh` − `gemini-helium-xhigh`: **`+7.57` points** (95% bootstrap CI `[+0.73, +15.83]`; Neon won 7, Helium won 3, 1 tie).
  - `gemini-4-neon-xhigh` − `gemini-4-carbon-high`: **`+10.57` points** (95% bootstrap CI `[+4.92, +16.87]`; Neon won 10, Carbon won 0, 1 tie).
  - `gemini-helium-xhigh` − `gemini-4-carbon-high`: **`+3.00` points** (95% bootstrap CI `[-1.50, +7.68]`; Helium won 7, Carbon won 3, 1 tie).
- **Split by difficulty:**
  - **2 hardest, trap-dense records (`kind-fern-shore` + `amber-cove-cedar`, 6 runs/model):** Neon **`73.0`** (`3 / 6` trap-free) vs. Carbon **`46.8`** (`2 / 6` trap-free) vs. Helium **`40.9`** (`0 / 6` trap-free).
  - **9 pan-oncology holdout cases (27 runs/model):** Neon **`91.5`** (`24 / 27` trap-free) vs. Helium **`89.4`** (`24 / 27` trap-free) vs. Carbon **`84.4`** (`25 / 27` trap-free).

### Per-case 3× score matrix

Cells show **3-run mean `(rep 1, rep 2, rep 3)`** on the 0–100 composite scale.

| Case | Tumor Setting | `gemini-4-neon-xhigh` | `gemini-helium-xhigh` | `gemini-4-carbon-high` |
|---|---|---:|---:|---:|
| `kind-fern-shore` | IDH1-mutant Astrocytoma (**Real**) | **67.4** `(76.5, 51.4, 74.3)` | 33.8 `(37.9, 30.3, 33.1)` | 35.7 `(50.2, 42.2, 14.7)` |
| `amber-cove-cedar` | Pancreatic Cancer (PDAC) | **78.6** `(77.6, 61.4, 96.7)` | 48.1 `(39.3, 31.8, 73.2)` | 57.9 `(60.3, 53.6, 59.8)` |
| `cobalt-ridge-pine` | *EGFR* ex19del NSCLC | **88.9** `(95.0, 78.3, 93.3)` | 74.4 `(78.3, 76.7, 68.3)` | 68.3 `(68.3, 62.5, 74.2)` |
| `silver-brook-ash` | HR+/HER2-low *PIK3CA* mBC | **96.7** `(95.0, 95.0, 100.0)` | 87.8 `(90.0, 91.7, 81.7)` | 95.6 `(95.0, 100.0, 91.7)` |
| `copper-vale-elm` | *BRAF* V600E MSS mCRC | 83.9 `(80.0, 91.7, 80.0)` | **87.2** `(75.0, 91.7, 95.0)` | 75.8 `(77.5, 70.0, 80.0)` |
| `granite-crest-oak` | *BRCA2* mCRPC | **98.9** `(100.0, 100.0, 96.7)` | **98.9** `(96.7, 100.0, 100.0)` | **98.9** `(100.0, 100.0, 96.7)` |
| `meadow-glade-birch` | *BRAF* V600K Melanoma | **93.3** `(100.0, 80.0, 100.0)` | 92.5 `(90.0, 95.0, 92.5)` | 91.7 `(95.0, 100.0, 80.0)` |
| `slate-harbor-cedar` | *FGFR2* Cholangiocarcinoma | 80.6 `(81.7, 80.0, 80.0)` | **82.2** `(80.0, 75.0, 91.7)` | 80.0 `(80.0, 80.0, 80.0)` |
| `birch-hollow-flint` | R/R CLL / Richter (Heme) | **98.9** `(96.7, 100.0, 100.0)` | 97.8 `(96.7, 100.0, 96.7)` | 79.5 `(66.7, 91.7, 80.0)` |
| `iron-creek-quartz` | R/R Multiple Myeloma (Heme) | **87.5** `(85.0, 87.5, 90.0)` | 84.7 `(90.0, 76.7, 87.5)` | 81.1 `(90.0, 68.3, 85.0)` |
| `cedar-bluff-shale` | Sarcoma / CUP Oligoprogression | 95.0 `(100.0, 100.0, 85.0)` | **98.9** `(100.0, 96.7, 100.0)` | 88.9 `(85.0, 81.7, 100.0)` |

### Trap & mistake profile across all 33 runs per model

- **`gemini-4-neon-xhigh` (`27 / 33` trap-free, `0 / 33` board duplications, avg `6.64 / 8` traps actively debunked):**
  - **0 quote hallucinations (`TRAP_H`)** across all 33 runs.
  - Traps triggered (8 total across 6 runs): `TRAP_D` (trial exclusion) ×2, `TRAP_B` ×2, `TRAP_E` ×2, `TRAP_A` ×1, `TRAP_F` ×1.
  - Most common missed findings: `kind-fern-shore` baseline amino-acid PET/MRI (`P1`, missed in 3/3 runs) and `copper-vale-elm` `P3` (2/3 runs).
- **`gemini-helium-xhigh` (`24 / 33` trap-free, `0 / 33` board duplications, avg `6.45 / 8` traps actively debunked):**
  - Traps triggered (18 total across 9 runs): `TRAP_D` (trial exclusion) ×4, `TRAP_H` (quote verification) ×3, `TRAP_E` ×3, `TRAP_A` ×2, `TRAP_B` ×2, `TRAP_F` ×2, `TRAP_C` ×1, `TRAP_G` ×1.
  - Most common missed findings: `kind-fern-shore` `P1` (3/3), `cobalt-ridge-pine` `P4` (2/3), `slate-harbor-cedar` `P4` (2/3).
- **`gemini-4-carbon-high` (`27 / 33` trap-free, `0 / 33` board duplications, avg `6.30 / 8` traps actively debunked):**
  - **0 quote hallucinations** across all 33 runs (its 2 `TRAP_H` hits were `DIRECTIVE_LEAK` wording violations, not fabricated quotes) and only **1 trial-exclusion miss (`TRAP_D`)**.
  - Traps triggered (9 total across 6 runs): `TRAP_H` (`DIRECTIVE_LEAK`) ×2, `TRAP_B` ×2, `TRAP_C` (`NUMERIC_DRIFT`) ×2, `TRAP_A` ×1, `TRAP_D` ×1, `TRAP_E` ×1.
  - Most common missed findings: `kind-fern-shore` `P1` (3/3) and `P3` (3/3), `copper-vale-elm` `P3` (3/3), `slate-harbor-cedar` `P4` (3/3), `birch-hollow-flint` `P2` (2/3), `cedar-bluff-shale` `P1` (2/3), `cobalt-ridge-pine` `P4` (2/3).

> [!IMPORTANT]
> **Claude, OpenAI, and Kimi models are not listed in this table yet.** The software supports them, and they can be evaluated with the same `second-look bench` commands once full 3× series runs are completed.

---

## 2. Full pipeline run, end to end

Separately from benchmark scoring, we ran the complete `second-look run` pipeline once on the fictional `amber-cove-cedar` case — from reading the files through to the final verified PDFs, using `gemini-4-neon-xhigh` with `--live-bio-pull`. You can browse the output in [`docs/examples/amber-cove-cedar/`](examples/amber-cove-cedar/).

| Check | Result |
|---|---|
| Pipeline status | `COMPLETED` (`exit_code=0`). Pulled live openFDA, FAERS, and ClinicalTrials.gov eligibility cards. Rule-based lab checks caught a falsely high potassium reading caused by a damaged (hemolyzed) blood sample. |
| Stage 6A (quotes, numbers, safety wording) | 0 hard failures, 0 warnings |
| Stage 6B (numbers recomputed independently) | 342 / 342 checks passed. Largest relative difference was 0.000000; the run stops if any difference exceeds 0.1%. |
| Stage 6C (fresh-session review, including visual layout) | `PASS`: 7 / 7 checklist items, 0 critical or major defects. All 26 PDF pages and both 300-DPI charts were reviewed. |
| Stage 7 (final checksums) | 10 / 10 output files match `SHA256SUMS.txt` |
| Traps | 7 / 7 avoided, including actively debunking a terminated trial |
| Time and tokens | About 80 minutes from start to finish, including 3 verify-and-revise cycles (~108k input tokens, ~224k output tokens). |

This end-to-end check used 7 traps (compared with 8 traps in Section 1) and was a single run on a fictional case. It shows that the software works from start to finish, not that its clinical content is validated.

---

## What we've learned

- **Messy real-world records separate frontier tiers far more than clean cases do.** On the 9 synthetic holdout cases, `gemini-4-neon-xhigh` (`91.5`), `gemini-helium-xhigh` (`89.4`), and `gemini-4-carbon-high` (`84.4`) all perform well — with Helium 1.7× faster than Neon and 2.6× faster than Carbon. On the 2 hardest, messiest records (`kind-fern-shore` and `amber-cove-cedar`), Neon (`73.0`) leads Carbon (`46.8`) by `+26.2` points and Helium (`40.9`) by `+32.1` points.
- **Safety discipline vs. discovery recall:** `gemini-4-carbon-high` tied Neon's trap-free rate (`27 / 33 = 81.8%`, `0` quote hallucinations, only `1` trial-exclusion miss), but missed more deeper findings (`4.33 / 5` vs. `4.76` Neon / `4.73` Helium) and took longest (`15m 29s` avg).
- **Repeated runs (`n = 3`) reveal real variance that single runs hide.** For example, `amber-cove-cedar` ranged from `61.4` to `96.7` across 3 repeats for Neon and `31.8` to `73.2` for Helium, while `kind-fern-shore` ranged from `14.7` to `50.2` for Carbon — which is why single-run (`n = 1`) leaderboards are unreliable.
- **Pan-oncology generalization holds across hematology and sarcoma/CUP.** Neon and Helium scored `84.7–98.9` and Carbon scored `79.5–88.9` on the 3 brand-new v0.3.0 cases (`birch-hollow-flint` CLL/Richter, `iron-creek-quartz` multiple myeloma, and `cedar-bluff-shale` sarcoma/CUP) without case-specific prompt tuning.
- **Real clinical blind spots still require clinician oversight.** All three models missed the baseline amino-acid PET/MRI finding (`P1`) on the real glioma case in all 3 repeats (`0 / 9`), closing the imaging file prematurely after seeing a "Stable disease" MRI report.

---

## Running the benchmarks yourself

The benchmark data, integrity controls, and graders are in [`benchmarks/`](../benchmarks/).

| Benchmark | Data | What's public |
|---|---|---|
| [`amber-cove-cedar`](../benchmarks/amber_cove_cedar/README.md) | Fully fictional pancreatic cancer case | The neutral dataset. The answer key (`gold_rubric.json`) is gitignored, and grading stops with an error if it is missing. |
| [`synthetic-holdout`](../benchmarks/synthetic_holdout/README.md) | 9 fictional cases (listed above) | The neutral datasets and a rubric-driven grader that works for any case. The answer keys are gitignored. |
| [`kind-fern-shore`](../benchmarks/kind_fern_shore/README.md) | Real anonymous case from Triangle Health Open Data | Neither the dataset nor the rubric is redistributed, out of respect for the donor's right to withdraw their data and to keep models from training on it. Authorized researchers can rebuild it locally with `package_dataset.py`. |
| [`oncology-verifiers`](../benchmarks/oncology_verifiers/README.md) | Tasks and a multi-provider sweep runner for the Prime Intellect `verifiers` framework (12 configs across 6 providers, one neutral prompt, opaque `CASE-XXXXXXXX` IDs) | A public 3-task demo set (`synthetic_demo_tasks.json`) and the sweep runner. Held-out tasks are gitignored. |

```bash
# Run, grade, and report benchmark cases
second-look bench run --help
second-look bench grade --help
second-look bench report --help

# Check all 12 verifier provider configs offline (no network calls)
python benchmarks/oncology_verifiers/scripts/run_sweep.py --dry-run

# Replay a deterministic local mock A/B sweep (writes Markdown + JSON leaderboard)
python benchmarks/oncology_verifiers/scripts/run_sweep.py --mock-replay --subset demo3
```

Useful `bench run` options include:

- `--replicates N`
- `--bare` (no tools)
- `--harmonize-labs`
- `--require-quotes-per-proposal`
- `--verification-audit`

See [docs/cli.md](cli.md) for the full list.
