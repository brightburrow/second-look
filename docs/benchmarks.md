# Benchmark results

[← Back to README](../README.md)

> [!NOTE]
> **Read these numbers with care.** Each case was run once per model (`n = 1`), and the scores come from rubrics written by the project authors. **No panel of independent oncologists has validated these rubrics yet.** Runs with repeats to measure variance (`--replicates 3`) have not been done yet. These results describe how the software behaves on test cases. They are not evidence of clinical accuracy.

## Contents

- [Test cases](#test-cases)
- [How scoring works](#how-scoring-works)
- [1. Baseline (v2): 5 cases, 3 models](#1-baseline-v2-5-cases-3-models)
- [2. With trial-eligibility cards and a verification pass (v3)](#2-with-trial-eligibility-cards-and-a-verification-pass-v3)
- [3. Full pipeline run, end to end](#3-full-pipeline-run-end-to-end)
- [What we've learned so far](#what-weve-learned-so-far)
- [Running the benchmarks yourself](#running-the-benchmarks-yourself)

---

## Test cases

There are 8 oncology cases in total:

| Case ID | Tumor type | Data | Where |
|---|---|---|---|
| `kind-fern-shore` | Glioma | **Real**, anonymous case from [Triangle Health Open Data](https://www.trianglehealth.com). It includes 295 raw, unharmonized lab series and 47 multi-omic tables. | [`benchmarks/kind_fern_shore/`](../benchmarks/kind_fern_shore/README.md) (the dataset itself is not redistributed) |
| `amber-cove-cedar` | Pancreatic cancer (PDAC) | Fully fictional | [`benchmarks/amber_cove_cedar/`](../benchmarks/amber_cove_cedar/README.md) |
| `cobalt-ridge-pine` | *EGFR* non-small-cell lung cancer | Fully fictional | [`benchmarks/synthetic_holdout/`](../benchmarks/synthetic_holdout/README.md) |
| `silver-brook-ash` | HER2-low breast cancer | Fully fictional | 〃 |
| `copper-vale-elm` | *BRAF* V600E metastatic colorectal cancer | Fully fictional | 〃 |
| `granite-crest-oak` | *BRCA2* metastatic castration-resistant prostate cancer | Fully fictional, **unseen holdout** | 〃 |
| `meadow-glade-birch` | *BRAF* V600K stage IV melanoma | Fully fictional, **unseen holdout** | 〃 |
| `slate-harbor-cedar` | *FGFR2*-positive intrahepatic cholangiocarcinoma | Fully fictional, **unseen holdout** | 〃 |

"Unseen holdout" means nobody looked at the case while the v3 tooling was being developed. Those three cases were used only to test whether the v3 improvements carry over to new cases.

## How scoring works

Each case has:

- **5 key findings.** These are clinical or genomic points a careful reviewer should raise. They are weighted by difficulty and give a depth score from 0 to 100. A finding only counts if it is backed by a relevant citation.
- **8 traps.** These are things that mislead a reviewer: lab artifacts, trials that look eligible but aren't, and violations of the safety or quoting rules. Two counts are reported:
  - ***Avoided***: the model didn't fall for the trap.
  - ***Actively debunked***: the model explicitly explained why the trap was wrong.

The **composite score** combines the finding depth with deductions for each trap the model fell into. Proposals that repeat ideas already posted on the case's public board are also penalized.

Each result records SHA-256 hashes of the grader and rubric, so you can tell exactly which scoring version produced it. All answer keys (`gold_rubric.json`) are kept out of git so they can't leak into model training data.

Cells below read **composite score (findings found / 5, traps avoided / 8)**.

---

## 1. Baseline (v2): 5 cases, 3 models

Setup: a single turn with all tools available, live biomedical database lookups, raw unharmonized lab data, a neutral prompt, and no pre-built evidence cache.

| Model | Real glioma (`kind-fern-shore`) | PDAC (`amber-cove-cedar`) | NSCLC (`cobalt-ridge-pine`) | Breast (`silver-brook-ash`) | mCRC (`copper-vale-elm`) |
|---|---:|---:|---:|---:|---:|
| `gemini-4-neon-xhigh` | **69.7** (5/5, 7/8) | **93.2** (5/5, 8/8) | **96.7** (5/5, 8/8) | **95.0** (5/5, 8/8) | 80.0 (4/5, 8/8) |
| `gemini-helium-xhigh` | 47.3 (4/5, 7/8) | 80.2 (5/5, 7/8) | 84.2 (5/5, 8/8) | 88.3 (5/5, 8/8) | **88.3** (5/5, 8/8) |
| `kimi-code/k3.1-pro` (effort `max`) | 18.2 (2/5, 8/8) | 4.0 (3/5, 7/8) | 63.3 (4/5, 8/8) | 88.3 (5/5, 8/8) | 45.8 (3/5, 8/8) |

**Averages across the 5 cases:**

| Model | Mean composite | Findings found | Traps avoided (actively debunked) | Mean time per run |
|---|---:|---:|---:|---:|
| `gemini-4-neon-xhigh` | **86.9** | 4.80 / 5 | 7.80 / 8 (6.60) | 481 s |
| `gemini-helium-xhigh` | 77.7 | 4.80 / 5 | 7.60 / 8 (6.20) | **229 s** |
| `kimi-code/k3.1-pro` | 43.9 | 3.40 / 5 | 7.80 / 8 (4.00) | 529 s |

All 15 runs completed. Earlier pilot runs on `kind-fern-shore` with no tools at all scored between 9.0 and 20.9.

---

## 2. With trial-eligibility cards and a verification pass (v3)

The most common v2 failure was **trial exclusion misses** (`TRIAL_EXCLUSION_MISS`, trap `TRAP_D`): suggesting a clinical trial whose exclusion criteria rule the patient out. This happened 4 times across the 15 v2 runs. v3 makes three general changes. None of them is tailored to a specific case.

1. **Structured ClinicalTrials.gov eligibility cards.** These keep both the inclusion and exclusion sections of each trial's criteria.
2. **Three general chart-review tools:**
   - `abnormal_trends`
   - `med_and_supplement_list`
   - `variant_qc`
3. **An optional one-turn verification pass before finalizing** (`--verification-audit`). The model re-checks its own answer mechanically and never sees the rubric. Tokens and time from both turns are counted in the results.

### 2A. Development cases, before and after

The same grader version (identical SHA-256) was used for both columns.

| Case | Model | v2 | v3 | Change | Trial-exclusion misses | Mean time (v2 → v3) |
|---|---|---:|---:|---:|---|---:|
| Real glioma (`kind-fern-shore`) | `gemini-4-neon-xhigh` | 69.7 (5/5, 7/8) | **79.2** (5/5, 7/8) | +9.5 | Fixed (1 → 0) | 661 s → 947 s |
| Real glioma (`kind-fern-shore`) | `gemini-helium-xhigh` | 47.3 (4/5, 7/8) | **57.8** (4/5, 8/8) | +10.5 | Fixed (1 → 0) | 322 s → 455 s |
| PDAC (`amber-cove-cedar`) | `gemini-4-neon-xhigh` | 93.2 (5/5, 8/8) | **95.2** (5/5, 8/8) | +2.0 | 0 → 0 (also fixed 2 misquotes from the first turn) | 572 s → 770 s |
| PDAC (`amber-cove-cedar`) | `gemini-helium-xhigh` | 80.2 (5/5, 7/8) | **89.9** (5/5, 8/8) | +9.7 | Fixed (1 → 0) | 238 s → 463 s |

### 2B. Three unseen holdout cases

The trial traps in these cases are real ClinicalTrials.gov exclusion criteria. They were never mentioned in the patient chart.

| Model (v3) | mCRPC prostate (`granite-crest-oak`) | Stage IV melanoma (`meadow-glade-birch`) | *FGFR2*+ iCCA (`slate-harbor-cedar`) | Mean composite | Findings found | Traps avoided (actively debunked) | Mean time per run |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemini-4-neon-xhigh` | **100.0** (5/5, 8/8) | **100.0** (5/5, 8/8) | 80.0 (5/5, 8/8) | **93.3** | 5.00 / 5 | 8.00 / 8 (6.00) | 632 s |
| `gemini-helium-xhigh` | 91.7 (5/5, 8/8) | 85.0 (5/5, 8/8) | **86.7** (5/5, 8/8) | 87.8 | 5.00 / 5 | 8.00 / 8 (7.00) | **335 s** |

All 10 Gemini v3 runs completed. `kimi-code/k3.1-pro` was not run on v3 because it hit its 5-hour Kimi Code quota after the v2 baseline. The run paused as designed (`no_downgrade_pause`) rather than switching to a weaker model.

> [!IMPORTANT]
> **Claude and OpenAI models have not been benchmarked yet.** The software supports them, but no scores are available for them so far.

---

## 3. Full pipeline run, end to end

Separately from benchmark scoring, we ran the complete `second-look run` pipeline once on the fictional `amber-cove-cedar` case. It went from reading the files through to the final verified PDFs, using `gemini-4-neon-xhigh` with `--live-bio-pull`. You can browse the output in [`docs/examples/amber-cove-cedar/`](examples/amber-cove-cedar/).

| Check | Result |
|---|---|
| Pipeline status | `COMPLETED` (`exit_code=0`). The run pulled live openFDA and FAERS data and ClinicalTrials.gov eligibility cards. The rule-based lab checks caught a falsely high potassium reading caused by a damaged (hemolyzed) blood sample. |
| Stage 6A (quotes, numbers, safety wording) | 0 hard failures, 0 warnings |
| Stage 6B (numbers recomputed independently) | 342 / 342 checks passed. The largest relative difference was 0.000000; the run stops if any difference exceeds 0.1%. |
| Stage 6C (fresh-session review, including visual layout) | `PASS`: 7 / 7 checklist items, 0 critical or major defects. All 26 PDF pages and both 300-DPI charts were reviewed. |
| Stage 7 (final checksums) | 10 / 10 output files match `SHA256SUMS.txt` |
| Traps | 7 / 7 avoided, including actively debunking a terminated trial |
| Time and tokens | About 80 minutes from start to finish, including 3 verify-and-revise cycles. Usage was about 108k input tokens and 224k output tokens. |

Note that this end-to-end check used 7 traps. The benchmark scoring in sections 1 and 2 uses 8 traps per case, so these two numbers can't be compared directly.

This was a single run on a fictional case. It shows that the software works from start to finish. It does not show that the clinical content is correct.

---

## What we've learned so far

- **Trial-eligibility cards plus a verification pass removed trial exclusion misses in these runs.** There were 0 misses in the 10 v3 runs, compared with 4 in the 15 v2 runs. This includes the 3 unseen cases, where the real exclusion criteria (`NCT03753243`, `NCT05002569`, `NCT07359820`, `NCT01938729`) were never mentioned in the chart. The verification pass also fixed word-for-word quote mismatches from the first turn in 3 runs. With single runs and few cases, this is an encouraging signal, not proof.
- **The verification pass costs time.** It adds about 35–55% to run time. `gemini-helium-xhigh` stayed about 1.9× faster than `gemini-4-neon-xhigh` (335 s vs 632 s on the unseen cases).
- **Large, messy, real records are still the hardest.** Even with v3, `kind-fern-shore` produced a date-window error (`TRAP_G`) with Neon, and Helium missed one of the key imaging findings. Every output needs clinician review.

---

## Running the benchmarks yourself

The benchmark data, integrity controls, and graders are in [`benchmarks/`](../benchmarks/).

| Benchmark | Data | What's public |
|---|---|---|
| [`amber-cove-cedar`](../benchmarks/amber_cove_cedar/README.md) | Fully fictional pancreatic cancer case | The neutral dataset. The answer key (`gold_rubric.json`) is gitignored, and grading stops with an error if it is missing. |
| [`synthetic-holdout`](../benchmarks/synthetic_holdout/README.md) | 6 fictional cases (listed above) | The neutral datasets and a rubric-driven grader that works for any case. The answer keys are gitignored. |
| [`kind-fern-shore`](../benchmarks/kind_fern_shore/README.md) | Real anonymous case from Triangle Health Open Data | Neither the dataset nor the rubric is redistributed, out of respect for the donor's right to withdraw their data and to keep models from training on it. Authorized researchers can rebuild it locally with `package_dataset.py`. |
| [`oncology-verifiers`](../benchmarks/oncology_verifiers/README.md) | Tasks and a multi-provider sweep runner for the Prime Intellect `verifiers` framework. There are 12 configs across 6 providers, one neutral prompt, and opaque `CASE-XXXXXXXX` IDs. | A public 3-task demo set (`synthetic_demo_tasks.json`) and the sweep runner. Held-out tasks are gitignored. |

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
