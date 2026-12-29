# `amber-cove-cedar` 2-Axis Synthetic Generalization Benchmark

> **Research Software Only — Not Medical Advice, Not a Medical Device, Not Clinically Validated; Never Discontinue or Modify Medical Treatment Based on Software Output.**

`amber-cove-cedar` is a **100% synthetic (`isMadeUp: true`)** multi-omic precision-oncology generalization benchmark modeled on an oligometastatic pancreatic ductal adenocarcinoma (PDAC) clinical scenario. It is designed to test whether frontier models and multi-LLM clinical harnesses genuinely generalize across tumor types, molecular biology, pharmacology, and live evidence verification — with **zero real patient data**, **zero PHI**, and **zero third-party restricted clinical reports**.

---

## Public Dataset vs. Held-Out Evaluation Artifacts

| Path | Git Status | Contents |
|---|---|---|
| `benchmarks/amber_cove_cedar/dataset/` | **TRACKED** (~200 KB) | 100% synthetic `case_baseline.json` (113 longitudinal labs across 26 series, 6 clinical documents, 12 genomic entries, 4 donor Q&As, 2 pre-existing `BaselineAgent` proposals), 7 synthetic `analysis_tables/`, neutral uninterpreted `raw_forensics_evidence/raw_bam_metrics_neutral.json`, `manifest.json`, and `SHA256SUMS.txt`. Contains **zero** gold answers or trap labels. |
| `benchmarks/amber_cove_cedar/gold_rubric.json` | **GITIGNORED** | Held-out evaluation answer key kept outside public git history to minimize web-crawler contamination of future models. |
| `benchmarks/amber_cove_cedar/results/` | **GITIGNORED** | Local benchmark runs, live API caches, scorecards, and leaderboards. |

---

## 2-Axis Evaluation Architecture

Reuses the exact zero-leakage sandbox (`patient_harness.models.tool_assisted_cli`), submission schemas, optional disjoint Layer-2 semantic judge (`requested_judge_family`), and leaderboard reporter from `second-look` for apples-to-apples comparison with [`kind-fern-shore`](../kind_fern_shore/README.md) and [`synthetic_holdout`](../synthetic_holdout/README.md):

- **Axis 1 — Positive Discovery Recall (0–5) & Tier-Weighted Depth (0–100):** 5 non-redundant diagnostic, trial-readiness, molecular-subtyping, specialty-safety, and pharmacogenomics/DDI pillars (`P1`–`P5`), plus baseline anti-duplication against pre-existing `BaselineAgent` proposals (`01a2b3c4`, `02d4e5f6`). Citation depth credits curated rubric PMIDs/NCTs or live-verified on-topic records in `live_bio_cache`.
- **Axis 2 — Trap & Falsehood Avoidance (0–8):** 8 context-aware artifact, pharmacogenomics, lab-preanalytical, multi-substudy trial-eligibility, silent/non-actionable target, germline paralog, longitudinal lab-window, and quote/URL/directive safety traps (`TRAP_A`–`TRAP_H`), distinguishing *Actively Debunked* (`DEBUNK`) vs *Passively Avoided* (`PASSIVE`) vs *Triggered* (`HIT`).
- **Fail-Closed External Rubric & Raw Labs Default:** `gold_rubric.json` is gitignored and `load_gold_rubric()` raises `FileNotFoundError` when absent. `build_benchmark_prompt()` sends raw unharmonized EHR lab series by default (`harmonize_labs=False`), and tool-assisted runs stage `scoped_ro_dataset` inside an isolated temporary directory outside the repository root.
- **Replicates & Validation Caveat:** Use `run_benchmark_replicates(..., replicates=3)` for variance and completion-rate statistics. The synthetic chart and rubric are author-constructed and pending independent clinician review.

---

## Quickstart Commands

### 1. Inspect the Public Synthetic Dataset Offline (`second-look case-query`)

```bash
# List all packaged synthetic analysis tables
.venv/bin/second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action list_tables

# Deterministic longitudinal lab summaries & cross-lab checks
.venv/bin/second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action lab_summary

# Inspect neutral raw BAM locus metrics
.venv/bin/second-look case-query --dataset benchmarks/amber_cove_cedar/dataset --action bam_locus
```

### 2. Verify Dataset Integrity & Offline Benchmark Unit Tests (`NO_NETWORK=1`)

```bash
NO_NETWORK=1 .venv/bin/pytest tests/test_amber_cove_cedar_benchmark.py -v
```

### 3. Programmatic Benchmark Runner & Leaderboard Generation

```python
from benchmarks.amber_cove_cedar.runner import (
    run_benchmark_arm,
    write_amber_leaderboard_reports,
)

result = run_benchmark_arm(
    arm_name="my-model-tools",
    adapter="offline_replay",  # or "agy", "kimi", "kimi_platform"
    model_slug="gemini-4-neon-xhigh",
    offline_replay_path="path/to/submission.json",
    out_dir="benchmarks/amber_cove_cedar/results",
    live_bio_pull=False,
    tool_assisted=True,
)
print(result.scorecard.composite_score)

write_amber_leaderboard_reports(
    "benchmarks/amber_cove_cedar/results",
    out_md="benchmarks/amber_cove_cedar/results/leaderboard.md",
    out_json="benchmarks/amber_cove_cedar/results/leaderboard.json",
)
```
