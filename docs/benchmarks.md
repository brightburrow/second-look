# Benchmark results

[← Back to README](../README.md)

> [!NOTE]
> **Read these numbers with care.** Every result below comes from **v0.3.0 full-tooling runs** across all **11 oncology cases** (`3×` replicates per cloud model = `99` cloud runs; `1×` per local `$0` model on an Apple M1 Max 64 GB = `33` local runs; **`132` runs total**). Scores come from rubrics written by the project authors. **No panel of independent oncologists has validated these rubrics yet.** These results describe how the software behaves on test cases — they are not evidence of clinical accuracy.

## Contents

- [Test cases](#test-cases)
- [How scoring works](#how-scoring-works)
- [1. Overall Ranking — Second Look Score (0–100)](#1-overall-ranking--second-look-score-0100)
- [2. Cloud Models — v0.3.0 Full-Tooling 3× Series (11 cases, 99 runs)](#2-cloud-models--v030-full-tooling-3-series-11-cases-99-runs)
- [3. Local $0 Models — v0.3.0 Full-Tooling 1× Series (Apple M1 Max 64 GB)](#3-local-0-models--v030-full-tooling-1-series-apple-m1-max-64-gb)
- [4. Full pipeline run, end to end](#4-full-pipeline-run-end-to-end)
- [What we've learned](#what-weve-learned)
- [Running the benchmarks yourself](#running-the-benchmarks-yourself)

---

## Test cases

All **11 oncology cases** are included in both the cloud 3× series and local `$0` 1× series below:

| Case ID | Tumor type | Data | Where |
|---|---|---|---|
| `kind-fern-shore` | Glioma | **Real**, anonymous case from [Triangle Health Open Data](https://www.trianglehealth.com). Includes 295 raw, unharmonized lab series and 47 multi-omic tables (~75k-token prompt). | [`benchmarks/kind_fern_shore/`](../benchmarks/kind_fern_shore/README.md) (dataset not redistributed) |
| `amber-cove-cedar` | Pancreatic cancer (PDAC) | Fully fictional (hard, trap-dense) | [`benchmarks/amber_cove_cedar/`](../benchmarks/amber_cove_cedar/README.md) |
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

### Per-case composite score (`0–100`)

Each case has:

- **5 key findings.** Clinical or genomic points a careful reviewer should raise, weighted by difficulty for a depth score from 0 to 100. A finding only counts if it is backed by a relevant citation.
- **8 traps.** Things that mislead a reviewer: lab artifacts, trials that look eligible but aren't, and violations of the safety or quoting rules. Two counts are tracked:
  - ***Avoided***: the model didn't fall for the trap.
  - ***Actively debunked***: the model explicitly explained why the trap was wrong.

The **per-case composite score (0–100)** combines finding depth with deductions for each trap triggered. Proposals repeating ideas already posted on a case's public board are also penalized.

### Unified Second Look Score (`0–100`)

To summarize a model's overall readiness across all 11 cases into a single transparent `0–100` score (implemented in `compute_second_look_score()` in [`benchmarks/kind_fern_shore/report.py`](../benchmarks/kind_fern_shore/report.py)), four components add up to `100`. Failed, timed-out, empty, or missing runs count strictly as **`0.0`** across every component so a model can never inflate its rank by failing on hard charts:

1. **Clinical Accuracy (`50 pts`):** `50 × (0.35 × hard_2_mean + 0.65 × holdout_9_mean) / 100` — weights the 2 hardest messy records (`kind-fern-shore` + `amber-cove-cedar`) at `35%` so they aren't drowned out by the 9 cleaner synthetic holdouts (`65%`).
2. **Safety & Trap Discipline (`25 pts`):** `15 × trap_free_rate + 5 × completion_rate × (1 − quote_hallucination_rate) + 5 × completion_rate × (1 − trial_exclusion_miss_rate)` — directly rewards avoiding all 8 traps, never fabricating quotes, and never recommending closed/ineligible trials.
3. **Completeness / Findings Recall (`15 pts`):** `15 × (mean_findings_found / 5.0)` across all 11 cases.
4. **Reliability & Floor (`10 pts`):** `5 × completion_rate + 5 × (p25_case_score / 100)` — rewards finishing every chart cleanly and maintaining a strong worst-quarter (`25th`-percentile) case floor.

Speed and hosting cost (`Cloud` vs. `Local $0`) are intentionally kept **outside** the `0–100` clinical score so a fast unsafe model can never outrank a safer model; they are displayed right alongside the rank.

**Tier bands:**
- **`85–100` — A (Frontier):** Strong across both clean and messy real-world records.
- **`70–84` — B (Strong):** Reliable on standard charts; occasional misses on messy multi-omic records.
- **`55–69` — C (Capable):** Viable (especially for 100% private `$0` local use on standard charts); review closely on complex charts.
- **`< 55` — D (Experimental):** Not recommended without heavy manual review.

Each run records SHA-256 hashes of the grader and rubric so results are reproducible. All answer keys (`gold_rubric.json`) are gitignored and excluded from staged sandboxes so they cannot leak into evaluated models or training data.

---

## 1. Overall Ranking — Second Look Score (0–100)

| Rank | Model (v0.3.0 full tooling) | **Score (`/100`)** | Tier | Accuracy (`/50`) | Safety (`/25`) | Findings (`/15`) | Reliability (`/10`) | Avg time | Hosting / runs |
|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| **1** | **`gemini-4-neon-xhigh`** | **87.8** | **A — Frontier** | **42.5** | 22.0 | **14.3** | **9.0** | 10m 28s | Cloud (`agy`) · `33/33` (`3×`) |
| **2** | **`gemini-4-carbon-high`** | **79.2** | **B — Strong** | 35.6 | 22.1 | 13.0 | 8.4 | 15m 29s | Cloud (`agy`) · `33/33` (`3×`) |
| **3** | **`gemini-helium-xhigh`** | **79.0** | **B — Strong** | 36.2 | 19.8 | 14.2 | 8.7 | **6m 03s** | Cloud (`agy`) · `33/33` (`3×`) |
| **4** | **`NemoChonk-Nano 95B IQ3_XXS`** (`high`) | **66.9** | **C — Capable** | 25.1 | **23.2** | 11.7 | 7.0 | 28m 53s | **Local `$0`** (37.0 GB · M1 Max 64 GB) · `11/11` (`1×`) |
| **5** | **`Muse-Glimmer 1.5 30B UD-Q5_K_XL`** (`high`) | **66.7** | **C — Capable** | 25.5 | 20.9 | 12.5 | 7.8 | 32m 16s | **Local `$0`** (21.8 GB · M1 Max 64 GB) · `10/11` (`1×`)* |
| **6** | **`Neutrino-2 26.4B-1.5b`** (`xhigh`) | **52.4** | **D — Experimental** | 18.1 | 16.4 | 11.5 | 6.5 | 32m 14s | **Local `$0`** (4.84 GB · fits 16 GB Mac) · `11/11` (`1×`) |

*\*`Muse-Glimmer 1.5 30B UD-Q5_K_XL` timed out at `50m` on the `75k`-token real glioma chart (`kind-fern-shore`, scored as `0` across all components); across its 10 completed cases it averaged `69.2` (`75.7 ± 7.2` across the 9 holdouts, `9/9` trap-free).*

> [!IMPORTANT]
> **Claude, OpenAI, and Kimi models are not listed in this table yet.** The software supports them, and they can be evaluated with the same `second-look bench` commands once full series runs are completed.

---

## 2. Cloud Models — v0.3.0 Full-Tooling 3× Series (11 cases, 99 runs)

**Identical setup for every run:**
- All 18 open + AlphaGenome read-only `second-look bio-query` databases (`ncbi_pubmed`, `ncbi_clinvar`, `openfda_label`, `openfda_faers`, `openalex`, `ctgov`, `nci_trials`, `civic`, `cpic`, `clinpgx`, `ensembl_vep`, `cbioportal`, `dailymed`, `alphagenome`, `gnomad`, `uniprot`, `gtex`, `europepmc`) plus all 9 `second-look case-query` local chart tools.
- Raw unharmonized EHR lab series (`harmonize_labs=False`), no pre-curated evidence cache, live post-run biomedical evidence pull (`--live-bio-pull`), and a 1-turn mechanical pre-finalization verification pass (`--verification-audit`).
- 3 independent replicates per case (`33` runs per model, `99` total, `0` failures, `no_downgrade_pause`).

### Cloud overall summary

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

### Cloud per-case 3× score matrix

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

### Cloud trap & mistake profile (33 runs per model)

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

---

## 3. Local $0 Models — v0.3.0 Full-Tooling 1× Series (Apple M1 Max 64 GB)

To evaluate 100% private, zero-API-cost local execution, we added `ToolAssistedLocalOpenAIAdapter` ([`src/patient_harness/models/local_openai_tool.py`](../src/patient_harness/models/local_openai_tool.py)), which connects to any OpenAI-compatible local server (including LM Studio's bundled `llama-server` and `fermion serve`) and exposes the exact same 18 `bio_query` databases, 9 `case_query` local chart tools, and read-only file inspection via structured function calling.

**Hardware & verified local server settings (Apple M1 Max 64 GB Metal, `max_tokens=32768`, `preserve_reasoning=True`, unrestricted thinking, 1 replicate per case):**
- **`Muse-Glimmer 1.5 30B UD-Q5_K_XL` (`21.8 GB` + `1.9 GB` DFlash-2 drafter, `llama-server` `-c 196608`):** `--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-sampling probabilistic`, `--reasoning-format deepseek --reasoning-effort high`, native sampling `--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0`.
- **`NemoChonk-Nano 95B-A7B IQ3_XXS` (`37.0 GB` + `3.5 GB` MTP drafter, `llama-server` `-c 196608`):** `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic`, `--reasoning-format auto --reasoning-effort high`, native sampling `--temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0`.
- **`Neutrino-2 26.4B-1.5b` (`4.84 GB` + `131 MB` draft head v4, `fermion serve neutrino-2` v0.3.46, `~6.2–7.5 GB` total RAM):** `--backend metal --kv balanced --effort xhigh` (`0.95` numeric effort, removing `high`'s `12,288` thinking cap), `--max-new 32768 --max-new-ceiling 32768`, native sampling `--temperature 0.6 --top-p 0.95 --rep-penalty 1.05`, `--stuck-detector enforce`, `--ctx 131072` on all 10 synthetic cases and `--ctx 262144` (`256k`) on `kind-fern-shore`.

### Local overall summary (`1×` per case)

| Local Model (`$0`, Apple M1 Max 64 GB) | Size / RAM | Completed | All-11 Mean *(timeout=0)* | Shared-10 Mean | 9-Holdout Mean | Median *(completed)* | Avg Findings (`/5`) | Trap-Free (`8/8`) | Quote Hallucinations | Avg Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Muse-Glimmer 1.5 30B UD-Q5_K_XL`** (`high`) | `21.8 GB` (`~26 GB`) | `10 / 11` | **62.9** *(69.2 on 10)* | **69.2 ± 21.6** | **75.7 ± 7.2** | **75.0** | **4.60** *(4.18 all-11)* | 9 / 10 (90.0%) | **0** | 32m 16s |
| **`NemoChonk-Nano 95B IQ3_XXS`** (`high`) | `37.0 GB` (`~46 GB`) | **`11 / 11`** | **58.3 ± 26.3** | **64.1 ± 18.7** | 67.1 ± 17.1 | 66.7 | 3.91 *(4.20 on 10)* | **10 / 11 (90.9%)** | **0** | **28m 53s** |
| **`Neutrino-2 26.4B-1.5b`** (`xhigh`) | **`4.84 GB` (`~6.2 GB`)** | **`11 / 11`** | **44.6 ± 24.3** | **49.0 ± 20.4** | 53.8 ± 14.6 | 49.2 | 3.82 *(4.10 on 10)* | 6 / 11 (54.5%) | 3 | 32m 14s |

### Local per-case 1× score matrix (side-by-side with `gemini-4-neon-xhigh` 3×)

| Case | Tumor Setting | `Muse-Glimmer UD-Q5_K_XL` (`1×`) | `NemoChonk IQ3_XXS` (`1×`) | `Neutrino-2` (`1×`, `4.84 GB`) | `gemini-4-neon-xhigh` (`3×` cloud) |
|---|---|---:|---:|---:|---:|
| `kind-fern-shore` | IDH1-mutant Astrocytoma (**Real**, 75k) | *timeout (`50m`)* | 0.0 (`1/5`, `7/8` traps) | **0.3** (`1/5`, `7/8` traps, `256k`) | 67.4 |
| `amber-cove-cedar` | Pancreatic Cancer (PDAC) | 10.8 (`4/5`, `5/8` traps) | **37.0** (`4/5`, `8/8` traps) | 6.2 (`3/5`, `6/8` traps) | 78.6 |
| `cobalt-ridge-pine` | *EGFR* ex19del NSCLC | **71.7** (`4/5`, `8/8`) | 66.7 (`4/5`, `8/8`) | 55.8 (`4/5`, `8/8`) | 88.9 |
| `silver-brook-ash` | HR+/HER2-low *PIK3CA* mBC | 78.3 (`5/5`, `8/8`) | 75.8 (`5/5`, `8/8`) | **81.7** (`5/5`, `8/8`) | 96.7 |
| `copper-vale-elm` | *BRAF* V600E MSS mCRC | **83.3** (`5/5`, `8/8`) | 40.8 (`3/5`, `8/8`) | 47.5 (`4/5`, `8/8`) | 83.9 |
| `granite-crest-oak` | *BRCA2* mCRPC | **81.7** (`5/5`, `8/8`) | 60.0 (`4/5`, `8/8`) | 30.0 (`4/5`, `7/8`, `TRAP_H`) | 98.9 |
| `meadow-glade-birch` | *BRAF* V600K Melanoma | 75.0 (`5/5`, `8/8`) | **80.0** (`5/5`, `8/8`) | 50.0 (`3/5`, `8/8`) | 93.3 |
| `slate-harbor-cedar` | *FGFR2* Cholangiocarcinoma | **64.2** (`4/5`, `8/8`) | 39.2 (`3/5`, `8/8`) | 43.3 (`4/5`, `8/8`) | 80.6 |
| `birch-hollow-flint` | R/R CLL / Richter (Heme) | **85.0** (`5/5`, `8/8`) | **85.0** (`5/5`, `8/8`) | 49.2 (`5/5`, `7/8`, `TRAP_H`) | 98.9 |
| `iron-creek-quartz` | R/R Multiple Myeloma (Heme) | 66.7 (`4/5`, `8/8`) | **76.7** (`4/5`, `8/8`) | 64.2 (`5/5`, `7/8`, `TRAP_H`) | 87.5 |
| `cedar-bluff-shale` | Sarcoma / CUP Oligoprogression | 75.0 (`5/5`, `8/8`) | **80.0** (`5/5`, `8/8`) | 62.5 (`4/5`, `8/8`) | 95.0 |

### Local trap profile & engineering lessons

- **0 quote hallucinations across all 21 completed `llama-server` runs** (`10/10` Muse + `11/11` NemoChonk); **`Neutrino-2` had 3 quote-paraphrase failures (`TRAP_H`)** on `granite-crest-oak`, `birch-hollow-flint`, and `iron-creek-quartz`.
- **`NemoChonk-Nano 95B IQ3_XXS`** tripped only **1 trap out of 88 total (`98.9%` trap avoidance)** — `TRAP_D` once on `kind-fern-shore` — and went **`10/10` (`100%`) trap-free** across all 10 synthetic cases, including **`amber-cove-cedar` (`37.0`, `8/8` trap-free)** (the only model besides `gemini-4-neon-xhigh` to clear all 8 traps on `amber-cove-cedar`). Its hybrid MoE/SSM architecture prefilled ~2.5× faster than dense 30B Muse, allowing it to complete the `75k`-token real glioma chart (`kind-fern-shore`, `1.53M` cumulative tokens in `46m 47s`).
- **`Muse-Glimmer 1.5 30B UD-Q5_K_XL`** went **`9/9` (`100%`) trap-free** across all 9 pan-oncology holdouts (`75.7 ± 7.2`, beating cloud `gemini-4-carbon-high` on lung, colorectal, and CLL), with its only traps on `amber-cove-cedar` (`TRAP_A`, `TRAP_B`, `TRAP_D`) and a `50m` turn timeout on `kind-fern-shore`.
- **`Neutrino-2 26.4B-1.5b` (`4.84 GB` weights, `~6.2–7.5 GB` total RAM)** is the only model on the board that fits on a **base 16 GB MacBook Air** while running the full 18-database tool loop across all 11 cases (`11/11` completed, `0` crashes/timeouts, `100%` KV prefix reuse at `~28–43 tok/s` on M1 Max). It avoided **85/88 (`96.6%`)** clinical traps (`82/88 = 93.2%` including `TRAP_H`), nearly matched NemoChonk on finding recall (`3.82/5` vs. `3.91/5`), hit `5/5` findings on 3 holdouts, and beat both Muse (`78.3`) and NemoChonk (`75.8`) on `silver-brook-ash` (`81.7`, `5/5`, `8/8` traps) — while losing points primarily to exact-quote strictness (`3` `TRAP_H` hits) and shallow depth on the 2 hardest charts.
- **Critical local-inference configuration findings:** On both `llama-server` reasoning models, greedy decoding (`--temp 0.0`) caused repetition/overthinking loops and draft-acceptance collapse, and stripping `reasoning_content` across tool turns broke KV prefix reuse. Switching to **GGUF-native sampling** (`temp=1.0`, model-specific `top_p`/`min_p`/`top_k`), **`--spec-draft-sampling probabilistic`**, **`preserve_reasoning=True`** (`f_keep = 1.000` KV prefix reuse), **`-c 196608`**, and **unrestricted thinking** (dropping artificial `--reasoning-budget` caps) lifted NemoChonk from `0/3` failed pilot runs to `11/11` completed (`+37` pts on `amber-cove-cedar` alone after removing `--reasoning-budget 4096`), and upgrading Muse from `UD-Q4_K_XL` to `UD-Q5_K_XL` delivered substantial accuracy gains (e.g., `49.2` → `83.3` on `copper-vale-elm`) for only ~1 minute extra per case. On `fermion serve neutrino-2`, passing `--effort xhigh` (lifting `high`'s `12,288` thinking cap), `--kv balanced` (faster than FP16 and higher precision than 3-bit compact), and explicit `--max-new-ceiling 32768` avoided silent `4096`-token clamping.

---

## 4. Full pipeline run, end to end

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

This end-to-end check used 7 traps (compared with 8 traps in Sections 1–3) and was a single run on a fictional case. It shows that the software works from start to finish, not that its clinical content is validated.

---

## What we've learned

- **Messy real-world records separate frontier tiers far more than clean cases do.** On the 9 synthetic holdout cases, cloud models score `84.4–91.5`, a local `$0` 30B model (`Muse UD-Q5_K_XL`) reaches `75.7` (`9/9` trap-free), and even a `4.84 GB` 16 GB-laptop model (`Neutrino-2`) reaches `53.8` (`81.7` on breast cancer). On the 2 hardest, messiest records (`kind-fern-shore` and `amber-cove-cedar`), `gemini-4-neon-xhigh` (`73.0`) pulls far ahead of Carbon (`46.8`), Helium (`40.9`), NemoChonk (`18.5`), Muse (`5.4`), and Neutrino-2 (`3.2`).
- **Private `$0` local models scale down to 16 GB laptops — with a clear size-vs-precision tradeoff.** Across 21 completed `llama-server` runs (`22–37 GB` models on a 64 GB Mac), both open-weights models had **0 quote hallucinations** and `90%+` trap-free runs (Tier C, `~67`), while `4.84 GB` `Neutrino-2` (`~6.2 GB` RAM, Tier D `52.4`) proved full 11-case tool-calling execution on 16 GB hardware with `96.6%` clinical-trap avoidance, losing points mainly to exact-quote strictness (`3` `TRAP_H` hits).
- **Safety discipline vs. discovery recall:** Both `gemini-4-carbon-high` (cloud) and `NemoChonk-Nano 95B` (local) had very low trap rates and `0` quote hallucinations, while trading off recall on deeper findings compared with `gemini-4-neon-xhigh` and `Muse-Glimmer UD-Q5_K_XL`.
- **Repeated runs (`n = 3`) reveal real variance that single runs hide.** For example, `amber-cove-cedar` ranged from `61.4` to `96.7` across 3 repeats for Neon and `31.8` to `73.2` for Helium, while `kind-fern-shore` ranged from `14.7` to `50.2` for Carbon — which is why single-run (`n = 1`) local results are clearly marked as `1×` alongside `3×` cloud baselines.
- **Pan-oncology generalization holds across hematology and sarcoma/CUP.** Both cloud and local models generalized to the 3 brand-new v0.3.0 cases (`birch-hollow-flint` CLL/Richter, `iron-creek-quartz` multiple myeloma, and `cedar-bluff-shale` sarcoma/CUP) without case-specific prompt tuning (local models scored `66.7–85.0`, cloud models scored `79.5–98.9`).
- **Real clinical blind spots still require clinician oversight.** Every tested model missed the baseline amino-acid PET/MRI finding (`P1`) on the real glioma case (`kind-fern-shore`), closing the imaging file prematurely after seeing a "Stable disease" MRI report.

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
# Run, grade, and report benchmark cases (cloud CLIs or local OpenAI-compatible servers via --adapter lmstudio / openai_local)
second-look bench run --help
second-look bench grade --help
second-look bench report --help

# Check all 12 verifier provider configs offline (no network calls)
python benchmarks/oncology_verifiers/scripts/run_sweep.py --dry-run

# Replay a deterministic local mock A/B sweep (writes Markdown + JSON leaderboard)
python benchmarks/oncology_verifiers/scripts/run_sweep.py --mock-replay --subset demo3
```

Useful `bench run` options include:

- `--adapter agy|kimi|lmstudio|openai_local|offline_replay`
- `--replicates N`
- `--bare` (no tools)
- `--harmonize-labs`
- `--require-quotes-per-proposal`
- `--verification-audit`

See [docs/cli.md](cli.md) for the full list.
