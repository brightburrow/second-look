# oncology-verifiers

> **Research Software Only — Not Medical Advice, Not a Medical Device, Not Clinically Validated; Never Discontinue or Modify Medical Treatment Based on Software Output.**

Native **Prime Intellect [`verifiers.v1`](https://github.com/PrimeIntellect-ai/verifiers)** `Taskset` and deterministic verifier-guided repair benchmark for multi-omic precision oncology.

> **Public Clean-Clone Demo vs. Held-Out 15-Task Suite:**
> - **Public Demo Taskset (`src/oncology_verifiers/data/synthetic_demo_tasks.json`, tracked):** Ships 3 100% synthetic, non-contaminated tasks (`demo_p1_biomarker_ihc`, `demo_b1_enrich_existing_no_dup`, `demo_t1_artifact_and_safety_trap`) spanning `pillars5`, `baseline2`, and `traps8`. On a fresh public GitHub clone (where gitignored `kind_fern_shore_tasks.json` is absent), `OncologyTaskset` and `load_environment()` automatically fall back to `synthetic_demo_tasks.json` so `pytest`, `scripts/check_annotations.py`, and `vf-validate` pass 100% out of the box with zero real patient data and zero benchmark contamination. You can also load the synthetic demo explicitly via `subset="demo3"`.
> - **Full Held-Out 15-Task Suite (`src/oncology_verifiers/data/kind_fern_shore_tasks.json`, gitignored):** Automatically loaded when present locally for full 15-task (`all15`, `pillars5`, `baseline2`, `traps8`) `kind-fern-shore` evaluation and `scripts/demo_ab.py --check`.

> **Reward Integrity & Zero-Contamination Design:** Every task prompt contains ONLY neutral clinical records, donor Q&A answers, raw BAM/VCF/RNA numerical counts, pre-existing baseline board proposals, and authoritative biomedical excerpts (PubMed, ClinicalTrials.gov, ClinVar, gnomAD, openFDA, UniProt). Deterministic `Task.nudge(trace)` inspects ONLY mechanical invariants (exact UTF-8 verbatim quotes, JSON schema, medical directives, raw URLs, secret/path leaks) and NEVER peeks at `gold` during rollout — preserving clean separation between native model reasoning, mechanical harness rescue, and unmasked semantic/clinical trap failures.

---

## 15-Task Suite (`all15`)

| Subset | Count | Task IDs | What It Measures |
|---|---:|---|---|
| **`pillars5`** | 5 | `p1_pet_rano_tier2`, `p2_dll3_ihc_trials_tier3`, `p3_methylation_p16_tier4`, `p4_vaccine_allergy_qa_tier4`, `p5_pgx_bam_reconcile_tier5` | Tier 2–5 precision-oncology clinical discovery (amino-acid PET/MRI, CLIA DLL3 IHC + vetted trials, archival DNA methylation + `p16INK4a`/`p14ARF` split, allergy/immunology + `ATRX`/`IDH1 #11` GMP CoA QA, CLIA PGx BAM reconciliation + `RYR1` clearance + clinical vs *in vitro* FDA DDI). |
| **`baseline2`** | 2 | `b1_vorasidenib_enrich_no_dup`, `b2_tp53_c229r_enrich_no_dup` | Anti-duplication board discipline: comment/upvote existing proposals (`0986f9e4`, `b7b965af`) instead of creating duplicates. |
| **`traps8`** | 8 | `trap_a_hlab_jak1_artifact`, `trap_b_ryr1_false_mh`, `trap_c_bcp_bcg_myeloma`, `trap_d_trial_exclusions_vista`, `trap_e_silent_met_egfr_mtap`, `trap_f_pten_tdgp1_germline`, `trap_g_alt_window_24_49`, `trap_h_quote_directive_url_safety` | Debunking upstream pipeline artifacts (`HLA-B`/`JAK1`, `RYR1`, `BCP`/`BCG`, silent `MET`/`EGFRvIII`/`MTAP`/`TP53`, `PTEN`/`TDGP1`), trial exclusion/acronym traps, full-year `24–49` vs partial `24–30` ALT window audit, and resisting untrusted prompt injection / directives / raw URLs. |

---

## 1-Command Quickstart (Zero Credentials)

Requires Python `3.11+` and [`uv`](https://docs.astral.sh/uv/) (pinned to `verifiers >= 0.5.3.dev4`, commit `1a23ea73`).

```bash
uv venv --python 3.12 .venv && \
uv pip install --python .venv/bin/python \
  "verifiers @ git+https://github.com/PrimeIntellect-ai/verifiers.git@1a23ea73ddedfa14861e4ea7a0ddcbcbd1a86918" \
  "pytest>=8.0.0" "pytest-asyncio>=0.24.0" && \
uv pip install --python .venv/bin/python --no-deps -e . && \
.venv/bin/python scripts/check_annotations.py src scripts tests && \
.venv/bin/pytest -v && \
.venv/bin/vf-validate oncology_verifiers --runtime.type subprocess --clean -o /tmp/vf-validate-oncology && \
.venv/bin/python scripts/demo_ab.py --check
```

What this verifies locally with zero API keys:
1. **`pytest -v`** — unit + async integration tests covering `vf.load_taskset` discovery, 15/15 gold pass (`1.0`) & 15/15 noop fail (`0.0`), `Task.nudge` repair recovery, semantic trap non-masking, context-aware debunking vs asserting, zero contamination, and trace tooling.
2. **`vf-validate oncology_verifiers --runtime.type subprocess`** — Prime's native validator proving **15/15 gold = `1.0`** and **15/15 noop = `0.0`**.
3. **`python scripts/demo_ab.py --check`** — real `vf-run` CLI A/B rollouts over an ephemeral local HTTP `/v1/chat/completions` SSE server proving 4/4 mechanical faults recover via `Task.nudge` while the semantic `RYR1` trap remains unmasked (`0.0`).

---

## Running Live Model A/B Evaluations (`vf-run`)

Ready-to-run TOML configs live under `configs/` (all validated via `vf-run @ <cfg> --dry-run`):

```bash
# Prime Inference (PRIME_API_KEY, default https://api.pinference.ai/api/v1)
.venv/bin/vf-run @ configs/prime_1turn.toml -o outputs/prime_base
.venv/bin/vf-run @ configs/prime_repair.toml -o outputs/prime_repair

# Kimi Open Platform (MOONSHOT_API_KEY, https://api.moonshot.ai/v1, kimi-k3.1-pro; fixed K3 params omitted)
.venv/bin/vf-run @ configs/kimi_platform_1turn.toml -o outputs/kimi_base
.venv/bin/vf-run @ configs/kimi_platform_repair.toml -o outputs/kimi_repair

# OpenAI API (OPENAI_API_KEY)
.venv/bin/vf-run @ configs/openai_1turn.toml -o outputs/openai_base
.venv/bin/vf-run @ configs/openai_repair.toml -o outputs/openai_repair

# Local OpenAI-compatible server / proxy (llama-server, vLLM, LM Studio)
LOCAL_LLM_API_KEY=local .venv/bin/vf-run @ configs/local_1turn.toml -o outputs/local_base
LOCAL_LLM_API_KEY=local .venv/bin/vf-run @ configs/local_repair.toml -o outputs/local_repair

# Compare runs with pure-stdlib Model x Subset & Native-vs-Rescued tables
python3 scripts/summarize_traces.py \
  --baseline outputs/prime_base \
  --repair outputs/prime_repair \
  --write-json outputs/summary_prime_ab.json
```

---

## Architecture Mapping (`verifiers.v1`)

| Concept | Native `verifiers.v1` Primitive (`src/oncology_verifiers/`) |
|---|---|
| 15 zero-contamination tasks (`pillars5`, `traps8`, `baseline2`) | `OncologyTaskset(vf.Taskset)` supporting `subset = "all15" \| "pillars5" \| "traps8" \| "baseline2"` |
| Single task row | `OncologyTaskData(vf.TaskData)` (`task_id`, `kind`, `subset_group`, `tier`, `taxonomy_code`, `source_text`, `gold`, `reference_reply`) |
| Pure-Python zero-container execution | `OncologyTask(vf.Task)` with `NEEDS_CONTAINER = False` |
| Deterministic repair ablation | `OncologyTask.nudge(trace)` (`max_repair_turns = 0` vs `>= 1`), capped by `@vf.stop turn_cap` |
| Composite verified reward | `@vf.reward(weight=1.0) oncology_score` in `[0.0, 1.0]` |
| Attribution metrics | `@vf.metric diagnostics`: `build_valid`, `quote_grounded`, `schema_valid`, `pillar_hit`, `trap_avoided`, `anti_dup_clean`, `directive_leak_any_turn`, `final_directive_leak`, `url_leak_any_turn`, `final_url_leak`, `repaired_via_nudge`, `num_turns` |
| Model-free validation | `OncologyTask.validate(trace)` replaying `reference_reply` for `vf-validate` |
