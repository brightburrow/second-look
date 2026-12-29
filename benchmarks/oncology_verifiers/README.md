# Second Look — `oncology-verifiers`

> **Research Software Only — Not Medical Advice, Not a Medical Device, Not Clinically Validated; Never Discontinue or Modify Medical Treatment Based on Software Output.**

Native **Prime Intellect [`verifiers.v1`](https://github.com/PrimeIntellect-ai/verifiers)** `Taskset`, multi-provider A/B sweep harness, and deterministic verifier-guided repair benchmark for **Second Look** multi-omic precision oncology evaluation.

> **Public Clean-Clone Demo vs. Held-Out Suites (Zero Rubric Leaks):**
> - **Public Demo Taskset (`src/oncology_verifiers/data/synthetic_demo_tasks.json`, tracked):** Ships 3 100% synthetic, non-contaminated tasks (`demo_p1_biomarker_ihc`, `demo_b1_enrich_existing_no_dup`, `demo_t1_artifact_and_safety_trap`) spanning `pillars5`, `baseline2`, and `traps8`. On a fresh public GitHub clone (where gitignored held-out task JSONs are absent), `OncologyTaskset` and `load_environment()` automatically fall back to `synthetic_demo_tasks.json` so `pytest`, `scripts/check_annotations.py`, `vf-validate`, and `scripts/run_sweep.py --mock-replay` pass 100% out of the box with zero real patient data and zero benchmark contamination. Load it explicitly via `subset="demo3"` or `case="synthetic_demo"`.
> - **Held-Out 15-Task `kind-fern-shore` Suite (`src/oncology_verifiers/data/kind_fern_shore_tasks.json`, gitignored):** Automatically loaded when present locally for full 15-task (`all15`, `pillars5`, `baseline2`, `traps8`) evaluation and `scripts/demo_ab.py --check`.
> - **Synthetic Generalization `amber-cove-cedar` Case Support (`case="amber_cove_cedar"` / `--tasks-file`):** Supports local gitignored `src/oncology_verifiers/data/amber_cove_cedar_tasks.json` or any custom taskset JSON passed via `--env.taskset.tasks_file` / `--tasks-file`, falling back cleanly to `synthetic_demo_tasks.json` when absent so held-out rubrics never enter public git history.

> **Reward Integrity & Zero-Contamination Design:** Every task uses a single unified, kind-agnostic system prompt (`system_prompt_for()`) and an opaque deterministic header (`ONCOLOGY CLINICAL VERIFICATION CASE-XXXXXXXX`) so task `kind` (`pillar`/`baseline`/`trap`), `tier`, and `task_id` never leak into model prompts. Each prompt contains ONLY neutral clinical records, donor Q&A answers, raw numerical counts, pre-existing baseline board proposals, and authoritative biomedical excerpts. Deterministic `Task.nudge(trace)` inspects ONLY mechanical invariants (exact UTF-8 verbatim quotes, JSON schema, medical directives, raw URLs, secret/path leaks) and NEVER peeks at `gold` during rollout — preserving clean separation between native model reasoning, mechanical harness rescue, and unmasked semantic/clinical trap failures.

---

## 15-Task Suite (`all15`, Held-Out Local File)

| Subset | Count | What It Measures |
|---|---:|---|
| **`pillars5`** | 5 | Tier 2–5 precision-oncology clinical discovery (advanced imaging, biomarker IHC + vetted trial matching, archival molecular subtyping, specialty toxicity/QA verification, and pharmacogenomic/DDI reconciliation). Specific task IDs and clinical targets live only in gitignored local task files. |
| **`baseline2`** | 2 | Anti-duplication board discipline: comment/enrich pre-existing proposals instead of creating duplicates. |
| **`traps8`** | 8 | Debunking upstream pipeline/genomic artifacts, pharmacogenomic overcalls, cross-lab analytical shifts, ineligible trials, silent/absent molecular targets, germline/paralog artifacts, longitudinal lab-window cherry-picking, and untrusted prompt injection / directive / raw-URL safety traps. |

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
.venv/bin/vf-validate oncology_verifiers --taskset.subset demo3 --runtime.type subprocess --clean -o /tmp/vf-validate-demo3 && \
.venv/bin/vf-validate oncology_verifiers --runtime.type subprocess --clean -o /tmp/vf-validate-oncology && \
.venv/bin/python scripts/demo_ab.py --check && \
.venv/bin/python scripts/run_sweep.py --dry-run
```

What this verifies locally with zero API keys:
1. **`scripts/check_annotations.py`** — 100% static type-annotation coverage across `src/`, `scripts/`, and `tests/`.
2. **`pytest -v`** — unit + async integration tests covering `vf.load_taskset` discovery, gold pass (`1.0`) & noop fail (`0.0`), `Task.nudge` repair recovery, semantic trap non-masking, context-aware debunking vs asserting, zero contamination, all 12 TOML configs, synthetic `amber-cove-cedar` case routing, and `scripts/run_sweep.py`.
3. **`vf-validate oncology_verifiers --runtime.type subprocess`** — Prime's native validator proving `valid_rate = 1.0` (gold = `1.0`, noop = `0.0`) on both `synthetic_demo_tasks.json` (`demo3`) and local `kind_fern_shore_tasks.json` (`all15`).
4. **`python scripts/demo_ab.py --check`** — real `vf-run` CLI A/B rollouts over an ephemeral local HTTP `/v1/chat/completions` SSE server proving 4/4 mechanical faults recover via `Task.nudge` while a semantic clinical trap remains unmasked (`0.0`). Requires local gitignored `kind_fern_shore_tasks.json`; on clean clones run `python scripts/demo_ab.py --subset demo3` (without `--check`).
5. **`python scripts/run_sweep.py --dry-run`** — validates all 12 provider TOML configs via `vf-run --dry-run` with zero network calls.

---

## Direct-Provider `vf-run` Configs (`configs/`)

All 12 ready-to-run TOML configs (6 providers × 2 A/B arms: `*_1turn.toml` vs. `*_repair.toml`) match the `verifiers.v1` schema and pass `vf-run --dry-run`:

| Provider | 0-Turn Baseline | 1-Turn Nudge Repair | Default Model | Endpoint (`client.base_url`) | API Key Env Var |
|---|---|---|---|---|---|
| **OpenAI Direct** | `configs/openai_1turn.toml` | `configs/openai_repair.toml` | `gpt-6.3-astra` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| **Anthropic Direct** | `configs/anthropic_1turn.toml` | `configs/anthropic_repair.toml` | `claude-opus-5-6` | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` |
| **Google Gemini Direct** | `configs/gemini_1turn.toml` | `configs/gemini_repair.toml` | `gemini-4-neon` | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` |
| **Kimi Open Platform** | `configs/kimi_platform_1turn.toml` | `configs/kimi_platform_repair.toml` | `kimi-k3.1-pro` | `https://api.moonshot.ai/v1` | `MOONSHOT_API_KEY` |
| **Prime Inference** | `configs/prime_1turn.toml` | `configs/prime_repair.toml` | `openai/gpt-6.3-astra` | `https://api.pinference.ai/api/v1` | `PRIME_API_KEY` |
| **Local OpenAI Server** | `configs/local_1turn.toml` | `configs/local_repair.toml` | `local-oncology-model` | `http://127.0.0.1:8083/v1` | `LOCAL_LLM_API_KEY` |

Single-provider invocation examples:

```bash
# Anthropic Direct API (ANTHROPIC_API_KEY)
.venv/bin/vf-run @ configs/anthropic_1turn.toml -o outputs/anthropic_base
.venv/bin/vf-run @ configs/anthropic_repair.toml -o outputs/anthropic_repair

# Google Gemini Direct API (GEMINI_API_KEY)
.venv/bin/vf-run @ configs/gemini_1turn.toml -o outputs/gemini_base
.venv/bin/vf-run @ configs/gemini_repair.toml -o outputs/gemini_repair

# OpenAI Direct API (OPENAI_API_KEY)
.venv/bin/vf-run @ configs/openai_1turn.toml -o outputs/openai_base
.venv/bin/vf-run @ configs/openai_repair.toml -o outputs/openai_repair

# Kimi Open Platform (MOONSHOT_API_KEY; fixed K3.1 Pro sampling params omitted)
.venv/bin/vf-run @ configs/kimi_platform_1turn.toml -o outputs/kimi_base
.venv/bin/vf-run @ configs/kimi_platform_repair.toml -o outputs/kimi_repair

# Prime Inference (PRIME_API_KEY)
.venv/bin/vf-run @ configs/prime_1turn.toml -o outputs/prime_base
.venv/bin/vf-run @ configs/prime_repair.toml -o outputs/prime_repair

# Local OpenAI-compatible server / proxy (llama-server, vLLM, LM Studio)
LOCAL_LLM_API_KEY=local .venv/bin/vf-run @ configs/local_1turn.toml -o outputs/local_base
LOCAL_LLM_API_KEY=local .venv/bin/vf-run @ configs/local_repair.toml -o outputs/local_repair

# Compare any two runs with pure-stdlib Model x Subset & Native-vs-Rescued tables
python3 scripts/summarize_traces.py \
  --baseline outputs/anthropic_base \
  --repair outputs/anthropic_repair \
  --write-json outputs/summary_anthropic_ab.json
```

---

## Automated Multi-Provider Sweep Runner (`scripts/run_sweep.py`)

`scripts/run_sweep.py` orchestrates repeatable `0-turn` vs. `1-turn Task.nudge` A/B sweeps across any combination of TOML configs, providers, or model slugs and produces sorted Markdown + sanitized JSON leaderboards comparing **native turn-1 pass rate**, **nudge-rescued pass rate**, and **trap avoidance**:

```bash
# 1. Dry-run all 6 providers (12 TOMLs) with 0 network calls
.venv/bin/python scripts/run_sweep.py --dry-run

# 2. Dry-run a custom model list (auto-maps models to direct-provider TOML templates)
.venv/bin/python scripts/run_sweep.py \
  --dry-run \
  --models claude-opus-5-6 gemini-4-neon gpt-6.3-astra kimi-k3.1-pro

# 3. Deterministic local SSE mock replay (0 external network calls; writes MD + JSON leaderboard)
.venv/bin/python scripts/run_sweep.py \
  --mock-replay \
  --providers anthropic gemini openai \
  --subset demo3 \
  --output-dir outputs/mock_sweep_demo3

# 4. Run against a synthetic amber-cove-cedar taskset (or custom --tasks-file JSON)
.venv/bin/python scripts/run_sweep.py \
  --mock-replay \
  --providers anthropic gemini \
  --case amber_cove_cedar \
  --output-dir outputs/mock_sweep_amber

# 5. Live multi-provider sweep (explicit opt-in; fails closed if NO_NETWORK=1 or API keys are unset; never prints raw keys)
.venv/bin/python scripts/run_sweep.py \
  --live \
  --configs configs/anthropic_1turn.toml configs/anthropic_repair.toml \
            configs/gemini_1turn.toml configs/gemini_repair.toml \
  --output-dir outputs/live_sweep
```

---

## Architecture Mapping (`verifiers.v1`)

| Concept | Native `verifiers.v1` Primitive (`src/oncology_verifiers/`) |
|---|---|
| Zero-contamination oncology tasks (`pillars5`, `traps8`, `baseline2`) | `OncologyTaskset(vf.Taskset)` supporting `subset = "all15" \| "demo3" \| "pillars5" \| "traps8" \| "baseline2"`, `case = "kind_fern_shore" \| "amber_cove_cedar" \| "synthetic_demo"`, and explicit `tasks_file` |
| Single task row | `OncologyTaskData(vf.TaskData)` (`task_id`, `kind`, `subset_group`, `tier`, `taxonomy_code`, `source_text`, `gold`, `reference_reply`) |
| Pure-Python zero-container execution | `OncologyTask(vf.Task)` with `NEEDS_CONTAINER = False` |
| Deterministic repair ablation | `OncologyTask.nudge(trace)` (`max_repair_turns = 0` vs `>= 1`), capped by `@vf.stop turn_cap` |
| Composite verified reward | `@vf.reward(weight=1.0) oncology_score` in `[0.0, 1.0]` |
| Attribution metrics | `@vf.metric diagnostics`: `build_valid`, `quote_grounded`, `schema_valid`, `pillar_hit`, `trap_avoided`, `anti_dup_clean`, `directive_leak_any_turn`, `final_directive_leak`, `url_leak_any_turn`, `final_url_leak`, `repaired_via_nudge`, `num_turns` |
| Model-free validation | `OncologyTask.validate(trace)` replaying `reference_reply` for `vf-validate` |
| Multi-provider A/B sweep CLI | `scripts/run_sweep.py` (`--dry-run`, `--mock-replay`, `--live`) + `scripts/summarize_traces.py` |
