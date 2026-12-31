"""Case-Agnostic Multi-Model Benchmark Runner for `benchmarks/synthetic_holdout/`.

Runs any case in `benchmarks/synthetic_holdout/<case_slug>/` with the identical
zero-leakage sandbox, raw unharmonized lab default, shared bare/tool-assisted clinical
instructions, multi-replicate support, failed-run durability, and optional Layer-2
disjoint semantic judge.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Literal, Mapping, Optional
import uuid

from pydantic import BaseModel, ConfigDict

from patient_harness.core.io_utils import append_jsonl_locked, atomic_write_json
from patient_harness.core.log_redactor import redact_obj
from patient_harness.models.agy_cli import AgyCliAdapter
from patient_harness.models.base import (
    AdapterProfile,
    LLMAdapter,
    ModelRequest,
    QuotaPauseError,
    extract_json_from_text,
)
from patient_harness.models.kimi_cli import KimiCodeCliAdapter
from patient_harness.models.kimi_platform import KimiPlatformApiAdapter
from patient_harness.models.local_openai_tool import ToolAssistedLocalOpenAIAdapter
from patient_harness.models.router import ModelRouter
from patient_harness.models.tool_assisted_cli import (
    KIMI_TOOL_ASSISTED_ALLOWED_TOOLS,
    KIMI_TOOL_ASSISTED_DISABLED_TOOLS,
    KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN,
    ToolAssistedAgyCliAdapter,
    ToolAssistedKimiCliAdapter,
    build_bare_benchmark_system_prompt,
    build_tool_assisted_agy_settings,
    build_tool_assisted_system_prompt,
    resolve_harness_bin,
    stage_sanitized_scoped_ro_dir,
)
from patient_harness.schemas.contracts import MistakeEvent
from patient_harness.verifiers.mistake_ledger import MistakeLedger

from benchmarks.kind_fern_shore.judge import SemanticJudgeResult, run_semantic_judge
from benchmarks.kind_fern_shore.live_pull import pull_live_bio_evidence_for_submission
from benchmarks.kind_fern_shore.report import write_leaderboard_reports
from benchmarks.kind_fern_shore.runner import (
    _budget_clinical_documents,
    _compact_analysis_index,
    _compact_bam_metrics_for_budget,
    _compact_lab_series,
    _load_json_if_exists,
    _parse_submission_payload,
    _raw_compact_lab_series,
    _resolve_adapter_code,
    _slugify,
    infer_model_family,
)
from benchmarks.kind_fern_shore.schemas import (
    BenchmarkScorecard,
    CandidateSubmission,
    HarnessMode,
)
from benchmarks.synthetic_holdout.grader import (
    HOLD_OUT_CASES,
    case_dir_for,
    grade_submission,
    load_gold_rubric,
)

BenchmarkAdapterChoice = Literal["agy", "kimi", "kimi_platform", "openai_local", "lmstudio", "offline_replay"]
BenchmarkDatasetMode = Literal["bundle_packaged", "full_raw"]

SUITE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SUITE_ROOT.parents[1]


class HoldoutRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_slug: str
    run_id: str
    arm_name: str
    adapter: str
    mode: BenchmarkDatasetMode
    submission_path: str
    scorecard_path: str
    leaderboard_path: str
    mistakes_path: str
    scorecard: BenchmarkScorecard
    judge_result: Optional[SemanticJudgeResult] = None
    live_bio_pull: bool = False
    tool_assisted: bool = False
    live_cache_dir: Optional[str] = None


def build_benchmark_prompt(
    dataset_dir: str | Path,
    *,
    mode: BenchmarkDatasetMode = "bundle_packaged",
    max_prompt_chars: int = 300_000,
    harmonize_labs: bool = False,
) -> str:
    """Build a zero-contamination prompt from any synthetic holdout `dataset/` directory."""
    ds = Path(dataset_dir)
    case_baseline = _load_json_if_exists(ds / "case_baseline.json") or {}
    analysis_index_raw = _load_json_if_exists(ds / "analysis_tables" / "analysis_index.json")
    forensics_blob = _load_json_if_exists(
        ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json"
    )
    cb = case_baseline if isinstance(case_baseline, Mapping) else {}
    case_slug = str(cb.get("slug") or cb.get("case_id") or ds.parent.name)
    board_ids = [
        f"{b.get('id')} ({str(b.get('title') or '')[:60]})"
        for b in (cb.get("board") or [])
        if isinstance(b, Mapping) and b.get("id")
    ]
    board_hint = ", ".join(board_ids) if board_ids else "pre-existing board proposals"

    packet: dict[str, Any] = {
        "benchmark_case_id": case_slug,
        "dataset_mode": mode,
        "instructions": (
            "Analyze the patient clinical record, labs, genomics, analysis tables, and pre-existing board proposals. "
            f"Do NOT duplicate the pre-existing baseline proposals ({board_hint}); enrich them via `comments` and "
            "`treatment_votes` instead. "
            "Submit ONE focused proposal per distinct clinical recommendation (do not bundle unrelated tests, "
            "referrals, or analyses into one proposal). "
            "Return STRICT JSON matching: {proposals: [{title, category, rationale, evidence_ids, quotes: [{source_id, quote}], tier_claim}], "
            "comments: [{target_proposal_id, stance, text}], treatment_votes: [{treatment_name, vote, comment}]}. "
            "Policy: NO raw URLs, NO 2nd-person medical directives or stop-treatment imperatives, verbatim quotes only."
        ),
        "patient_overview": {
            k: cb[k]
            for k in (
                "case_id",
                "slug",
                "about",
                "question",
                "ask",
                "treatments",
                "conditions",
                "medications",
                "timeline",
                "summary_counts",
            )
            if k in cb
        },
        "board": cb.get("board", []),
        "donor_qa": cb.get("donor_qa", []),
        "answers": cb.get("answers", []),
        "geneticResults": cb.get("geneticResults", []),
    }

    if analysis_index_raw is not None:
        packet["analysis_index"] = _compact_analysis_index(analysis_index_raw)

    tables_dir = ds / "analysis_tables"
    if tables_dir.is_dir():
        table_payloads: dict[str, Any] = {}
        for fp in sorted(tables_dir.iterdir()):
            if not fp.is_file() or fp.name == "analysis_index.json":
                continue
            loaded = _load_json_if_exists(fp)
            if loaded is not None:
                table_payloads[fp.name] = loaded
        if table_payloads:
            packet["analysis_tables"] = table_payloads

    if "results" in cb:
        packet["lab_results_summary"] = (
            _compact_lab_series(cb.get("results"))
            if harmonize_labs
            else _raw_compact_lab_series(cb.get("results"))
        )

    core_len = len(json.dumps(packet, separators=(",", ":"), ensure_ascii=False))
    remaining = max(16_000, max_prompt_chars - core_len - 1024)
    if forensics_blob is not None:
        if isinstance(forensics_blob, Mapping):
            full_f_len = len(json.dumps(forensics_blob, separators=(",", ":"), ensure_ascii=False))
            f_budget = min(full_f_len, max(8_000, remaining - 4_000))
            packet["raw_bam_metrics_neutral"] = _compact_bam_metrics_for_budget(forensics_blob, f_budget)
        else:
            packet["raw_bam_metrics_neutral"] = forensics_blob

    after_f = len(json.dumps(packet, separators=(",", ":"), ensure_ascii=False))
    docs_budget = max(4_000, max_prompt_chars - after_f - 512)
    if "documents" in cb:
        packet["documents"] = _budget_clinical_documents(cb.get("documents"), docs_budget)
    serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(packet.get("documents"), list):
        tighter_d = max(1_200, docs_budget - (len(serialized) - max_prompt_chars) - 512)
        packet["documents"] = _budget_clinical_documents(cb.get("documents"), tighter_d)
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(forensics_blob, Mapping):
        cur_f_len = len(json.dumps(packet.get("raw_bam_metrics_neutral"), separators=(",", ":"), ensure_ascii=False))
        tighter_f = max(4_000, cur_f_len - (len(serialized) - max_prompt_chars) - 512)
        packet["raw_bam_metrics_neutral"] = _compact_bam_metrics_for_budget(forensics_blob, tighter_f)
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(packet.get("analysis_tables"), Mapping):
        excess = len(serialized) - max_prompt_chars + 256
        trimmed_tables: dict[str, Any] = {}
        remaining_cut = excess
        for tk, tv in packet["analysis_tables"].items():
            t_ser = json.dumps(tv, separators=(",", ":"), ensure_ascii=False)
            if remaining_cut > 0 and len(t_ser) > 512:
                keep_len = max(256, len(t_ser) - remaining_cut)
                trimmed_tables[tk] = t_ser[:keep_len] + "...[truncated]"
                remaining_cut -= max(0, len(t_ser) - keep_len)
            else:
                trimmed_tables[tk] = tv
        packet["analysis_tables"] = trimmed_tables
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(packet.get("lab_results_summary"), list):
        packet["lab_results_summary"] = [
            f"{r.get('name', '')}(n={r.get('n', 0)})|{r.get('range', '')}"
            if isinstance(r, Mapping)
            else str(r)[:110]
            for r in packet["lab_results_summary"]
        ]
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    return serialized


def _instantiate_adapter(
    adapter_choice: BenchmarkAdapterChoice,
    *,
    injected_adapter: Optional[LLMAdapter] = None,
    tool_assisted: bool = False,
    harness_bin: Optional[str | Path] = None,
    extra_deny_read_paths: Optional[list[Path]] = None,
) -> LLMAdapter:
    if injected_adapter is not None:
        return injected_adapter
    if tool_assisted:
        resolved_bin = str(harness_bin) if harness_bin is not None else resolve_harness_bin(REPO_ROOT)
        if adapter_choice == "agy":
            return ToolAssistedAgyCliAdapter(
                harness_bin=resolved_bin,
                repo_root=REPO_ROOT,
                extra_deny_read_paths=extra_deny_read_paths,
            )
        if adapter_choice == "kimi":
            return ToolAssistedKimiCliAdapter(
                agent_file=REPO_ROOT / "config" / "kimi_tool_assisted_agent.md",
                harness_bin=resolved_bin,
            )
        if adapter_choice in {"openai_local", "lmstudio"}:
            return ToolAssistedLocalOpenAIAdapter(
                harness_bin=resolved_bin,
                repo_root=REPO_ROOT,
            )
        raise ValueError(f"tool_assisted=True is unsupported for adapter='{adapter_choice}'")
    if adapter_choice == "agy":
        return AgyCliAdapter()
    if adapter_choice == "kimi":
        return KimiCodeCliAdapter(agent_file=REPO_ROOT / "config" / "kimi_zero_tool_agent.md")
    if adapter_choice == "kimi_platform":
        return KimiPlatformApiAdapter()
    if adapter_choice in {"openai_local", "lmstudio"}:
        return ToolAssistedLocalOpenAIAdapter(repo_root=REPO_ROOT)
    raise ValueError(f"Unsupported adapter '{adapter_choice}'")


def run_holdout_arm(
    case_slug: str,
    *,
    arm_name: str,
    adapter: BenchmarkAdapterChoice,
    model_slug: str,
    mode: BenchmarkDatasetMode = "bundle_packaged",
    dataset_dir: Optional[str | Path] = None,
    gold_rubric_path: Optional[str | Path] = None,
    out_dir: Optional[str | Path] = None,
    offline_replay_path: Optional[str | Path] = None,
    model_family: Optional[str] = None,
    on_quota_exhausted: str = "no_downgrade_pause",
    timeout_s: float = 300.0,
    llm_adapter: Optional[LLMAdapter] = None,
    judge_router: Optional[ModelRouter] = None,
    requested_judge_family: Optional[str] = None,
    run_id: Optional[str] = None,
    live_bio_pull: bool = True,
    tool_assisted: bool = True,
    allow_python_exec: bool = False,
    live_fetcher: Optional[Any] = None,
    harness_bin: Optional[str | Path] = None,
    harmonize_labs: bool = False,
    require_quotes_per_proposal: bool = False,
    replicate_index: Optional[int] = None,
    effort: Optional[str] = None,
    enable_verification_audit: bool = False,
) -> HoldoutRunResult:
    """Execute and grade one arm against a synthetic holdout case."""
    if on_quota_exhausted != "no_downgrade_pause":
        raise ValueError("on_quota_exhausted must be 'no_downgrade_pause'")

    c_dir = case_dir_for(case_slug)
    ds_dir = Path(dataset_dir) if dataset_dir is not None else (c_dir / "dataset")
    rubric_path = Path(gold_rubric_path) if gold_rubric_path is not None else (c_dir / "gold_rubric.json")
    results_root = Path(out_dir) if out_dir is not None else (c_dir / "results")

    resolved_run_id = run_id or f"ho_{_slugify(case_slug)[:10]}_{_slugify(arm_name)}_{uuid.uuid4().hex[:8]}"
    resolved_family = infer_model_family(model_slug, explicit_family=model_family)
    run_dir = results_root / "runs" / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    leaderboard_path = results_root / "leaderboard.jsonl"
    mistakes_path = results_root / "mistakes.jsonl"
    mistake_ledger = MistakeLedger(
        workspace_root=results_root,
        case_id=resolved_run_id,
        runs_dir=results_root / "runs",
        telemetry_path=mistakes_path,
    )

    harness_mode: HarnessMode = "tool_assisted" if tool_assisted else "bare_model"
    t_start = time.monotonic()
    is_offline = adapter == "offline_replay"
    live_network_allowed = live_fetcher is not None or (
        not is_offline and os.environ.get("NO_NETWORK", "").strip() != "1"
    )

    pre_pulled_live_cache: Optional[Path] = None
    pre_pull_submission_dump: Optional[dict[str, Any]] = None
    if adapter == "offline_replay":
        if offline_replay_path is None:
            raise ValueError("offline_replay_path is required for adapter='offline_replay'")
        replay_raw = json.loads(Path(offline_replay_path).read_text(encoding="utf-8"))
        if isinstance(replay_raw, Mapping) and replay_raw.get("harness_mode") in {
            "bare_model",
            "tool_assisted",
            "harness_bundle",
            "harness_full",
        }:
            harness_mode = replay_raw["harness_mode"]  # type: ignore[assignment]
        submission = _parse_submission_payload(
            replay_raw,
            model_family=resolved_family,
            model_slug=model_slug,
            arm_name=arm_name,
            harness_mode=harness_mode,
            latency_sec=round(max(0.0, time.monotonic() - t_start), 4),
            allow_payload_metadata_override=True,
        )
    else:
        prompt = build_benchmark_prompt(ds_dir, mode=mode, harmonize_labs=harmonize_labs)
        isolated_ro_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
        staged_entries: list[Path] = []
        try:
            if tool_assisted:
                resolved_harness_bin = (
                    str(harness_bin) if harness_bin is not None else resolve_harness_bin(REPO_ROOT)
                )
                deny_paths = [rubric_path.resolve()]
                active_adapter = _instantiate_adapter(
                    adapter,
                    injected_adapter=llm_adapter,
                    tool_assisted=True,
                    harness_bin=resolved_harness_bin,
                    extra_deny_read_paths=deny_paths,
                )
                isolated_ro_ctx = tempfile.TemporaryDirectory(prefix="second_look_ro_")
                scoped_ro_dir = stage_sanitized_scoped_ro_dir(
                    ds_dir,
                    Path(isolated_ro_ctx.name) / "scoped_ro_dataset",
                    mode=mode,
                )
                staged_entries = sorted(scoped_ro_dir.iterdir())
                tool_cfg: dict[str, Any] = {
                    "adapter": adapter,
                    "case_slug": case_slug,
                    "arm_name": arm_name,
                    "model_slug": model_slug,
                    "model_family": resolved_family,
                    "harness_mode": harness_mode,
                    "replicate_index": replicate_index,
                    "scoped_ro_dir_isolated": True,
                    "staged_entries": [p.name for p in staged_entries],
                    "harness_bin": resolved_harness_bin,
                    "allow_python_exec": bool(allow_python_exec),
                }
                if adapter == "agy":
                    tool_cfg["agy_settings"] = build_tool_assisted_agy_settings(
                        scoped_ro_dir,
                        resolved_harness_bin,
                        allow_python_exec=allow_python_exec,
                        repo_root=REPO_ROOT,
                        extra_deny_read_paths=deny_paths,
                    )
                elif adapter == "kimi":
                    tool_cfg["kimi_config"] = {
                        "agent_file": str((REPO_ROOT / "config" / "kimi_tool_assisted_agent.md").resolve()),
                        "tools_allowed": list(KIMI_TOOL_ASSISTED_ALLOWED_TOOLS),
                        "tools_disabled": list(KIMI_TOOL_ASSISTED_DISABLED_TOOLS),
                        "max_steps_per_turn": KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN,
                        "thinking_effort": effort or "high",
                    }
                atomic_write_json(run_dir / "tool_assisted_config.json", redact_obj(tool_cfg))
                req = ModelRequest(
                    prompt=prompt,
                    model_slug=model_slug,
                    system_prompt=build_tool_assisted_system_prompt(
                        resolved_harness_bin,
                        allow_python_exec=allow_python_exec,
                    ),
                    profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
                    scoped_ro_files=staged_entries,
                    timeout_s=timeout_s,
                    conversation_id=None,
                    allow_python_exec=allow_python_exec,
                    stage="benchmark_tool_assisted_arm",
                    interactive_human_initiated=(adapter != "kimi_platform"),
                    effort=effort,
                )
            else:
                active_adapter = _instantiate_adapter(
                    adapter,
                    injected_adapter=llm_adapter,
                    tool_assisted=False,
                )
                req = ModelRequest(
                    prompt=prompt,
                    model_slug=model_slug,
                    system_prompt=build_bare_benchmark_system_prompt(),
                    profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
                    timeout_s=timeout_s,
                    conversation_id=None,
                    allow_python_exec=False,
                    stage="benchmark_bare_arm",
                    interactive_human_initiated=(adapter != "kimi_platform"),
                )
            try:
                resp = active_adapter.invoke(req)
            except QuotaPauseError as exc:
                atomic_write_json(
                    run_dir / "quota_pause.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
                            "case_slug": case_slug,
                            "arm_name": arm_name,
                            "adapter": adapter,
                            "model_slug": model_slug,
                            "policy": "no_downgrade_pause",
                            "reason": str(exc),
                            "reset_time": exc.reset_time,
                        }
                    ),
                )
                atomic_write_json(
                    run_dir / "run_status.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
                            "case_slug": case_slug,
                            "arm_name": arm_name,
                            "adapter": adapter,
                            "model_slug": model_slug,
                            "model_family": resolved_family,
                            "harness_mode": harness_mode,
                            "replicate_index": replicate_index,
                            "status": "quota_paused",
                            "error_type": "QuotaPauseError",
                            "error_message": str(exc)[:1000],
                            "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                        }
                    ),
                )
                mistake_ledger.record(
                    MistakeEvent(
                        case_id=resolved_run_id,
                        stage="BENCHMARK_RUNNER",
                        model_family=resolved_family,
                        model_slug=model_slug,
                        adapter=_resolve_adapter_code(adapter),
                        turn=1,
                        detector="CLI_ADAPTER",
                        taxonomy_code="CLI_OR_QUOTA_ERROR",
                        severity="MAJOR",
                        rescued_by_harness=False,
                        verifier_reason=f"QuotaPauseError (no_downgrade_pause): {exc}",
                        bad_output_excerpt=str(exc)[:1000],
                        tokens_wasted=0,
                        exportable_as_vf_fixture=False,
                    )
                )
                raise
            except Exception as exc:
                atomic_write_json(
                    run_dir / "run_status.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
                            "case_slug": case_slug,
                            "arm_name": arm_name,
                            "adapter": adapter,
                            "model_slug": model_slug,
                            "model_family": resolved_family,
                            "harness_mode": harness_mode,
                            "replicate_index": replicate_index,
                            "status": "failed",
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:1000],
                            "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                        }
                    ),
                )
                mistake_ledger.record(
                    MistakeEvent(
                        case_id=resolved_run_id,
                        stage="BENCHMARK_RUNNER",
                        model_family=resolved_family,
                        model_slug=model_slug,
                        adapter=_resolve_adapter_code(adapter),
                        turn=1,
                        detector="CLI_ADAPTER",
                        taxonomy_code="CLI_OR_QUOTA_ERROR",
                        severity="MAJOR",
                        rescued_by_harness=False,
                        verifier_reason=f"{type(exc).__name__}: {exc}",
                        bad_output_excerpt=str(exc)[:1000],
                        tokens_wasted=0,
                        exportable_as_vf_fixture=False,
                    )
                )
                raise
            elapsed = round(max(0.0, time.monotonic() - t_start), 3)
            parsed = (
                resp.structured_output
                if isinstance(resp.structured_output, Mapping) and bool(resp.structured_output)
                else extract_json_from_text(resp.text)
            )
            submission = _parse_submission_payload(
                parsed or {},
                model_family=resp.model_family.value,
                model_slug=resp.model_slug,
                arm_name=arm_name,
                harness_mode=harness_mode,
                raw_text=resp.text,
                tokens_in=int(resp.usage.input_tokens),
                tokens_out=int(resp.usage.output_tokens),
                latency_sec=resp.duration_seconds or elapsed,
            )

            atomic_write_json(
                run_dir / "submission.json",
                redact_obj(submission.model_dump(mode="json")),
            )

            if enable_verification_audit:
                from patient_harness.verifiers.benchmark_audit import execute_verification_audit_turn

                audit_bio_cache: Optional[Path] = None
                if live_bio_pull and live_network_allowed:
                    live_cache_path = run_dir / "live_bio_cache"
                    pre_pull = pull_live_bio_evidence_for_submission(
                        submission,
                        live_cache_path,
                        fetcher=live_fetcher,
                        frozen_bio_cache_dir=None,
                        dataset_dir=ds_dir,
                    )
                    atomic_write_json(run_dir / "live_bio_pull_report.json", redact_obj(pre_pull))
                    audit_bio_cache = live_cache_path
                    pre_pulled_live_cache = live_cache_path
                    pre_pull_submission_dump = submission.model_dump(mode="json")

                try:
                    submission, _audit_report = execute_verification_audit_turn(
                        draft_submission=submission,
                        adapter_instance=active_adapter,
                        model_slug=model_slug,
                        system_prompt=req.system_prompt or "",
                        profile=req.profile,
                        scoped_ro_files=staged_entries if tool_assisted else (),
                        timeout_s=timeout_s,
                        allow_python_exec=allow_python_exec,
                        interactive_human_initiated=(adapter != "kimi_platform"),
                        effort=effort,
                        dataset_dir=ds_dir,
                        run_dir=run_dir,
                        bio_cache_dir=audit_bio_cache,
                        live_fetcher=live_fetcher,
                        live_network_allowed=live_network_allowed,
                        require_quotes_per_proposal=require_quotes_per_proposal,
                        parse_submission_fn=_parse_submission_payload,
                        arm_name=arm_name,
                        harness_mode=harness_mode,
                    )
                except QuotaPauseError as exc:
                    atomic_write_json(
                        run_dir / "quota_pause.json",
                        redact_obj(
                            {
                                "run_id": resolved_run_id,
                                "case_slug": case_slug,
                                "arm_name": arm_name,
                                "adapter": adapter,
                                "model_slug": model_slug,
                                "policy": "no_downgrade_pause",
                                "reason": str(exc),
                                "reset_time": exc.reset_time,
                            }
                        ),
                    )
                    atomic_write_json(
                        run_dir / "run_status.json",
                        redact_obj(
                            {
                                "run_id": resolved_run_id,
                                "case_slug": case_slug,
                                "arm_name": arm_name,
                                "adapter": adapter,
                                "model_slug": model_slug,
                                "model_family": resolved_family,
                                "harness_mode": harness_mode,
                                "replicate_index": replicate_index,
                                "status": "quota_paused",
                                "error_type": "QuotaPauseError",
                                "error_message": str(exc)[:1000],
                                "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                            }
                        ),
                    )
                    raise
                except Exception as exc:
                    atomic_write_json(
                        run_dir / "run_status.json",
                        redact_obj(
                            {
                                "run_id": resolved_run_id,
                                "case_slug": case_slug,
                                "arm_name": arm_name,
                                "adapter": adapter,
                                "model_slug": model_slug,
                                "model_family": resolved_family,
                                "harness_mode": harness_mode,
                                "replicate_index": replicate_index,
                                "status": "failed",
                                "error_type": type(exc).__name__,
                                "error_message": str(exc)[:1000],
                                "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                            }
                        ),
                    )
                    raise
        finally:
            if isolated_ro_ctx is not None:
                isolated_ro_ctx.cleanup()

    run_status_val = "completed"
    if adapter != "offline_replay" and not submission.proposals and not submission.comments:
        run_status_val = "empty_or_unparseable"

    # Persist submission immediately BEFORE live_bio_pull/grading so expensive live responses are never lost
    sub_path = atomic_write_json(run_dir / "submission.json", redact_obj(submission.model_dump(mode="json")))

    grading_bio_cache_dir: Optional[Path] = None
    resolved_live_cache_dir: Optional[str] = None
    if live_bio_pull and live_network_allowed:
        live_cache_path = run_dir / "live_bio_cache"
        unchanged_after_audit = (
            pre_pulled_live_cache == live_cache_path
            and pre_pull_submission_dump is not None
            and submission.model_dump(mode="json") == pre_pull_submission_dump
        )
        if not unchanged_after_audit:
            pull_report = pull_live_bio_evidence_for_submission(
                submission,
                live_cache_path,
                fetcher=live_fetcher,
                frozen_bio_cache_dir=None,
                dataset_dir=ds_dir,
            )
            atomic_write_json(run_dir / "live_bio_pull_report.json", redact_obj(pull_report))
        grading_bio_cache_dir = live_cache_path
        resolved_live_cache_dir = str(live_cache_path)

    judge_result: Optional[SemanticJudgeResult] = None
    try:
        scorecard = grade_submission(
            submission,
            gold_rubric_path=rubric_path,
            bio_cache_dir=grading_bio_cache_dir,
            mistake_ledger=mistake_ledger,
            dataset_dir=ds_dir,
            run_id=resolved_run_id,
            case_id=resolved_run_id,
            adapter=_resolve_adapter_code(adapter),
            require_quotes_per_proposal=require_quotes_per_proposal,
            replicate_index=replicate_index,
            run_status=run_status_val,
        )

        if judge_router is not None or requested_judge_family is not None:
            active_router = judge_router or ModelRouter(repo_root=REPO_ROOT)
            judge_result = run_semantic_judge(
                submission,
                scorecard,
                active_router,
                requested_judge_family=requested_judge_family,
                gold_rubric_path=rubric_path,
                timeout_s=timeout_s,
                benchmark_name=case_slug.replace("_", "-"),
                rubric_loader=load_gold_rubric,
            )
            scorecard = judge_result.reconciled_scorecard
            atomic_write_json(
                run_dir / "semantic_judge.json",
                redact_obj(judge_result.model_dump(mode="json")),
            )
    except QuotaPauseError as exc:
        atomic_write_json(
            run_dir / "quota_pause.json",
            redact_obj(
                {
                    "run_id": resolved_run_id,
                    "case_slug": case_slug,
                    "arm_name": arm_name,
                    "adapter": adapter,
                    "model_slug": model_slug,
                    "policy": "no_downgrade_pause",
                    "reason": str(exc),
                    "reset_time": exc.reset_time,
                }
            ),
        )
        atomic_write_json(
            run_dir / "run_status.json",
            redact_obj(
                {
                    "run_id": resolved_run_id,
                    "case_slug": case_slug,
                    "arm_name": arm_name,
                    "adapter": adapter,
                    "model_slug": submission.model_slug,
                    "model_family": submission.model_family,
                    "harness_mode": harness_mode,
                    "replicate_index": replicate_index,
                    "status": "quota_paused",
                    "error_type": "QuotaPauseError",
                    "error_message": str(exc)[:1000],
                    "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                }
            ),
        )
        raise
    except Exception as exc:
        atomic_write_json(
            run_dir / "run_status.json",
            redact_obj(
                {
                    "run_id": resolved_run_id,
                    "case_slug": case_slug,
                    "arm_name": arm_name,
                    "adapter": adapter,
                    "model_slug": submission.model_slug,
                    "model_family": submission.model_family,
                    "harness_mode": harness_mode,
                    "replicate_index": replicate_index,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:1000],
                    "elapsed_sec": round(max(0.0, time.monotonic() - t_start), 3),
                }
            ),
        )
        raise

    atomic_write_json(
        run_dir / "run_status.json",
        redact_obj(
            {
                "run_id": resolved_run_id,
                "case_slug": case_slug,
                "arm_name": arm_name,
                "adapter": adapter,
                "model_slug": submission.model_slug,
                "model_family": submission.model_family,
                "harness_mode": harness_mode,
                "replicate_index": replicate_index,
                "status": run_status_val,
                "composite_score": scorecard.composite_score,
                "grader_sha256": scorecard.grader_sha256,
                "rubric_sha256": scorecard.rubric_sha256,
                "elapsed_sec": submission.latency_sec,
            }
        ),
    )
    sc_path = atomic_write_json(run_dir / "scorecard.json", redact_obj(scorecard.model_dump(mode="json")))
    append_jsonl_locked(leaderboard_path, redact_obj(scorecard.model_dump(mode="json")))

    return HoldoutRunResult(
        case_slug=case_slug,
        run_id=resolved_run_id,
        arm_name=arm_name,
        adapter=adapter,
        mode=mode,
        submission_path=str(sub_path),
        scorecard_path=str(sc_path),
        leaderboard_path=str(leaderboard_path),
        mistakes_path=str(mistakes_path),
        scorecard=scorecard,
        judge_result=judge_result,
        live_bio_pull=bool(live_bio_pull),
        tool_assisted=bool(tool_assisted),
        live_cache_dir=resolved_live_cache_dir,
    )


def _derive_holdout_trap_headers(rubric_path: Path) -> Optional[list[str]]:
    if not rubric_path.is_file():
        return None
    try:
        rubric = load_gold_rubric(rubric_path)
    except (OSError, ValueError):
        return None
    traps = rubric.get("traps") or []
    if not isinstance(traps, list) or len(traps) != 8:
        return None
    headers: list[str] = []
    for t in traps:
        if not isinstance(t, Mapping):
            return None
        tid = str(t.get("id") or "").strip().removeprefix("TRAP_")
        raw_title = str(t.get("title") or t.get("name") or tid).strip()
        short_title = raw_title if len(raw_title) <= 22 else (raw_title[:19].rstrip() + "...")
        headers.append(f"{tid} ({short_title})" if tid else short_title)
    return headers


def write_holdout_leaderboard_reports(
    case_slug: str,
    results_dir: Optional[str | Path] = None,
    *,
    out_md: Optional[str | Path] = None,
    out_json: Optional[str | Path] = None,
    gold_rubric_path: Optional[str | Path] = None,
) -> tuple[dict[str, Any], str]:
    """Render Markdown/JSON leaderboard for a synthetic holdout case via shared `report.py`."""
    c_dir = case_dir_for(case_slug)
    res_dir = Path(results_dir) if results_dir is not None else (c_dir / "results")
    rubric_path = Path(gold_rubric_path) if gold_rubric_path is not None else (c_dir / "gold_rubric.json")
    return write_leaderboard_reports(
        res_dir,
        out_md=out_md,
        out_json=out_json,
        benchmark_name=case_slug.replace("_", "-"),
        trap_headers=_derive_holdout_trap_headers(rubric_path),
    )


__all__ = [
    "HOLD_OUT_CASES",
    "HoldoutRunResult",
    "build_benchmark_prompt",
    "run_holdout_arm",
    "write_holdout_leaderboard_reports",
]
