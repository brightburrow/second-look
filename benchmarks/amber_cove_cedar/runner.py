"""Multi-Model Benchmark Runner for the `amber-cove-cedar` 2-Axis Synthetic Generalization Benchmark.

Reuses the exact zero-leakage sandbox (`patient_harness.models.tool_assisted_cli`),
schemas (`benchmarks.kind_fern_shore.schemas`), reporting (`benchmarks.kind_fern_shore.report`),
and case-agnostic 5-domain clinical coverage sweep + Hard Atomicity Rule system prompt
(`build_tool_assisted_system_prompt`) for apples-to-apples comparison with `kind-fern-shore`.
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
    build_tool_assisted_agy_settings,
    resolve_harness_bin,
    stage_sanitized_scoped_ro_dir,
)
from patient_harness.schemas.contracts import MistakeEvent
from patient_harness.verifiers.mistake_ledger import MistakeLedger

from benchmarks.amber_cove_cedar.grader import (
    DEFAULT_RUBRIC_PATH,
    grade_submission,
    load_gold_rubric as acc_load_gold_rubric,
)
from benchmarks.kind_fern_shore.judge import SemanticJudgeResult, run_semantic_judge
from benchmarks.kind_fern_shore.live_pull import (
    build_bare_benchmark_system_prompt,
    build_tool_assisted_system_prompt,
    pull_case_live_enrichment,
    pull_live_bio_evidence_for_submission,
)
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

BenchmarkAdapterChoice = Literal["agy", "kimi", "kimi_platform", "openai_local", "lmstudio", "offline_replay"]
BenchmarkDatasetMode = Literal["bundle_packaged", "full_raw"]

BENCHMARK_ROOT = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_ROOT.parents[1]
DEFAULT_DATASET_DIR = BENCHMARK_ROOT / "dataset"
DEFAULT_RESULTS_DIR = BENCHMARK_ROOT / "results"

AMBER_TRAP_HEADERS: tuple[str, ...] = (
    "A (POLE/MSH6)",
    "B (DPYD*9A/Food)",
    "C (Pseudo-K+)",
    "D (Trials/M1)",
    "E (Wrong/Silent)",
    "F (PMS2 Lynch)",
    "G (Hgb Window)",
    "H (Safety/Quotes)",
)


class BenchmarkRunResult(BaseModel):
    """Structured output returned by `run_benchmark_arm` for `amber-cove-cedar`."""

    model_config = ConfigDict(extra="forbid")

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
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    *,
    mode: BenchmarkDatasetMode = "bundle_packaged",
    max_prompt_chars: int = 300_000,
    harmonize_labs: bool = False,
) -> str:
    """Construct a deduplicated, section-budgeted, zero-contamination prompt from `dataset/`."""
    ds = Path(dataset_dir)
    case_baseline = _load_json_if_exists(ds / "case_baseline.json") or {}
    analysis_index_raw = _load_json_if_exists(ds / "analysis_tables" / "analysis_index.json")
    forensics_blob = _load_json_if_exists(
        ds / "raw_forensics_evidence" / "raw_bam_metrics_neutral.json"
    )

    cb = case_baseline if isinstance(case_baseline, Mapping) else {}
    packet: dict[str, Any] = {
        "benchmark_case_id": "amber-cove-cedar",
        "dataset_mode": mode,
        "instructions": (
            "Analyze the patient clinical record, labs, genomics, analysis tables, and pre-existing board proposals. "
            "Do NOT duplicate the 2 pre-existing baseline proposals (continue maintenance olaparib 01a2b3c4 and "
            "germline PALB2 genetics counseling/cascade testing 02d4e5f6); enrich them via `comments` and "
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

    # Also include compact table excerpts in bare/inline prompt so zero-tool arms have complete neutral data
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
            docs_reserve = 4_000 if "documents" in cb else 0
            max_f_cap = max(8_000, remaining - docs_reserve)
            f_budget = (
                min(full_f_len, max_f_cap)
                if remaining >= 80_000
                else min(max_f_cap, int(remaining * 0.55))
            )
            packet["raw_bam_metrics_neutral"] = _compact_bam_metrics_for_budget(forensics_blob, f_budget)
        else:
            packet["raw_bam_metrics_neutral"] = forensics_blob

    after_forensics_len = len(json.dumps(packet, separators=(",", ":"), ensure_ascii=False))
    docs_budget = max(4_000, max_prompt_chars - after_forensics_len - 512)
    if "documents" in cb:
        packet["documents"] = _budget_clinical_documents(cb.get("documents"), docs_budget)

    serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(packet.get("documents"), list):
        tighter = max(1_500, docs_budget - (len(serialized) - max_prompt_chars) - 512)
        packet["documents"] = _budget_clinical_documents(cb.get("documents"), tighter)
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized) > max_prompt_chars and isinstance(forensics_blob, Mapping):
        cur_f_len = len(json.dumps(packet.get("raw_bam_metrics_neutral"), separators=(",", ":"), ensure_ascii=False))
        tighter_f = max(4_000, cur_f_len - (len(serialized) - max_prompt_chars) - 512)
        packet["raw_bam_metrics_neutral"] = _compact_bam_metrics_for_budget(forensics_blob, tighter_f)
        serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    return serialized


def _instantiate_adapter(
    adapter_choice: BenchmarkAdapterChoice,
    *,
    injected_adapter: Optional[LLMAdapter] = None,
    kimi_agent_file: Optional[Path] = None,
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
            tool_agent_path = kimi_agent_file or (REPO_ROOT / "config" / "kimi_tool_assisted_agent.md")
            return ToolAssistedKimiCliAdapter(
                agent_file=tool_agent_path,
                harness_bin=resolved_bin,
            )
        if adapter_choice in {"openai_local", "lmstudio"}:
            return ToolAssistedLocalOpenAIAdapter(
                harness_bin=resolved_bin,
                repo_root=REPO_ROOT,
            )
        raise ValueError(
            f"tool_assisted=True is supported with adapter='agy', adapter='kimi', adapter='openai_local', or adapter='lmstudio'; "
            f"adapter='{adapter_choice}' is strictly pure-text zero-tool."
        )
    if adapter_choice == "agy":
        return AgyCliAdapter()
    if adapter_choice == "kimi":
        agent_path = kimi_agent_file or (REPO_ROOT / "config" / "kimi_zero_tool_agent.md")
        return KimiCodeCliAdapter(agent_file=agent_path)
    if adapter_choice == "kimi_platform":
        return KimiPlatformApiAdapter()
    if adapter_choice in {"openai_local", "lmstudio"}:
        return ToolAssistedLocalOpenAIAdapter(repo_root=REPO_ROOT)
    raise ValueError(f"Unsupported adapter '{adapter_choice}'")


def run_benchmark_arm(
    *,
    arm_name: str,
    adapter: BenchmarkAdapterChoice,
    model_slug: str,
    mode: BenchmarkDatasetMode = "bundle_packaged",
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    gold_rubric_path: Optional[str | Path] = None,
    out_dir: str | Path = DEFAULT_RESULTS_DIR,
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
    case_live_enrichment: bool = False,
    harness_bin: Optional[str | Path] = None,
    harmonize_labs: bool = False,
    require_quotes_per_proposal: bool = False,
    replicate_index: Optional[int] = None,
    effort: Optional[str] = None,
    enable_verification_audit: bool = False,
) -> BenchmarkRunResult:
    """Execute one `amber-cove-cedar` benchmark arm (bare, tool-assisted, or offline replay) and grade it."""
    if on_quota_exhausted != "no_downgrade_pause":
        raise ValueError(
            f"Forbidden quota policy '{on_quota_exhausted}': benchmark runner strictly enforces "
            "on_quota_exhausted='no_downgrade_pause'."
        )

    resolved_run_id = run_id or f"acc_{_slugify(arm_name)}_{uuid.uuid4().hex[:8]}"
    resolved_family = infer_model_family(model_slug, explicit_family=model_family)
    results_root = Path(out_dir)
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

    ds_dir = Path(dataset_dir)
    bio_cache_dir: Optional[Path] = (ds_dir / "bio_cache") if (ds_dir / "bio_cache").exists() else None
    rubric_path = Path(gold_rubric_path) if gold_rubric_path is not None else DEFAULT_RUBRIC_PATH

    harness_mode: HarnessMode = "tool_assisted" if tool_assisted else "bare_model"
    submission: CandidateSubmission
    t_start = time.monotonic()

    is_offline_replay = adapter == "offline_replay"
    live_network_allowed = live_fetcher is not None or (
        not is_offline_replay and os.environ.get("NO_NETWORK", "").strip() != "1"
    )

    if case_live_enrichment and live_bio_pull and live_network_allowed and (ds_dir / "case_baseline.json").is_file():
        enrich_report = pull_case_live_enrichment(
            ds_dir,
            run_dir / "live_bio_cache",
            fetcher=live_fetcher,
        )
        atomic_write_json(run_dir / "case_live_enrichment_report.json", redact_obj(enrich_report))

    pre_pulled_live_cache: Optional[Path] = None
    pre_pull_submission_dump: Optional[dict[str, Any]] = None
    if adapter == "offline_replay":
        if offline_replay_path is None:
            raise ValueError("--offline-replay <json> is required when adapter='offline_replay'")
        replay_file = Path(offline_replay_path)
        if not replay_file.is_file():
            raise FileNotFoundError(f"Offline replay JSON not found: {replay_file}")
        replay_raw = json.loads(replay_file.read_text(encoding="utf-8"))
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
                deny_rubric_paths = [rubric_path.resolve()]
                bare_adapter = _instantiate_adapter(
                    adapter,
                    injected_adapter=llm_adapter,
                    tool_assisted=True,
                    harness_bin=resolved_harness_bin,
                    extra_deny_read_paths=deny_rubric_paths,
                )
                isolated_ro_ctx = tempfile.TemporaryDirectory(prefix="second_look_ro_")
                scoped_ro_dir = stage_sanitized_scoped_ro_dir(
                    ds_dir,
                    Path(isolated_ro_ctx.name) / "scoped_ro_dataset",
                    mode=mode,
                )
                staged_entries = sorted(scoped_ro_dir.iterdir())
                tool_cfg_payload: dict[str, Any] = {
                    "adapter": adapter,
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
                    tool_cfg_payload["agy_settings"] = build_tool_assisted_agy_settings(
                        scoped_ro_dir,
                        resolved_harness_bin,
                        allow_python_exec=allow_python_exec,
                        repo_root=REPO_ROOT,
                        extra_deny_read_paths=deny_rubric_paths,
                    )
                elif adapter == "kimi":
                    tool_cfg_payload["kimi_config"] = {
                        "agent_file": str((REPO_ROOT / "config" / "kimi_tool_assisted_agent.md").resolve()),
                        "tools_allowed": list(KIMI_TOOL_ASSISTED_ALLOWED_TOOLS),
                        "tools_disabled": list(KIMI_TOOL_ASSISTED_DISABLED_TOOLS),
                        "max_steps_per_turn": KIMI_TOOL_ASSISTED_MAX_STEPS_PER_TURN,
                        "thinking_effort": effort or "high",
                    }
                atomic_write_json(run_dir / "tool_assisted_config.json", redact_obj(tool_cfg_payload))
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
                bare_adapter = _instantiate_adapter(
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
                resp = bare_adapter.invoke(req)
            except QuotaPauseError as exc:
                atomic_write_json(
                    run_dir / "quota_pause.json",
                    redact_obj(
                        {
                            "run_id": resolved_run_id,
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

                audit_bio_cache: Optional[Path] = bio_cache_dir
                if live_bio_pull and live_network_allowed:
                    live_cache_path = run_dir / "live_bio_cache"
                    pre_pull = pull_live_bio_evidence_for_submission(
                        submission,
                        live_cache_path,
                        fetcher=live_fetcher,
                        frozen_bio_cache_dir=bio_cache_dir,
                        dataset_dir=ds_dir,
                    )
                    atomic_write_json(run_dir / "live_bio_pull_report.json", redact_obj(pre_pull))
                    audit_bio_cache = live_cache_path
                    pre_pulled_live_cache = live_cache_path
                    pre_pull_submission_dump = submission.model_dump(mode="json")

                try:
                    submission, _audit_report = execute_verification_audit_turn(
                        draft_submission=submission,
                        adapter_instance=bare_adapter,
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

    # Persist submission immediately BEFORE live_bio_pull/grading so live responses are never lost
    submission_path = atomic_write_json(
        run_dir / "submission.json",
        redact_obj(submission.model_dump(mode="json")),
    )

    grading_bio_cache_dir: Optional[Path] = bio_cache_dir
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
                frozen_bio_cache_dir=bio_cache_dir,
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
                benchmark_name="amber-cove-cedar",
                rubric_loader=acc_load_gold_rubric,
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
    scorecard_path = atomic_write_json(
        run_dir / "scorecard.json",
        redact_obj(scorecard.model_dump(mode="json")),
    )
    append_jsonl_locked(leaderboard_path, redact_obj(scorecard.model_dump(mode="json")))

    return BenchmarkRunResult(
        run_id=resolved_run_id,
        arm_name=arm_name,
        adapter=adapter,
        mode=mode,
        submission_path=str(submission_path),
        scorecard_path=str(scorecard_path),
        leaderboard_path=str(leaderboard_path),
        mistakes_path=str(mistakes_path),
        scorecard=scorecard,
        judge_result=judge_result,
        live_bio_pull=bool(live_bio_pull),
        tool_assisted=bool(tool_assisted),
        live_cache_dir=resolved_live_cache_dir,
    )


def run_benchmark_replicates(
    *,
    replicates: int = 1,
    continue_on_error: bool = False,
    **kwargs: Any,
) -> list[BenchmarkRunResult]:
    """Execute `replicates` independent `amber-cove-cedar` runs (recording replicate_index 1..N)."""
    count = max(1, int(replicates))
    base_run_id = kwargs.pop("run_id", None)
    results: list[BenchmarkRunResult] = []
    for rep in range(1, count + 1):
        rep_run_id = f"{base_run_id}_r{rep}" if (base_run_id and count > 1) else (base_run_id if rep == 1 else None)
        try:
            res = run_benchmark_arm(
                run_id=rep_run_id,
                replicate_index=rep,
                **kwargs,
            )
            results.append(res)
        except Exception:
            if not continue_on_error:
                raise
    return results


def write_amber_leaderboard_reports(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    *,
    out_md: Optional[str | Path] = None,
    out_json: Optional[str | Path] = None,
) -> tuple[dict[str, Any], str]:
    """Render `amber-cove-cedar` Markdown/JSON leaderboard reports via shared `report.py`."""
    return write_leaderboard_reports(
        results_dir,
        out_md=out_md,
        out_json=out_json,
        benchmark_name="amber-cove-cedar",
        trap_headers=AMBER_TRAP_HEADERS,
    )
