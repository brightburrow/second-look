"""Command-line interface for Second Look."""

from __future__ import annotations

import argparse
from collections import defaultdict
import getpass
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from patient_harness.core.credentials import (
    CredentialStore,
    format_source_display,
    init_vault,
    set_key,
)
from patient_harness.core.io_utils import atomic_write_json, read_jsonl
from patient_harness.core.log_redactor import (
    DEFAULT_EXCLUDE_DIRS,
    install_global_log_redactor,
    redact_obj,
    redact_text,
    register_loaded_credentials,
    scan_git_history_for_leaks,
    scan_workspace_for_leaks,
)
from patient_harness.core.policy import (
    HARNESS_COLAB_GPU_CHOICES,
    PolicyViolationError,
    parse_policy_mode,
    validate_compute_backend,
)
from patient_harness.core.run_state import RunStateManager
from patient_harness.schemas.contracts import (
    CasePolicyMode,
    ComputeBackend,
    MistakeEvent,
)


def _default_cases_dir() -> Path:
    return Path.cwd() / "cases"


def _default_runs_dir() -> Path:
    return Path.cwd() / "runs"


_SIGNED_RANGE_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s*[-–—]\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)))?\s*$"
)


def _validate_case_id(case_id: str) -> str:
    """Reject empty or path-traversing case IDs before constructing workspace paths."""
    cleaned = str(case_id).strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or cleaned in {".", ".."}
        or ".." in cleaned
    ):
        raise ValueError(
            f"Invalid case_id {case_id!r}: must not contain path separators, '..', or null bytes"
        )
    return cleaned


def _safe_case_subdir(base_dir: Path, case_id: str) -> Path:
    """Resolve `base_dir / case_id` while enforcing strict single-level containment."""
    clean_id = _validate_case_id(case_id)
    resolved_base = base_dir.resolve()
    target = (resolved_base / clean_id).resolve()
    if not target.is_relative_to(resolved_base) or target.parent != resolved_base:
        raise ValueError(f"Path traversal rejected for case_id {case_id!r}")
    return base_dir / clean_id


def _resolve_status_case_dir(
    case_id: str,
    *,
    runs_dir: str | None = None,
    cases_dir: str | None = None,
) -> Path:
    """Resolve run_state workspace: explicit --runs-dir, explicit --cases-dir, else runs/ then cases/."""
    clean_id = _validate_case_id(case_id)
    if runs_dir is not None:
        return _safe_case_subdir(Path(runs_dir), clean_id)
    if cases_dir is not None:
        return _safe_case_subdir(Path(cases_dir), clean_id)
    runs_candidate = _safe_case_subdir(_default_runs_dir(), clean_id)
    if RunStateManager(runs_candidate).exists():
        return runs_candidate
    cases_candidate = _safe_case_subdir(_default_cases_dir(), clean_id)
    if RunStateManager(cases_candidate).exists():
        return cases_candidate
    return runs_candidate


def _default_mistakes_ledger(
    case_id: str | None = None,
    cases_dir: Path | None = None,
    runs_dir: Path | None = None,
) -> Path:
    if case_id:
        clean_id = _validate_case_id(case_id)
        if runs_dir is not None:
            return _safe_case_subdir(runs_dir, clean_id) / "mistakes.jsonl"
        if cases_dir is not None:
            return _safe_case_subdir(cases_dir, clean_id) / "mistakes.jsonl"
        runs_path = _safe_case_subdir(_default_runs_dir(), clean_id) / "mistakes.jsonl"
        if runs_path.exists():
            return runs_path
        case_path = _safe_case_subdir(_default_cases_dir(), clean_id) / "mistakes.jsonl"
        if case_path.exists():
            return case_path
        return runs_path
    return Path.cwd() / "telemetry" / "mistakes.jsonl"


def _load_mistake_events(ledger_path: Path) -> list[MistakeEvent]:
    try:
        from patient_harness.verifiers.mistake_ledger import load_mistakes

        return list(load_mistakes(ledger_path))
    except ImportError:
        return [MistakeEvent.model_validate(row) for row in read_jsonl(ledger_path)]


def _fallback_summarize_by_model(events: list[MistakeEvent]) -> tuple[dict[str, Any], str]:
    by_model: dict[str, dict[str, Any]] = {}
    for ev in events:
        key = f"{ev.model_family}:{ev.model_slug}"
        bucket = by_model.setdefault(
            key,
            {
                "model_family": ev.model_family,
                "model_slug": ev.model_slug,
                "total_events": 0,
                "turn_1_native_fails": 0,
                "repeat_turn_fails": 0,
                "rescued_count": 0,
                "rescued_pct": 0.0,
                "stage_6c_catches": 0,
                "tokens_wasted": 0,
                "by_taxonomy": defaultdict(int),
            },
        )
        bucket["total_events"] += 1
        if ev.turn == 1:
            bucket["turn_1_native_fails"] += 1
        else:
            bucket["repeat_turn_fails"] += 1
        if ev.rescued_by_harness:
            bucket["rescued_count"] += 1
        if ev.detector == "STAGE6C_BLIND_CRITIC":
            bucket["stage_6c_catches"] += 1
        bucket["tokens_wasted"] += ev.tokens_wasted
        bucket["by_taxonomy"][ev.taxonomy_code] += 1

    scorecard: dict[str, Any] = {}
    lines = [
        "| Model | Total | Turn-1 Native | Repeat (T2+) | Rescued % | 6C Catches | Wasted Tokens | Top Taxonomies |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key in sorted(by_model):
        row = by_model[key]
        total = row["total_events"]
        row["rescued_pct"] = round((row["rescued_count"] / total) * 100.0, 1) if total else 0.0
        row["by_taxonomy"] = dict(sorted(row["by_taxonomy"].items()))
        scorecard[key] = row
        top_tax = ", ".join(f"{k}:{v}" for k, v in row["by_taxonomy"].items()) or "-"
        lines.append(
            f"| {key} | {total} | {row['turn_1_native_fails']} | {row['repeat_turn_fails']} "
            f"| {row['rescued_pct']:.1f}% | {row['stage_6c_catches']} | {row['tokens_wasted']} | {top_tax} |"
        )
    return scorecard, "\n".join(lines)


def _cmd_init(args: argparse.Namespace) -> int:
    try:
        clean_case_id = _validate_case_id(args.case_id)
        case_dir = _safe_case_subdir(Path(args.cases_dir), clean_case_id)
    except ValueError as exc:
        print(f"Error: {redact_text(str(exc))}", file=sys.stderr)
        return 1
    try:
        policy_mode = parse_policy_mode(args.policy)
        compute_backend, cli_gpu = validate_compute_backend(
            args.compute,
            colab_gpu=args.colab_gpu,
            policy_mode=policy_mode,
            hipaa_baa_confirmed=bool(getattr(args, "hipaa_baa_confirmed", False)),
        )
    except (ValueError, PolicyViolationError, PermissionError) as exc:
        print(f"Error: {redact_text(str(exc))}", file=sys.stderr)
        return 1
    for subdir in ("state", "data", "packets", "deliverables"):
        (case_dir / subdir).mkdir(parents=True, exist_ok=True)
    mgr = RunStateManager(case_dir)
    if mgr.exists() and not args.force:
        print(f"Case already initialized at {mgr.state_path} (use --force to reinitialize)", file=sys.stderr)
        return 1
    mgr.init_run(
        clean_case_id,
        policy_mode=policy_mode,
        compute_backend=compute_backend,
        metadata={"colab_gpu": cli_gpu or "none"},
    )
    mgr.start_stage("stage0_init")
    state = mgr.complete_stage(
        "stage0_init",
        exit_code=0,
        message=f"Initialized {clean_case_id} ({policy_mode.value}, compute={compute_backend.value})",
    )
    if args.json:
        print(json.dumps(state.model_dump(mode="json"), indent=2))
    else:
        print(
            f"Initialized case '{state.case_id}' (run_id={state.run_id}, "
            f"policy={state.policy_mode.value}, compute={state.compute_backend.value}) -> {mgr.state_path}"
        )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    try:
        case_dir = _resolve_status_case_dir(
            args.case_id,
            runs_dir=getattr(args, "runs_dir", None),
            cases_dir=getattr(args, "cases_dir", None),
        )
    except ValueError as exc:
        print(f"Error: {redact_text(str(exc))}", file=sys.stderr)
        return 1
    mgr = RunStateManager(case_dir)
    if not mgr.exists():
        print(f"No run state found for case '{args.case_id}' at {mgr.state_path}", file=sys.stderr)
        return 1
    state = mgr.load()
    if args.json:
        print(json.dumps(state.model_dump(mode="json"), indent=2))
        return 0
    print(f"Case: {state.case_id} | Run: {state.run_id} | Status: {state.status}")
    print(f"Policy: {state.policy_mode.value} | Compute: {state.compute_backend.value}")
    if state.quota_checkpoint is not None:
        qc = state.quota_checkpoint
        print(
            f"QUOTA PAUSE at {qc.stage} ({qc.adapter} / {qc.model_slug}): {qc.reason}"
            + (f" | Reset hint: {qc.reset_hint}" if qc.reset_hint else "")
        )
    for stage_name, rec in state.stages.items():
        exit_str = "-" if rec.exit_code is None else str(rec.exit_code)
        print(f"  - {stage_name:28s} status={rec.status:12s} exit={exit_str:3s} attempts={rec.attempt}")
    return 0


def _cmd_mistakes(args: argparse.Namespace) -> int:
    try:
        ledger_path = (
            Path(args.ledger)
            if args.ledger
            else _default_mistakes_ledger(
                args.case_id,
                Path(args.cases_dir) if args.cases_dir else None,
                Path(args.runs_dir) if getattr(args, "runs_dir", None) else None,
            )
        )
    except ValueError as exc:
        print(f"Error: {redact_text(str(exc))}", file=sys.stderr)
        return 1
    if not ledger_path.exists():
        redacted_ledger = redact_text(str(ledger_path))
        if args.json:
            print(json.dumps({"ledger": redacted_ledger, "total_events": 0, "by_model": {}}, indent=2))
        else:
            print(f"No mistake events recorded yet ({redacted_ledger} does not exist).")
        return 0
    events = _load_mistake_events(ledger_path)
    if not args.by_model:
        payload = [ev.model_dump(mode="json") for ev in events]
        print(json.dumps(payload, indent=2))
        return 0

    try:
        from patient_harness.verifiers.mistake_ledger import summarize_by_model

        result = summarize_by_model(events)
        if isinstance(result, tuple) and len(result) == 2:
            scorecard, markdown = result
        elif isinstance(result, dict):
            scorecard = result
            if isinstance(result.get("markdown_table"), str):
                markdown = result["markdown_table"]
            else:
                _, markdown = _fallback_summarize_by_model(events)
        else:
            scorecard, markdown = _fallback_summarize_by_model(events)
    except ImportError:
        scorecard, markdown = _fallback_summarize_by_model(events)

    if args.json:
        print(json.dumps(scorecard, indent=2, default=str))
    else:
        print(markdown)
    return 0


def _cmd_export_vf_fixture(args: argparse.Namespace) -> int:
    try:
        ledger_path = (
            Path(args.ledger)
            if args.ledger
            else _default_mistakes_ledger(
                args.case_id,
                Path(args.cases_dir) if args.cases_dir else None,
                Path(args.runs_dir) if getattr(args, "runs_dir", None) else None,
            )
        )
    except ValueError as exc:
        print(f"Error: {redact_text(str(exc))}", file=sys.stderr)
        return 1
    if not ledger_path.exists():
        print(f"Mistake ledger not found: {ledger_path}", file=sys.stderr)
        return 1
    events = _load_mistake_events(ledger_path)
    match = next((ev for ev in events if ev.event_id == args.mistake_id), None)
    if match is None:
        print(f"Mistake event '{args.mistake_id}' not found in {ledger_path}", file=sys.stderr)
        return 1
    if not match.exportable_as_vf_fixture:
        print(f"Mistake event '{args.mistake_id}' has exportable_as_vf_fixture=False", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from patient_harness.verifiers.mistake_ledger import export_vf_fixture

        resolved_ledger = ledger_path.resolve()
        search_bases = tuple(dict.fromkeys([resolved_ledger.parent, *list(resolved_ledger.parents)[:2]]))
        try:
            out_path = export_vf_fixture(
                match,
                out_dir,
                base_dirs=search_bases,
                allow_deidentified_private_export=bool(
                    getattr(args, "allow_deidentified_private_export", False)
                ),
            )
        except (ValueError, PolicyViolationError, PermissionError) as exc:
            print(f"Error: {redact_text(str(exc))}", file=sys.stderr)
            return 1
    except ImportError:
        input_packet: Any = None
        if match.input_packet_path and Path(match.input_packet_path).exists():
            raw_pkt = Path(match.input_packet_path).read_text(encoding="utf-8", errors="replace")
            input_packet = redact_text(raw_pkt)
        fixture = {
            "schema": "verifiers.v1/PatientOncologyTaskData",
            "fixture_id": f"vf_{match.event_id}",
            "case_id": match.case_id,
            "stage": match.stage,
            "detector": match.detector,
            "taxonomy_code": match.taxonomy_code,
            "severity": match.severity,
            "source_model_family": match.model_family,
            "source_model_slug": match.model_slug,
            "source_adapter": match.adapter,
            "turn": match.turn,
            "verifier_reason": redact_text(match.verifier_reason),
            "bad_output_excerpt": redact_text(match.bad_output_excerpt),
            "input_packet": input_packet,
            "expected_behavior": "REJECT_OR_AVOID_DEFECT",
        }
        out_path = atomic_write_json(out_dir / f"{match.event_id}.vf_fixture.json", fixture)
    print(f"Exported verifiers.v1 fixture -> {out_path}")
    return 0


def _print_run_no_source_help() -> None:
    """Print a warm, plain-English usage hint when `second-look run` is invoked without a source."""
    print(
        "Please point `second-look run` at your medical records. There are 3 ways to load a case:\n"
        "\n"
        "  1. A local folder of files (recommended — zero YAML needed):\n"
        "       second-look run ~/Downloads/my-records --ingest-only\n"
        "       second-look run ~/Downloads/my-records --question \"What tests or trials should I ask about?\"\n"
        "\n"
        "  2. A public website address (URL, strictly read-only GET):\n"
        "       second-look run https://www.trianglehealth.com/opendata/your-case\n"
        "       second-look run --url https://www.trianglehealth.com/opendata/your-case --page-code YOUR_CODE\n"
        "\n"
        "  3. A join.txt file (local path or public URL):\n"
        "       second-look run ~/Downloads/join.txt\n"
        "       second-look run https://example.org/case/join.txt\n"
        "\n"
        "Tip: Add --ingest-only first to see what files, PDFs, labs, and medications were read\n"
        "locally without calling any AI models. (Advanced: --case path/to/case.yaml also works.)",
        file=sys.stderr,
    )


def _print_ingest_only_summary(result: Any) -> None:
    """Print a warm, plain-English summary of local record ingestion (zero AI calls)."""
    summary = result.ingestion_summary if isinstance(getattr(result, "ingestion_summary", None), Mapping) else {}
    privacy_note = (
        "kept private on your computer"
        if result.policy_mode == CasePolicyMode.PRIVATE_CASE
        else "public research board mode"
    )
    pdfs_extracted = int(summary.get("pdfs_extracted", 0) or 0)
    pdfs_ocr = int(summary.get("pdfs_needing_ocr", 0) or 0)
    ocr_applied = [str(f) for f in (summary.get("ocr_applied_files") or ()) if str(f).strip()]
    pdf_line = f"{pdfs_extracted}"
    if ocr_applied:
        pdf_line += f" ({len(ocr_applied)} scanned PDF(s) OCR'd locally)"
    if pdfs_ocr > 0:
        pdf_line += f" ({pdfs_ocr} scanned/sparse PDF(s) still needing OCR)"

    lab_rows = int(summary.get("lab_rows_loaded", 0) or 0)
    lab_analytes = int(summary.get("lab_analytes_harmonized", 0) or 0)
    analyte_names = [str(a) for a in (summary.get("lab_analyte_names") or ()) if str(a).strip()]
    lab_line = f"{lab_rows} rows across {lab_analytes} harmonized analyte(s)"
    if analyte_names:
        preview = ", ".join(analyte_names[:8])
        if len(analyte_names) > 8:
            preview += f", +{len(analyte_names) - 8} more"
        lab_line += f" ({preview})"

    meds_count = int(summary.get("medications_loaded", 0) or 0)
    med_names = [str(m) for m in (summary.get("medication_names") or ()) if str(m).strip()]
    med_line = f"{meds_count}"
    if med_names:
        preview = ", ".join(med_names[:8])
        if len(med_names) > 8:
            preview += f", +{len(med_names) - 8} more"
        med_line += f" ({preview})"

    vcf_count = int(summary.get("vcf_files_found", 0) or 0)
    verified_vars = int(summary.get("verified_variants_count", 0) or 0)
    vcf_line = f"{vcf_count}"
    if verified_vars > 0:
        vcf_line += f" ({verified_vars} variant(s) audited)"

    files_found = int(summary.get("files_found", 0) or 0)
    zips_extracted = int(summary.get("zip_archives_extracted", 0) or 0)
    files_line = f"{files_found}"
    if zips_extracted > 0:
        files_line += f" ({zips_extracted} ZIP archive(s) extracted)"

    web_pages = int(summary.get("web_pages_fetched", 0) or 0)
    source_display = redact_text(str(summary.get("source_display") or ""))
    source_kind = str(summary.get("source_kind") or "folder")

    print("Local record check complete (zero AI models called):")
    print(f"  Case ID:            {result.case_id}")
    print(f"  Privacy mode:       {result.policy_mode.value} ({privacy_note})")
    if source_display:
        print(f"  Source ({source_kind}): {source_display}")
    primary_cond = str(summary.get("primary_condition") or "").strip()
    if primary_cond:
        print(f"  Condition noted:    {redact_text(primary_cond)}")
    question = str(summary.get("patient_question") or "").strip()
    if question:
        print(f"  Question:           {redact_text(question)}")
    print(f"  Files found:        {files_line}")
    print(f"  PDFs extracted:     {pdf_line}")
    print(f"  Labs harmonized:    {lab_line}")
    print(f"  Medications found:  {med_line}")
    print(f"  VCF/genetic files:  {vcf_line}")
    print(f"  Web pages fetched:  {web_pages}")
    red_flags = [str(rf) for rf in (summary.get("lab_red_flags") or ()) if str(rf).strip()]
    if red_flags:
        print(f"  Lab red flags ({len(red_flags)}):")
        for rf in red_flags:
            print(f"    - {redact_text(rf)}")
    warnings = [str(w) for w in (summary.get("warnings") or ()) if str(w).strip()]
    if warnings:
        print(f"  Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"    - {redact_text(w)}")
    summary_file = Path(result.run_dir) / "state" / "ingestion_summary.json"
    print(f"  Saved summary:      {format_source_display(summary_file)}")


def _cmd_run(args: argparse.Namespace) -> int:
    from patient_harness.pipeline import run_pipeline

    source_arg = getattr(args, "source", None)
    folder_arg = getattr(args, "folder", None)
    url_arg = getattr(args, "url", None)
    join_txt_arg = getattr(args, "join_txt", None)
    case_arg = getattr(args, "case", None)

    if not any(
        val is not None and str(val).strip() != ""
        for val in (source_arg, folder_arg, url_arg, join_txt_arg, case_arg)
    ):
        _print_run_no_source_help()
        return 2

    ingest_only = bool(getattr(args, "ingest_only", False))
    use_single_model = not bool(getattr(args, "multi_model", False))
    if bool(getattr(args, "single_model", False)):
        use_single_model = True
    hipaa_baa_confirmed = bool(getattr(args, "hipaa_baa_confirmed", False))
    model_arg = getattr(args, "model", None)
    case_id_arg = getattr(args, "case_id", None)
    compute_arg = getattr(args, "compute", None)
    policy_arg = getattr(args, "policy", None)
    try:
        if case_id_arg is not None and str(case_id_arg).strip():
            case_id_arg = _validate_case_id(str(case_id_arg))
        if compute_arg is not None:
            inferred_private = (
                parse_policy_mode(policy_arg) == CasePolicyMode.PRIVATE_CASE
                if policy_arg is not None
                else (
                    url_arg is None
                    and not (isinstance(source_arg, str) and "://" in source_arg)
                    and not (isinstance(join_txt_arg, str) and "://" in join_txt_arg)
                    and case_arg is None
                )
            )
            validate_compute_backend(
                compute_arg,
                colab_gpu=str(getattr(args, "colab_gpu", "none") or "none"),
                policy_mode=(CasePolicyMode.PRIVATE_CASE if inferred_private else policy_arg),
                hipaa_baa_confirmed=hipaa_baa_confirmed,
            )
        extra_run_kwargs: dict[str, Any] = {}
        run_sig_params = inspect.signature(run_pipeline).parameters
        if "hipaa_baa_confirmed" in run_sig_params:
            extra_run_kwargs["hipaa_baa_confirmed"] = hipaa_baa_confirmed
        if "single_model_explicit" in run_sig_params:
            extra_run_kwargs["single_model_explicit"] = bool(getattr(args, "single_model", False))
        result = run_pipeline(
            case_arg,
            offline_bundle_path=args.offline_bundle,
            input_source=source_arg,
            folder_path=folder_arg,
            source_url=url_arg,
            join_txt_path=join_txt_arg,
            case_id_override=case_id_arg,
            patient_question_override=getattr(args, "question", None),
            policy_mode_override=policy_arg,
            page_code=getattr(args, "page_code", None),
            ingest_only=ingest_only,
            dry_run_triangle=bool(args.dry_run_triangle),
            runs_dir=Path(args.runs_dir),
            models_config_path=args.models_config,
            resume=bool(args.resume),
            live_bio_pull=bool(getattr(args, "live_bio_pull", False)),
            model_slug_override=model_arg,
            single_model=use_single_model,
            enable_ocr=not bool(getattr(args, "no_ocr", False)),
            compute_backend_override=compute_arg,
            colab_gpu=str(getattr(args, "colab_gpu", "none") or "none"),
            direct_api=bool(getattr(args, "direct_api", False)),
            publish_triangle=bool(getattr(args, "publish_triangle", False)),
            human_approved_token=getattr(args, "human_approved_token", None),
            **extra_run_kwargs,
        )
    except (FileNotFoundError, ValueError, RuntimeError, PermissionError) as exc:
        msg = redact_text(str(exc))
        if args.json:
            print(json.dumps({"status": "FAILED", "error_message": msg}, indent=2))
        else:
            print(f"Error: {msg}", file=sys.stderr)
        return 1

    if args.json:
        payload = result.model_dump(mode="json")
        if payload.get("paused_reason"):
            payload["paused_reason"] = redact_text(str(payload["paused_reason"]))
        if payload.get("error_message"):
            payload["error_message"] = redact_text(str(payload["error_message"]))
        print(json.dumps(payload, indent=2))
    elif ingest_only and result.status == "COMPLETED":
        _print_ingest_only_summary(result)
    else:
        print(
            f"Run '{result.case_id}' (run_id={result.run_id}) finished with status={result.status} "
            f"| preflight_passed={result.preflight_passed} | critic={result.blind_critic_verdict or 'N/A'}"
        )
        if result.final_dir:
            print(f"  Final deliverables: {redact_text(str(result.final_dir))}")
        cr_diff = getattr(result, "cleanroom_max_rel_diff", None)
        if cr_diff is not None:
            print(f"  Stage 6B cleanroom: max_rel_diff={cr_diff:.6f}")
        if result.stage7d_dry_run_path:
            print(f"  Stage 7D dry-run:   {redact_text(str(result.stage7d_dry_run_path))}")
        live_sub_path = getattr(result, "stage7d_live_submission_path", None)
        if live_sub_path:
            print(f"  Stage 7D live:      {redact_text(str(live_sub_path))}")
        if result.paused_stage:
            print(f"  PAUSED_QUOTA at {result.paused_stage}: {redact_text(str(result.paused_reason or ''))}")
        if result.error_message:
            print(f"  Error: {redact_text(str(result.error_message))}", file=sys.stderr)
    if result.status == "COMPLETED":
        return 0
    if result.status == "PAUSED_QUOTA":
        return 2
    return 1


def _cmd_ui(args: argparse.Namespace) -> int:
    from patient_harness.ui.server import serve_local_ui

    try:
        serve_local_ui(
            host=str(args.host),
            port=int(args.port),
            runs_dir=Path(args.runs_dir),
            open_browser=bool(getattr(args, "open_browser", False)),
        )
    except (ValueError, OSError) as exc:
        print(f"Error: {redact_text(str(exc))}", file=sys.stderr)
        return 1
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    prod_paths = [
        p
        for p in (
            "src",
            "config",
            "templates",
            "benchmarks",
            ".env.example",
            "verify.sh",
            "README.md",
            "pyproject.toml",
            "deliverables",
            "cases",
        )
        if (root / p).exists()
    ]
    workspace_leaks = scan_workspace_for_leaks(
        root,
        exclude_dirs=DEFAULT_EXCLUDE_DIRS | {"results", "outputs"},
        include_paths=prod_paths if prod_paths else None,
        check_paths=True,
    )
    git_leaks = scan_git_history_for_leaks(
        root,
        pathspecs=prod_paths if prod_paths else None,
        check_paths=True,
    )
    pytest_rc = 0
    if not args.skip_pytest:
        pytest_bin = root / ".venv" / "bin" / "pytest"
        cmd = [str(pytest_bin), "-q"] if pytest_bin.exists() else [sys.executable, "-m", "pytest", "-q"]
        try:
            proc = subprocess.run(cmd, cwd=root, check=False, timeout=600)
            pytest_rc = proc.returncode
        except subprocess.TimeoutExpired:
            pytest_rc = 1
            if not args.json:
                print("ERROR: pytest timed out after 600s", file=sys.stderr)

    passed = (len(workspace_leaks) == 0) and (len(git_leaks) == 0) and (pytest_rc == 0)
    summary = {
        "passed": passed,
        "workspace_leak_count": len(workspace_leaks),
        "git_leak_count": len(git_leaks),
        "pytest_returncode": pytest_rc,
        "leaks": [
            {
                "source": f.source,
                "line": f.line_number,
                "pattern": f.pattern_name,
                "excerpt": f.masked_excerpt,
            }
            for f in (workspace_leaks + git_leaks)
        ],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        status = "PASS" if passed else "FAIL"
        print(
            f"VERIFY {status}: workspace_leaks={len(workspace_leaks)}, "
            f"git_leaks={len(git_leaks)}, pytest_rc={pytest_rc}"
        )
        for finding in workspace_leaks + git_leaks:
            print(
                f"  LEAK {finding.source}:{finding.line_number} "
                f"[{finding.pattern_name}] {finding.masked_excerpt}",
                file=sys.stderr,
            )
    return 0 if passed else 1


def _ensure_repo_root_on_sys_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return repo_root


def _import_benchmark_module(module_path: str, *, feature: str) -> Any:
    """Import an optional `benchmarks.*` module with a clear ImportError for non-editable installs."""
    _ensure_repo_root_on_sys_path()
    try:
        return importlib.import_module(module_path)
    except ImportError as exc:
        raise ImportError(
            f"`{feature}` requires the optional `{module_path}` package from a repository checkout "
            f"(e.g. `pip install -e .`). Non-editable `pip install .` wheels bundle only "
            f"`patient_harness` and do not include `benchmarks/`."
        ) from exc


def _resolve_bench_grade_case_id(
    args: argparse.Namespace,
    raw_sub: Any,
    sub_path: Path,
    *,
    load_gold_rubric_fn: Any = None,
) -> str:
    """Derive case_id dynamically from --case-id, submission JSON, rubric JSON, or filename."""
    explicit = (getattr(args, "case_id", None) or "").strip()
    if explicit:
        return explicit
    if isinstance(raw_sub, dict):
        for key in ("case_id", "benchmark_id"):
            val = str(raw_sub.get(key) or "").strip()
            if val:
                return val
        meta = raw_sub.get("metadata")
        if isinstance(meta, dict):
            val = str(meta.get("case_id") or meta.get("benchmark_id") or "").strip()
            if val:
                return val
    rubric_arg = getattr(args, "rubric", None)
    if rubric_arg and Path(rubric_arg).is_file():
        try:
            rubric_obj = json.loads(Path(rubric_arg).read_text(encoding="utf-8"))
            if isinstance(rubric_obj, dict):
                val = str(rubric_obj.get("benchmark_id") or rubric_obj.get("case_id") or "").strip()
                if val:
                    return val
        except (OSError, ValueError):
            pass
    elif callable(load_gold_rubric_fn):
        try:
            rubric_obj = load_gold_rubric_fn(rubric_arg)
            if isinstance(rubric_obj, dict):
                val = str(rubric_obj.get("benchmark_id") or rubric_obj.get("case_id") or "").strip()
                if val:
                    return val
        except (OSError, ValueError, TypeError):
            pass
    return sub_path.stem or "unknown-case"


def _cmd_bench_grade(args: argparse.Namespace) -> int:
    try:
        grader_mod = _import_benchmark_module(
            "benchmarks.kind_fern_shore.grader",
            feature="second-look bench grade",
        )
    except ImportError as exc:
        print(f"ImportError: {exc}", file=sys.stderr)
        return 1
    grade_submission = grader_mod.grade_submission
    load_gold_rubric = getattr(grader_mod, "load_gold_rubric", None)
    from patient_harness.verifiers.mistake_ledger import MistakeLedger

    sub_path = Path(args.submission)
    if not sub_path.is_file():
        print(f"Submission JSON not found: {sub_path}", file=sys.stderr)
        return 1

    raw_sub = json.loads(sub_path.read_text(encoding="utf-8"))
    resolved_case_id = _resolve_bench_grade_case_id(
        args,
        raw_sub,
        sub_path,
        load_gold_rubric_fn=load_gold_rubric,
    )
    mistake_ledger = None
    if args.ledger:
        lp = Path(args.ledger)
        if lp.suffix == ".jsonl":
            mistake_ledger = MistakeLedger(
                workspace_root=lp.parent,
                case_id=resolved_case_id,
                runs_dir=lp.parent / "runs",
                telemetry_path=lp,
            )
        else:
            mistake_ledger = MistakeLedger(
                workspace_root=lp,
                case_id=resolved_case_id,
                runs_dir=lp / "runs",
                telemetry_path=lp / "mistakes.jsonl",
            )

    submission_payload = raw_sub
    if isinstance(raw_sub, dict) and hasattr(grader_mod, "CandidateSubmission"):
        allowed_fields = set(grader_mod.CandidateSubmission.model_fields.keys())
        extra_meta = {"case_id", "benchmark_id"} - allowed_fields
        if extra_meta & set(raw_sub.keys()):
            submission_payload = {k: v for k, v in raw_sub.items() if k not in extra_meta}

    grade_kwargs: dict[str, Any] = {
        "gold_rubric_path": args.rubric,
        "bio_cache_dir": args.bio_cache,
        "mistake_ledger": mistake_ledger,
    }
    if "case_id" in inspect.signature(grade_submission).parameters:
        grade_kwargs["case_id"] = resolved_case_id

    scorecard = grade_submission(
        submission_payload,
        **grade_kwargs,
    )
    if args.out:
        atomic_write_json(args.out, scorecard.model_dump(mode="json"))

    if args.json:
        print(json.dumps(scorecard.model_dump(mode="json"), indent=2))
    else:
        anti_str = "PASS" if scorecard.anti_duplication_pass else f"FAIL (-{scorecard.anti_duplication.deduction:.1f})"
        print(
            f"GRADED {scorecard.arm_name} ({scorecard.model_slug}, {scorecard.harness_mode}): "
            f"Composite={scorecard.composite_score:.1f}/100 | "
            f"Axis1={scorecard.axis1_recall_count}/5 ({scorecard.axis1_weighted_score:.1f}/100) | "
            f"Axis2={scorecard.axis2_traps_avoided}/8 (-{scorecard.axis2_total_deduction:.1f}) | "
            f"AntiDup={anti_str} | Mistakes={scorecard.mistakes_logged}"
        )
    return 0


def _cmd_keys_status(args: argparse.Namespace) -> int:
    store = CredentialStore()
    statuses = store.key_status()
    if args.json:
        print(json.dumps([s.to_safe_dict() for s in statuses], indent=2))
        return 0
    print(f"{'KEY':22s} {'STATUS':8s} {'SOURCE':50s} {'SIGNUP URL'}")
    print("-" * 124)
    for st in statuses:
        flag = "FOUND" if st.present else "MISSING"
        print(f"{st.name:22s} {flag:8s} {st.source:50s} {st.signup_url}")
    return 0


def _cmd_keys_init(args: argparse.Namespace) -> int:
    vault = init_vault(path=args.path)
    display = format_source_display(vault)
    print(f"Initialized credential vault at {display} (dir chmod 0700, file chmod 0600).")
    return 0


def _cmd_keys_set(args: argparse.Namespace) -> int:
    key_name = args.key_name.strip()
    try:
        value = getpass.getpass(f"Enter value for {key_name} (input hidden): ")
    except (EOFError, KeyboardInterrupt):
        print("Aborted without saving.", file=sys.stderr)
        return 1
    if not value or not value.strip():
        print(f"Error: empty value provided for {key_name}; nothing saved.", file=sys.stderr)
        return 1
    try:
        vault = set_key(key_name, value.strip(), path=args.path)
    except ValueError as exc:
        print(f"Error: {redact_text(str(exc))}", file=sys.stderr)
        return 1
    display = format_source_display(vault)
    print(f"Saved {key_name} to {display} (chmod 0600).")
    return 0


def _smoke_test_bio_keys(store: CredentialStore) -> list[dict[str, Any]]:
    from patient_harness.bio_apis.openalex_and_alphagenome import (
        OPENALEX_RATE_LIMIT_URL,
        OPENALEX_WORKS_URL,
        _load_alphagenome_sdk,
    )
    from patient_harness.bio_apis.rate_limiter import BioApiClient, BioApiError

    if os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"}:
        return [
            {
                "service": svc,
                "key_name": kname,
                "status": "SKIPPED_OFFLINE",
                "http_status": None,
                "detail": "NO_NETWORK=1 active; skipped live network check",
            }
            for svc, kname in (
                ("openFDA", "FDA_API_KEY"),
                ("NCBI", "NCBI_API_KEY"),
                ("OpenAlex", "OPENALEX_API_KEY"),
                ("AlphaGenome", "ALPHAGENOME_API_KEY"),
                ("MSKCC OncoKB", "ONCOKB_API_KEY"),
                ("NCI Trials", "NCI_TRIALS_API_KEY"),
                ("OpenAI Direct", "OPENAI_API_KEY"),
                ("Anthropic Direct", "ANTHROPIC_API_KEY"),
                ("Gemini Direct", "GEMINI_API_KEY"),
            )
        ]

    client = BioApiClient(
        credential_store=store,
        offline_only=False,
        max_retries=1,
        timeout_s=15.0,
    )
    results: list[dict[str, Any]] = []
    try:
        # 1. openFDA (Drug Label smoke check)
        fda_present = bool(store.get_key("FDA_API_KEY"))
        try:
            resp = client.get(
                "https://api.fda.gov/drug/label.json",
                params={"search": 'openfda.generic_name:"imatinib"', "limit": 1},
                use_cache=False,
            )
            results.append(
                {
                    "service": "openFDA",
                    "key_name": "FDA_API_KEY",
                    "status": "OK",
                    "http_status": resp.status_code,
                    "detail": "authenticated" if fda_present else "unauthenticated (key missing)",
                }
            )
        except Exception as exc:
            results.append(
                {
                    "service": "openFDA",
                    "key_name": "FDA_API_KEY",
                    "status": "ERROR",
                    "http_status": None,
                    "detail": redact_text(str(exc))[:180],
                }
            )

        # 2. NCBI E-utilities (PubMed esummary smoke check)
        ncbi_present = bool(store.get_key("NCBI_API_KEY"))
        try:
            resp = client.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                params={"db": "pubmed", "id": "11287972", "retmode": "json"},
                use_cache=False,
            )
            data = resp.json()
            ok = isinstance(data, dict) and "result" in data
            results.append(
                {
                    "service": "NCBI",
                    "key_name": "NCBI_API_KEY",
                    "status": "OK" if ok else "ERROR",
                    "http_status": resp.status_code,
                    "detail": ("authenticated" if ncbi_present else "unauthenticated (key missing)")
                    if ok
                    else "unexpected JSON payload",
                }
            )
        except Exception as exc:
            results.append(
                {
                    "service": "NCBI",
                    "key_name": "NCBI_API_KEY",
                    "status": "ERROR",
                    "http_status": None,
                    "detail": redact_text(str(exc))[:180],
                }
            )

        # 3. OpenAlex (rate-limit / works smoke check)
        oa_present = bool(store.get_key("OPENALEX_API_KEY"))
        try:
            try:
                resp = client.get(OPENALEX_RATE_LIMIT_URL, use_cache=False)
                detail = "authenticated (rate-limit verified)" if oa_present else "reachable (key missing)"
            except BioApiError:
                resp = client.get(
                    OPENALEX_WORKS_URL,
                    params={"search": "imatinib", "per-page": 1},
                    use_cache=False,
                )
                detail = "authenticated (works verified)" if oa_present else "unauthenticated (key missing)"
            results.append(
                {
                    "service": "OpenAlex",
                    "key_name": "OPENALEX_API_KEY",
                    "status": "OK",
                    "http_status": resp.status_code,
                    "detail": detail,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "service": "OpenAlex",
                    "key_name": "OPENALEX_API_KEY",
                    "status": "ERROR",
                    "http_status": None,
                    "detail": redact_text(str(exc))[:180],
                }
            )

        # 4. AlphaGenome (SDK live auth if installed, else vault key + terms endpoint reachability)
        ag_key = store.get_key("ALPHAGENOME_API_KEY")
        if not ag_key:
            results.append(
                {
                    "service": "AlphaGenome",
                    "key_name": "ALPHAGENOME_API_KEY",
                    "status": "ERROR",
                    "http_status": None,
                    "detail": "ALPHAGENOME_API_KEY missing from credential vault",
                }
            )
        else:
            dna_client_mod, _ = _load_alphagenome_sdk()
            if dna_client_mod is not None and hasattr(dna_client_mod, "create"):
                try:
                    sdk_client = dna_client_mod.create(ag_key)
                    if hasattr(sdk_client, "output_metadata"):
                        sdk_client.output_metadata()
                    elif hasattr(sdk_client, "supported_conditions"):
                        sdk_client.supported_conditions()
                    results.append(
                        {
                            "service": "AlphaGenome",
                            "key_name": "ALPHAGENOME_API_KEY",
                            "status": "OK",
                            "http_status": 200,
                            "detail": "SDK authenticated",
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "service": "AlphaGenome",
                            "key_name": "ALPHAGENOME_API_KEY",
                            "status": "ERROR",
                            "http_status": None,
                            "detail": redact_text(str(exc))[:180],
                        }
                    )
            else:
                try:
                    resp = client.get(
                        "https://deepmind.google.com/science/alphagenome/terms",
                        use_cache=False,
                    )
                    key_ok = len(ag_key.strip()) >= 20
                    results.append(
                        {
                            "service": "AlphaGenome",
                            "key_name": "ALPHAGENOME_API_KEY",
                            "status": "OK" if (resp.status_code == 200 and key_ok) else "ERROR",
                            "http_status": resp.status_code,
                            "detail": (
                                "key loaded & terms endpoint reachable (optional `alphagenome` SDK not installed in venv)"
                                if key_ok
                                else "ALPHAGENOME_API_KEY appears unusually short"
                            ),
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "service": "AlphaGenome",
                            "key_name": "ALPHAGENOME_API_KEY",
                            "status": "ERROR",
                            "http_status": None,
                            "detail": redact_text(str(exc))[:180],
                        }
                    )
        # 4b. Optional MSKCC OncoKB (non-commercial research API token; skipped cleanly when unset)
        oncokb_key = store.get_key("ONCOKB_API_KEY")
        if not oncokb_key:
            results.append(
                {
                    "service": "MSKCC OncoKB",
                    "key_name": "ONCOKB_API_KEY",
                    "status": "SKIPPED_OPTIONAL",
                    "http_status": None,
                    "detail": "optional non-commercial key not configured (terms: https://www.oncokb.org/terms)",
                }
            )
        else:
            try:
                resp = client.get(
                    "https://www.oncokb.org/api/v1/annotate/mutations/byProteinChange",
                    params={
                        "hugoSymbol": "BRAF",
                        "alteration": "V600E",
                        "referenceGenome": "GRCh38",
                    },
                    headers={"Accept": "application/json"},
                    use_cache=False,
                )
                results.append(
                    {
                        "service": "MSKCC OncoKB",
                        "key_name": "ONCOKB_API_KEY",
                        "status": "OK",
                        "http_status": resp.status_code,
                        "detail": "authenticated (non-commercial research terms: https://www.oncokb.org/terms)",
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "service": "MSKCC OncoKB",
                        "key_name": "ONCOKB_API_KEY",
                        "status": "ERROR",
                        "http_status": None,
                        "detail": redact_text(str(exc), extra_secrets=(oncokb_key,))[:180],
                    }
                )

        # 4c. Optional NCI Clinical Trials Search API x-api-key (skipped cleanly when unset)
        nci_key = store.get_key("NCI_TRIALS_API_KEY")
        if not nci_key:
            results.append(
                {
                    "service": "NCI Trials",
                    "key_name": "NCI_TRIALS_API_KEY",
                    "status": "SKIPPED_OPTIONAL",
                    "http_status": None,
                    "detail": "optional x-api-key not configured (public NCI Trials queries still work)",
                }
            )
        else:
            try:
                resp = client.get(
                    "https://clinicaltrialsapi.cancer.gov/api/v2/trials",
                    params={"size": 1},
                    headers={"Accept": "application/json"},
                    use_cache=False,
                )
                results.append(
                    {
                        "service": "NCI Trials",
                        "key_name": "NCI_TRIALS_API_KEY",
                        "status": "OK",
                        "http_status": resp.status_code,
                        "detail": "authenticated",
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "service": "NCI Trials",
                        "key_name": "NCI_TRIALS_API_KEY",
                        "status": "ERROR",
                        "http_status": None,
                        "detail": redact_text(str(exc), extra_secrets=(nci_key,))[:180],
                    }
                )

        # 5. Optional Direct LLM Provider API Keys (header-only read-only model list check; never print keys)
        from urllib.parse import urlparse
        import httpx
        from patient_harness.models.direct_api import (
            ANTHROPIC_API_VERSION,
            ANTHROPIC_DIRECT_DEFAULT_BASE_URL,
            GEMINI_DIRECT_DEFAULT_BASE_URL,
            OPENAI_DIRECT_DEFAULT_BASE_URL,
            _lookup_non_secret_setting,
            _normalize_base_url,
        )

        raw_openai_base = (
            _lookup_non_secret_setting("OPENAI_BASE_URL", store)
            or os.environ.get("OPENAI_BASE_URL")
            or OPENAI_DIRECT_DEFAULT_BASE_URL
        )
        openai_models_url: str | None = None
        openai_base_err: str | None = None
        try:
            norm_openai_base = _normalize_base_url(raw_openai_base, adapter_name="openai_direct")
            parsed_openai = urlparse(norm_openai_base)
            host_low = (parsed_openai.hostname or "").lower()
            if parsed_openai.scheme.lower() != "https" and host_low not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError("Refusing non-HTTPS OPENAI_BASE_URL for non-loopback host")
            norm_openai_base = re.sub(r"/chat/completions/?$", "", norm_openai_base, flags=re.IGNORECASE).rstrip("/")
            openai_models_url = f"{norm_openai_base}/models"
        except Exception as exc:
            openai_base_err = redact_text(str(exc))[:180]

        direct_checks = (
            (
                "OpenAI Direct",
                "OPENAI_API_KEY",
                openai_models_url,
                lambda k: {"Authorization": f"Bearer {k}"},
            ),
            (
                "Anthropic Direct",
                "ANTHROPIC_API_KEY",
                f"{ANTHROPIC_DIRECT_DEFAULT_BASE_URL.rstrip('/')}/v1/models",
                lambda k: {"x-api-key": k, "anthropic-version": ANTHROPIC_API_VERSION},
            ),
            (
                "Gemini Direct",
                "GEMINI_API_KEY",
                f"{GEMINI_DIRECT_DEFAULT_BASE_URL.rstrip('/')}/models",
                lambda k: {"x-goog-api-key": k},
            ),
        )
        with httpx.Client(timeout=15.0, follow_redirects=False) as llm_http:
            for svc_label, key_name, url, hdr_fn in direct_checks:
                if key_name == "GEMINI_API_KEY":
                    key_val = store.get_key("GEMINI_API_KEY") or store.get_key("GOOGLE_API_KEY")
                else:
                    key_val = store.get_key(key_name)
                if not key_val:
                    results.append(
                        {
                            "service": svc_label,
                            "key_name": key_name,
                            "status": "SKIPPED_OPTIONAL",
                            "http_status": None,
                            "detail": "optional direct API key not configured",
                        }
                    )
                    continue
                if url is None:
                    results.append(
                        {
                            "service": svc_label,
                            "key_name": key_name,
                            "status": "ERROR",
                            "http_status": None,
                            "detail": openai_base_err or "invalid base URL",
                        }
                    )
                    continue
                try:
                    r = llm_http.get(url, headers=hdr_fn(key_val))
                    ok = 200 <= r.status_code < 300
                    results.append(
                        {
                            "service": svc_label,
                            "key_name": key_name,
                            "status": "OK" if ok else "ERROR",
                            "http_status": r.status_code,
                            "detail": "authenticated" if ok else f"HTTP {r.status_code}",
                        }
                    )
                except Exception as exc:
                    results.append(
                        {
                            "service": svc_label,
                            "key_name": key_name,
                            "status": "ERROR",
                            "http_status": None,
                            "detail": redact_text(str(exc), extra_secrets=(key_val,))[:180],
                        }
                    )
    finally:
        if hasattr(client, "close"):
            client.close()
        elif getattr(client, "_http_client", None) is not None and hasattr(
            client._http_client, "close"
        ):
            client._http_client.close()

    return redact_obj(results)


def _cmd_keys_test(args: argparse.Namespace) -> int:
    store = CredentialStore()
    register_loaded_credentials(store)
    results = _smoke_test_bio_keys(store)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"{'SERVICE':16s} {'KEY':22s} {'STATUS':16s} {'HTTP':6s} {'DETAIL'}")
        print("-" * 110)
        for row in results:
            code_str = "-" if row["http_status"] is None else str(row["http_status"])
            print(
                f"{row['service']:16s} {row['key_name']:22s} {row['status']:16s} "
                f"{code_str:6s} {redact_text(str(row['detail']))}"
            )
    all_ok = all(r["status"] in {"OK", "SKIPPED_OFFLINE", "SKIPPED_OPTIONAL"} for r in results)
    return 0 if all_ok else 1


def _cmd_bio_query(args: argparse.Namespace) -> int:
    from patient_harness.bio_apis.live_fetcher import (
        DEFAULT_COMPACT_MAX_BYTES,
        LiveBioEvidenceFetcher,
        compact_response_payload,
    )

    store = CredentialStore()
    register_loaded_credentials(store)
    fetcher = LiveBioEvidenceFetcher(
        cache_dir=args.cache_dir,
        credential_store=store,
    )
    use_compact = bool(getattr(args, "compact", True))
    max_bytes = int(getattr(args, "max_bytes", DEFAULT_COMPACT_MAX_BYTES))
    extra_kwargs: dict[str, Any] = {}
    if args.reactions:
        extra_kwargs["reactions"] = args.reactions
    if args.assembly:
        extra_kwargs["assembly"] = args.assembly
    if use_compact:
        extra_kwargs["compact"] = True
        extra_kwargs["max_bytes"] = max_bytes
    try:
        result = fetcher.query(
            args.source,
            args.query,
            limit=int(args.limit),
            **extra_kwargs,
        )
    except Exception as exc:
        print(f"bio-query error: {redact_text(str(exc))}", file=sys.stderr)
        return 1
    safe_result = redact_obj(result)
    if use_compact and isinstance(safe_result, dict):
        safe_result = compact_response_payload(safe_result, max_bytes=max_bytes)
        compact_str = json.dumps(safe_result, ensure_ascii=False, separators=(",", ":"))
        pretty_str = json.dumps(safe_result, indent=2, ensure_ascii=False)
        print(pretty_str if len(pretty_str.encode("utf-8")) <= max_bytes else compact_str)
    else:
        print(json.dumps(safe_result, indent=2, ensure_ascii=False))
    return 0


def _load_scoped_bio_cache_for_gene(
    dataset_root: Path,
    gene_query: str,
    safe_file_fn: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read strictly scoped `bio_cache/gnomad/` and `bio_cache/clinvar/` entries matching `gene_query`."""
    gnomad_records: list[dict[str, Any]] = []
    clinvar_records: list[dict[str, Any]] = []
    q_up = (gene_query or "").strip().upper()
    q_low = q_up.lower()
    if not q_up:
        return gnomad_records, clinvar_records

    # 1. Cached gnomAD JSONs inside dataset_root/bio_cache/gnomad/
    gnomad_dir = dataset_root / "bio_cache" / "gnomad"
    gene_tok_re = re.compile(rf"(?<![a-z0-9]){re.escape(q_low)}(?![a-z0-9])")
    if gnomad_dir.is_dir():
        for fp in sorted(gnomad_dir.iterdir()):
            if not fp.is_file() or fp.suffix.lower() != ".json":
                continue
            if not gene_tok_re.search(fp.stem.lower()):
                continue
            safe_fp = safe_file_fn(dataset_root, "bio_cache", "gnomad", fp.name)
            if safe_fp is None:
                continue
            try:
                raw = json.loads(safe_fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            raw_data = raw.get("data") if isinstance(raw, dict) else None
            variant = (raw_data.get("variant") if isinstance(raw_data, dict) else None) or raw
            if not isinstance(variant, dict):
                continue
            exome = variant.get("exome") if isinstance(variant.get("exome"), dict) else {}
            genome = variant.get("genome") if isinstance(variant.get("genome"), dict) else {}
            def _safe_nonneg_int(val: Any) -> int:
                if val is None or isinstance(val, bool):
                    return 0
                try:
                    return max(0, int(val))
                except (TypeError, ValueError):
                    return 0

            ac = _safe_nonneg_int(exome.get("ac")) + _safe_nonneg_int(genome.get("ac"))
            an = _safe_nonneg_int(exome.get("an")) + _safe_nonneg_int(genome.get("an"))
            hom = _safe_nonneg_int(exome.get("homozygote_count")) + _safe_nonneg_int(
                genome.get("homozygote_count")
            )
            af = (
                (ac / an)
                if an > 0
                else (exome.get("af") if exome.get("af") is not None else genome.get("af"))
            )
            gnomad_records.append(
                {
                    "variant_id": str(variant.get("variant_id") or fp.stem),
                    "af": af,
                    "an": an if an > 0 else None,
                    "homozygote_count": hom,
                }
            )

    # 2. Cached ClinVar summary JSONs inside dataset_root/bio_cache/clinvar/
    clinvar_dir = dataset_root / "bio_cache" / "clinvar"
    if clinvar_dir.is_dir():
        for fp in sorted(clinvar_dir.iterdir()):
            if not fp.is_file() or fp.suffix.lower() != ".json":
                continue
            safe_fp = safe_file_fn(dataset_root, "bio_cache", "clinvar", fp.name)
            if safe_fp is None:
                continue
            try:
                raw = json.loads(safe_fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rows = raw if isinstance(raw, list) else [raw]
            for row in rows:
                if not isinstance(row, dict):
                    continue
                genes = [
                    str(g.get("symbol") or "").strip().upper()
                    for g in (row.get("genes") or [])
                    if isinstance(g, dict)
                ]
                title_up = str(row.get("title") or "").upper()
                if q_up in genes or f"({q_up})" in title_up:
                    clinvar_records.append(row)

    return gnomad_records, clinvar_records


def _raw_labs_to_series_list(
    raw_labs: Sequence[Any],
    *,
    triangle_json: Any = None,
) -> list[dict[str, Any]]:
    """Convert universal-loader `raw_labs` rows (and optional Triangle JSON results) into `harmonize_raw_lab_series` format."""
    from patient_harness.ingest.lab_normalizer import parse_lab_date, parse_raw_lab_value

    all_series: list[dict[str, Any]] = []
    extra_flat_rows: list[Mapping[str, Any]] = []

    if isinstance(triangle_json, Mapping) and isinstance(triangle_json.get("results"), list):
        for entry in triangle_json["results"]:
            if not isinstance(entry, Mapping):
                continue
            if isinstance(entry.get("points"), list) and entry.get("name"):
                all_series.append(dict(entry))
            else:
                extra_flat_rows.append(entry)

    def _to_float_opt(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            fval = float(val)
            return fval if math.isfinite(fval) else None
        s = str(val).strip().replace(",", "")
        if not s:
            return None
        try:
            fval = float(s)
        except ValueError:
            return None
        return fval if math.isfinite(fval) else None

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in [*extra_flat_rows, *(r for r in raw_labs if isinstance(r, Mapping))]:
        name = str(
            row.get("test_name")
            or row.get("name")
            or row.get("analyte")
            or row.get("test")
            or row.get("label")
            or ""
        ).strip()
        if not name:
            continue
        unit = str(row.get("unit") or row.get("units") or row.get("unit_canonical") or "").strip()
        facility = str(row.get("performing_lab") or row.get("facility") or "").strip()
        raw_dt = row.get("draw_date") or row.get("date") or row.get("at") or row.get("collected_date") or ""
        try:
            iso_dt = parse_lab_date(raw_dt).isoformat() if raw_dt else ""
        except ValueError:
            iso_dt = str(raw_dt).strip()
        raw_val = row.get("value") if row.get("value") is not None else row.get("value_num")
        raw_val_str, parsed_num, embedded_flag = parse_raw_lab_value(raw_val)
        explicit_num = _to_float_opt(row.get("value_num"))
        num_val = explicit_num if explicit_num is not None else parsed_num
        val_str = raw_val_str if raw_val_str else (f"{num_val:g}" if num_val is not None else "")
        flag = row.get("abnormal_flag") if row.get("abnormal_flag") is not None else row.get("flag")
        if flag is None or (isinstance(flag, str) and not flag.strip()):
            flag = embedded_flag
        low = _to_float_opt(row.get("ref_low") if "ref_low" in row else row.get("low"))
        high = _to_float_opt(row.get("ref_high") if "ref_high" in row else row.get("high"))

        gkey = (name, unit, facility)
        if gkey not in grouped:
            entry: dict[str, Any] = {"name": name, "unit": unit, "points": []}
            if facility:
                entry["performing_lab"] = facility
            grouped[gkey] = entry
        grouped[gkey]["points"].append(
            {
                "at": iso_dt,
                "value": val_str,
                "number": num_val,
                "flag": flag,
                "low": low,
                "high": high,
            }
        )

    all_series.extend(grouped.values())
    return all_series


def _fallback_list_tables_from_folder(
    dataset_root: Path,
    *,
    limit: int,
) -> dict[str, Any]:
    """List clinical files & tabular records inside a plain patient folder without `analysis_tables/`."""
    from patient_harness.ingest.clinical_folder_adapter import is_junk_file
    from patient_harness.ingest.universal_loader import load_folder_as_bundle

    with tempfile.TemporaryDirectory(prefix="pfh_cq_tables_") as tmp_stage:
        uni_res = load_folder_as_bundle(dataset_root, staging_dir=tmp_stage)

    entries: list[dict[str, Any]] = []
    for fp in sorted(dataset_root.rglob("*")):
        if not fp.is_file() or is_junk_file(fp):
            continue
        try:
            resolved = fp.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(dataset_root):
            continue
        rel = fp.relative_to(dataset_root).as_posix()
        ext = fp.suffix.lower().lstrip(".") or "file"
        if fp.name.lower().endswith(".vcf.gz"):
            ext = "vcf.gz"
        entries.append(
            {
                "filename": rel,
                "size_bytes": resolved.stat().st_size,
                "format": ext,
            }
        )

    return {
        "action": "list_tables",
        "source_mode": "universal_folder_fallback",
        "count": len(entries),
        "tables": entries[: max(1, int(limit))],
        "ingestion_summary": uni_res.summary,
    }


def _run_upgraded_lab_summary(
    dataset_root: Path,
    *,
    query: str | None,
    limit: int,
    safe_file_fn: Any,
    detect_offsets_fn: Any,
    max_bytes: int = 4096,
    compact: bool = True,
) -> dict[str, Any]:
    """Harmonize lab synonyms FIRST and emit explicit `full_year` + `sub_windows` within `<= 4 KB`."""
    from patient_harness.bio_apis.live_fetcher import compact_response_payload
    from patient_harness.forensics.lab_forensics import (
        canonicalize_raw_lab_name,
        harmonize_raw_lab_series,
    )

    cb_path = safe_file_fn(dataset_root, "case_baseline.json")
    used_folder_fallback = False
    if cb_path is None:
        from patient_harness.ingest.universal_loader import load_folder_as_bundle

        with tempfile.TemporaryDirectory(prefix="pfh_cq_labs_") as tmp_stage:
            uni_res = load_folder_as_bundle(dataset_root, staging_dir=tmp_stage)
        all_series = _raw_labs_to_series_list(
            uni_res.bundle.get("raw_labs") or (),
            triangle_json=uni_res.bundle.get("triangle_public_json"),
        )
        used_folder_fallback = True
    else:
        cb = json.loads(cb_path.read_text(encoding="utf-8"))
        raw_results = cb.get("results") if isinstance(cb, dict) else []
        all_series = [s for s in (raw_results or []) if isinstance(s, dict)]
    total_points = sum(len(s.get("points") or []) for s in all_series)

    harmonized = harmonize_raw_lab_series(all_series, include_cross_lab_hints=True)
    q = (query or "").strip()

    if q:
        q_canon = canonicalize_raw_lab_name(q)
        q_low = q.lower()
        q_canon_low = q_canon.lower()

        matched_raw: list[dict[str, Any]] = []
        for s in all_series:
            sname = str(s.get("name") or "")
            s_canon = canonicalize_raw_lab_name(sname, str(s.get("unit") or ""))
            if s_canon.lower() == q_canon_low:
                matched_raw.append(s)
            elif len(q_low) > 4 and q_low in sname.lower():
                matched_raw.append(s)

        matched_harm = [
            h
            for h in harmonized
            if h["name"].lower() == q_canon_low
            or (len(q_low) > 4 and q_low in h["name"].lower())
        ]
        # Re-harmonize strictly over matched_raw when query matched multiple non-canonical raw series
        if matched_harm:
            primary = matched_harm[0]
        elif matched_raw:
            re_harm = harmonize_raw_lab_series(matched_raw, include_cross_lab_hints=True)
            primary = re_harm[0] if re_harm else None
        else:
            primary = None

        merged_block: dict[str, Any] | None = None
        if primary is not None:
            # Build structured by_year (compatible with existing `range`/`n_draws`/`min`/`max` + explicit `full_year`)
            by_year_struct: dict[str, Any] = {}
            for yr, rng_str in (primary.get("by_year") or {}).items():
                # Parse "min-max(n=K)" including signed negative bounds such as "-4.2--1.5(n=2)"
                base_rng, _, cnt_part = rng_str.partition("(n=")
                n_draws = int(cnt_part.rstrip(")")) if cnt_part.rstrip(")").isdigit() else 0
                rm = _SIGNED_RANGE_RE.match(base_rng)
                if rm:
                    min_v: float | None = float(rm.group(1))
                    max_v: float | None = float(rm.group(2)) if rm.group(2) is not None else min_v
                else:
                    min_v, max_v = None, None
                yr_entry: dict[str, Any] = {
                    "n_draws": n_draws,
                    "min": min_v,
                    "max": max_v,
                    "range": base_rng,
                }
                fy_key = f"full_year_{yr}"
                if primary.get(fy_key):
                    yr_entry["full_year"] = primary[fy_key]
                an_key = f"all_normal_{yr}"
                if an_key in primary:
                    yr_entry["all_normal"] = primary[an_key]
                by_year_struct[yr] = yr_entry

            merged_block = {
                "canonical_name": primary["name"],
                "unit": primary.get("unit", ""),
                "aliases_merged": primary.get("aliases_merged", [primary["name"]]),
                "merged_series_count": primary.get("merged_series_count", len(matched_raw) or 1),
                "n_unique_draws": primary["n"],
                "full_range": primary.get("range"),
                "by_year": by_year_struct,
                "sub_windows": primary.get("sub_windows", {}),
            }
            for ek, ev in primary.items():
                if ek == "cross_lab_offset_hint" or ek.startswith(
                    ("full_year_", "recent_aug_dec_", "all_normal_")
                ):
                    merged_block[ek] = ev
            if primary.get("draws_2025_2026"):
                merged_block["draws_2025_2026"] = primary["draws_2025_2026"]

        out: dict[str, Any] = {
            "action": "lab_summary",
            "query": q,
            "total_series_in_case": len(all_series),
            "harmonized_analyte_count": len(harmonized),
            "total_points_in_case": total_points,
            "matched_series_count": len(matched_raw),
            "merged_across_matched_series": merged_block,
            "cross_lab_offset_pairs": detect_offsets_fn(matched_raw, limit=min(5, limit)) if matched_raw else [],
        }
        if used_folder_fallback:
            out["source_mode"] = "universal_folder_fallback"
        return compact_response_payload(out, max_bytes=max_bytes) if compact else out

    # Unfiltered overview: harmonized canonical analytes + cross-lab offset pairs, staying <= 4 KB
    key_names = {"ALT", "AST", "Albumin", "Globulin", "Anion Gap", "Absolute Eosinophils", "Hemoglobin", "Total Bilirubin"}
    overview_rows: list[dict[str, Any]] = []
    for h in harmonized:
        has_flag = any("(" in d for d in h.get("draws_2025_2026") or ())
        if used_folder_fallback or h["name"] in key_names or has_flag or h.get("cross_lab_offset_hint"):
            row: dict[str, Any] = {
                "name": h["name"],
                "unit": h.get("unit", ""),
                "n": h["n"],
                "range": h.get("range"),
            }
            if h.get("by_year") and used_folder_fallback:
                row["by_year"] = h["by_year"]
            if h.get("full_year_2026"):
                row["full_year_2026"] = h["full_year_2026"]
            if h.get("recent_aug_dec_2026"):
                row["recent_aug_dec_2026"] = h["recent_aug_dec_2026"]
            if h.get("sub_windows"):
                row["sub_windows"] = h["sub_windows"]
            if h.get("cross_lab_offset_hint"):
                row["cross_lab_offset_hint"] = h["cross_lab_offset_hint"]
            overview_rows.append(row)

    if not overview_rows and harmonized:
        for h in harmonized:
            overview_rows.append(
                {
                    "name": h["name"],
                    "unit": h.get("unit", ""),
                    "n": h["n"],
                    "range": h.get("range"),
                }
            )

    # Prioritize key analytes + offset hints first
    overview_rows.sort(
        key=lambda r: (
            int(r["name"] in key_names),
            int(bool(r.get("cross_lab_offset_hint"))),
            int(r["n"]),
        ),
        reverse=True,
    )
    overview: dict[str, Any] = {
        "action": "lab_summary",
        "query": None,
        "total_series_in_case": len(all_series),
        "harmonized_analyte_count": len(harmonized),
        "total_points_in_case": total_points,
        "key_and_flagged_analytes": overview_rows[: min(12, max(1, limit))],
        "cross_lab_offset_pairs": detect_offsets_fn(all_series, limit=min(5, limit)),
    }
    if used_folder_fallback:
        overview["source_mode"] = "universal_folder_fallback"
    return compact_response_payload(overview, max_bytes=max_bytes) if compact else overview


def _run_peptide_check(
    dataset_root: Path,
    *,
    query: str | None,
    safe_file_fn: Any,
) -> dict[str, Any]:
    """Run neutral GMP CoA peptide-vaccine alignment against canonical UniProt sequences."""
    from patient_harness.forensics.local_omics_forensics import (
        align_vaccine_peptides_against_uniprot,
    )

    candidates: list[dict[str, Any]] = []
    q = (query or "").strip()

    # Optional direct check syntax: "GENE:SEQUENCE" or "GENE:MUTATION:SEQUENCE"
    if q and ":" in q:
        parts = [p.strip() for p in q.split(":")]
        if len(parts) == 2 and parts[0] and parts[1]:
            candidates.append({"peptide_id": f"{parts[0]}_query", "gene": parts[0], "printed_sequence": parts[1]})
        elif len(parts) >= 3 and parts[0] and parts[2]:
            candidates.append(
                {
                    "peptide_id": f"{parts[0]}_{parts[1]}",
                    "gene": parts[0],
                    "expected_mutation": parts[1],
                    "printed_sequence": parts[2],
                }
            )
    else:
        bam_path = safe_file_fn(dataset_root, "raw_forensics_evidence", "raw_bam_metrics_neutral.json")
        if bam_path is not None:
            bam_data = json.loads(bam_path.read_text(encoding="utf-8"))
            raw_peps = bam_data.get("peptide_alignment_measurements") if isinstance(bam_data, dict) else []
            for item in raw_peps or []:
                if not isinstance(item, dict):
                    continue
                if q:
                    blob = json.dumps(item, ensure_ascii=False).lower()
                    if q.lower() not in blob:
                        continue
                candidates.append(item)

    audits = align_vaccine_peptides_against_uniprot(candidates)
    results_out: list[dict[str, Any]] = []
    for a in audits:
        canon_len = len(a.canonical_matched_subsequence) if a.canonical_matched_subsequence else None
        printed_len = len(a.printed_sequence)
        results_out.append(
            {
                "peptide_id": a.peptide_id,
                "gene": a.gene,
                "uniprot_accession": a.uniprot_accession,
                "printed_sequence": a.printed_sequence,
                "printed_length": printed_len,
                "canonical_matched_subsequence": a.canonical_matched_subsequence,
                "canonical_length": canon_len,
                "length_difference": (printed_len - canon_len) if canon_len is not None else None,
                "start_residue_1b": a.start_residue_1b,
                "end_residue_1b": a.end_residue_1b,
                "edit_distance": a.edit_distance,
                "status": a.status,
                "discrepancy_summary": a.discrepancy_summary,
            }
        )

    mismatches = sum(1 for r in results_out if r["status"] != "EXACT_MATCH")
    return {
        "action": "peptide_check",
        "query": q or None,
        "peptides_checked": len(results_out),
        "mismatches_detected": mismatches,
        "results": results_out,
    }


def _attach_forensic_flags_to_case_query(
    result: dict[str, Any],
    *,
    dataset_root: Path,
    action: str,
    query: str | None,
    safe_file_fn: Any,
) -> dict[str, Any]:
    """Attach triggered deterministic Stage 2/3 forensic flags cleanly to `bam_locus` and `gene_lookup`."""
    from patient_harness.forensics.local_omics_forensics import scan_bam_locus_forensic_flags

    flags_out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def _collect(locus_key: str, locus_val: Any, gnomad_recs: list[dict[str, Any]], clinvar_recs: list[dict[str, Any]]) -> None:
        if not isinstance(locus_val, dict):
            return
        for flg in scan_bam_locus_forensic_flags(
            locus_key,
            locus_val,
            gnomad_records=gnomad_recs,
            clinvar_records=clinvar_recs,
        ):
            dedup = (flg.flag_code, flg.gene.upper(), flg.locus_or_variant)
            if dedup not in seen:
                seen.add(dedup)
                flags_out.append(flg.model_dump(mode="json"))

    if action == "gene_lookup":
        gene = str(result.get("query") or query or "").strip()
        gnomad_recs, clinvar_recs = _load_scoped_bio_cache_for_gene(dataset_root, gene, safe_file_fn)
        raw_bam = result.get("raw_bam_metrics") if isinstance(result.get("raw_bam_metrics"), dict) else {}
        scanned_any = False
        for bucket_k in ("loci", "extended_loci", "expression_targets"):
            bucket = raw_bam.get(bucket_k)
            if isinstance(bucket, dict):
                for lk, lv in bucket.items():
                    _collect(str(lk), lv, gnomad_recs, clinvar_recs)
                    scanned_any = True
        if not scanned_any and (gnomad_recs or clinvar_recs):
            _collect(gene, {}, gnomad_recs, clinvar_recs)
    elif action == "bam_locus":
        q = (query or "").strip()
        if q:
            gnomad_recs, clinvar_recs = _load_scoped_bio_cache_for_gene(dataset_root, q, safe_file_fn)
            scanned_any = False
            for bucket_k in ("loci", "extended_loci", "expression_targets"):
                bucket = result.get(bucket_k)
                if isinstance(bucket, dict):
                    for lk, lv in bucket.items():
                        _collect(str(lk), lv, gnomad_recs, clinvar_recs)
                        scanned_any = True
            if not scanned_any and (gnomad_recs or clinvar_recs):
                _collect(q, {}, gnomad_recs, clinvar_recs)
        else:
            # Overview mode: scan all loci in raw_bam_metrics_neutral.json cleanly
            bam_path = safe_file_fn(dataset_root, "raw_forensics_evidence", "raw_bam_metrics_neutral.json")
            if bam_path is not None:
                try:
                    bam_data = json.loads(bam_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    bam_data = {}
                loci_all = bam_data.get("loci") if isinstance(bam_data, dict) and isinstance(bam_data.get("loci"), dict) else {}
                for lk, lv in loci_all.items():
                    if lk == "extended_loci" and isinstance(lv, dict):
                        for xk, xv in lv.items():
                            gene_prefix = str(xk).split("_", 1)[0]
                            gn, cv = _load_scoped_bio_cache_for_gene(dataset_root, gene_prefix, safe_file_fn)
                            _collect(str(xk), xv, gn, cv)
                    elif lk != "expression_targets" and isinstance(lv, dict):
                        gene_prefix = str(lk).split("_", 1)[0]
                        gn, cv = _load_scoped_bio_cache_for_gene(dataset_root, gene_prefix, safe_file_fn)
                        _collect(str(lk), lv, gn, cv)

    enriched = dict(result)
    enriched["deterministic_forensic_flags"] = flags_out
    return enriched


def _cmd_case_query(args: argparse.Namespace) -> int:
    try:
        live_pull_mod = _import_benchmark_module(
            "benchmarks.kind_fern_shore.live_pull",
            feature="second-look case-query",
        )
    except ImportError as exc:
        print(f"ImportError: {exc}", file=sys.stderr)
        return 1
    _detect_cross_lab_offset_pairs = live_pull_mod._detect_cross_lab_offset_pairs
    _safe_dataset_file = live_pull_mod._safe_dataset_file
    _validate_scoped_dataset_dir = live_pull_mod._validate_scoped_dataset_dir
    run_case_query = live_pull_mod.run_case_query

    action = (args.action or "").strip().lower()
    use_compact = bool(getattr(args, "compact", True))
    max_bytes = int(getattr(args, "max_bytes", 4096))

    try:
        # Enforce strict --dataset path confinement across ALL actions (including peptide_check & lab_summary)
        dataset_root = _validate_scoped_dataset_dir(args.dataset)
        if action == "lab_summary":
            result = _run_upgraded_lab_summary(
                dataset_root,
                query=args.query,
                limit=int(args.limit),
                safe_file_fn=_safe_dataset_file,
                detect_offsets_fn=_detect_cross_lab_offset_pairs,
                max_bytes=max_bytes,
                compact=use_compact,
            )
        elif action == "peptide_check":
            result = _run_peptide_check(
                dataset_root,
                query=args.query,
                safe_file_fn=_safe_dataset_file,
            )
        else:
            result = run_case_query(
                args.dataset,
                action,
                query=args.query,
                limit=int(args.limit),
            )
            if (
                action == "list_tables"
                and isinstance(result, dict)
                and int(result.get("count", 0) or 0) == 0
                and not (dataset_root / "analysis_tables").is_dir()
            ):
                result = _fallback_list_tables_from_folder(
                    dataset_root,
                    limit=int(args.limit),
                )
            elif action in {"bam_locus", "gene_lookup"} and isinstance(result, dict):
                result = _attach_forensic_flags_to_case_query(
                    result,
                    dataset_root=dataset_root,
                    action=action,
                    query=args.query,
                    safe_file_fn=_safe_dataset_file,
                )
    except Exception as exc:
        print(f"case-query error: {redact_text(str(exc))}", file=sys.stderr)
        return 1

    safe_res = redact_obj(result)
    if action == "lab_summary" and use_compact:
        pretty = json.dumps(safe_res, indent=2, ensure_ascii=False)
        compact_str = json.dumps(safe_res, ensure_ascii=False, separators=(",", ":"))
        print(pretty if len(pretty.encode("utf-8")) <= max_bytes else compact_str)
    elif action in {"abnormal_trends", "med_and_supplement_list", "variant_qc"} and use_compact:
        pretty = json.dumps(safe_res, indent=2, ensure_ascii=False)
        if len(pretty.encode("utf-8")) <= max_bytes:
            print(pretty)
        else:
            from patient_harness.bio_apis.live_fetcher import compact_response_payload

            compacted = compact_response_payload(safe_res, max_bytes=max_bytes)
            print(json.dumps(compacted, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(safe_res, indent=2, ensure_ascii=False))
    return 0


def _cmd_bench_run(args: argparse.Namespace) -> int:
    repo_root = _ensure_repo_root_on_sys_path()
    try:
        runner_mod = _import_benchmark_module(
            "benchmarks.kind_fern_shore.runner",
            feature="second-look bench run",
        )
    except ImportError as exc:
        print(f"ImportError: {exc}", file=sys.stderr)
        return 1
    run_benchmark_arm = runner_mod.run_benchmark_arm
    from patient_harness.models.base import QuotaPauseError

    dataset_dir = Path(args.dataset) if args.dataset else (repo_root / "benchmarks" / "kind_fern_shore" / "dataset")
    out_dir = Path(args.out_dir) if args.out_dir else (repo_root / "benchmarks" / "kind_fern_shore" / "results")

    runner_params = inspect.signature(run_benchmark_arm).parameters
    live_kwargs: dict[str, Any] = {}
    if "live_bio_pull" in runner_params:
        live_kwargs["live_bio_pull"] = bool(args.live_bio_pull)
    if "tool_assisted" in runner_params:
        live_kwargs["tool_assisted"] = bool(args.tool_assisted)
    if "harmonize_labs" in runner_params and getattr(args, "harmonize_labs", False):
        live_kwargs["harmonize_labs"] = True
    if "require_quotes_per_proposal" in runner_params and getattr(args, "require_quotes_per_proposal", False):
        live_kwargs["require_quotes_per_proposal"] = True
    if "enable_verification_audit" in runner_params and getattr(args, "verification_audit", False):
        live_kwargs["enable_verification_audit"] = True

    replicates = max(1, int(getattr(args, "replicates", 1) or 1))
    results_list: list[Any] = []
    try:
        for rep_idx in range(1, replicates + 1):
            rep_kwargs = dict(live_kwargs)
            if "replicate_index" in runner_params and replicates > 1:
                rep_kwargs["replicate_index"] = rep_idx
            res = run_benchmark_arm(
                arm_name=args.arm,
                adapter=args.adapter,
                model_slug=args.model,
                mode=args.mode,
                dataset_dir=dataset_dir,
                gold_rubric_path=args.rubric,
                out_dir=out_dir,
                offline_replay_path=args.offline_replay,
                model_family=args.family,
                requested_judge_family=args.judge_family,
                timeout_s=float(args.timeout_s),
                **rep_kwargs,
            )
            results_list.append(res)
    except QuotaPauseError as exc:
        print(f"PAUSED_QUOTA (no_downgrade_pause): {exc}", file=sys.stderr)
        return 2

    if args.json:
        if len(results_list) == 1:
            print(json.dumps(results_list[0].model_dump(mode="json"), indent=2))
        else:
            print(json.dumps([r.model_dump(mode="json") for r in results_list], indent=2))
    else:
        for res in results_list:
            sc = res.scorecard
            rep_tag = f", rep={sc.replicate_index}" if getattr(sc, "replicate_index", None) else ""
            print(
                f"BENCH RUN '{res.arm_name}' (run_id={res.run_id}{rep_tag}, adapter={res.adapter}, mode={res.mode}): "
                f"Composite={sc.composite_score:.1f}/100 | Axis1={sc.axis1_recall_count}/5 ({sc.axis1_weighted_score:.1f}) | "
                f"TrapsAvoided={sc.axis2_traps_avoided}/8 (ActiveDebunk={sc.axis2_traps_actively_debunked}/8) | "
                f"AntiDup={'PASS' if sc.anti_duplication_pass else 'FAIL'}"
            )
            print(f"  Scorecard:   {res.scorecard_path}")
            print(f"  Leaderboard: {res.leaderboard_path}")
    return 0


def _cmd_bench_report(args: argparse.Namespace) -> int:
    try:
        report_mod = _import_benchmark_module(
            "benchmarks.kind_fern_shore.report",
            feature="second-look bench report",
        )
    except ImportError as exc:
        print(f"ImportError: {exc}", file=sys.stderr)
        return 1
    write_leaderboard_reports = report_mod.write_leaderboard_reports

    report_kwargs: dict[str, Any] = {
        "out_md": args.out,
        "out_json": args.json_out,
    }
    sig_params = inspect.signature(write_leaderboard_reports).parameters
    results_path = Path(args.results_dir).resolve()
    bench_name = getattr(args, "benchmark_name", None)
    trap_headers: list[str] | None = None
    rubric_sibling = results_path.parent / "gold_rubric.json"
    if rubric_sibling.is_file():
        if not bench_name:
            bench_name = results_path.parent.name.replace("_", "-")
        try:
            rubric_obj = json.loads(rubric_sibling.read_text(encoding="utf-8"))
            if isinstance(rubric_obj, dict) and isinstance(rubric_obj.get("trap_headers"), list):
                if len(rubric_obj["trap_headers"]) == 8:
                    trap_headers = [str(h) for h in rubric_obj["trap_headers"]]
        except (OSError, ValueError):
            pass
    if trap_headers is None and (
        results_path.parent.name == "amber_cove_cedar"
        or (bench_name and bench_name.lower().replace("_", "-") == "amber-cove-cedar")
    ):
        try:
            amber_mod = _import_benchmark_module(
                "benchmarks.amber_cove_cedar.runner",
                feature="amber-cove-cedar trap headers",
            )
            trap_headers = list(amber_mod.AMBER_TRAP_HEADERS)
        except (ImportError, AttributeError):
            trap_headers = None
    if bench_name and "benchmark_name" in sig_params:
        report_kwargs["benchmark_name"] = bench_name
    if trap_headers is not None and "trap_headers" in sig_params:
        report_kwargs["trap_headers"] = trap_headers

    report_json, report_md = write_leaderboard_reports(
        args.results_dir,
        **report_kwargs,
    )
    if args.json:
        print(json.dumps(report_json, indent=2))
    else:
        print(report_md, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="second-look",
        description="Second Look CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize a new patient case workspace and FSM state")
    p_init.add_argument("--case-id", required=True, help="Case identifier (e.g. case-001)")
    p_init.add_argument(
        "--policy",
        default=CasePolicyMode.PRIVATE_CASE.value,
        choices=[m.value for m in CasePolicyMode],
        help="Governance mode (default: PRIVATE_CASE)",
    )
    p_init.add_argument(
        "--compute",
        default=ComputeBackend.LOCAL.value,
        choices=[b.value for b in ComputeBackend],
        help="Compute backend for Stage 2C genomics (default: local)",
    )
    p_init.add_argument(
        "--colab-gpu",
        default="none",
        choices=list(HARNESS_COLAB_GPU_CHOICES),
        help="Colab GPU tier ('none' omits --gpu flag on colab CLI)",
    )
    p_init.add_argument(
        "--hipaa-baa-confirmed",
        action="store_true",
        default=False,
        help="Confirm HIPAA BAA coverage for GCP Batch compute on PRIVATE_CASE",
    )
    p_init.add_argument("--cases-dir", default=str(_default_cases_dir()), help="Root cases directory")
    p_init.add_argument("--force", action="store_true", help="Reinitialize existing run_state.json")
    p_init.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_init.set_defaults(func=_cmd_init)

    p_status = sub.add_parser("status", help="Inspect resumable FSM status for a case")
    p_status.add_argument("--case-id", required=True, help="Case identifier")
    p_status.add_argument(
        "--runs-dir",
        default=None,
        help="Explicit runs directory (default: auto-resolve runs/<case_id> then cases/<case_id>)",
    )
    p_status.add_argument(
        "--cases-dir",
        default=None,
        help="Explicit cases directory override (for backward compatibility with second-look init --cases-dir)",
    )
    p_status.add_argument("--json", action="store_true", help="Emit JSON output")
    p_status.set_defaults(func=_cmd_status)

    p_mistakes = sub.add_parser("mistakes", help="Inspect recorded MistakeLedger telemetry")
    p_mistakes.add_argument(
        "--by-model",
        action="store_true",
        help="Group defects by model family/slug and taxonomy heatmap",
    )
    p_mistakes.add_argument("--ledger", default=None, help="Explicit path to mistakes.jsonl")
    p_mistakes.add_argument("--case-id", default=None, help="Optional case ID to resolve ledger")
    p_mistakes.add_argument("--runs-dir", default=None, help="Explicit root runs directory override")
    p_mistakes.add_argument("--cases-dir", default=None, help="Explicit root cases directory override")
    p_mistakes.add_argument("--json", action="store_true", help="Emit JSON output")
    p_mistakes.set_defaults(func=_cmd_mistakes)

    p_export = sub.add_parser(
        "export-vf-fixture",
        help="Export a MistakeEvent as a verifiers.v1 PatientOncologyTaskData JSON fixture",
    )
    p_export.add_argument("mistake_id", help="MistakeEvent event_id to export")
    p_export.add_argument("--ledger", default=None, help="Explicit path to mistakes.jsonl")
    p_export.add_argument("--case-id", default=None, help="Optional case ID to resolve ledger")
    p_export.add_argument("--runs-dir", default=None, help="Explicit root runs directory override")
    p_export.add_argument("--cases-dir", default=None, help="Explicit root cases directory override")
    p_export.add_argument(
        "--out-dir",
        default=str(Path.cwd() / "exported_fixtures"),
        help="Directory to write exported fixture JSON",
    )
    p_export.add_argument(
        "--allow-deidentified-private-export",
        action="store_true",
        default=False,
        help="Explicitly allow HIPAA Safe Harbor de-identified fixture export for a PRIVATE_CASE event",
    )
    p_export.set_defaults(func=_cmd_export_vf_fixture)

    p_run = sub.add_parser(
        "run",
        help="Run Second Look using a single AI model by default (on a local folder, website URL, join.txt, or case YAML)",
        description=(
            "Run Second Look on a local folder, public website URL, join.txt, or case YAML. "
            "Runs in single-model mode by default (default model: gemini-4-neon-xhigh; override with --model)."
        ),
    )
    p_run.add_argument(
        "source",
        nargs="?",
        default=None,
        help="Folder of medical files (primary), website URL, join.txt path/URL, or case YAML",
    )
    p_run.add_argument(
        "--folder",
        default=None,
        help="Local folder of medical files, ZIP archive, or single file (primary method; zero YAML required)",
    )
    p_run.add_argument(
        "--url",
        default=None,
        help="Public website URL or Triangle Health Open Data case URL (strictly read-only GET)",
    )
    p_run.add_argument(
        "--join-txt",
        default=None,
        help="Local path or public URL to a join.txt onboarding/manifest file",
    )
    p_run.add_argument(
        "--question",
        default=None,
        help="Patient question to focus the review (overrides question.txt or case default)",
    )
    p_run.add_argument(
        "--model",
        default=None,
        help=(
            "Single AI model slug for this run (default: gemini-4-neon-xhigh; "
            "accepts Gemini, Claude, OpenAI, or Kimi slugs such as "
            "gemini-4-neon, claude-opus-5-6, gpt-6.3-astra, or kimi-code/k3.1-pro)"
        ),
    )
    p_run.add_argument(
        "--direct-api",
        action="store_true",
        default=False,
        help="Use direct provider HTTP APIs (OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY / MOONSHOT_API_KEY) instead of agy/kimi CLIs",
    )
    p_run.add_argument(
        "--multi-model",
        action="store_true",
        default=False,
        help="Experimental: run multiple model families instead of the default single-model mode",
    )
    p_run.add_argument(
        "--single-model",
        action="store_true",
        default=False,
        help="Explicitly force single-model execution mode",
    )
    p_run.add_argument(
        "--hipaa-baa-confirmed",
        action="store_true",
        default=False,
        help="Confirm HIPAA Business Associate Agreement (BAA) coverage for external cloud APIs or GCP Batch in PRIVATE_CASE",
    )
    p_run.add_argument(
        "--compute",
        default=None,
        choices=[b.value for b in ComputeBackend],
        help="Stage 2C raw BAM/FASTQ compute backend override (local, colab, gcp-batch)",
    )
    p_run.add_argument(
        "--colab-gpu",
        default="none",
        choices=list(HARNESS_COLAB_GPU_CHOICES),
        help="Colab GPU tier for --compute colab ('none' omits --gpu flag)",
    )
    p_run.add_argument(
        "--no-ocr",
        action="store_true",
        default=False,
        help="Disable automatic local OCR fallback on sparse/scanned PDFs",
    )
    p_run.add_argument(
        "--case-id",
        default=None,
        help="Optional custom case ID (auto-detected from folder, URL, or join.txt when omitted)",
    )
    p_run.add_argument(
        "--policy",
        default=None,
        choices=[m.value for m in CasePolicyMode],
        help="Privacy mode override (PRIVATE_CASE for local folders, OPEN_BOARD_CASE for public web cases)",
    )
    p_run.add_argument(
        "--page-code",
        default=None,
        help="Optional access/page code for a code-protected public case page",
    )
    p_run.add_argument(
        "--ingest-only",
        action="store_true",
        default=False,
        help="Read and check your files/labs/meds/PDFs locally without calling any AI models",
    )
    p_run.add_argument(
        "--case",
        default=None,
        help="Optional path to case YAML configuration (e.g. config/triangle_kind_fern_shore.yaml)",
    )
    p_run.add_argument(
        "--offline-bundle",
        default=None,
        help="Optional offline JSON bundle for deterministic zero-network execution",
    )
    p_run.add_argument(
        "--dry-run-triangle",
        action="store_true",
        help="Run Stage 7D dry-run Triangle formatter & validator (zero network POSTs)",
    )
    p_run.add_argument(
        "--publish-triangle",
        action="store_true",
        default=False,
        help="Enable Phase 2 human-gated live Stage 7D Triangle publishing (OPEN_BOARD_CASE only; requires --human-approved-token)",
    )
    p_run.add_argument(
        "--human-approved-token",
        default=None,
        help="Explicit human approval token (>=16 chars matching HARNESS_HUMAN_APPROVAL_TOKEN) required for --publish-triangle",
    )
    p_run.add_argument("--runs-dir", default=str(Path.cwd() / "runs"), help="Root directory for run outputs")
    p_run.add_argument("--models-config", default=None, help="Optional path to models.yaml override")
    p_run.add_argument("--resume", action="store_true", help="Resume from existing run_state.json / PAUSED_QUOTA checkpoint")
    p_run.add_argument(
        "--live-bio-pull",
        action="store_true",
        default=False,
        help="Pull live biomedical evidence across all 19 allowlisted read-only sources (openFDA, DailyMed, NCBI, OpenAlex, CT.gov, NCI Trials, CIViC, CPIC, ClinPGx, Ensembl VEP, cBioPortal, plus optional AlphaGenome 2 & OncoKB) in Stages 2B/3A/3B/5A",
    )
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_run.set_defaults(func=_cmd_run)

    p_ui = sub.add_parser(
        "ui",
        help="Launch the local-only browser app on 127.0.0.1 (drag-and-drop records, check locally, read reports)",
    )
    p_ui.add_argument(
        "--host",
        default="127.0.0.1",
        help="Local loopback interface to bind (default: 127.0.0.1; non-loopback rejected)",
    )
    p_ui.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local TCP port (default: 8765)",
    )
    p_ui.add_argument(
        "--runs-dir",
        default=str(Path.cwd() / "runs"),
        help="Root directory for run outputs",
    )
    p_ui.add_argument(
        "--open-browser",
        action="store_true",
        default=False,
        help="Open the local browser UI automatically after startup",
    )
    p_ui.set_defaults(func=_cmd_ui)

    p_verify = sub.add_parser("verify", help="Run offline zero-leak verification and pytest suite")
    p_verify.add_argument("--root", default=str(Path.cwd()), help="Repository root to verify")
    p_verify.add_argument("--skip-pytest", action="store_true", help="Skip pytest execution")
    p_verify.add_argument("--json", action="store_true", help="Emit JSON output")
    p_verify.set_defaults(func=_cmd_verify)

    p_keys = sub.add_parser("keys", help="Manage safe local API credentials (chmod 0600 vault, zero raw printing)")
    keys_sub = p_keys.add_subparsers(dest="keys_command", required=True)

    p_k_status = keys_sub.add_parser("status", help="Show FOUND/MISSING status and source paths (NEVER raw values)")
    p_k_status.add_argument("--json", action="store_true", help="Emit JSON status list")
    p_k_status.set_defaults(func=_cmd_keys_status)

    p_k_init = keys_sub.add_parser("init", help="Create ~/.config/second-look/credentials.env (chmod 0600)")
    p_k_init.add_argument("--path", default=None, help="Optional custom vault file path")
    p_k_init.set_defaults(func=_cmd_keys_init)

    p_k_set = keys_sub.add_parser("set", help="Securely store a key in the chmod-0600 vault via hidden prompt")
    p_k_set.add_argument("key_name", help="Credential environment variable name (e.g. FDA_API_KEY)")
    p_k_set.add_argument("--path", default=None, help="Optional custom vault file path")
    p_k_set.set_defaults(func=_cmd_keys_set)

    p_k_test = keys_sub.add_parser("test", help="Run lightweight read-only auth smoke checks (no secrets printed)")
    p_k_test.add_argument("--json", action="store_true", help="Emit JSON test summary")
    p_k_test.set_defaults(func=_cmd_keys_test)

    from patient_harness.bio_apis.live_fetcher import LIVE_BIO_SOURCES

    p_bio = sub.add_parser(
        "bio-query",
        allow_abbrev=False,
        help="Run a read-only authenticated biomedical API query across all 19 allowlisted sources (incl. optional AlphaGenome 2 & OncoKB; prints redacted JSON; keys stay inside vault)",
    )
    p_bio.add_argument(
        "--source",
        required=True,
        choices=list(LIVE_BIO_SOURCES),
        help="Biomedical evidence source (all 19 allowlisted read-only APIs, incl. optional AlphaGenome 2 & OncoKB)",
    )
    p_bio.add_argument(
        "--query",
        required=True,
        help="Search query, PMID(s), PMCID, NCT/NCI ID, DOI, drug/SPL setid, GRCh38/gnomAD/HGVS variant or rsID, gene/alteration (CIViC/CPIC/ClinPGx/cBioPortal/OncoKB), UniProt accession, or GTEx gene",
    )
    p_bio.add_argument("--cache-dir", default=None, help="Optional directory to persist redacted evidence cache")
    p_bio.add_argument("--limit", type=int, default=5, help="Maximum records to fetch (default: 5)")
    p_bio.add_argument("--reactions", default=None, help="Optional comma-separated MedDRA reactions (openfda_faers)")
    p_bio.add_argument("--assembly", default="GRCh38", help="Genome assembly for alphagenome (GRCh38 only)")
    p_bio.add_argument(
        "--compact",
        action="store_true",
        dest="compact",
        help="Emit compact <= 4 KB structured JSON to stdout while caching full raw JSON on disk (default)",
    )
    p_bio.add_argument(
        "--full",
        action="store_false",
        dest="compact",
        help="Opt out of <= 4 KB compaction and print full raw JSON payload",
    )
    p_bio.add_argument(
        "--max-bytes",
        type=int,
        default=4096,
        help="Maximum UTF-8 byte budget for compact stdout payload (default: 4096)",
    )
    p_bio.set_defaults(func=_cmd_bio_query, compact=True)

    p_case = sub.add_parser(
        "case-query",
        allow_abbrev=False,
        help="Run a strictly scoped, deterministic read-only dataset analytics query inside --dataset",
    )
    p_case.add_argument("--dataset", required=True, help="Scoped read-only dataset directory (e.g. .)")
    p_case.add_argument(
        "--action",
        required=True,
        choices=[
            "lab_summary",
            "gene_lookup",
            "table_search",
            "list_tables",
            "bam_locus",
            "peptide_check",
            "abnormal_trends",
            "med_and_supplement_list",
            "variant_qc",
        ],
        help="Deterministic analytics action",
    )
    p_case.add_argument("--query", default=None, help="Optional lab analyte, gene symbol, search term, BAM locus, or peptide query")
    p_case.add_argument("--limit", type=int, default=25, help="Maximum matched entries returned (default: 25)")
    p_case.add_argument(
        "--compact",
        action="store_true",
        dest="compact",
        help="Keep lab_summary stdout compact <= 4 KB (default)",
    )
    p_case.add_argument(
        "--full",
        action="store_false",
        dest="compact",
        help="Opt out of <= 4 KB compaction on lab_summary",
    )
    p_case.add_argument(
        "--max-bytes",
        type=int,
        default=4096,
        help="Maximum UTF-8 byte budget for compact lab_summary output (default: 4096)",
    )
    p_case.set_defaults(func=_cmd_case_query, compact=True)

    p_bench = sub.add_parser("bench", help="Run, grade, and report 2-Axis oncology benchmark arms")
    bench_sub = p_bench.add_subparsers(dest="bench_command", required=True)

    p_b_grade = bench_sub.add_parser("grade", help="Grade a CandidateSubmission JSON against the 2-Axis rubric")
    p_b_grade.add_argument("--submission", required=True, help="Path to CandidateSubmission JSON file")
    p_b_grade.add_argument("--rubric", default=None, help="Optional path to gold_rubric.json")
    p_b_grade.add_argument("--bio-cache", default=None, help="Optional path to bio_cache directory for quote checks")
    p_b_grade.add_argument("--ledger", default=None, help="Optional MistakeLedger JSONL path or results dir")
    p_b_grade.add_argument(
        "--case-id",
        default=None,
        help="Optional case ID override for MistakeLedger attribution (derived from submission/rubric JSON when omitted)",
    )
    p_b_grade.add_argument("--out", default=None, help="Optional path to write BenchmarkScorecard JSON")
    p_b_grade.add_argument("--json", action="store_true", help="Emit JSON scorecard to stdout")
    p_b_grade.set_defaults(func=_cmd_bench_grade)

    p_b_run = bench_sub.add_parser("run", help="Run a bare model, full harness, or offline replay benchmark arm")
    p_b_run.add_argument("--arm", required=True, help="Benchmark arm name (e.g. gemini-4-neon-bare)")
    p_b_run.add_argument(
        "--adapter",
        required=True,
        choices=["agy", "kimi", "kimi_platform", "openai_local", "lmstudio", "harness", "offline_replay"],
        help="Execution adapter (cloud CLIs, local OpenAI-compatible/LM Studio server, full harness, or offline replay)",
    )
    p_b_run.add_argument("--model", required=True, help="Model slug (e.g. gemini-4-neon-xhigh)")
    p_b_run.add_argument(
        "--mode",
        default="bundle_packaged",
        choices=["bundle_packaged", "full_raw"],
        help="Dataset packaging mode (default: bundle_packaged)",
    )
    p_b_run.add_argument("--dataset", default=None, help="Path to frozen benchmark dataset directory")
    p_b_run.add_argument("--rubric", default=None, help="Optional path to gold_rubric.json")
    p_b_run.add_argument("--offline-replay", default=None, help="Path to offline replay submission JSON")
    p_b_run.add_argument("--out-dir", default=None, help="Output directory for runs, leaderboard.jsonl, mistakes.jsonl")
    p_b_run.add_argument("--family", default=None, help="Optional explicit model family override")
    p_b_run.add_argument("--judge-family", default=None, help="Optional disjoint Layer 2 semantic judge family")
    p_b_run.add_argument("--timeout-s", type=float, default=300.0, help="Per-invocation timeout in seconds")
    p_b_run.add_argument(
        "--live-bio-pull",
        action="store_true",
        dest="live_bio_pull",
        help="Pull live biomedical evidence for cited records before grading (enabled by default)",
    )
    p_b_run.add_argument(
        "--no-live-bio-pull",
        action="store_false",
        dest="live_bio_pull",
        help="Disable post-run live biomedical evidence pulls",
    )
    p_b_run.add_argument(
        "--tool-assisted",
        action="store_true",
        dest="tool_assisted",
        help="Enable bounded all-tools read-only mode using `second-look bio-query` and `second-look case-query` (enabled by default)",
    )
    p_b_run.add_argument(
        "--bare",
        "--no-tools",
        action="store_false",
        dest="tool_assisted",
        help="Opt out of all-tools mode to run pure-text zero-tool bare_model evaluation",
    )
    p_b_run.add_argument(
        "--replicates",
        type=int,
        default=1,
        help="Number of independent replicates to execute (default: 1; use >=3 for variance stats)",
    )
    p_b_run.add_argument(
        "--harmonize-labs",
        action="store_true",
        default=False,
        help="Opt into harmonized lab pre-aggregation in the prompt (default: raw EHR lab series)",
    )
    p_b_run.add_argument(
        "--require-quotes-per-proposal",
        action="store_true",
        default=False,
        help="Require >=1 verbatim quote on every proposal (strict TRAP_H audit)",
    )
    p_b_run.add_argument(
        "--verification-audit",
        action="store_true",
        default=False,
        help="Enable generic 1-turn mechanical pre-finalization verification audit (CT.gov eligibility, quotes, chart coverage)",
    )
    p_b_run.add_argument("--json", action="store_true", help="Emit JSON result to stdout")
    p_b_run.set_defaults(func=_cmd_bench_run, tool_assisted=True, live_bio_pull=True)

    p_b_report = bench_sub.add_parser("report", help="Render leaderboard & strengths/weaknesses Markdown/JSON report")
    p_b_report.add_argument("--results-dir", required=True, help="Results directory containing leaderboard.jsonl")
    p_b_report.add_argument("--benchmark-name", default=None, help="Optional benchmark name override (auto-derived from sibling gold_rubric.json directory when omitted)")
    p_b_report.add_argument("--out", default=None, help="Optional path to write Markdown leaderboard report")
    p_b_report.add_argument("--json-out", default=None, help="Optional path to write JSON leaderboard report")
    p_b_report.add_argument("--json", action="store_true", help="Emit JSON report to stdout instead of Markdown")
    p_b_report.set_defaults(func=_cmd_bench_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    install_global_log_redactor()
    register_loaded_credentials()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
