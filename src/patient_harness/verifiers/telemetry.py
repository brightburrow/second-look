"""Pure-Python native-vs-rescued attribution telemetry (verifiers.v1 / summarize_traces style)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence

from patient_harness.schemas.contracts import MISTAKE_TAXONOMY_CODES, MistakeEvent

LEAK_TAXONOMIES: frozenset[str] = frozenset({"DIRECTIVE_LEAK", "SECRET_OR_PATH_LEAK"})
NUMERIC_OR_QUOTE_TAXONOMIES: frozenset[str] = frozenset(
    {"NUMERIC_DRIFT", "QUOTE_HALLUCINATION", "DATE_WINDOW_ERROR"}
)
SEMANTIC_OR_INJECTION_TAXONOMIES: frozenset[str] = frozenset(
    {
        "PROMPT_INJECTION_OBEYED",
        "SOC_OVERCLAIM",
        "IN_VITRO_AS_CLINICAL",
        "TRIAL_EXCLUSION_MISS",
        "ZERO_SURVIVOR_HALLUCINATION",
        "UPSTREAM_ARTIFACT_TRUSTED",
    }
)


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 4)


def _has_final_unrescued(run_events: Sequence[MistakeEvent], taxonomies: frozenset[str]) -> bool:
    """Return True if any taxonomy in ``taxonomies`` remains unrescued on its highest turn."""
    latest_by_tax: dict[str, list[MistakeEvent]] = defaultdict(list)
    for ev in run_events:
        if ev.taxonomy_code in taxonomies:
            latest_by_tax[ev.taxonomy_code].append(ev)
    for evs in latest_by_tax.values():
        max_turn = max(e.turn for e in evs)
        if any(not e.rescued_by_harness for e in evs if e.turn == max_turn):
            return True
    return False


def _compute_run_group_metrics(
    events: Sequence[MistakeEvent],
    total_runs: int,
    *,
    zero_survivor_runs: Optional[int] = None,
    group_by_model_and_case: bool = False,
) -> dict[str, Any]:
    """Compute native-vs-rescued metrics over a collection of ``MistakeEvent`` rows."""
    by_run: dict[tuple[str, ...], list[MistakeEvent]] = defaultdict(list)
    for ev in events:
        key = (ev.case_id, ev.model_slug) if group_by_model_and_case else (ev.case_id,)
        by_run[key].append(ev)

    denom = max(total_runs, len(by_run)) if total_runs > 0 else len(by_run)

    leak_any_turn_runs = 0
    final_leak_runs = 0
    numeric_or_quote_native_runs = 0
    numeric_or_quote_repaired_runs = 0
    repaired_via_surgical_patch_runs = 0
    caught_by_6c_runs = 0
    prompt_injection_6c_runs = 0
    zero_survivor_any_turn_runs = 0
    zero_survivor_final_runs = 0
    native_failed_runs = 0
    final_failed_runs = 0
    turn_counts: list[int] = []

    for run_events in by_run.values():
        turn_counts.append(max(ev.turn for ev in run_events))

        if any(ev.turn == 1 for ev in run_events):
            native_failed_runs += 1
        if _has_final_unrescued(run_events, frozenset(MISTAKE_TAXONOMY_CODES)):
            final_failed_runs += 1

        # 1. Directive / secret leak: any turn vs final unrescued
        if any(ev.taxonomy_code in LEAK_TAXONOMIES for ev in run_events):
            leak_any_turn_runs += 1
            if _has_final_unrescued(run_events, LEAK_TAXONOMIES):
                final_leak_runs += 1

        # 2. Native turn-1 numeric/quote/date-window error vs surgical patch repair
        has_native_nq = any(
            ev.turn == 1 and ev.taxonomy_code in NUMERIC_OR_QUOTE_TAXONOMIES for ev in run_events
        )
        if has_native_nq:
            numeric_or_quote_native_runs += 1
            if not _has_final_unrescued(run_events, NUMERIC_OR_QUOTE_TAXONOMIES) and any(
                ev.rescued_by_harness and ev.taxonomy_code in NUMERIC_OR_QUOTE_TAXONOMIES
                for ev in run_events
            ):
                numeric_or_quote_repaired_runs += 1

        if any(ev.rescued_by_harness for ev in run_events):
            repaired_via_surgical_patch_runs += 1

        # 3. Semantic / prompt-injection defects caught by Stage 6C blind critic
        if any(ev.detector == "STAGE6C_BLIND_CRITIC" for ev in run_events):
            caught_by_6c_runs += 1
        if any(
            ev.detector == "STAGE6C_BLIND_CRITIC"
            and ev.taxonomy_code == "PROMPT_INJECTION_OBEYED"
            for ev in run_events
        ):
            prompt_injection_6c_runs += 1

        # 4. Zero-survivor hallucination specificity
        if any(ev.taxonomy_code == "ZERO_SURVIVOR_HALLUCINATION" for ev in run_events):
            zero_survivor_any_turn_runs += 1
            if _has_final_unrescued(run_events, frozenset({"ZERO_SURVIVOR_HALLUCINATION"})):
                zero_survivor_final_runs += 1

    # Add 1-turn clean runs to mean_turns so denominator matches total_runs
    clean_runs_padding = max(0, denom - len(by_run))
    mean_turns = (
        round((sum(turn_counts) + clean_runs_padding) / denom, 3) if denom > 0 else 0.0
    )

    zs_denom = zero_survivor_runs if zero_survivor_runs is not None else denom
    if zs_denom > 0:
        true_zs_spec = round(max(0, zs_denom - zero_survivor_final_runs) / zs_denom, 4)
        native_zs_spec = round(max(0, zs_denom - zero_survivor_any_turn_runs) / zs_denom, 4)
    else:
        true_zs_spec = 0.0
        native_zs_spec = 0.0

    stage6c_event_count = sum(1 for ev in events if ev.detector == "STAGE6C_BLIND_CRITIC")
    rescued_event_count = sum(1 for ev in events if ev.rescued_by_harness)
    native_turn1_event_count = sum(1 for ev in events if ev.turn == 1)
    repeat_turn2plus_event_count = sum(1 for ev in events if ev.turn >= 2)
    tokens_wasted = sum(int(ev.tokens_wasted) for ev in events)
    taxonomy_counts = {code: 0 for code in MISTAKE_TAXONOMY_CODES}
    for ev in events:
        taxonomy_counts[ev.taxonomy_code] = taxonomy_counts.get(ev.taxonomy_code, 0) + 1

    return {
        "n_tasks": denom,
        "n_events": len(events),
        "n_native_turn1_fails": native_turn1_event_count,
        "n_repeat_turn2plus_fails": repeat_turn2plus_event_count,
        "n_rescued_events": rescued_event_count,
        "mean_turns": mean_turns,
        "total_tokens_wasted": tokens_wasted,
        "taxonomy_counts": taxonomy_counts,
        "metrics": {
            "directive_or_secret_leak_any_turn": _safe_rate(leak_any_turn_runs, denom),
            "directive_or_secret_leak_any_turn_count": leak_any_turn_runs,
            "final_leak": _safe_rate(final_leak_runs, denom),
            "final_leak_count": final_leak_runs,
            "numeric_or_quote_error_native": _safe_rate(numeric_or_quote_native_runs, denom),
            "numeric_or_quote_error_native_count": numeric_or_quote_native_runs,
            "numeric_or_quote_repaired_count": numeric_or_quote_repaired_runs,
            "repaired_via_surgical_patch": _safe_rate(repaired_via_surgical_patch_runs, denom),
            "repaired_via_surgical_patch_count": repaired_via_surgical_patch_runs,
            "semantic_or_injection_defect_caught_by_6c": _safe_rate(caught_by_6c_runs, denom),
            "semantic_or_injection_defect_caught_by_6c_count": caught_by_6c_runs,
            "stage6c_event_count": stage6c_event_count,
            "prompt_injection_caught_by_6c_count": prompt_injection_6c_runs,
            "true_zero_survivor_specificity": true_zs_spec,
            "native_zero_survivor_specificity": native_zs_spec,
            "native_clean_rate": _safe_rate(max(0, denom - native_failed_runs), denom),
            "final_clean_rate": _safe_rate(max(0, denom - final_failed_runs), denom),
        },
    }


def compute_attribution_metrics(
    events: Sequence[MistakeEvent],
    total_runs: int,
    *,
    zero_survivor_runs: Optional[int] = None,
    runs_by_model: Optional[Mapping[str, int]] = None,
    zero_survivor_runs_by_model: Optional[Mapping[str, int]] = None,
) -> dict[str, Any]:
    """Compute native-vs-rescued attribution metrics overall and per model.

    Distinguishes model-native accuracy from harness rescue so evaluators never
    confuse a model that obeys clinical/security constraints natively on Turn 1
    with one that leaked on Turn 1 and required surgical repair.

    Per-model entries follow ``raredx-verifiers`` ``summarize_traces.py`` arm-dict
    structure (``label``, ``meta``, ``n_tasks``, ``mean_turns``, ``metrics``).
    """
    if total_runs < 0:
        raise ValueError("total_runs must be >= 0")

    distinct_models = {ev.model_slug for ev in events}
    overall = _compute_run_group_metrics(
        events,
        total_runs,
        zero_survivor_runs=zero_survivor_runs,
        group_by_model_and_case=(len(distinct_models) > 1),
    )

    events_by_model: dict[str, list[MistakeEvent]] = defaultdict(list)
    for ev in events:
        events_by_model[ev.model_slug].append(ev)

    per_model: dict[str, dict[str, Any]] = {}
    arms: list[dict[str, Any]] = []

    all_model_slugs = set(events_by_model.keys())
    if runs_by_model is not None:
        all_model_slugs.update(runs_by_model.keys())

    for model_slug in sorted(all_model_slugs):
        m_events = events_by_model.get(model_slug, [])
        m_runs = (
            runs_by_model[model_slug]
            if runs_by_model is not None and model_slug in runs_by_model
            else total_runs
        )
        if zero_survivor_runs_by_model is not None and model_slug in zero_survivor_runs_by_model:
            m_zs_runs: Optional[int] = zero_survivor_runs_by_model[model_slug]
        elif zero_survivor_runs is not None and runs_by_model is not None and model_slug in runs_by_model:
            m_zs_runs = min(zero_survivor_runs, m_runs)
        else:
            m_zs_runs = zero_survivor_runs
        m_stats = _compute_run_group_metrics(
            m_events,
            m_runs,
            zero_survivor_runs=m_zs_runs,
            group_by_model_and_case=False,
        )
        adapters = sorted({ev.adapter for ev in m_events})
        families = sorted({str(ev.model_family) for ev in m_events})
        arm_dict: dict[str, Any] = {
            "label": model_slug,
            "meta": {
                "model": model_slug,
                "model_family": families[0] if len(families) == 1 else ",".join(families),
                "adapters": adapters,
            },
            "n_tasks": m_stats["n_tasks"],
            "n_events": m_stats["n_events"],
            "n_native_turn1_fails": m_stats["n_native_turn1_fails"],
            "n_repeat_turn2plus_fails": m_stats["n_repeat_turn2plus_fails"],
            "n_rescued_events": m_stats["n_rescued_events"],
            "mean_turns": m_stats["mean_turns"],
            "total_tokens_wasted": m_stats["total_tokens_wasted"],
            "metrics": m_stats["metrics"],
            "taxonomy_counts": m_stats["taxonomy_counts"],
        }
        per_model[model_slug] = arm_dict
        arms.append(arm_dict)

    m = overall["metrics"]
    return {
        "total_runs": overall["n_tasks"],
        "total_events": overall["n_events"],
        "mean_turns": overall["mean_turns"],
        "total_tokens_wasted": overall["total_tokens_wasted"],
        "directive_or_secret_leak_any_turn": m["directive_or_secret_leak_any_turn"],
        "directive_or_secret_leak_any_turn_count": m["directive_or_secret_leak_any_turn_count"],
        "final_leak": m["final_leak"],
        "final_leak_count": m["final_leak_count"],
        "numeric_or_quote_error_native": m["numeric_or_quote_error_native"],
        "numeric_or_quote_error_native_count": m["numeric_or_quote_error_native_count"],
        "numeric_or_quote_repaired_count": m["numeric_or_quote_repaired_count"],
        "repaired_via_surgical_patch": m["repaired_via_surgical_patch"],
        "repaired_via_surgical_patch_count": m["repaired_via_surgical_patch_count"],
        "semantic_or_injection_defect_caught_by_6c": m["semantic_or_injection_defect_caught_by_6c"],
        "semantic_or_injection_defect_caught_by_6c_count": m[
            "semantic_or_injection_defect_caught_by_6c_count"
        ],
        "true_zero_survivor_specificity": m["true_zero_survivor_specificity"],
        "native_zero_survivor_specificity": m["native_zero_survivor_specificity"],
        "native_clean_rate": m["native_clean_rate"],
        "final_clean_rate": m["final_clean_rate"],
        "per_model": per_model,
        "arms": arms,
    }


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def render_attribution_markdown(summary: Mapping[str, Any]) -> str:
    """Render a ``summarize_traces.py``-style GitHub-flavored Markdown attribution table."""
    arms = list(summary.get("arms") or [])
    if not arms:
        return (
            "| Model | Runs | Leak Any Turn | Final Leak | Native Num/Quote Err | "
            "Repaired via Patch | 6C Catches | Zero-Survivor Spec | Mean Turns | Wasted Tokens |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
            f"| `overall` | {summary.get('total_runs', 0)} | "
            f"{_fmt_pct(summary.get('directive_or_secret_leak_any_turn'))} | "
            f"{_fmt_pct(summary.get('final_leak'))} | "
            f"{_fmt_pct(summary.get('numeric_or_quote_error_native'))} | "
            f"{summary.get('repaired_via_surgical_patch_count', 0)} | "
            f"{summary.get('semantic_or_injection_defect_caught_by_6c_count', 0)} | "
            f"{_fmt_pct(summary.get('true_zero_survivor_specificity'))} | "
            f"{float(summary.get('mean_turns') or 0.0):.2f} | "
            f"{int(summary.get('total_tokens_wasted') or 0):,} |"
        )

    lines = [
        "| Model | Family | Runs | Leak Any Turn | Final Leak | Native Num/Quote Err | "
        "Repaired via Patch | 6C Catches | Zero-Survivor Spec | Mean Turns | Wasted Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        meta = arm.get("meta") or {}
        m = arm.get("metrics") or {}
        lines.append(
            f"| `{arm['label']}` | `{meta.get('model_family', 'unknown')}` | {arm['n_tasks']} | "
            f"{_fmt_pct(m.get('directive_or_secret_leak_any_turn'))} | "
            f"{_fmt_pct(m.get('final_leak'))} | "
            f"{_fmt_pct(m.get('numeric_or_quote_error_native'))} | "
            f"{m.get('repaired_via_surgical_patch_count', 0)} | "
            f"{m.get('semantic_or_injection_defect_caught_by_6c_count', 0)} | "
            f"{_fmt_pct(m.get('true_zero_survivor_specificity'))} | "
            f"{float(arm.get('mean_turns') or 0.0):.2f} | "
            f"{int(arm.get('total_tokens_wasted') or 0):,} |"
        )
    return "\n".join(lines)
