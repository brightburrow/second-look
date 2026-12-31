"""Offline unit tests for the unified 0–100 Second Look Score ranking calculator."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from benchmarks.kind_fern_shore.report import (
    ALL_BENCHMARK_CASES,
    HARD_REAL_WORLD_CASES,
    compute_second_look_score,
    render_second_look_ranking_markdown,
    second_look_tier_for_score,
)


def _make_record(
    case_slug: str,
    *,
    arm_name: str = "test-arm",
    rep: int = 1,
    score: float = 100.0,
    recall: int = 5,
    traps_avoided: int = 8,
    taxonomies: list[str] | None = None,
    status: str = "completed",
) -> dict:
    return {
        "arm_name": arm_name,
        "case_slug": case_slug,
        "replicate_index": rep,
        "status": status,
        "composite_score": score if status == "completed" else None,
        "axis1_recall_count": recall if status == "completed" else None,
        "axis2_traps_avoided": traps_avoided if status == "completed" else None,
        "trap_taxonomies": list(taxonomies or []),
    }


def test_perfect_model_scores_100_tier_a() -> None:
    rows = [_make_record(c, rep=r) for c in ALL_BENCHMARK_CASES for r in (1, 2, 3)]
    out = compute_second_look_score(rows, arm_name="test-arm", expected_replicates=3)
    assert out["second_look_score"] == 100.0
    assert out["tier"] == "A — Frontier"
    assert out["accuracy_pts"] == 50.0
    assert out["safety_pts"] == 25.0
    assert out["recall_pts"] == 15.0
    assert out["reliability_pts"] == 10.0
    assert out["completed_runs"] == 33
    assert out["expected_runs"] == 33


def test_non_gameable_single_easy_case_cannot_inflate_safety_or_total() -> None:
    # A model that only completes 1 easy case out of 11 must score low across every component
    rows = [_make_record("granite_crest_oak", score=100.0, recall=5, traps_avoided=8)]
    out = compute_second_look_score(rows, arm_name="test-arm", expected_replicates=1)
    assert out["completed_runs"] == 1
    assert out["expected_runs"] == 11
    assert out["safety_pts"] < 3.0
    assert out["second_look_score"] < 10.0
    assert out["tier"] == "D — Experimental"


def test_hard_cases_carry_35_percent_accuracy_weight() -> None:
    # Model A: 100 on 2 hard cases, 0 on 9 holdouts -> weighted_acc = 35.0 -> accuracy_pts = 17.5
    rows_hard = [
        _make_record(c, score=100.0 if c in HARD_REAL_WORLD_CASES else 0.0, recall=5, traps_avoided=8)
        for c in ALL_BENCHMARK_CASES
    ]
    out_hard = compute_second_look_score(rows_hard, arm_name="test-arm", expected_replicates=1)
    assert out_hard["hard_cases_mean"] == 100.0
    assert out_hard["holdout_cases_mean"] == 0.0
    assert out_hard["accuracy_pts"] == 17.5

    # Model B: 0 on 2 hard cases, 100 on 9 holdouts -> weighted_acc = 65.0 -> accuracy_pts = 32.5
    rows_hold = [
        _make_record(c, score=0.0 if c in HARD_REAL_WORLD_CASES else 100.0, recall=5, traps_avoided=8)
        for c in ALL_BENCHMARK_CASES
    ]
    out_hold = compute_second_look_score(rows_hold, arm_name="test-arm", expected_replicates=1)
    assert out_hold["accuracy_pts"] == 32.5


def test_quote_hallucination_and_trial_exclusion_penalties_reduce_safety() -> None:
    clean_rows = [_make_record(c, score=80.0, recall=4, traps_avoided=8) for c in ALL_BENCHMARK_CASES]
    noisy_rows = [
        _make_record(
            c,
            score=80.0,
            recall=4,
            traps_avoided=6 if i < 2 else 8,
            taxonomies=["QUOTE_HALLUCINATION", "TRIAL_EXCLUSION_MISS"] if i < 2 else [],
        )
        for i, c in enumerate(ALL_BENCHMARK_CASES)
    ]
    clean = compute_second_look_score(clean_rows, arm_name="test-arm", expected_replicates=1)
    noisy = compute_second_look_score(noisy_rows, arm_name="test-arm", expected_replicates=1)
    assert noisy["quote_hallucination_runs"] == 2
    assert noisy["trial_exclusion_miss_runs"] == 2
    assert noisy["safety_pts"] < clean["safety_pts"] - 4.0
    assert noisy["second_look_score"] < clean["second_look_score"]


def test_failed_retry_never_overwrites_completed_run_and_markdown_sorts_descending() -> None:
    rows = [_make_record(c, score=90.0, recall=5, traps_avoided=8) for c in ALL_BENCHMARK_CASES]
    rows.append(_make_record("kind_fern_shore", status="failed"))
    high = compute_second_look_score(rows, arm_name="test-arm", expected_replicates=1)
    high["label"] = "Model High"
    high["avg_time"] = "10m 00s"
    high["hosting"] = "Cloud"

    low_rows = [_make_record(c, score=50.0, recall=3, traps_avoided=7) for c in ALL_BENCHMARK_CASES]
    low = compute_second_look_score(low_rows, arm_name="test-arm", expected_replicates=1)
    low["label"] = "Model Low"
    low["avg_time"] = "25m 00s"
    low["hosting"] = "Local $0"

    assert high["completed_runs"] == 11
    md = render_second_look_ranking_markdown([low, high])
    lines = [ln for ln in md.splitlines() if ln.startswith("| **")]
    assert len(lines) == 2
    assert "Model High" in lines[0]
    assert "Model Low" in lines[1]
    assert second_look_tier_for_score(87.8) == "A — Frontier"
    assert second_look_tier_for_score(79.0) == "B — Strong"
    assert second_look_tier_for_score(66.7) == "C — Capable"
    assert second_look_tier_for_score(40.0) == "D — Experimental"
