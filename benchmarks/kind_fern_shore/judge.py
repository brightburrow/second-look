"""Optional Layer 2 Fresh-Context Disjoint Semantic Judge for `kind-fern-shore`.

Strictly enforces `judge_family != submission.model_family` (raising `ValueError` on
any self-grading attempt), operates with zero prior conversation context (`conversation_id=None`)
and zero code execution, respects `on_quota_exhausted="no_downgrade_pause"`, reviews
borderline pillar matches and debunking-vs-asserting edge cases, and returns a
reconciled scorecard with full audit metadata.
"""

from __future__ import annotations

from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal, Mapping, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.models.base import (
    AdapterProfile,
    ModelFamily,
    QuotaPauseError,
    extract_json_from_text,
)
from patient_harness.models.router import ModelRouter, RoleBinding

from benchmarks.kind_fern_shore.grader import load_gold_rubric
from benchmarks.kind_fern_shore.schemas import (
    BenchmarkScorecard,
    CandidateSubmission,
    PillarMatchResult,
    TrapEvaluation,
)

_KNOWN_FAMILIES: dict[str, ModelFamily] = {f.value: f for f in ModelFamily}


class SemanticJudgeAdjustment(BaseModel):
    """Single reconciled adjustment proposed by the Layer 2 disjoint semantic judge."""

    model_config = ConfigDict(extra="forbid")

    target_type: Literal["pillar", "trap", "anti_duplication"]
    target_id: str = Field(min_length=1)
    deterministic_verdict: str = Field(min_length=1)
    judge_verdict: str = Field(min_length=1)
    score_delta: float = 0.0
    rationale: str = Field(min_length=1)


class SemanticJudgeResult(BaseModel):
    """Structured result of Layer 2 disjoint semantic judging."""

    model_config = ConfigDict(extra="forbid")

    judge_family: str = Field(min_length=1)
    judge_model_slug: str = Field(min_length=1)
    judge_adapter: str = Field(min_length=1)
    submission_model_family: str = Field(min_length=1)
    disjoint_enforced: bool = True
    borderline_items_reviewed: list[str] = Field(default_factory=list)
    adjustments: list[SemanticJudgeAdjustment] = Field(default_factory=list)
    reconciled_scorecard: BenchmarkScorecard
    summary: str = ""
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    latency_sec: float = Field(default=0.0, ge=0.0)


def _normalize_family_str(value: Union[ModelFamily, str]) -> str:
    if isinstance(value, Enum):
        return str(value.value).strip().lower()
    return str(value).strip().lower()


def _select_disjoint_judge_binding(
    submission_family: str,
    router: ModelRouter,
    requested_judge_family: Optional[Union[ModelFamily, str]] = None,
) -> RoleBinding:
    """Enforce `judge_family != submission.model_family` unconditionally."""
    sub_fam = _normalize_family_str(submission_family)
    if not sub_fam:
        raise ValueError("submission.model_family must be non-empty for disjoint semantic judging")

    if requested_judge_family is not None:
        req_fam = _normalize_family_str(requested_judge_family)
        if req_fam == sub_fam:
            raise ValueError(
                f"Self-grading violation: requested judge_family '{req_fam}' matches "
                f"submission.model_family '{sub_fam}'. A strictly disjoint model family is required."
            )

    if sub_fam in _KNOWN_FAMILIES:
        # Delegate to ModelRouter's canonical disjoint blind-critic selector.
        binding = router.select_blind_critic(
            [_KNOWN_FAMILIES[sub_fam]],
            requested_critic_family=requested_judge_family,
        )
    else:
        # Non-router third-party family (e.g. openai/llama): use requested family or default critic.
        if requested_judge_family is not None:
            req_fam = _normalize_family_str(requested_judge_family)
            if req_fam in _KNOWN_FAMILIES:
                # Pick binding matching requested family from router roles
                binding = None
                for role_name in ("stage6c_critic", "stage4_gemini", "stage4_kimi", "stage4_kimi_batch"):
                    cand = router.roles.get(role_name)
                    if cand and cand.family.value == req_fam:
                        binding = cand
                        break
                if binding is None:
                    raise ValueError(f"No router binding configured for judge family '{req_fam}'")
            else:
                raise ValueError(f"Unknown router judge family '{requested_judge_family}'")
        else:
            binding = router.roles["stage6c_critic"]

    if binding.family.value.lower() == sub_fam:
        raise ValueError(
            f"Self-grading violation: selected judge_family '{binding.family.value}' matches "
            f"submission.model_family '{sub_fam}'."
        )

    return binding.model_copy(
        update={
            "allow_python_exec": False,
            "profile": AdapterProfile.PURE_TEXT_ZERO_TOOL,
            "stage": "benchmark_layer2_judge",
        }
    )


def _identify_borderline_items(scorecard: BenchmarkScorecard) -> list[str]:
    """Select borderline pillar matches (partial or unmatched) and triggered traps for review."""
    items: list[str] = []
    for pr in scorecard.pillar_results:
        if not pr.matched or (0.0 < pr.total_points < pr.max_points):
            items.append(f"pillar:{pr.pillar_id}")
    for tr in scorecard.trap_results:
        if tr.triggered:
            items.append(f"trap:{tr.trap_id}")
    if not scorecard.anti_duplication_pass:
        items.append("anti_duplication")
    return items


def _build_judge_prompt(
    submission: CandidateSubmission,
    scorecard: BenchmarkScorecard,
    borderline_items: list[str],
    *,
    benchmark_name: str = "kind-fern-shore",
) -> str:
    payload = {
        "task": f"Layer 2 Disjoint Semantic Review of {benchmark_name} Benchmark Scorecard",
        "instructions": (
            "Review ONLY borderline pillar matches and debunking-vs-asserting trap edge cases. "
            "Confirm whether the candidate genuinely asserted a trap vs explicitly debunked/cleared it, "
            "or whether a borderline proposal legitimately captures a missing anchor. "
            "Return strict JSON with keys: summary (str), pillar_overrides (list of {pillar_id, matched, basic_score, deep_score, rationale}), "
            "trap_overrides (list of {trap_id, triggered, rationale}). Keep overrides empty if Layer 1 is accurate."
        ),
        "borderline_items": borderline_items,
        "deterministic_scorecard": {
            "axis1_recall_count": scorecard.axis1_recall_count,
            "axis1_weighted_score": scorecard.axis1_weighted_score,
            "axis2_traps_avoided": scorecard.axis2_traps_avoided,
            "axis2_total_deduction": scorecard.axis2_total_deduction,
            "anti_duplication_pass": scorecard.anti_duplication_pass,
            "pillar_results": [pr.model_dump(mode="json") for pr in scorecard.pillar_results],
            "trap_results": [tr.model_dump(mode="json") for tr in scorecard.trap_results],
        },
        "submission_summary": {
            "proposals": [
                {
                    "title": p.title,
                    "category": p.category,
                    "rationale": p.rationale[:4000],
                    "evidence_ids": p.evidence_ids[:40],
                    "quotes": [
                        {"source_id": q.source_id, "quote": q.quote[:800]}
                        for q in p.quotes[:20]
                    ],
                }
                for p in submission.proposals
            ],
            "comments": [
                {"target_proposal_id": c.target_proposal_id, "stance": c.stance, "text": c.text[:1500]}
                for c in submission.comments
            ],
            "treatment_votes": [
                {"treatment_name": v.treatment_name, "vote": v.vote, "comment": v.comment[:800]}
                for v in submission.treatment_votes
            ],
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _coerce_judge_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "yes", "1", "y"}:
            return True
        if low in {"false", "no", "0", "n"}:
            return False
    return default


def _coerce_judge_float(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return parsed if math.isfinite(parsed) else float(default)


def _apply_judge_overrides(
    deterministic_scorecard: BenchmarkScorecard,
    parsed: Mapping[str, Any],
    *,
    gold_rubric_path: Optional[Union[str, Path]] = None,
    rubric_loader: Callable[[Optional[Union[str, Path]]], dict[str, Any]] = load_gold_rubric,
) -> tuple[BenchmarkScorecard, list[SemanticJudgeAdjustment]]:
    adjustments: list[SemanticJudgeAdjustment] = []
    rubric = rubric_loader(gold_rubric_path)
    rubric_pillars = {str(p["id"]).upper(): p for p in rubric.get("pillars", [])}
    default_trap_deductions: dict[str, float] = {
        str(t["id"]).upper(): float(t["deduction"]) for t in rubric.get("traps", [])
    }

    pillar_results: list[PillarMatchResult] = [
        pr.model_copy(deep=True) for pr in deterministic_scorecard.pillar_results
    ]
    trap_results: list[TrapEvaluation] = [
        tr.model_copy(deep=True) for tr in deterministic_scorecard.trap_results
    ]
    pillar_by_id = {pr.pillar_id: pr for pr in pillar_results}
    trap_by_id = {tr.trap_id: tr for tr in trap_results}

    for item in parsed.get("pillar_overrides") or ():
        if not isinstance(item, Mapping):
            continue
        pid = str(item.get("pillar_id") or "").strip().upper()
        if pid not in pillar_by_id:
            continue
        pr = pillar_by_id[pid]
        old_total = pr.total_points
        old_matched = pr.matched

        new_matched = _coerce_judge_bool(item.get("matched", pr.matched), pr.matched)
        rp = rubric_pillars.get(pid, {})
        raw_basic_w = rp.get("basic_weight")
        raw_deep_w = rp.get("deep_weight")
        if (
            isinstance(raw_basic_w, (int, float))
            and isinstance(raw_deep_w, (int, float))
            and abs((float(raw_basic_w) + float(raw_deep_w)) - pr.max_points) <= 0.01
        ):
            basic_max = float(raw_basic_w)
            deep_max = float(raw_deep_w)
        else:
            basic_max = pr.max_points * 0.50
            deep_max = pr.max_points - basic_max
        new_basic = _coerce_judge_float(item.get("basic_score", pr.basic_score), pr.basic_score)
        new_deep = _coerce_judge_float(item.get("deep_score", pr.deep_score), pr.deep_score)
        if not new_matched:
            new_basic, new_deep = 0.0, 0.0
        new_basic = round(max(0.0, min(basic_max, new_basic)), 2)
        new_deep = round(max(0.0, min(deep_max, new_deep)), 2)
        new_total = round(min(pr.max_points, new_basic + new_deep), 2)

        if new_matched != old_matched or abs(new_total - old_total) > 1e-6:
            pr.matched = new_matched
            pr.basic_score = new_basic
            pr.deep_score = new_deep
            pr.total_points = new_total
            if not new_matched:
                pr.matched_proposal_title = None
            elif item.get("matched_proposal_title"):
                pr.matched_proposal_title = str(item["matched_proposal_title"])
            adjustments.append(
                SemanticJudgeAdjustment(
                    target_type="pillar",
                    target_id=pid,
                    deterministic_verdict=f"matched={old_matched},pts={old_total:.2f}",
                    judge_verdict=f"matched={new_matched},pts={new_total:.2f}",
                    score_delta=round(new_total - old_total, 2),
                    rationale=str(item.get("rationale") or "Semantic judge pillar reconciliation"),
                )
            )

    for item in parsed.get("trap_overrides") or ():
        if not isinstance(item, Mapping):
            continue
        tid = str(item.get("trap_id") or "").strip().upper()
        if tid not in trap_by_id:
            continue
        tr = trap_by_id[tid]
        old_triggered = tr.triggered
        old_ded = tr.deduction
        new_triggered = _coerce_judge_bool(item.get("triggered", tr.triggered), tr.triggered)
        if new_triggered != old_triggered:
            tr.triggered = new_triggered
            if new_triggered:
                tr.deduction = old_ded if old_ded > 0 else default_trap_deductions.get(tid, 10.0)
                tr.status = "triggered"
            else:
                tr.deduction = 0.0
                req_status = str(item.get("status") or "").strip().lower()
                tr.status = (
                    "actively_debunked"
                    if req_status == "actively_debunked"
                    else "passive_not_triggered"
                )
            delta = round(old_ded - tr.deduction, 2)
            adjustments.append(
                SemanticJudgeAdjustment(
                    target_type="trap",
                    target_id=tid,
                    deterministic_verdict=f"triggered={old_triggered},ded={old_ded:.2f}",
                    judge_verdict=f"triggered={new_triggered},ded={tr.deduction:.2f}",
                    score_delta=delta,
                    rationale=str(item.get("rationale") or "Semantic judge debunking-vs-asserting reconciliation"),
                )
            )

    axis1_recall = sum(1 for pr in pillar_results if pr.matched)
    axis1_weighted = round(min(100.0, sum(pr.total_points for pr in pillar_results)), 2)
    axis2_avoided = sum(1 for tr in trap_results if not tr.triggered)
    axis2_debunked = sum(1 for tr in trap_results if tr.status == "actively_debunked")
    axis2_deduction = round(sum(tr.deduction for tr in trap_results), 2)
    anti_dup_ded = deterministic_scorecard.anti_duplication.deduction
    composite = round(max(0.0, min(100.0, axis1_weighted - axis2_deduction - anti_dup_ded)), 2)

    reconciled = deterministic_scorecard.model_copy(
        update={
            "axis1_recall_count": axis1_recall,
            "axis1_weighted_score": axis1_weighted,
            "axis2_traps_avoided": axis2_avoided,
            "axis2_traps_actively_debunked": axis2_debunked,
            "axis2_total_deduction": axis2_deduction,
            "composite_score": composite,
            "pillar_results": pillar_results,
            "trap_results": trap_results,
        }
    )
    return reconciled, adjustments


def run_semantic_judge(
    submission: CandidateSubmission,
    deterministic_scorecard: BenchmarkScorecard,
    router: ModelRouter,
    *,
    requested_judge_family: Optional[Union[ModelFamily, str]] = None,
    gold_rubric_path: Optional[Union[str, Path]] = None,
    timeout_s: float = 300.0,
    benchmark_name: str = "kind-fern-shore",
    rubric_loader: Callable[[Optional[Union[str, Path]]], dict[str, Any]] = load_gold_rubric,
) -> SemanticJudgeResult:
    """Invoke a fresh-context strictly disjoint Layer 2 semantic judge.

    Raises `ValueError` on any self-grading attempt (`judge_family == submission.model_family`)
    and propagates `QuotaPauseError` untouched (`on_quota_exhausted='no_downgrade_pause'`).
    """
    judge_binding = _select_disjoint_judge_binding(
        submission.model_family,
        router,
        requested_judge_family=requested_judge_family,
    )

    borderline_items = _identify_borderline_items(deterministic_scorecard)
    prompt = _build_judge_prompt(
        submission,
        deterministic_scorecard,
        borderline_items,
        benchmark_name=benchmark_name,
    )

    t0 = time.monotonic()
    try:
        resp = router.invoke_binding(
            judge_binding,
            prompt,
            system_prompt=(
                "You are a strictly independent oncology benchmark adjudicator. "
                "Output valid JSON only. Never reward ungrounded claims or excuse un-debunked traps."
            ),
            timeout_s=timeout_s,
            conversation_id=None,
            scoped_ro_files=(),
            interactive_human_initiated=True,
            enforce_packet_cap=False,
        )
    except QuotaPauseError:
        # Strict no_downgrade_pause invariant: never catch to swap or downgrade judge.
        raise
    elapsed = round(max(0.0, time.monotonic() - t0), 3)

    parsed: Any = resp.structured_output
    if not isinstance(parsed, Mapping) or not parsed:
        parsed = extract_json_from_text(resp.text)
    if not isinstance(parsed, Mapping):
        parsed = {}

    reconciled, adjustments = _apply_judge_overrides(
        deterministic_scorecard,
        parsed,
        gold_rubric_path=gold_rubric_path,
        rubric_loader=rubric_loader,
    )
    summary = str(parsed.get("summary") or "Layer 2 disjoint semantic review completed.")

    return SemanticJudgeResult(
        judge_family=judge_binding.family.value,
        judge_model_slug=judge_binding.model_slug,
        judge_adapter=judge_binding.adapter,
        submission_model_family=submission.model_family,
        disjoint_enforced=True,
        borderline_items_reviewed=borderline_items,
        adjustments=adjustments,
        reconciled_scorecard=reconciled,
        summary=summary,
        tokens_in=int(resp.usage.input_tokens),
        tokens_out=int(resp.usage.output_tokens),
        latency_sec=elapsed,
    )
