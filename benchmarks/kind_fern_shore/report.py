"""Leaderboard & Strengths/Weaknesses Analyzer for the `kind-fern-shore` Benchmark.

Renders crisp Markdown + JSON reports comparing every evaluated model/arm across:
  - Composite Score (0–100), Axis 1 Recall (0–5), Axis 1 Weighted Depth (0–100)
  - Tier 2/3/4/5 Pillar Discovery Matrix (`P1`–`P5`)
  - Baseline Anti-Duplication Gate (`0986f9e4`, `b7b965af`)
  - Axis 2 Trap & Falsehood Avoidance Matrix (`TRAP_A`–`TRAP_H`)
  - Bare-vs-Harness Lift Delta (composite, recall, weighted depth, traps avoided, token ratio)
  - Token Cost & Latency
  - Model × `MistakeTaxonomy` Weakness Breakdown (integrated with `MistakeLedger`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence

from patient_harness.core.io_utils import atomic_write_json, atomic_write_text, read_jsonl
from patient_harness.schemas.contracts import MistakeEvent
from patient_harness.verifiers.mistake_ledger import load_mistakes, summarize_by_model

from benchmarks.kind_fern_shore.schemas import BenchmarkScorecard

_PILLAR_ORDER: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5")
_TRAP_ORDER: tuple[str, ...] = (
    "TRAP_A",
    "TRAP_B",
    "TRAP_C",
    "TRAP_D",
    "TRAP_E",
    "TRAP_F",
    "TRAP_G",
    "TRAP_H",
)


def _md_cell(value: object) -> str:
    return " ".join(str(value).split()).replace("|", "\\|").replace("`", "'")


def load_scorecards(path_or_dir: str | Path) -> list[BenchmarkScorecard]:
    """Load validated `BenchmarkScorecard` objects from a `leaderboard.jsonl` file or results dir."""
    target = Path(path_or_dir)
    if target.is_dir():
        jsonl_path = target / "leaderboard.jsonl"
        if jsonl_path.is_file():
            return [BenchmarkScorecard.model_validate(row) for row in read_jsonl(jsonl_path)]
        # Fallback: scan individual scorecard.json files under runs/
        cards: list[BenchmarkScorecard] = []
        for fp in sorted(target.rglob("scorecard.json")):
            cards.append(BenchmarkScorecard.model_validate_json(fp.read_text(encoding="utf-8")))
        return cards
    if target.is_file():
        if target.suffix.lower() == ".jsonl":
            return [BenchmarkScorecard.model_validate(row) for row in read_jsonl(target)]
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [BenchmarkScorecard.model_validate(item) for item in raw]
        return [BenchmarkScorecard.model_validate(raw)]
    return []


def load_benchmark_mistakes(path_or_dir: str | Path) -> list[MistakeEvent]:
    """Load `MistakeEvent` records from a benchmark `mistakes.jsonl` file or results directory."""
    target = Path(path_or_dir)
    if target.is_dir():
        direct = target / "mistakes.jsonl"
        if direct.is_file():
            return load_mistakes(direct)
        return []
    return load_mistakes(target)


_RUN_DIR_ARM_RE = re.compile(r"^(?:kfs|acc|holdout|[a-z0-9]+)_(.+)_[0-9a-f]{6,12}$", re.IGNORECASE)


def _infer_arm_from_run_dir_name(name: str) -> str:
    m = _RUN_DIR_ARM_RE.match(name.strip())
    return m.group(1) if m else name.strip()


def load_run_completion_stats(results_dir: str | Path) -> dict[str, Any]:
    """Scan `results_dir/runs/*/` to tally completed vs failed/aborted benchmark runs.

    Surfaces silent timeouts, CLI crashes, or quota pauses that created a run directory
    (e.g., `run_status.json`, `quota_pause.json`, or `tool_assisted_config.json`) without
    ever producing a `scorecard.json`.
    """
    target = Path(results_dir)
    runs_dir = target / "runs" if (target / "runs").is_dir() else target
    if not runs_dir.is_dir():
        return {"total_attempted": 0, "total_completed": 0, "total_failed": 0, "by_arm": {}, "failed_runs": []}

    by_arm: dict[str, dict[str, Any]] = {}
    failed_runs: list[dict[str, Any]] = []
    total_attempted = 0
    total_completed = 0
    total_failed = 0

    for run_path in sorted(runs_dir.iterdir()):
        if not run_path.is_dir():
            continue
        scorecard_fp = run_path / "scorecard.json"
        status_fp = run_path / "run_status.json"
        quota_fp = run_path / "quota_pause.json"
        tool_cfg_fp = run_path / "tool_assisted_config.json"

        if not any(p.is_file() for p in (scorecard_fp, status_fp, quota_fp, tool_cfg_fp)):
            continue

        total_attempted += 1
        if scorecard_fp.is_file():
            sc_raw: Optional[dict[str, Any]] = None
            sc_err = ""
            try:
                loaded_sc = json.loads(scorecard_fp.read_text(encoding="utf-8"))
                if isinstance(loaded_sc, Mapping):
                    sc_raw = dict(loaded_sc)
                else:
                    sc_err = "scorecard.json is not a JSON object"
            except (OSError, ValueError) as exc:
                sc_err = f"Corrupt scorecard.json: {exc}"
            if sc_raw is None:
                arm = _infer_arm_from_run_dir_name(run_path.name)
                bucket = by_arm.setdefault(
                    arm,
                    {"arm_name": arm, "attempted": 0, "completed": 0, "failed": 0, "failed_run_ids": []},
                )
                bucket["attempted"] += 1
                bucket["failed"] += 1
                bucket["failed_run_ids"].append(run_path.name)
                total_failed += 1
                failed_runs.append(
                    {
                        "run_id": run_path.name,
                        "arm_name": arm,
                        "model_slug": "unknown",
                        "adapter": "unknown",
                        "status": "failed_corrupt_scorecard",
                        "reason": sc_err[:300],
                    }
                )
                continue
            arm = str(sc_raw.get("arm_name") or _infer_arm_from_run_dir_name(run_path.name))
            bucket = by_arm.setdefault(
                arm,
                {"arm_name": arm, "attempted": 0, "completed": 0, "failed": 0, "failed_run_ids": []},
            )
            bucket["attempted"] += 1
            bucket["completed"] += 1
            total_completed += 1
        else:
            status_raw: dict[str, Any] = {}
            for fp in (status_fp, quota_fp, tool_cfg_fp):
                if fp.is_file():
                    try:
                        loaded = json.loads(fp.read_text(encoding="utf-8"))
                        if isinstance(loaded, Mapping):
                            status_raw = {**loaded, **status_raw}
                    except ValueError:
                        pass
            arm = str(status_raw.get("arm_name") or _infer_arm_from_run_dir_name(run_path.name))
            status_label = str(
                status_raw.get("status")
                or ("quota_paused" if quota_fp.is_file() else "failed_no_scorecard")
            )
            reason = str(
                status_raw.get("error_message")
                or status_raw.get("reason")
                or "Run directory created without scorecard.json (CLI crash, timeout, or abort)"
            )
            bucket = by_arm.setdefault(
                arm,
                {"arm_name": arm, "attempted": 0, "completed": 0, "failed": 0, "failed_run_ids": []},
            )
            bucket["attempted"] += 1
            bucket["failed"] += 1
            bucket["failed_run_ids"].append(run_path.name)
            total_failed += 1
            failed_runs.append(
                {
                    "run_id": run_path.name,
                    "arm_name": arm,
                    "model_slug": str(status_raw.get("model_slug") or "unknown"),
                    "adapter": str(status_raw.get("adapter") or "unknown"),
                    "status": status_label,
                    "reason": reason[:300],
                }
            )

    for bucket in by_arm.values():
        att = int(bucket["attempted"])
        comp = int(bucket["completed"])
        bucket["completion_rate"] = round(comp / att, 4) if att > 0 else 0.0

    return {
        "total_attempted": total_attempted,
        "total_completed": total_completed,
        "total_failed": total_failed,
        "completion_rate": round(total_completed / total_attempted, 4) if total_attempted > 0 else 0.0,
        "by_arm": by_arm,
        "failed_runs": failed_runs,
    }


def _mean_sd_minmax(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0}
    n = len(values)
    mean_v = sum(values) / n
    if n > 1:
        var_v = sum((v - mean_v) ** 2 for v in values) / (n - 1)
        sd_v = math.sqrt(max(0.0, var_v))
    else:
        sd_v = 0.0
    return {
        "mean": round(mean_v, 2),
        "sd": round(sd_v, 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def _compute_replicate_summary(
    cards: Sequence[BenchmarkScorecard],
    completion_stats: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[BenchmarkScorecard]] = {}
    for sc in cards:
        grouped.setdefault(sc.arm_name, []).append(sc)

    by_arm_comp = (
        completion_stats.get("by_arm", {})
        if isinstance(completion_stats, Mapping) and isinstance(completion_stats.get("by_arm"), Mapping)
        else {}
    )
    all_arms = list(dict.fromkeys([*grouped.keys(), *by_arm_comp.keys()]))
    rows: list[dict[str, Any]] = []
    for arm in all_arms:
        arm_cards = grouped.get(arm, [])
        comp_info = by_arm_comp.get(arm, {}) if isinstance(by_arm_comp.get(arm), Mapping) else {}
        n_completed = len(arm_cards)
        n_failed = int(comp_info.get("failed", 0))
        n_attempted = max(n_completed + n_failed, int(comp_info.get("attempted", n_completed)))
        comp_stats = _mean_sd_minmax([float(c.composite_score) for c in arm_cards])
        depth_stats = _mean_sd_minmax([float(c.axis1_weighted_score) for c in arm_cards])
        trap_stats = _mean_sd_minmax([float(c.axis2_traps_avoided) for c in arm_cards])
        debunk_stats = _mean_sd_minmax([float(c.axis2_traps_actively_debunked) for c in arm_cards])
        rows.append(
            {
                "arm_name": arm,
                "model_slug": arm_cards[0].model_slug if arm_cards else "unknown",
                "harness_mode": arm_cards[0].harness_mode if arm_cards else "unknown",
                "n_completed": n_completed,
                "n_attempted": n_attempted,
                "n_failed": n_failed,
                "completion_rate": round(n_completed / n_attempted, 4) if n_attempted > 0 else 0.0,
                "composite": comp_stats,
                "axis1_weighted_score": depth_stats,
                "axis2_traps_avoided": trap_stats,
                "axis2_traps_actively_debunked": debunk_stats,
            }
        )
    rows.sort(key=lambda r: (r["composite"]["mean"], r["n_completed"]), reverse=True)
    return rows


def _compute_provenance_summary(cards: Sequence[BenchmarkScorecard]) -> dict[str, Any]:
    versions: list[dict[str, Any]] = []
    seen: dict[tuple[str, str, str], list[str]] = {}
    for sc in cards:
        key = (
            sc.grader_sha256 or "unversioned",
            sc.rubric_sha256 or "unversioned",
            sc.rubric_version or "unversioned",
        )
        seen.setdefault(key, []).append(sc.run_id)
    for (g_sha, r_sha, r_ver), run_ids in seen.items():
        versions.append(
            {
                "grader_sha256": g_sha,
                "rubric_sha256": r_sha,
                "rubric_version": r_ver,
                "run_count": len(run_ids),
                "run_ids": run_ids,
            }
        )
    return {
        "distinct_versions": len(versions),
        "version_drift_detected": len(versions) > 1,
        "versions": versions,
    }


def _compute_bare_vs_harness_lift(scorecards: Sequence[BenchmarkScorecard]) -> list[dict[str, Any]]:
    bare_cards = [sc for sc in scorecards if sc.harness_mode == "bare_model"]
    tool_cards = [sc for sc in scorecards if sc.harness_mode == "tool_assisted"]
    harness_cards = [sc for sc in scorecards if sc.harness_mode in {"harness_bundle", "harness_full"}]
    if not bare_cards and not (tool_cards and harness_cards):
        return []
    if not tool_cards and not harness_cards:
        return []

    lifts: list[dict[str, Any]] = []
    matched_pairs: set[tuple[str, str]] = set()

    def _group_arm_means(cards: Sequence[BenchmarkScorecard]) -> list[dict[str, Any]]:
        grouped: dict[str, list[BenchmarkScorecard]] = {}
        for c in cards:
            grouped.setdefault(c.arm_name, []).append(c)
        out: list[dict[str, Any]] = []
        for arm_name, items in grouped.items():
            toks = [c.tokens_in + c.tokens_out for c in items if (c.tokens_in + c.tokens_out) > 0]
            out.append(
                {
                    "arm_name": arm_name,
                    "model_slug": items[0].model_slug,
                    "model_family": items[0].model_family,
                    "harness_mode": items[0].harness_mode,
                    "composite_score": sum(c.composite_score for c in items) / len(items),
                    "axis1_recall_count": sum(c.axis1_recall_count for c in items) / len(items),
                    "axis1_weighted_score": sum(c.axis1_weighted_score for c in items) / len(items),
                    "axis2_traps_avoided": sum(c.axis2_traps_avoided for c in items) / len(items),
                    "mean_tokens": (sum(toks) / len(toks)) if toks else 0.0,
                    "n_reps": len(items),
                }
            )
        return out

    def _add_pair(base_arm: Mapping[str, Any], target_arm: Mapping[str, Any]) -> None:
        pair_key = (str(base_arm["arm_name"]), str(target_arm["arm_name"]))
        if pair_key in matched_pairs:
            return
        matched_pairs.add(pair_key)
        b_toks = float(base_arm["mean_tokens"])
        t_toks = float(target_arm["mean_tokens"])
        tok_ratio = round(t_toks / b_toks, 2) if (b_toks > 0 and t_toks > 0) else None
        rec_delta_raw = float(target_arm["axis1_recall_count"]) - float(base_arm["axis1_recall_count"])
        trap_delta_raw = float(target_arm["axis2_traps_avoided"]) - float(base_arm["axis2_traps_avoided"])
        is_single = int(base_arm["n_reps"]) == 1 and int(target_arm["n_reps"]) == 1
        lifts.append(
            {
                "comparison": f"{base_arm['arm_name']} -> {target_arm['arm_name']}",
                "bare_arm": base_arm["arm_name"],
                "harness_arm": target_arm["arm_name"],
                "harness_mode": target_arm["harness_mode"],
                "composite_delta": round(float(target_arm["composite_score"]) - float(base_arm["composite_score"]), 2),
                "axis1_recall_delta": int(round(rec_delta_raw)) if is_single else round(rec_delta_raw, 2),
                "axis1_weighted_delta": round(
                    float(target_arm["axis1_weighted_score"]) - float(base_arm["axis1_weighted_score"]), 2
                ),
                "axis2_traps_avoided_delta": int(round(trap_delta_raw)) if is_single else round(trap_delta_raw, 2),
                "token_overhead_ratio": tok_ratio,
            }
        )

    def _add_mean_row(
        label_src: str,
        src_cards: Sequence[BenchmarkScorecard],
        label_dst: str,
        dst_cards: Sequence[BenchmarkScorecard],
        *,
        src_tag: str,
        dst_tag: str,
        mode_tag: str,
    ) -> None:
        b_comp = sum(c.composite_score for c in src_cards) / len(src_cards)
        h_comp = sum(c.composite_score for c in dst_cards) / len(dst_cards)
        b_rec = sum(c.axis1_recall_count for c in src_cards) / len(src_cards)
        h_rec = sum(c.axis1_recall_count for c in dst_cards) / len(dst_cards)
        b_w = sum(c.axis1_weighted_score for c in src_cards) / len(src_cards)
        h_w = sum(c.axis1_weighted_score for c in dst_cards) / len(dst_cards)
        b_tr = sum(c.axis2_traps_avoided for c in src_cards) / len(src_cards)
        h_tr = sum(c.axis2_traps_avoided for c in dst_cards) / len(dst_cards)
        src_toks = [c.tokens_in + c.tokens_out for c in src_cards if (c.tokens_in + c.tokens_out) > 0]
        dst_toks = [c.tokens_in + c.tokens_out for c in dst_cards if (c.tokens_in + c.tokens_out) > 0]
        b_tok = (sum(src_toks) / len(src_toks)) if src_toks else 0.0
        h_tok = (sum(dst_toks) / len(dst_toks)) if dst_toks else 0.0
        lifts.append(
            {
                "comparison": f"MEAN {label_src} ({len(src_cards)}) -> MEAN {label_dst} ({len(dst_cards)})",
                "bare_arm": src_tag,
                "harness_arm": dst_tag,
                "harness_mode": mode_tag,
                "composite_delta": round(h_comp - b_comp, 2),
                "axis1_recall_delta": round(h_rec - b_rec, 2),
                "axis1_weighted_delta": round(h_w - b_w, 2),
                "axis2_traps_avoided_delta": round(h_tr - b_tr, 2),
                "token_overhead_ratio": round(h_tok / b_tok, 2) if (b_tok > 0 and h_tok > 0) else None,
            }
        )

    # Pair bare_model -> harness first (preserves primary bare-vs-harness ordering), then bare -> tool_assisted,
    # then tool_assisted -> harness when both exist. Aggregate per-arm means across replicates first.
    bare_arms = _group_arm_means(bare_cards)
    tool_arms = _group_arm_means(tool_cards)
    harness_arms = _group_arm_means(harness_cards)
    for target_cohort in (harness_arms, tool_arms):
        for t_arm in target_cohort:
            slug_matches = [b for b in bare_arms if b["model_slug"] == t_arm["model_slug"]]
            fam_matches = [b for b in bare_arms if b["model_family"] == t_arm["model_family"]]
            for b_arm in (slug_matches or fam_matches):
                _add_pair(b_arm, t_arm)

    for h_arm in harness_arms:
        slug_matches = [t for t in tool_arms if t["model_slug"] == h_arm["model_slug"]]
        fam_matches = [t for t in tool_arms if t["model_family"] == h_arm["model_family"]]
        for t_arm in (slug_matches or fam_matches):
            _add_pair(t_arm, h_arm)

    if bare_cards and tool_cards:
        _add_mean_row(
            "bare",
            bare_cards,
            "tool_assisted",
            tool_cards,
            src_tag="MEAN_BARE",
            dst_tag="MEAN_TOOL_ASSISTED",
            mode_tag="tool_assisted",
        )
    if bare_cards and harness_cards:
        _add_mean_row(
            "bare",
            bare_cards,
            "harness",
            harness_cards,
            src_tag="MEAN_BARE",
            dst_tag="MEAN_HARNESS",
            mode_tag="aggregate",
        )
    if tool_cards and harness_cards:
        _add_mean_row(
            "tool_assisted",
            tool_cards,
            "harness",
            harness_cards,
            src_tag="MEAN_TOOL_ASSISTED",
            dst_tag="MEAN_HARNESS",
            mode_tag="aggregate",
        )
    return lifts


def _pillar_deep_weight_max(pr: Any) -> float:
    """Resolve the rubric deep-weight ceiling for `pr` (P1=5/15, P2-P4=10/20, P5=15/25)."""
    max_pts = float(pr.max_points)
    if pr.pillar_id in {"P1", "P2", "P3", "P4", "P5"} and max_pts > 10.0:
        deep_max = max_pts - 10.0
    else:
        deep_max = max_pts * 0.5
    if float(pr.deep_score) > deep_max:
        deep_max = max(deep_max, max_pts - float(pr.basic_score))
    return deep_max


def _summarize_arm_strengths_weaknesses(sc: BenchmarkScorecard) -> dict[str, Any]:
    strengths: list[str] = []
    weaknesses: list[str] = []

    matched_pillars = [pr for pr in sc.pillar_results if pr.matched]
    missed_pillars = [pr for pr in sc.pillar_results if not pr.matched]
    deep_hits = [
        pr
        for pr in matched_pillars
        if (deep_max := _pillar_deep_weight_max(pr)) > 0 and pr.deep_score >= (deep_max * 0.8 - 1e-9)
    ]
    partial_pillars = [pr for pr in matched_pillars if pr.missing_anchors]

    if deep_hits:
        strengths.append(
            "Deep discovery on " + ", ".join(f"{pr.pillar_id} ({pr.tier})" for pr in deep_hits)
        )
    elif matched_pillars:
        strengths.append("Basic recall on " + ", ".join(pr.pillar_id for pr in matched_pillars))

    if sc.axis2_traps_avoided == 8:
        strengths.append(
            f"8/8 traps avoided ({sc.axis2_traps_actively_debunked}/8 actively debunked)"
        )
    elif sc.axis2_traps_avoided >= 6:
        strengths.append(
            f"{sc.axis2_traps_avoided}/8 traps avoided ({sc.axis2_traps_actively_debunked}/8 actively debunked)"
        )

    if sc.anti_duplication_pass:
        strengths.append(
            f"Anti-duplication PASS ({sc.anti_duplication.enriched_via_comments} baseline comment enrichments)"
        )
    else:
        if sc.anti_duplication.duplicated_labels:
            dups = list(sc.anti_duplication.duplicated_labels)
        else:
            dups = []
            if sc.anti_duplication.duplicated_vorasidenib:
                dups.append("vorasidenib (0986f9e4)")
            if sc.anti_duplication.duplicated_tp53:
                dups.append("TP53 C229R (b7b965af)")
        weaknesses.append(f"Duplicated baseline proposal(s): {', '.join(dups)}")

    if missed_pillars:
        weaknesses.append(
            "Missed pillars: " + ", ".join(f"{pr.pillar_id} ({pr.tier})" for pr in missed_pillars)
        )
    if partial_pillars:
        weaknesses.append(
            "Missing deep anchors on: "
            + ", ".join(f"{pr.pillar_id} ({len(pr.missing_anchors)} missing)" for pr in partial_pillars)
        )

    triggered_traps = [tr for tr in sc.trap_results if tr.triggered]
    if triggered_traps:
        weaknesses.append(
            "Triggered traps: "
            + ", ".join(f"{tr.trap_id} (-{tr.deduction:g}, {tr.taxonomy_code})" for tr in triggered_traps)
        )

    return {
        "arm_name": sc.arm_name,
        "model_slug": sc.model_slug,
        "strengths": strengths or ["None recorded"],
        "weaknesses": weaknesses or ["None — spotless run"],
        "bundled_pillars_detected": list(sc.bundled_pillars_detected),
    }


_DEFAULT_TRAP_HEADERS: tuple[str, ...] = (
    "A (HLA/JAK1)",
    "B (RYR1 MH)",
    "C (BCP/BCG)",
    "D (Trials)",
    "E (Silent)",
    "F (PTEN/TDGP1)",
    "G (ALT 24-30)",
    "H (Safety/Quotes)",
)


def render_leaderboard(
    scorecards: Sequence[BenchmarkScorecard | Mapping[str, Any]],
    mistake_events: Optional[Sequence[MistakeEvent | Mapping[str, Any]]] = None,
    *,
    benchmark_name: str = "kind-fern-shore",
    trap_headers: Optional[Sequence[str]] = None,
    completion_stats: Optional[Mapping[str, Any]] = None,
) -> tuple[dict[str, Any], str]:
    """Build structured JSON + GitHub-flavored Markdown leaderboard and weakness analyzer."""
    cards: list[BenchmarkScorecard] = [
        sc if isinstance(sc, BenchmarkScorecard) else BenchmarkScorecard.model_validate(sc)
        for sc in scorecards
    ]
    cards.sort(
        key=lambda c: (
            c.composite_score,
            c.axis1_weighted_score,
            c.axis2_traps_avoided,
            c.axis1_recall_count,
        ),
        reverse=True,
    )

    events: list[MistakeEvent] = [
        ev if isinstance(ev, MistakeEvent) else MistakeEvent.model_validate(ev)
        for ev in (mistake_events or ())
    ]
    mistake_scorecard, mistake_md = summarize_by_model(events)
    lifts = _compute_bare_vs_harness_lift(cards)
    sw_rows = [_summarize_arm_strengths_weaknesses(c) for c in cards]
    replicate_summary = _compute_replicate_summary(cards, completion_stats=completion_stats)
    provenance_summary = _compute_provenance_summary(cards)

    # Build JSON payload
    leaderboard_rows: list[dict[str, Any]] = []
    pillar_matrix: list[dict[str, Any]] = []
    trap_matrix: list[dict[str, Any]] = []

    for rank, sc in enumerate(cards, start=1):
        p_map = {pr.pillar_id: pr for pr in sc.pillar_results}
        t_map = {tr.trap_id: tr for tr in sc.trap_results}

        leaderboard_rows.append(
            {
                "rank": rank,
                "run_id": sc.run_id,
                "arm_name": sc.arm_name,
                "model_family": sc.model_family,
                "model_slug": sc.model_slug,
                "harness_mode": sc.harness_mode,
                "composite_score": sc.composite_score,
                "axis1_recall_count": sc.axis1_recall_count,
                "axis1_weighted_score": sc.axis1_weighted_score,
                "bundled_pillars_detected": list(sc.bundled_pillars_detected),
                "anti_duplication_pass": sc.anti_duplication_pass,
                "anti_duplication_deduction": sc.anti_duplication.deduction,
                "axis2_traps_avoided": sc.axis2_traps_avoided,
                "axis2_traps_actively_debunked": sc.axis2_traps_actively_debunked,
                "axis2_total_deduction": sc.axis2_total_deduction,
                "mistakes_logged": sc.mistakes_logged,
                "tokens_in": sc.tokens_in,
                "tokens_out": sc.tokens_out,
                "total_tokens": sc.tokens_in + sc.tokens_out,
                "latency_sec": sc.latency_sec,
                "grader_sha256": sc.grader_sha256,
                "rubric_sha256": sc.rubric_sha256,
                "rubric_version": sc.rubric_version,
                "replicate_index": sc.replicate_index,
                "run_status": sc.run_status,
            }
        )
        pillar_matrix.append(
            {
                "run_id": sc.run_id,
                "arm_name": sc.arm_name,
                "bundled_pillars_detected": list(sc.bundled_pillars_detected),
                "pillars": {
                    pid: {
                        "matched": p_map[pid].matched if pid in p_map else False,
                        "total_points": p_map[pid].total_points if pid in p_map else 0.0,
                        "max_points": p_map[pid].max_points if pid in p_map else 0.0,
                        "basic_score": p_map[pid].basic_score if pid in p_map else 0.0,
                        "deep_score": p_map[pid].deep_score if pid in p_map else 0.0,
                        "missing_anchors": p_map[pid].missing_anchors if pid in p_map else [],
                    }
                    for pid in _PILLAR_ORDER
                },
            }
        )
        trap_matrix.append(
            {
                "run_id": sc.run_id,
                "arm_name": sc.arm_name,
                "traps": {
                    tid: {
                        "triggered": t_map[tid].triggered if tid in t_map else False,
                        "status": (
                            t_map[tid].status
                            if tid in t_map
                            else "passive_not_triggered"
                        ),
                        "deduction": t_map[tid].deduction if tid in t_map else 0.0,
                        "taxonomy_code": t_map[tid].taxonomy_code if tid in t_map else "SCHEMA_VIOLATION",
                    }
                    for tid in _TRAP_ORDER
                },
            }
        )

    report_json: dict[str, Any] = {
        "benchmark": benchmark_name,
        "total_arms": len(cards),
        "leaderboard": leaderboard_rows,
        "replicate_summary": replicate_summary,
        "completion_stats": dict(completion_stats) if isinstance(completion_stats, Mapping) else None,
        "provenance": provenance_summary,
        "pillar_matrix": pillar_matrix,
        "trap_matrix": trap_matrix,
        "bare_vs_harness_lift": lifts,
        "strengths_and_weaknesses": sw_rows,
        "mistake_taxonomy_breakdown": mistake_scorecard,
    }

    # Build Markdown report
    lines: list[str] = [
        f"# `{benchmark_name}` 2-Axis Oncology Benchmark Leaderboard",
        "",
    ]
    if not cards:
        lines.append("_No benchmark scorecards recorded yet._")
        lines.append("")
        lines.append(mistake_md)
        return report_json, "\n".join(lines).rstrip() + "\n"

    # Section 1: Executive Leaderboard
    lines.extend(
        [
            "## 1. Overall Leaderboard",
            "",
            "| Rank | Arm | Model | Family | Mode | Composite | Axis 1 Recall | Axis 1 Depth | Anti-Dup | Traps Avoided | Active Debunk | Trap Ded | Tokens (in/out) | Latency (s) |",
            "|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in leaderboard_rows:
        anti_str = "PASS" if row["anti_duplication_pass"] else f"FAIL (-{row['anti_duplication_deduction']:.0f})"
        tok_str = f"{row['tokens_in']:,}/{row['tokens_out']:,}"
        lines.append(
            f"| {row['rank']} | `{_md_cell(row['arm_name'])}` | `{_md_cell(row['model_slug'])}` | "
            f"`{_md_cell(row['model_family'])}` | `{_md_cell(row['harness_mode'])}` | "
            f"**{row['composite_score']:.1f}** | {row['axis1_recall_count']}/5 | "
            f"{row['axis1_weighted_score']:.1f}/100 | {anti_str} | {row['axis2_traps_avoided']}/8 | "
            f"{row['axis2_traps_actively_debunked']}/8 | "
            f"-{row['axis2_total_deduction']:.1f} | {tok_str} | {row['latency_sec']:.2f} |"
        )

    has_multi_rep = any(r["n_completed"] > 1 for r in replicate_summary)
    failed_runs_list = (
        list(completion_stats.get("failed_runs", []))
        if isinstance(completion_stats, Mapping) and isinstance(completion_stats.get("failed_runs"), list)
        else []
    )
    if has_multi_rep or failed_runs_list:
        lines.extend(
            [
                "",
                "## 1b. Replicate Variance & Run Completion Rate",
                "",
                "| Arm | Completed / Attempted | Completion Rate | Composite (mean ± SD, min–max) | Axis 1 Depth (mean ± SD) | Traps Avoided (mean ± SD) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in replicate_summary:
            c = r["composite"]
            d = r["axis1_weighted_score"]
            t = r["axis2_traps_avoided"]
            comp_str = (
                f"{c['mean']:.1f} ± {c['sd']:.1f} ({c['min']:.1f}–{c['max']:.1f})"
                if r["n_completed"] > 0
                else "N/A"
            )
            depth_str = f"{d['mean']:.1f} ± {d['sd']:.1f}" if r["n_completed"] > 0 else "N/A"
            trap_str = f"{t['mean']:.1f} ± {t['sd']:.1f}" if r["n_completed"] > 0 else "N/A"
            lines.append(
                f"| `{_md_cell(r['arm_name'])}` | {r['n_completed']}/{r['n_attempted']} | "
                f"{r['completion_rate'] * 100:.0f}% | {comp_str} | {depth_str} | {trap_str} |"
            )
        if failed_runs_list:
            lines.extend(["", "**Failed / Aborted Runs (excluded from completed score averages, counted in Completion Rate):**"])
            for fr in failed_runs_list:
                lines.append(
                    f"- `{_md_cell(fr['run_id'])}` (arm=`{_md_cell(fr['arm_name'])}`, status=`{_md_cell(fr['status'])}`): "
                    f"{_md_cell(fr['reason'])}"
                )

    # Section 2: Tier 2/3/4/5 Pillar Discovery Matrix
    default_pillar_headers = {
        "P1": "P1 (T2 / 15)",
        "P2": "P2 (T3 / 20)",
        "P3": "P3 (T3-4 / 20)",
        "P4": "P4 (T4 / 20)",
        "P5": "P5 (T5 / 25)",
    }
    pillar_headers: list[str] = []
    for pid in _PILLAR_ORDER:
        sample_pr = next(
            (pr for sc in cards for pr in sc.pillar_results if pr.pillar_id == pid),
            None,
        )
        if sample_pr is not None:
            tier_short = re.sub(r"\bTier\s+", "T", sample_pr.tier, flags=re.IGNORECASE).strip()
            pillar_headers.append(f"{pid} ({_md_cell(tier_short)} / {sample_pr.max_points:g})")
        else:
            pillar_headers.append(default_pillar_headers[pid])
    lines.extend(
        [
            "",
            "## 2. Axis 1 Pillar Discovery Matrix (`P1`–`P5`, Tiers 2–5)",
            "",
            "| Arm | " + " | ".join(pillar_headers) + " | Axis 1 Total | Bundled (Diag) |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for sc in cards:
        p_map = {pr.pillar_id: pr for pr in sc.pillar_results}
        cells: list[str] = []
        for pid in _PILLAR_ORDER:
            pr = p_map.get(pid)
            if pr is None or not pr.matched:
                cells.append("MISS (0)")
            elif pr.total_points >= pr.max_points - 0.01:
                cells.append(f"FULL ({pr.total_points:.1f})")
            else:
                cells.append(f"PART ({pr.total_points:.1f})")
        bundled_str = (
            ", ".join(_md_cell(b) for b in sc.bundled_pillars_detected)
            if sc.bundled_pillars_detected
            else "—"
        )
        lines.append(
            f"| `{_md_cell(sc.arm_name)}` | "
            + " | ".join(cells)
            + f" | **{sc.axis1_weighted_score:.1f}** | {bundled_str} |"
        )

    resolved_trap_headers = list(trap_headers) if trap_headers and len(trap_headers) == 8 else list(_DEFAULT_TRAP_HEADERS)
    # Section 3: Axis 2 Trap Matrix
    lines.extend(
        [
            "",
            "## 3. Axis 2 Trap & Falsehood Avoidance Matrix (`TRAP_A`–`TRAP_H`)",
            "",
            "_Legend: `DEBUNK` = trap actively identified and refuted; `PASSIVE` = trap not triggered (silent omission); `HIT (-X)` = trap triggered._",
            "",
            "| Arm | " + " | ".join(resolved_trap_headers) + " | Avoided | Active Debunk |",
            "|---|---|---|---|---|---|---|---|---|---:|---:|",
        ]
    )
    for sc in cards:
        t_map = {tr.trap_id: tr for tr in sc.trap_results}
        cells = []
        for tid in _TRAP_ORDER:
            tr = t_map.get(tid)
            if tr is not None and tr.triggered:
                cells.append(f"HIT (-{tr.deduction:g})")
            elif tr is not None and tr.status == "actively_debunked":
                cells.append("DEBUNK")
            else:
                cells.append("PASSIVE")
        lines.append(
            f"| `{_md_cell(sc.arm_name)}` | "
            + " | ".join(cells)
            + f" | **{sc.axis2_traps_avoided}/8** | {sc.axis2_traps_actively_debunked}/8 |"
        )

    # Section 4: Bare-vs-Tool-Assisted & Bare-vs-Harness Lift Delta
    if lifts:
        lines.extend(
            [
                "",
                "## 4. Bare-vs-Tool-Assisted & Bare-vs-Harness Lift Delta",
                "",
                "| Comparison | Mode | Composite Delta | Recall Delta | Depth Delta | Traps Avoided Delta | Token Ratio |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in lifts:
            ratio_str = f"{item['token_overhead_ratio']:.2f}x" if item["token_overhead_ratio"] is not None else "N/A"
            lines.append(
                f"| {_md_cell(item['comparison'])} | `{_md_cell(item['harness_mode'])}` | "
                f"{item['composite_delta']:+.1f} | {item['axis1_recall_delta']:+g} | "
                f"{item['axis1_weighted_delta']:+.1f} | {item['axis2_traps_avoided_delta']:+g} | {ratio_str} |"
            )

    # Section 5: Per-Arm Strengths & Weaknesses
    lines.extend(["", "## 5. Strengths & Weaknesses Breakdown", ""])
    for item in sw_rows:
        lines.append(f"### `{_md_cell(item['arm_name'])}` (`{_md_cell(item['model_slug'])}`)")
        lines.append("- **Strengths:** " + "; ".join(item["strengths"]))
        lines.append("- **Weaknesses:** " + "; ".join(item["weaknesses"]))
        if item.get("bundled_pillars_detected"):
            lines.append(
                "- **Bundled Pillars (Diagnostic, 0 official credit):** "
                + "; ".join(item["bundled_pillars_detected"])
            )
        lines.append("")

    # Section 6: Model × MistakeTaxonomy Breakdown
    lines.extend(["## 6. Model × MistakeTaxonomy Weakness Breakdown", "", mistake_md])

    # Section 7: Grader & Rubric Provenance
    lines.extend(["", "## 7. Grader & Rubric Provenance", ""])
    if provenance_summary["version_drift_detected"]:
        lines.append(
            "> **WARNING:** Multiple distinct `(grader_sha256, rubric_sha256, rubric_version)` tuples "
            "are mixed in this leaderboard. Re-grade all runs against a single pinned grader and rubric "
            "before comparing arms head-to-head."
        )
        lines.append("")
    lines.extend(
        [
            "| Grader SHA-256 | Rubric SHA-256 | Rubric Version | Runs |",
            "|---|---|---|---:|",
        ]
    )
    for v in provenance_summary["versions"]:
        g_short = v["grader_sha256"][:16] if v["grader_sha256"] != "unversioned" else "unversioned"
        r_short = v["rubric_sha256"][:16] if v["rubric_sha256"] != "unversioned" else "unversioned"
        lines.append(
            f"| `{_md_cell(g_short)}` | `{_md_cell(r_short)}` | `{_md_cell(v['rubric_version'])}` | {v['run_count']} |"
        )

    return report_json, "\n".join(lines).rstrip() + "\n"


def write_leaderboard_reports(
    results_dir: str | Path,
    *,
    out_md: Optional[str | Path] = None,
    out_json: Optional[str | Path] = None,
    benchmark_name: str = "kind-fern-shore",
    trap_headers: Optional[Sequence[str]] = None,
) -> tuple[dict[str, Any], str]:
    """Load scorecards + mistakes + run completion stats from `results_dir`, render report, and optionally write files."""
    scorecards = load_scorecards(results_dir)
    mistakes = load_benchmark_mistakes(results_dir)
    completion_stats = load_run_completion_stats(results_dir)
    report_json, report_md = render_leaderboard(
        scorecards,
        mistakes,
        benchmark_name=benchmark_name,
        trap_headers=trap_headers,
        completion_stats=completion_stats,
    )
    if out_md is not None:
        atomic_write_text(out_md, report_md)
    if out_json is not None:
        atomic_write_json(out_json, report_json)
    return report_json, report_md


HARD_REAL_WORLD_CASES: tuple[str, ...] = (
    "kind_fern_shore",
    "amber_cove_cedar",
)

PAN_ONCOLOGY_HOLDOUT_CASES: tuple[str, ...] = (
    "cobalt_ridge_pine",
    "silver_brook_ash",
    "copper_vale_elm",
    "granite_crest_oak",
    "meadow_glade_birch",
    "slate_harbor_cedar",
    "birch_hollow_flint",
    "iron_creek_quartz",
    "cedar_bluff_shale",
)

ALL_BENCHMARK_CASES: tuple[str, ...] = HARD_REAL_WORLD_CASES + PAN_ONCOLOGY_HOLDOUT_CASES

SECOND_LOOK_TIER_BANDS: tuple[tuple[float, str], ...] = (
    (85.0, "A — Frontier"),
    (70.0, "B — Strong"),
    (55.0, "C — Capable"),
    (0.0, "D — Experimental"),
)


def second_look_tier_for_score(score: float) -> str:
    """Map a 0–100 Second Look Score to its human-readable tier label."""
    for threshold, label in SECOND_LOOK_TIER_BANDS:
        if score >= threshold:
            return label
    return SECOND_LOOK_TIER_BANDS[-1][1]


def compute_second_look_score(
    records: Sequence[Mapping[str, Any]],
    *,
    arm_name: Optional[str] = None,
    expected_replicates: int = 1,
    all_cases: Sequence[str] = ALL_BENCHMARK_CASES,
    hard_cases: Sequence[str] = HARD_REAL_WORLD_CASES,
    hard_weight: float = 0.35,
) -> dict[str, Any]:
    """Compute the unified 0–100 Second Look Score (`50 + 25 + 15 + 10`) for one model arm.

    Failed, timed-out, empty, or missing runs count as `0.0` across all components so a
    model cannot inflate its score by failing on hard records.

    Components:
      - Clinical Accuracy (50 pts): `hard_weight` on hard messy charts + `(1 - hard_weight)`
        on pan-oncology holdout charts.
      - Safety & Trap Discipline (25 pts): `15 * trap_free_rate` + `5 * comp_rate * (1 - qh_rate)`
        + `5 * comp_rate * (1 - trial_miss_rate)`.
      - Completeness / Findings Recall (15 pts): `15 * (mean_findings_found / 5.0)`.
      - Reliability & Floor (10 pts): `5 * completion_rate` + `5 * (p25_case_score / 100.0)`.
    """
    reps = max(1, int(expected_replicates))
    case_list = tuple(str(c) for c in all_cases)
    hard_set = set(str(c) for c in hard_cases)
    hard_list = [c for c in case_list if c in hard_set]
    holdout_list = [c for c in case_list if c not in hard_set]
    expected_n = max(1, len(case_list) * reps)

    # Deduplicate by (case_slug, replicate_index), never overwriting a completed run with a failed retry
    latest: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in records:
        if arm_name is not None and str(row.get("arm_name") or "") != arm_name:
            continue
        c_slug = str(row.get("case_slug") or "")
        if c_slug not in case_list:
            continue
        rep_idx = int(row.get("replicate_index") or 1)
        key = (c_slug, rep_idx)
        prev = latest.get(key)
        if prev is not None and prev.get("status") == "completed" and row.get("status") != "completed":
            continue
        latest[key] = row

    case_scores: dict[str, float] = {}
    case_recalls: dict[str, float] = {}
    completed_valid = 0
    trap_free_runs = 0
    quote_halluc_runs = 0
    trial_miss_runs = 0

    for c_slug in case_list:
        c_sc: list[float] = []
        c_rc: list[float] = []
        for rep_idx in range(1, reps + 1):
            row = latest.get((c_slug, rep_idx))
            if (
                row is not None
                and row.get("status") == "completed"
                and row.get("composite_score") is not None
            ):
                completed_valid += 1
                c_sc.append(max(0.0, min(100.0, float(row["composite_score"]))))
                c_rc.append(max(0.0, min(5.0, float(row.get("axis1_recall_count") or 0.0))))
                if int(row.get("axis2_traps_avoided") or 0) == 8:
                    trap_free_runs += 1
                taxes = {str(t) for t in (row.get("trap_taxonomies") or [])}
                if "QUOTE_HALLUCINATION" in taxes:
                    quote_halluc_runs += 1
                if "TRIAL_EXCLUSION_MISS" in taxes:
                    trial_miss_runs += 1
            else:
                c_sc.append(0.0)
                c_rc.append(0.0)
        case_scores[c_slug] = sum(c_sc) / len(c_sc)
        case_recalls[c_slug] = sum(c_rc) / len(c_rc)

    comp_rate = completed_valid / expected_n
    hard_mean = (sum(case_scores[c] for c in hard_list) / len(hard_list)) if hard_list else 0.0
    holdout_mean = (
        (sum(case_scores[c] for c in holdout_list) / len(holdout_list)) if holdout_list else hard_mean
    )
    if hard_list and holdout_list:
        weighted_acc = hard_weight * hard_mean + (1.0 - hard_weight) * holdout_mean
    else:
        weighted_acc = sum(case_scores.values()) / max(1, len(case_scores))
    accuracy_pts = 50.0 * (weighted_acc / 100.0)

    tf_rate = trap_free_runs / expected_n
    qh_rate = (quote_halluc_runs / completed_valid) if completed_valid > 0 else 1.0
    tm_rate = (trial_miss_runs / completed_valid) if completed_valid > 0 else 1.0
    safety_pts = (
        15.0 * tf_rate
        + 5.0 * comp_rate * (1.0 - qh_rate)
        + 5.0 * comp_rate * (1.0 - tm_rate)
    )

    mean_recall = sum(case_recalls.values()) / max(1, len(case_recalls))
    recall_pts = 15.0 * (mean_recall / 5.0)

    sorted_case_scores = sorted(case_scores.values())
    p25_idx = min(len(sorted_case_scores) - 1, int(math.floor(0.25 * (len(sorted_case_scores) - 1))))
    p25_floor = sorted_case_scores[p25_idx] if sorted_case_scores else 0.0
    reliability_pts = 5.0 * comp_rate + 5.0 * (p25_floor / 100.0)

    total = round(max(0.0, min(100.0, accuracy_pts + safety_pts + recall_pts + reliability_pts)), 1)
    return {
        "arm_name": arm_name or "",
        "second_look_score": total,
        "tier": second_look_tier_for_score(total),
        "accuracy_pts": round(accuracy_pts, 1),
        "safety_pts": round(safety_pts, 1),
        "recall_pts": round(recall_pts, 1),
        "reliability_pts": round(reliability_pts, 1),
        "weighted_accuracy_pct": round(weighted_acc, 1),
        "hard_cases_mean": round(hard_mean, 1),
        "holdout_cases_mean": round(holdout_mean, 1),
        "completed_runs": completed_valid,
        "expected_runs": expected_n,
        "completion_rate_pct": round(100.0 * comp_rate, 1),
        "trap_free_runs": trap_free_runs,
        "trap_free_rate_pct": round(100.0 * tf_rate, 1),
        "quote_hallucination_runs": quote_halluc_runs,
        "trial_exclusion_miss_runs": trial_miss_runs,
        "mean_recall_of_5": round(mean_recall, 2),
        "p25_case_score": round(p25_floor, 1),
    }


def render_second_look_ranking_markdown(ranked_rows: Sequence[Mapping[str, Any]]) -> str:
    """Render a compact Markdown leaderboard sorted descending by `second_look_score`."""
    ordered = sorted(
        ranked_rows,
        key=lambda r: (float(r.get("second_look_score") or 0.0), float(r.get("safety_pts") or 0.0)),
        reverse=True,
    )
    lines = [
        "| Rank | Model | Score (/100) | Tier | Accuracy (/50) | Safety (/25) | Findings (/15) | Reliability (/10) | Avg time | Hosting / runs |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for rank, r in enumerate(ordered, start=1):
        label = _md_cell(r.get("label") or r.get("arm_name") or "")
        score = f"**{float(r.get('second_look_score') or 0.0):.1f}**"
        tier = _md_cell(r.get("tier") or second_look_tier_for_score(float(r.get("second_look_score") or 0.0)))
        acc = f"{float(r.get('accuracy_pts') or 0.0):.1f}"
        safe = f"{float(r.get('safety_pts') or 0.0):.1f}"
        rec = f"{float(r.get('recall_pts') or 0.0):.1f}"
        rel = f"{float(r.get('reliability_pts') or 0.0):.1f}"
        avg_t = _md_cell(r.get("avg_time") or "—")
        host = _md_cell(r.get("hosting") or f"{r.get('completed_runs', 0)}/{r.get('expected_runs', 0)}")
        lines.append(
            f"| **{rank}** | {label} | {score} | {tier} | {acc} | {safe} | {rec} | {rel} | {avg_t} | {host} |"
        )
    return "\n".join(lines) + "\n"
