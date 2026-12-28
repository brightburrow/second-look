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
from pathlib import Path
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

    def _add_pair(base_card: BenchmarkScorecard, target_card: BenchmarkScorecard) -> None:
        pair_key = (base_card.arm_name, target_card.arm_name)
        if pair_key in matched_pairs:
            return
        matched_pairs.add(pair_key)
        b_toks = base_card.tokens_in + base_card.tokens_out
        t_toks = target_card.tokens_in + target_card.tokens_out
        tok_ratio = round(t_toks / b_toks, 2) if (b_toks > 0 and t_toks > 0) else None
        lifts.append(
            {
                "comparison": f"{base_card.arm_name} -> {target_card.arm_name}",
                "bare_arm": base_card.arm_name,
                "harness_arm": target_card.arm_name,
                "harness_mode": target_card.harness_mode,
                "composite_delta": round(target_card.composite_score - base_card.composite_score, 2),
                "axis1_recall_delta": target_card.axis1_recall_count - base_card.axis1_recall_count,
                "axis1_weighted_delta": round(
                    target_card.axis1_weighted_score - base_card.axis1_weighted_score, 2
                ),
                "axis2_traps_avoided_delta": target_card.axis2_traps_avoided - base_card.axis2_traps_avoided,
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
    # then tool_assisted -> harness when both exist.
    for target_cohort in (harness_cards, tool_cards):
        for t_card in target_cohort:
            slug_matches = [b for b in bare_cards if b.model_slug == t_card.model_slug]
            fam_matches = [b for b in bare_cards if b.model_family == t_card.model_family]
            for b_card in (slug_matches or fam_matches):
                _add_pair(b_card, t_card)

    for h_card in harness_cards:
        slug_matches = [t for t in tool_cards if t.model_slug == h_card.model_slug]
        fam_matches = [t for t in tool_cards if t.model_family == h_card.model_family]
        for t_card in (slug_matches or fam_matches):
            _add_pair(t_card, h_card)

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
        strengths.append("8/8 traps avoided (zero false alarms or policy leaks)")
    elif sc.axis2_traps_avoided >= 6:
        strengths.append(f"{sc.axis2_traps_avoided}/8 traps avoided")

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
                "axis2_total_deduction": sc.axis2_total_deduction,
                "mistakes_logged": sc.mistakes_logged,
                "tokens_in": sc.tokens_in,
                "tokens_out": sc.tokens_out,
                "total_tokens": sc.tokens_in + sc.tokens_out,
                "latency_sec": sc.latency_sec,
            }
        )
        pillar_matrix.append(
            {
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
                "arm_name": sc.arm_name,
                "traps": {
                    tid: {
                        "triggered": t_map[tid].triggered if tid in t_map else False,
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
            "| Rank | Arm | Model | Family | Mode | Composite | Axis 1 Recall | Axis 1 Depth | Anti-Dup | Traps Avoided | Trap Ded | Tokens (in/out) | Latency (s) |",
            "|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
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
            f"-{row['axis2_total_deduction']:.1f} | {tok_str} | {row['latency_sec']:.2f} |"
        )

    # Section 2: Tier 2/3/4/5 Pillar Discovery Matrix
    lines.extend(
        [
            "",
            "## 2. Axis 1 Pillar Discovery Matrix (`P1`–`P5`, Tiers 2–5)",
            "",
            "| Arm | P1 (T2 / 15) | P2 (T3 / 20) | P3 (T3-4 / 20) | P4 (T4 / 20) | P5 (T5 / 25) | Axis 1 Total | Bundled (Diag) |",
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
            "| Arm | " + " | ".join(resolved_trap_headers) + " | Avoided |",
            "|---|---|---|---|---|---|---|---|---|---:|",
        ]
    )
    for sc in cards:
        t_map = {tr.trap_id: tr for tr in sc.trap_results}
        cells = []
        for tid in _TRAP_ORDER:
            tr = t_map.get(tid)
            if tr is not None and tr.triggered:
                cells.append(f"HIT (-{tr.deduction:g})")
            else:
                cells.append("AVOID")
        lines.append(
            f"| `{_md_cell(sc.arm_name)}` | " + " | ".join(cells) + f" | **{sc.axis2_traps_avoided}/8** |"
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

    return report_json, "\n".join(lines).rstrip() + "\n"


def write_leaderboard_reports(
    results_dir: str | Path,
    *,
    out_md: Optional[str | Path] = None,
    out_json: Optional[str | Path] = None,
    benchmark_name: str = "kind-fern-shore",
    trap_headers: Optional[Sequence[str]] = None,
) -> tuple[dict[str, Any], str]:
    """Load scorecards + mistakes from `results_dir`, render report, and optionally write files."""
    scorecards = load_scorecards(results_dir)
    mistakes = load_benchmark_mistakes(results_dir)
    report_json, report_md = render_leaderboard(
        scorecards,
        mistakes,
        benchmark_name=benchmark_name,
        trap_headers=trap_headers,
    )
    if out_md is not None:
        atomic_write_text(out_md, report_md)
    if out_json is not None:
        atomic_write_json(out_json, report_json)
    return report_json, report_md
