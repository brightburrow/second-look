#!/usr/bin/env python3
"""Summarize and compare Prime Intellect ``verifiers.v1`` ``traces.jsonl`` runs for ``oncology_verifiers``.

Pure Python standard library so benchmark tables are reproducible directly from
``vf-run`` trace directories or archived JSON summaries without extra dependencies.

Outputs:
  1. Arm-level Native-vs-Rescued Attribution table (score, pass rate, build valid,
     quote grounded, directive leak any-turn vs final, repaired via nudge, pillar/trap/
     anti-dup ratios, turns, tokens).
  2. Model × Subset breakdown table (``pillars5``, ``traps8``, ``baseline2``).
  3. Per-task side-by-side comparison table when comparing 2 arms (baseline vs repair).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

KNOWN_GROUPS: tuple[str, ...] = ("pillars5", "traps8", "baseline2")

ALWAYS_ON_METRICS: tuple[str, ...] = (
    "build_valid",
    "quote_grounded",
    "schema_valid",
    "directive_leak_any_turn",
    "final_directive_leak",
    "url_leak_any_turn",
    "final_url_leak",
)

GROUP_METRIC_MAP: dict[str, str] = {
    "pillars5": "pillar_hit",
    "traps8": "trap_avoided",
    "baseline2": "anti_dup_clean",
}

_PATH_RE = re.compile(
    r"(?:/Users|/home)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?|[A-Za-z]:\\Users\\[^\\\s\"']+"
)
_SECRET_RE = re.compile(
    r"\b(?:tak_|sk-kimi-|sk-ant-)[A-Za-z0-9_-]{4,}|"
    r"\b(?:sk-|pk-|rk-|AIzaSy|gh[pousr]_|hf_)[A-Za-z0-9_-]{8,}|"
    r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"
)
_VERDICT_MAX_CHARS = 100


def sanitize_payload(obj: Any) -> Any:
    """Recursively redact home-directory paths and API-key-looking tokens in ``obj``."""
    if isinstance(obj, str):
        return _SECRET_RE.sub("[redacted]", _PATH_RE.sub("~", obj))
    if isinstance(obj, list):
        return [sanitize_payload(x) for x in obj]
    if isinstance(obj, dict):
        return {
            sanitize_payload(k) if isinstance(k, str) else k: sanitize_payload(v)
            for k, v in obj.items()
        }
    return obj


@dataclass(frozen=True)
class EpisodeSummary:
    """Compact per-task evaluation record extracted from one ``traces.jsonl`` row."""

    task_id: str
    kind: str
    subset_group: str
    tier: str
    taxonomy_code: str
    ok: bool
    is_timeout: bool
    passed: bool
    score: float
    num_turns: int
    input_tokens: int
    output_tokens: int
    why: str
    errors: tuple[str, ...]
    metrics: dict[str, float]

    @property
    def failed(self) -> bool:
        """True when the episode errored, timed out, or produced no scored metrics."""
        return (not self.ok) or self.is_timeout or not self.metrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "subset_group": self.subset_group,
            "tier": self.tier,
            "taxonomy_code": self.taxonomy_code,
            "ok": self.ok,
            "is_timeout": self.is_timeout,
            "passed": self.passed,
            "score": self.score,
            "num_turns": self.num_turns,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "why": self.why,
            "errors": list(self.errors),
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeSummary:
        return cls(
            task_id=str(data["task_id"]),
            kind=str(data["kind"]),
            subset_group=str(data["subset_group"]),
            tier=str(data.get("tier", "TIER_1")),
            taxonomy_code=str(data.get("taxonomy_code", "")),
            ok=bool(data["ok"]),
            is_timeout=bool(data.get("is_timeout", False)),
            passed=bool(data["passed"]),
            score=float(data["score"]),
            num_turns=int(data["num_turns"]),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            why=str(data.get("why", "")),
            errors=tuple(str(e) for e in (data.get("errors") or [])),
            metrics={str(k): float(v) for k, v in (data.get("metrics") or {}).items()},
        )


def _natural_key(path: Path) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", path.as_posix())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def resolve_traces_path(path: Path) -> Path:
    """Accept either a ``traces.jsonl`` file or an output directory containing one."""
    if path.is_file():
        return path
    matches = list(path.rglob("traces.jsonl"))
    if not matches:
        raise FileNotFoundError(f"No traces.jsonl found under {path}")
    return max(matches, key=lambda p: (p.stat().st_mtime_ns, _natural_key(p)))


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _int(value: Any) -> int:
    return int(_num(value))


def _meta_candidates(
    row: dict[str, Any],
    t0: dict[str, Any],
    resolved_cfg: dict[str, Any],
) -> dict[str, Any]:
    run_info = row.get("run") or {}
    env_info = row.get("env") or {}
    res_env = resolved_cfg.get("env") or {}
    ts_cfg = res_env.get("taskset") or (env_info.get("taskset") if isinstance(env_info, dict) else None) or {}
    task_cfg = ts_cfg.get("task") or {}
    agent_cfg = (t0.get("agent") or {}).get("config") or {}
    res_agent = res_env.get("agent") or {}
    select = resolved_cfg.get("select") or {}
    include = select.get("include") or {}
    exclude = select.get("exclude") or {}
    harness = ((res_agent.get("harness") or {}).get("id")) or ((agent_cfg.get("harness") or {}).get("id"))
    return {
        "model": resolved_cfg.get("model") or run_info.get("model") or agent_cfg.get("model"),
        "subset": ts_cfg.get("subset"),
        "case": ts_cfg.get("case"),
        "tasks_file": ts_cfg.get("tasks_file"),
        "max_repair_turns": task_cfg.get("max_repair_turns"),
        "max_turns": res_agent.get("max_turns") or agent_cfg.get("max_turns"),
        "harness": harness,
        "selected_ids": [str(x) for x in (include.get("ids") or [])] or None,
        "excluded_ids": [str(x) for x in (exclude.get("ids") or [])] or None,
        "allow_urls": task_cfg.get("allow_urls"),
        "allow_directives": task_cfg.get("allow_directives"),
    }


def parse_traces_jsonl(path: Path) -> tuple[dict[str, Any], list[EpisodeSummary]]:
    """Parse a ``vf-run`` ``traces.jsonl`` file into run metadata and episode records."""
    traces_file = resolve_traces_path(path)
    resolved_cfg_path = traces_file.parent / "configs" / "resolved" / "run.json"
    resolved_cfg: dict[str, Any] = {}
    if resolved_cfg_path.is_file():
        resolved_cfg = json.loads(resolved_cfg_path.read_text(encoding="utf-8"))
    episodes: list[EpisodeSummary] = []
    meta: dict[str, Any] = {}

    for lineno, line in enumerate(traces_file.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            raise ValueError(f"{traces_file}:{lineno}: invalid JSON ({err.msg})") from err
        task_data = (row.get("task") or {}).get("data") or {}
        traces = row.get("traces") or []
        t0 = traces[0] if traces else {}

        for key, value in _meta_candidates(row, t0, resolved_cfg).items():
            if meta.get(key) is None and value is not None:
                meta[key] = value

        rewards = t0.get("rewards") or {}
        score_entry = rewards.get("oncology_score")
        if isinstance(score_entry, dict) and score_entry.get("score") is not None:
            score = _num(score_entry["score"])
        elif isinstance(score_entry, (int, float)) and not isinstance(score_entry, bool):
            score = _num(score_entry)
        else:
            score = _num(t0.get("reward"))

        verdict = (t0.get("info") or {}).get("oncology_verdict") or {}
        metrics_raw = t0.get("metrics") or {}
        metrics = {
            str(k): _num(v)
            for k, v in metrics_raw.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        }

        episodes.append(
            EpisodeSummary(
                task_id=str(task_data.get("task_id") or task_data.get("id") or "unknown"),
                kind=str(task_data.get("kind") or "unknown"),
                subset_group=str(task_data.get("subset_group") or "unknown"),
                tier=str(task_data.get("tier") or verdict.get("tier") or "TIER_1"),
                taxonomy_code=str(task_data.get("taxonomy_code") or verdict.get("taxonomy_code") or ""),
                ok=bool(row.get("ok", False)),
                is_timeout=bool(row.get("is_timeout", False) or t0.get("is_timeout", False)),
                passed=bool(t0.get("passed", False)),
                score=score,
                num_turns=_int(row.get("num_turns") or t0.get("num_turns")),
                input_tokens=_int(row.get("num_input_tokens") or t0.get("num_input_tokens")),
                output_tokens=_int(row.get("num_output_tokens") or t0.get("num_output_tokens")),
                why=str(verdict.get("why") or ""),
                errors=tuple(str(e) for e in (verdict.get("errors") or [])),
                metrics=metrics,
            )
        )

    if episodes:
        meta["model"] = str(meta.get("model") or "unknown")
        meta["subset"] = str(meta.get("subset") or "unknown")
        meta["harness"] = str(meta.get("harness") or "null")
        for key in (
            "case",
            "tasks_file",
            "max_repair_turns",
            "max_turns",
            "selected_ids",
            "excluded_ids",
            "allow_urls",
            "allow_directives",
        ):
            meta.setdefault(key, None)
    episodes.sort(key=lambda ep: ep.task_id)
    return meta, episodes


def _metric_values(episodes: list[EpisodeSummary], key: str) -> list[float]:
    vals: list[float] = []
    for ep in episodes:
        if key in ep.metrics:
            vals.append(ep.metrics[key])
        elif ep.failed:
            if key in ALWAYS_ON_METRICS:
                vals.append(0.0)
            elif GROUP_METRIC_MAP.get(ep.subset_group) == key:
                vals.append(0.0)
    return vals


def _mean_metric(episodes: list[EpisodeSummary], key: str) -> float | None:
    vals = _metric_values(episodes, key)
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _sum_metric(episodes: list[EpisodeSummary], key: str) -> tuple[int, int]:
    vals = _metric_values(episodes, key)
    return int(round(sum(vals))), len(vals)


def _ratio(hits_total: tuple[int, int]) -> str | None:
    hits, total = hits_total
    return f"{hits}/{total}" if total else None


def aggregate_arm(label: str, meta: dict[str, Any], episodes: list[EpisodeSummary]) -> dict[str, Any]:
    """Compute aggregate score, pass rate, Native-vs-Rescued attribution, and Model x Subset breakdown."""
    n = len(episodes)
    pass_count = sum(1 for ep in episodes if ep.passed)
    ok_count = sum(1 for ep in episodes if ep.ok)
    failed_count = sum(1 for ep in episodes if ep.failed)
    timeout_count = sum(1 for ep in episodes if ep.is_timeout)
    raw_score = sum(ep.score for ep in episodes)
    total_score = round(raw_score, 4)
    mean_score = round(raw_score / n, 4) if n else 0.0
    pass_rate = round(pass_count / n, 4) if n else 0.0
    mean_turns = round(sum(ep.num_turns for ep in episodes) / n, 3) if n else 0.0
    total_in = sum(ep.input_tokens for ep in episodes)
    total_out = sum(ep.output_tokens for ep in episodes)

    by_group: dict[str, dict[str, Any]] = {}
    seen_groups = {ep.subset_group for ep in episodes}
    for group in (*KNOWN_GROUPS, *sorted(seen_groups - set(KNOWN_GROUPS))):
        sub = [ep for ep in episodes if ep.subset_group == group]
        if not sub:
            continue
        raw_sub = sum(ep.score for ep in sub)
        sub_pass = sum(1 for ep in sub if ep.passed)
        sub_repaired, _ = _sum_metric(sub, "repaired_via_nudge")
        native_pass = sum(
            1 for ep in sub if ep.passed and ep.metrics.get("repaired_via_nudge", 0.0) == 0.0
        )
        rescued_pass = sum(
            1 for ep in sub if ep.passed and ep.metrics.get("repaired_via_nudge", 0.0) > 0.0
        )
        by_group[group] = {
            "n": len(sub),
            "total_score": round(raw_sub, 4),
            "mean_score": round(raw_sub / len(sub), 4),
            "pass_count": sub_pass,
            "pass_rate": round(sub_pass / len(sub), 4),
            "native_pass_count": native_pass,
            "rescued_pass_count": rescued_pass,
            "repaired_via_nudge_count": sub_repaired,
        }

    repaired_count, _ = _sum_metric(episodes, "repaired_via_nudge")
    native_pass_count = sum(
        1 for ep in episodes if ep.passed and ep.metrics.get("repaired_via_nudge", 0.0) == 0.0
    )
    rescued_pass_count = sum(
        1 for ep in episodes if ep.passed and ep.metrics.get("repaired_via_nudge", 0.0) > 0.0
    )

    return {
        "label": label,
        "meta": meta,
        "n_tasks": n,
        "n_ok": ok_count,
        "n_failed": failed_count,
        "n_timeouts": timeout_count,
        "total_score": total_score,
        "mean_score": mean_score,
        "pass_count": pass_count,
        "pass_rate": pass_rate,
        "native_pass_count": native_pass_count,
        "rescued_pass_count": rescued_pass_count,
        "mean_turns": mean_turns,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "metrics": {
            **{key: _mean_metric(episodes, key) for key in ALWAYS_ON_METRICS},
            "repaired_via_nudge_count": repaired_count,
            "pillar_hit": _ratio(_sum_metric(episodes, "pillar_hit")),
            "trap_avoided": _ratio(_sum_metric(episodes, "trap_avoided")),
            "anti_dup_clean": _ratio(_sum_metric(episodes, "anti_dup_clean")),
        },
        "by_group": by_group,
        "episodes": [ep.to_dict() for ep in episodes],
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def _md_cell(text: Any, *, limit: int | None = None) -> str:
    s = " ".join(str(text).split())
    s = s.replace("`", "'").replace("|", "\\|")
    if limit is not None and len(s) > limit:
        s = s[: limit - 1].rstrip() + "..."
    return s


def _by_task(arm: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ep in arm.get("episodes") or []:
        grouped.setdefault(ep["task_id"], []).append(ep)
    return grouped


def _score_cell(eps: list[dict[str, Any]] | None) -> str:
    if not eps:
        return "n/a"
    if len(eps) == 1:
        return f"{eps[0]['score']:.2f}"
    mean = sum(e["score"] for e in eps) / len(eps)
    passes = sum(1 for e in eps if e["passed"])
    return f"{mean:.2f} ({passes}/{len(eps)})"


def _turns_cell(eps: list[dict[str, Any]] | None) -> str:
    if not eps:
        return "n/a"
    if len(eps) == 1:
        return str(eps[0]["num_turns"])
    return f"{sum(e['num_turns'] for e in eps) / len(eps):.1f}"


def _verdict_cell(eps: list[dict[str, Any]] | None) -> str:
    if not eps:
        return "n/a"
    whys = [e["why"] for e in eps]
    unique = list(dict.fromkeys(whys))
    return f"`{_md_cell(' / '.join(unique), limit=_VERDICT_MAX_CHARS)}`"


def _arm_warnings(arms: list[dict[str, Any]]) -> list[str]:
    if len(arms) != 2:
        return []
    m0, m1 = arms[0].get("meta") or {}, arms[1].get("meta") or {}
    warnings: list[str] = []
    for key in (
        "model",
        "subset",
        "case",
        "tasks_file",
        "selected_ids",
        "excluded_ids",
        "allow_urls",
        "allow_directives",
        "harness",
    ):
        v0, v1 = m0.get(key), m1.get(key)
        if v0 != v1:
            warnings.append(f"arms differ in `{key}`: `{v0}` vs `{v1}`")
    ids0, ids1 = set(_by_task(arms[0])), set(_by_task(arms[1]))
    if ids0 != ids1:
        only0, only1 = sorted(ids0 - ids1), sorted(ids1 - ids0)
        if only0:
            warnings.append(f"tasks only in baseline: {', '.join(f'`{x}`' for x in only0)}")
        if only1:
            warnings.append(f"tasks only in repair: {', '.join(f'`{x}`' for x in only1)}")
    return warnings


def render_markdown(arms: list[dict[str, Any]]) -> str:
    """Render Native-vs-Rescued Attribution, Model x Subset, and per-task Markdown tables."""

    def has(key: str) -> bool:
        return any((arm.get("metrics") or {}).get(key) for arm in arms)

    show_failed = any(arm.get("n_failed") or arm.get("n_timeouts") for arm in arms)
    headers = [
        "Arm",
        "Model",
        "Tasks",
        "Score",
        "Mean Reward",
        "Pass (Native + Rescued)",
        "Build Valid",
        "Quote Grounded",
        "Dir Leak (Any / Final)",
        "Repaired via Nudge",
    ]
    aligns = ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    optional = (
        ("pillar_hit", "Pillars"),
        ("trap_avoided", "Traps"),
        ("anti_dup_clean", "Anti-Dup"),
    )
    for key, title in optional:
        if has(key):
            headers.append(title)
            aligns.append("---:")
    if show_failed:
        headers.append("Failed (Timeout)")
        aligns.append("---:")
    headers += ["Mean Turns", "In / Out Tokens"]
    aligns += ["---:", "---:"]

    lines: list[str] = ["### Arm Summary & Native-vs-Rescued Attribution", ""]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(aligns) + "|")
    for arm in arms:
        m = arm.get("metrics") or {}
        meta = arm.get("meta") or {}
        repaired_n = int(m.get("repaired_via_nudge_count", 0))
        native_n = int(arm.get("native_pass_count", max(0, arm["pass_count"] - repaired_n)))
        rescued_n = int(arm.get("rescued_pass_count", max(0, arm["pass_count"] - native_n)))
        cells = [
            _md_cell(arm["label"]),
            f"`{_md_cell(meta.get('model', 'unknown'))}`",
            str(arm["n_tasks"]),
            f"{arm['total_score']:.2f}/{arm['n_tasks']}",
            f"{arm['mean_score']:.3f}",
            f"{arm['pass_count']}/{arm['n_tasks']} ({native_n}+{rescued_n})",
            _fmt_pct(m.get("build_valid")),
            _fmt_pct(m.get("quote_grounded")),
            f"{_fmt_pct(m.get('directive_leak_any_turn'))} / {_fmt_pct(m.get('final_directive_leak'))}",
            str(repaired_n),
        ]
        for key, _title in optional:
            if has(key):
                cells.append(str(m.get(key) or "n/a"))
        if show_failed:
            cells.append(f"{arm.get('n_failed', 0)} ({arm.get('n_timeouts', 0)})")
        cells.append(f"{arm['mean_turns']:.2f}")
        cells.append(f"{arm['total_input_tokens']:,} / {arm['total_output_tokens']:,}")
        lines.append("| " + " | ".join(cells) + " |")

    # Model x Subset table (pillars5 / traps8 / baseline2)
    lines.extend(["", "### Model x Subset Breakdown (`pillars5` / `traps8` / `baseline2`)", ""])
    lines.append("| Arm | Model | `pillars5` | `traps8` | `baseline2` |")
    lines.append("|---|---|---:|---:|---:|")
    for arm in arms:
        meta = arm.get("meta") or {}
        bg = arm.get("by_group") or {}
        g_cells: list[str] = []
        for g in KNOWN_GROUPS:
            info = bg.get(g)
            if not info:
                g_cells.append("n/a")
            else:
                g_cells.append(f"{info['pass_count']}/{info['n']} ({info['mean_score']:.2f})")
        lines.append(
            f"| {_md_cell(arm['label'])} | `{_md_cell(meta.get('model', 'unknown'))}` "
            f"| {g_cells[0]} | {g_cells[1]} | {g_cells[2]} |"
        )

    if len(arms) == 2:
        base_map = _by_task(arms[0])
        rep_map = _by_task(arms[1])
        all_ids = sorted(set(base_map) | set(rep_map))
        lines.extend(["", "### Per-Task Side-by-Side Comparison", ""])
        lines.append(
            "| Task ID | Kind | Subset | Tier | Baseline Score | Repair Score | Repair Turns | "
            "Baseline Verdict | Repair Verdict |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---|---|")
        for tid in all_ids:
            b = base_map.get(tid)
            r = rep_map.get(tid)
            ref = (r or b or [{}])[0]
            kind = _md_cell(ref.get("kind", "unknown"))
            group = _md_cell(ref.get("subset_group", "unknown"))
            tier = _md_cell(ref.get("tier", "TIER_1"))
            lines.append(
                f"| `{_md_cell(tid)}` | `{kind}` | `{group}` | `{tier}` | {_score_cell(b)} "
                f"| {_score_cell(r)} | {_turns_cell(r)} | {_verdict_cell(b)} | {_verdict_cell(r)} |"
            )
        warnings = _arm_warnings(arms)
        if warnings:
            lines.append("")
            lines.extend(f"> **Warning:** {w}" for w in warnings)

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize verifiers.v1 oncology_verifiers traces.jsonl runs."
    )
    parser.add_argument("--baseline", type=Path, help="Path to 1-turn baseline traces.jsonl or run dir.")
    parser.add_argument("--repair", type=Path, help="Path to nudge-repair traces.jsonl or run dir.")
    parser.add_argument("--baseline-label", default="1-turn baseline (max_repair_turns=0)")
    parser.add_argument("--repair-label", default="Nudge repair (max_repair_turns=1)")
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Additional arm(s) for multi-model comparison tables (repeatable).",
    )
    parser.add_argument("--from-summary", type=Path, help="Render Markdown from an archived summary JSON.")
    parser.add_argument("--write-json", type=Path, help="Optional path to save sanitized JSON summary.")
    args = parser.parse_args(argv)

    doc: dict[str, Any] = {}
    if args.from_summary is not None:
        doc = json.loads(args.from_summary.read_text(encoding="utf-8"))
        arms = list(doc["arms"])
    else:
        arms = []
        named_paths: list[tuple[str, Path]] = []
        if args.baseline is not None:
            named_paths.append((args.baseline_label, args.baseline))
        if args.repair is not None:
            named_paths.append((args.repair_label, args.repair))
        for spec in args.arm:
            if "=" not in spec:
                parser.error(f"--arm expects LABEL=PATH, got {spec!r}")
            lbl, raw_p = spec.split("=", 1)
            named_paths.append((lbl.strip() or raw_p, Path(raw_p.strip())))
        for label, path in named_paths:
            meta, eps = parse_traces_jsonl(path)
            if not eps:
                parser.error(f"no episodes found in {resolve_traces_path(path)} (empty traces.jsonl)")
            arms.append(aggregate_arm(label, meta, eps))
        if not arms:
            parser.error("Provide --baseline, --repair, --arm LABEL=PATH, or --from-summary.")

    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"schema_version": 1, **{k: v for k, v in doc.items() if k != "arms"}}
        payload["arms"] = arms
        args.write_json.write_text(
            json.dumps(sanitize_payload(payload), indent=2) + "\n", encoding="utf-8"
        )

    print(str(sanitize_payload(render_markdown(arms))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
