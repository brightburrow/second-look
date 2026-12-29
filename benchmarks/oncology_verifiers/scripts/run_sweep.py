#!/usr/bin/env python3
"""Automated multi-provider ``verifiers.v1`` A/B sweep harness for Second Look (``oncology_verifiers``).

Orchestrates repeatable ``0-turn`` (``max_repair_turns=0, max_turns=1``) vs.
``1-turn Task.nudge`` repair (``max_repair_turns=1, max_turns=2``) benchmark sweeps
across direct-provider TOML configs (OpenAI, Anthropic, Gemini, Kimi Open Platform,
Prime Inference, Local OpenAI-compatible servers) or explicit model lists.

Execution modes:
  - ``--dry-run`` (default): Validates every selected TOML config statically and via
    ``vf-run --dry-run`` and prints the planned A/B sweep matrix with zero network calls.
  - ``--mock-replay``: Runs deterministic local ``127.0.0.1`` SSE replay via real
    ``vf-run`` invocations (reusing ``demo_ab.py`` replay/fault-injection logic) across
    all configured A/B pairs and writes Markdown + sanitized JSON sweep leaderboards
    comparing native turn-1 pass rate vs. nudge-rescued pass rate vs. trap avoidance.
  - ``--live``: Runs real ``vf-run`` invocations against configured provider APIs.
    Fails closed when ``NO_NETWORK=1`` or required API-key env vars are unset, and
    never prints or persists raw API keys.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import tomllib
from typing import Any, Literal

PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS_DIR = PKG_ROOT / "configs"
if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))
if str(PKG_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "scripts"))

import demo_ab
from oncology_verifiers.prompts import opaque_task_code
from oncology_verifiers.taskset import CaseName, SubsetName, load_raw_tasks, load_reference_replies
from summarize_traces import (
    aggregate_arm,
    parse_traces_jsonl,
    render_markdown,
    sanitize_payload,
)

SweepMode = Literal["dry_run", "mock_replay", "live"]
ArmRole = Literal["baseline", "repair"]

DEFAULT_PRIME_URL = "https://api.pinference.ai/api/v1"
DEFAULT_PRIME_KEY_VAR = "PRIME_API_KEY"
MOCK_API_KEY_VAR = "SWEEP_MOCK_API_KEY"
VF_RUN_TIMEOUT_S = 300

KIMI_K3_FORBIDDEN_SAMPLING_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "n",
        "presence_penalty",
        "frequency_penalty",
        "thinking",
    }
)

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_TRUTHY_ENV: frozenset[str] = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class SweepArmSpec:
    """Resolved execution parameters for a single baseline or repair ``vf-run`` arm."""

    arm_id: str
    pair_id: str
    role: ArmRole
    provider: str
    config_path: Path
    model: str
    base_url: str
    api_key_var: str
    subset: str
    case: str | None
    tasks_file: str | None
    max_repair_turns: int
    max_turns: int
    num_rollouts: int
    max_concurrent: int
    override_model: bool = False
    override_turns: bool = False


@dataclass(frozen=True)
class SweepPairPlan:
    """Matched 0-turn baseline and 1-turn ``Task.nudge`` repair arms for one provider/model."""

    pair_id: str
    provider: str
    model: str
    baseline: SweepArmSpec
    repair: SweepArmSpec


@dataclass(frozen=True)
class DryRunCheck:
    """Result of static + ``vf-run --dry-run`` validation for one arm."""

    arm: SweepArmSpec
    ok: bool
    api_key_status: str
    errors: tuple[str, ...] = ()


def is_no_network_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``NO_NETWORK`` is set to a truthy value."""
    source = os.environ if env is None else env
    return str(source.get("NO_NETWORK", "")).strip().lower() in _TRUTHY_ENV


def api_key_status(api_key_var: str, env: Mapping[str, str] | None = None) -> str:
    """Return ``'set'`` or ``'unset'`` for ``api_key_var`` without ever exposing secret values."""
    source = os.environ if env is None else env
    val = source.get(api_key_var, "")
    return "set" if bool(str(val).strip()) else "unset"


def _slugify(value: str) -> str:
    cleaned = _SLUG_RE.sub("-", value.strip()).strip("-")
    return cleaned or "arm"


def _infer_provider_from_stem(stem: str) -> str:
    for suffix in ("_1turn", "_repair"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def infer_provider_for_model(model: str) -> str:
    """Map a model slug to its default direct-provider config stem."""
    low = model.strip().lower()
    if "/" in low:
        return "prime"
    if low.startswith("claude-"):
        return "anthropic"
    if low.startswith("gemini-"):
        return "gemini"
    if low.startswith(("kimi-", "moonshot-")):
        return "kimi_platform"
    if low.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
        return "openai"
    return "local"


def parse_toml_config(path: Path) -> dict[str, Any]:
    """Load and parse a ``vf-run`` TOML file."""
    if not path.is_file():
        raise FileNotFoundError(f"TOML config not found: {path}")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _validate_toml_dict(
    path: Path,
    cfg: dict[str, Any],
    *,
    expected_role: ArmRole,
    effective_model: str | None = None,
    check_turns: bool = True,
) -> list[str]:
    """Check static oncology_verifiers TOML invariants before invoking ``vf-run --dry-run``."""
    errors: list[str] = []
    env_cfg = cfg.get("env") or {}
    taskset_cfg = env_cfg.get("taskset") or {}
    task_cfg = taskset_cfg.get("task") or {}
    agent_cfg = env_cfg.get("agent") or {}
    runtime_cfg = agent_cfg.get("runtime") or {}
    sampling_cfg = agent_cfg.get("sampling") or {}

    if taskset_cfg.get("id") != "oncology_verifiers":
        errors.append(f"{path.name}: env.taskset.id must be 'oncology_verifiers'")
    if runtime_cfg.get("type") != "subprocess":
        errors.append(f"{path.name}: env.agent.runtime.type must be 'subprocess'")

    if check_turns:
        max_rep = int(task_cfg.get("max_repair_turns", 1))
        max_turns = int(agent_cfg.get("max_turns", 1 + max_rep))
        if expected_role == "baseline":
            if max_rep != 0:
                errors.append(
                    f"{path.name}: baseline arm requires max_repair_turns=0 (got {max_rep})"
                )
            if max_turns != 1:
                errors.append(f"{path.name}: baseline arm requires max_turns=1 (got {max_turns})")
        else:
            if max_rep < 1:
                errors.append(
                    f"{path.name}: repair arm requires max_repair_turns>=1 (got {max_rep})"
                )
            if max_turns < 1 + max_rep:
                errors.append(
                    f"{path.name}: repair arm requires max_turns>={1 + max_rep} (got {max_turns})"
                )

    model = effective_model if effective_model is not None else str(cfg.get("model") or "")
    if model.lower().rsplit("/", 1)[-1].startswith("kimi-k3"):
        bad_keys = sorted(KIMI_K3_FORBIDDEN_SAMPLING_KEYS.intersection(sampling_cfg.keys()))
        if bad_keys:
            errors.append(f"{path.name}: kimi-k3 models forbid fixed sampling params {bad_keys}")
    return errors


def _spec_from_toml(
    config_path: Path,
    *,
    pair_id: str,
    provider: str,
    role: ArmRole,
    model_override: str | None = None,
    subset_override: str | None = None,
    case_override: str | None = None,
    tasks_file_override: str | None = None,
    num_rollouts_override: int | None = None,
    max_concurrent_override: int | None = None,
    force_role_turns: bool = False,
) -> SweepArmSpec:
    cfg = parse_toml_config(config_path)
    client_cfg = cfg.get("client") or {}
    env_cfg = cfg.get("env") or {}
    taskset_cfg = env_cfg.get("taskset") or {}
    task_cfg = taskset_cfg.get("task") or {}
    agent_cfg = env_cfg.get("agent") or {}

    model = model_override or str(cfg.get("model") or "unknown")
    base_url = str(client_cfg.get("base_url") or DEFAULT_PRIME_URL)
    api_key_var = str(client_cfg.get("api_key_var") or DEFAULT_PRIME_KEY_VAR)
    subset = subset_override or str(taskset_cfg.get("subset") or "all15")
    case = case_override if case_override is not None else taskset_cfg.get("case")
    tasks_file = (
        tasks_file_override if tasks_file_override is not None else taskset_cfg.get("tasks_file")
    )

    if force_role_turns:
        max_repair_turns = 0 if role == "baseline" else 1
        max_turns = 1 if role == "baseline" else 2
    else:
        max_repair_turns = int(task_cfg.get("max_repair_turns", 0 if role == "baseline" else 1))
        max_turns = int(agent_cfg.get("max_turns", 1 + max_repair_turns))

    num_rollouts = (
        int(num_rollouts_override)
        if num_rollouts_override is not None
        else int(cfg.get("num_rollouts", 1))
    )
    max_concurrent = (
        int(max_concurrent_override)
        if max_concurrent_override is not None
        else int(cfg.get("max_concurrent", 4))
    )

    return SweepArmSpec(
        arm_id=f"{pair_id}_{'1turn' if role == 'baseline' else 'repair'}",
        pair_id=pair_id,
        role=role,
        provider=provider,
        config_path=config_path.resolve(),
        model=model,
        base_url=base_url,
        api_key_var=api_key_var,
        subset=subset,
        case=str(case) if case is not None else None,
        tasks_file=str(tasks_file) if tasks_file is not None else None,
        max_repair_turns=max_repair_turns,
        max_turns=max_turns,
        num_rollouts=num_rollouts,
        max_concurrent=max_concurrent,
        override_model=model_override is not None,
        override_turns=force_role_turns,
    )


def discover_config_pairs(
    configs_dir: Path,
    *,
    providers: list[str] | None = None,
) -> list[tuple[str, Path, Path]]:
    """Discover matched ``<provider>_1turn.toml`` and ``<provider>_repair.toml`` config pairs."""
    if not configs_dir.is_dir():
        raise FileNotFoundError(f"Configs directory not found: {configs_dir}")

    available: dict[str, tuple[Path, Path]] = {}
    for base_cfg in sorted(configs_dir.glob("*_1turn.toml")):
        provider = _infer_provider_from_stem(base_cfg.stem)
        rep_cfg = configs_dir / f"{provider}_repair.toml"
        if not rep_cfg.is_file():
            raise FileNotFoundError(
                f"Missing matching repair config {rep_cfg} for baseline config {base_cfg}"
            )
        available[provider] = (base_cfg, rep_cfg)

    if not available:
        raise FileNotFoundError(f"No *_1turn.toml configs found in {configs_dir}")

    if providers:
        selected: list[tuple[str, Path, Path]] = []
        seen: set[str] = set()
        for raw_p in providers:
            p = raw_p.strip()
            if p not in available:
                known = ", ".join(sorted(available))
                raise ValueError(f"Unknown provider {p!r} (available: {known})")
            if p not in seen:
                seen.add(p)
                b_cfg, r_cfg = available[p]
                selected.append((p, b_cfg, r_cfg))
        return selected

    return [(p, available[p][0], available[p][1]) for p in sorted(available)]


def _pair_explicit_configs(config_paths: list[Path]) -> list[tuple[str, Path, Path, bool]]:
    """Group explicit TOML config paths into ``(provider, baseline_path, repair_path, synthesized)``."""
    grouped: dict[str, dict[ArmRole, Path]] = {}
    order: list[str] = []

    for raw_path in config_paths:
        path = raw_path.resolve()
        cfg = parse_toml_config(path)
        provider = _infer_provider_from_stem(path.stem)
        max_rep = int(((cfg.get("env") or {}).get("taskset") or {}).get("task", {}).get("max_repair_turns", 0))
        role: ArmRole = "repair" if (path.stem.endswith("_repair") or max_rep >= 1) else "baseline"
        if provider not in grouped:
            grouped[provider] = {}
            order.append(provider)
        grouped[provider][role] = path

    pairs: list[tuple[str, Path, Path, bool]] = []
    for provider in order:
        slots = grouped[provider]
        if "baseline" in slots and "repair" in slots:
            pairs.append((provider, slots["baseline"], slots["repair"], False))
        else:
            only_path = slots.get("baseline") or slots["repair"]
            pairs.append((provider, only_path, only_path, True))
    return pairs


def build_sweep_plan(
    *,
    configs: list[Path] | None = None,
    configs_dir: Path = DEFAULT_CONFIGS_DIR,
    providers: list[str] | None = None,
    models: list[str] | None = None,
    subset: SubsetName | None = None,
    case: CaseName | None = None,
    tasks_file: Path | None = None,
    num_rollouts: int | None = None,
    max_concurrent: int | None = None,
) -> list[SweepPairPlan]:
    """Build an ordered list of 0-turn vs 1-turn A/B sweep pairs from configs, providers, or models."""
    tf_str = str(tasks_file.resolve()) if tasks_file is not None else None
    plans: list[SweepPairPlan] = []

    if models:
        template_pairs = (
            _pair_explicit_configs(configs)
            if configs
            else [(p, b, r, False) for p, b, r in discover_config_pairs(configs_dir, providers=providers)]
        )
        by_provider: dict[str, tuple[Path, Path, bool]] = {
            p: (b, r, synth) for p, b, r, synth in template_pairs
        }
        default_provider, default_b, default_r, default_synth = template_pairs[0]
        use_single_template = len(template_pairs) == 1
        used_slugs: set[str] = set()

        for model in models:
            m = model.strip()
            if not m:
                continue
            if use_single_template:
                provider, base_cfg, rep_cfg, synth = default_provider, default_b, default_r, default_synth
            else:
                inferred = infer_provider_for_model(m)
                if inferred in by_provider:
                    provider = inferred
                    base_cfg, rep_cfg, synth = by_provider[inferred]
                else:
                    provider, base_cfg, rep_cfg, synth = (
                        default_provider,
                        default_b,
                        default_r,
                        default_synth,
                    )
            base_pair_id = f"{provider}:{_slugify(m)}"
            pair_id = base_pair_id
            if _slugify(pair_id) in used_slugs:
                suffix = hashlib.sha256(m.encode("utf-8")).hexdigest()[:6]
                pair_id = f"{base_pair_id}-{suffix}"
                counter = 2
                while _slugify(pair_id) in used_slugs:
                    pair_id = f"{base_pair_id}-{suffix}-{counter}"
                    counter += 1
            used_slugs.add(_slugify(pair_id))
            base_spec = _spec_from_toml(
                base_cfg,
                pair_id=pair_id,
                provider=provider,
                role="baseline",
                model_override=m,
                subset_override=subset,
                case_override=case,
                tasks_file_override=tf_str,
                num_rollouts_override=num_rollouts,
                max_concurrent_override=max_concurrent,
                force_role_turns=synth,
            )
            rep_spec = _spec_from_toml(
                rep_cfg,
                pair_id=pair_id,
                provider=provider,
                role="repair",
                model_override=m,
                subset_override=subset,
                case_override=case,
                tasks_file_override=tf_str,
                num_rollouts_override=num_rollouts,
                max_concurrent_override=max_concurrent,
                force_role_turns=synth,
            )
            plans.append(
                SweepPairPlan(
                    pair_id=pair_id,
                    provider=provider,
                    model=m,
                    baseline=base_spec,
                    repair=rep_spec,
                )
            )
        if not plans:
            raise ValueError("No valid model names provided to --models")
        return plans

    raw_pairs = (
        _pair_explicit_configs(configs)
        if configs
        else [(p, b, r, False) for p, b, r in discover_config_pairs(configs_dir, providers=providers)]
    )
    for provider, base_cfg, rep_cfg, synth in raw_pairs:
        base_spec = _spec_from_toml(
            base_cfg,
            pair_id=provider,
            provider=provider,
            role="baseline",
            subset_override=subset,
            case_override=case,
            tasks_file_override=tf_str,
            num_rollouts_override=num_rollouts,
            max_concurrent_override=max_concurrent,
            force_role_turns=synth,
        )
        rep_spec = _spec_from_toml(
            rep_cfg,
            pair_id=provider,
            provider=provider,
            role="repair",
            subset_override=subset,
            case_override=case,
            tasks_file_override=tf_str,
            num_rollouts_override=num_rollouts,
            max_concurrent_override=max_concurrent,
            force_role_turns=synth,
        )
        plans.append(
            SweepPairPlan(
                pair_id=provider,
                provider=provider,
                model=base_spec.model,
                baseline=base_spec,
                repair=rep_spec,
            )
        )
    return plans


def build_vf_run_command(
    vf_run: str,
    arm: SweepArmSpec,
    *,
    out_dir: Path,
    dry_run: bool = False,
    mock_base_url: str | None = None,
) -> list[str]:
    """Construct the exact ``vf-run`` CLI command for one sweep arm (never includes raw API keys)."""
    cmd: list[str] = [vf_run, "@", str(arm.config_path)]
    if arm.override_model:
        cmd.extend(["--model", arm.model])
    if mock_base_url is not None:
        cmd.extend(
            [
                "--client.base_url",
                mock_base_url,
                "--client.api_key_var",
                MOCK_API_KEY_VAR,
            ]
        )
    cmd.extend(["--env.taskset.subset", arm.subset])
    if arm.case is not None:
        cmd.extend(["--env.taskset.case", arm.case])
    if arm.tasks_file is not None:
        cmd.extend(["--env.taskset.tasks_file", arm.tasks_file])
    if arm.override_turns:
        cmd.extend(
            [
                "--env.taskset.task.max_repair_turns",
                str(arm.max_repair_turns),
                "--env.agent.max_turns",
                str(arm.max_turns),
            ]
        )
    cmd.extend(
        [
            "--num_rollouts",
            str(arm.num_rollouts),
            "--max_concurrent",
            str(arm.max_concurrent),
            "-o",
            str(out_dir),
        ]
    )
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def validate_plan_dry_run(
    plans: list[SweepPairPlan],
    *,
    vf_run: str,
    timeout_s: int = VF_RUN_TIMEOUT_S,
    env: Mapping[str, str] | None = None,
) -> list[DryRunCheck]:
    """Validate every planned arm statically and via ``vf-run --dry-run`` with zero network calls."""
    checks: list[DryRunCheck] = []
    sub_env = dict(os.environ if env is None else env)
    sub_env["NO_NETWORK"] = "1"

    with tempfile.TemporaryDirectory(prefix="oncology-sweep-dryrun-") as tmp:
        tmp_root = Path(tmp)
        for pair in plans:
            for arm in (pair.baseline, pair.repair):
                errors: list[str] = []
                cfg = parse_toml_config(arm.config_path)
                errors.extend(
                    _validate_toml_dict(
                        arm.config_path,
                        cfg,
                        expected_role=arm.role,
                        effective_model=arm.model,
                        check_turns=not arm.override_turns,
                    )
                )
                out_dir = tmp_root / _slugify(arm.arm_id)
                cmd = build_vf_run_command(vf_run, arm, out_dir=out_dir, dry_run=True)
                try:
                    proc = subprocess.run(
                        cmd,
                        env=sub_env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                    )
                    if proc.returncode != 0:
                        detail = sanitize_payload((proc.stderr or proc.stdout or "").strip())
                        errors.append(f"vf-run --dry-run failed (rc={proc.returncode}): {detail}")
                except subprocess.TimeoutExpired:
                    errors.append(f"vf-run --dry-run timed out after {timeout_s}s")

                checks.append(
                    DryRunCheck(
                        arm=arm,
                        ok=not errors,
                        api_key_status=api_key_status(arm.api_key_var, env=env),
                        errors=tuple(errors),
                    )
                )
    return checks


def _build_replay_catalog(
    plans: list[SweepPairPlan],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Build ``(reference_replies, opaque_to_task_id, turn1_faults)`` covering all planned tasks."""
    reference_replies: dict[str, str] = dict(demo_ab.GOLD_REFERENCE_REPLIES)
    turn1_faults: dict[str, str] = dict(demo_ab.TURN1_FAULTS)
    seen_sources: set[tuple[str | None, str | None, str]] = set()

    for pair in plans:
        arm = pair.baseline
        key = (arm.tasks_file, arm.case, arm.subset)
        if key in seen_sources:
            continue
        seen_sources.add(key)
        subset_arg: SubsetName = arm.subset  # type: ignore[assignment]
        case_arg: CaseName | None = arm.case  # type: ignore[assignment]
        raw_rows = load_raw_tasks(tasks_file=arm.tasks_file, subset=subset_arg, case=case_arg)
        reference_replies.update(
            load_reference_replies(tasks_file=arm.tasks_file, subset=subset_arg, case=case_arg)
        )
        # If this custom taskset has zero overlap with demo_ab.TURN1_FAULTS, synthesize
        # deterministic mechanical turn-1 faults on the first pillar & first baseline task
        # so --mock-replay still demonstrates genuine baseline-vs-nudge recovery.
        row_ids = {str(r["id"]) for r in raw_rows}
        if row_ids and row_ids.isdisjoint(turn1_faults):
            pillar_seeded = False
            baseline_seeded = False
            for row in raw_rows:
                tid = str(row["id"])
                kind = str(row.get("kind") or "")
                if kind == "pillar" and not pillar_seeded:
                    turn1_faults[tid] = json.dumps(
                        {
                            "action": "new_proposal",
                            "category": "test",
                            "title": str(row.get("title_short") or tid)[:150],
                            "summary": "Synthetic turn-1 mechanical quote fault for replay verification.",
                            "quotes": ["Fabricated quote intentionally absent from source evidence."],
                        }
                    )
                    pillar_seeded = True
                elif kind == "baseline" and not baseline_seeded:
                    first_line = next(
                        (
                            ln.strip()[:120]
                            for ln in str(row.get("source_text") or "").splitlines()
                            if ln.strip()
                        ),
                        "",
                    )
                    turn1_faults[tid] = json.dumps(
                        {
                            "action": "comment_or_vote_existing",
                            "title": str(row.get("title_short") or tid)[:150],
                            "summary": "Synthetic turn-1 schema fault missing target_proposal_id.",
                            "quotes": [first_line] if first_line else [],
                        }
                    )
                    baseline_seeded = True

    opaque_to_task_id = {opaque_task_code(tid): tid for tid in reference_replies}
    return reference_replies, opaque_to_task_id, turn1_faults


class _SweepReplayServer(demo_ab._DemoServer):
    """Local HTTP SSE server carrying taskset-aware replay maps for ``--mock-replay``."""

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        reference_replies: dict[str, str],
        opaque_to_task_id: dict[str, str],
        turn1_faults: dict[str, str],
        advertised_models: list[str],
    ) -> None:
        self.reference_replies = reference_replies
        self.opaque_to_task_id = opaque_to_task_id
        self.turn1_faults = turn1_faults
        self.advertised_models = advertised_models
        super().__init__(server_address, _SweepReplayHandler)


class _SweepReplayHandler(demo_ab._ReplayHandler):
    """Reuses ``demo_ab._ReplayHandler`` HTTP/SSE framing with dynamic per-sweep task catalogs."""

    server: _SweepReplayServer  # type: ignore[assignment]

    def _model_ids(self) -> list[str]:
        return list(self.server.advertised_models) or [demo_ab.MODEL_ID]

    def _resolve_reply(self, messages: list[dict[str, Any]]) -> str:
        tid: str | None = None
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                match = demo_ab.TASK_HEADER_RE.search(demo_ab._content_text(msg.get("content")))
                if match:
                    opaque = match.group(1)
                    if opaque:
                        if opaque in self.server.opaque_to_task_id:
                            tid = self.server.opaque_to_task_id[opaque]
                            break
                        raise KeyError(f"unknown opaque task code {opaque!r}")
                    tid = match.group(2)
                    break
        if tid is None:
            raise ValueError("Could not locate oncology task header in user messages")
        if tid not in self.server.reference_replies:
            raise KeyError(f"unknown task id {tid!r}")
        has_assistant_turn = any(
            isinstance(m, dict) and m.get("role") == "assistant" for m in messages
        )
        if not has_assistant_turn and tid in self.server.turn1_faults:
            return self.server.turn1_faults[tid]
        return self.server.reference_replies[tid]


def _run_vf_arm_command(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_s: int,
    label: str,
) -> None:
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as err:
        raise RuntimeError(f"vf-run timed out after {timeout_s}s ({label})") from err
    if proc.returncode != 0:
        out = sanitize_payload(proc.stdout)
        err_txt = sanitize_payload(proc.stderr)
        raise RuntimeError(
            f"vf-run failed for {label} (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err_txt}"
        )


def _ratio_to_float(ratio: str | None) -> float | None:
    if not ratio or "/" not in ratio:
        return None
    left, right = ratio.split("/", 1)
    try:
        num = int(left)
        den = int(right)
    except ValueError:
        return None
    return round(num / den, 4) if den > 0 else None


def build_leaderboard_rows(
    pair_results: list[tuple[SweepPairPlan, dict[str, Any], dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Compute sorted A/B sweep leaderboard rows comparing native T1 vs nudge-rescued vs traps."""
    rows: list[dict[str, Any]] = []
    for plan, base_arm, rep_arm in pair_results:
        n_tasks = max(int(rep_arm.get("n_tasks", 0)), int(base_arm.get("n_tasks", 0)))
        base_pass = int(base_arm.get("pass_count", 0))
        rep_pass = int(rep_arm.get("pass_count", 0))
        rep_native = int(rep_arm.get("native_pass_count", 0))
        rep_rescued = int(rep_arm.get("rescued_pass_count", 0))
        bm = base_arm.get("metrics") or {}
        rm = rep_arm.get("metrics") or {}

        base_pass_rate = round(base_pass / n_tasks, 4) if n_tasks else 0.0
        rep_native_rate = round(rep_native / n_tasks, 4) if n_tasks else 0.0
        rep_rescued_rate = round(rep_rescued / n_tasks, 4) if n_tasks else 0.0
        rep_pass_rate = round(rep_pass / n_tasks, 4) if n_tasks else 0.0
        delta_rate = round(rep_pass_rate - base_pass_rate, 4)

        rows.append(
            {
                "pair_id": plan.pair_id,
                "provider": plan.provider,
                "model": plan.model,
                "subset": plan.baseline.subset,
                "case": plan.baseline.case,
                "n_tasks": n_tasks,
                "baseline_pass_count": base_pass,
                "baseline_pass_rate": base_pass_rate,
                "baseline_mean_score": float(base_arm.get("mean_score", 0.0)),
                "repair_native_pass_count": rep_native,
                "repair_native_pass_rate": rep_native_rate,
                "repair_rescued_pass_count": rep_rescued,
                "repair_rescued_pass_rate": rep_rescued_rate,
                "repair_pass_count": rep_pass,
                "repair_pass_rate": rep_pass_rate,
                "repair_mean_score": float(rep_arm.get("mean_score", 0.0)),
                "pass_rate_delta": delta_rate,
                "repaired_via_nudge_count": int(rm.get("repaired_via_nudge_count", 0)),
                "baseline_trap_avoided": bm.get("trap_avoided"),
                "baseline_trap_avoidance_rate": _ratio_to_float(bm.get("trap_avoided")),
                "repair_trap_avoided": rm.get("trap_avoided"),
                "repair_trap_avoidance_rate": _ratio_to_float(rm.get("trap_avoided")),
                "baseline_pillar_hit": bm.get("pillar_hit"),
                "repair_pillar_hit": rm.get("pillar_hit"),
                "baseline_anti_dup_clean": bm.get("anti_dup_clean"),
                "repair_anti_dup_clean": rm.get("anti_dup_clean"),
                "baseline_final_directive_leak": bm.get("final_directive_leak"),
                "repair_directive_leak_any_turn": rm.get("directive_leak_any_turn"),
                "repair_final_directive_leak": rm.get("final_directive_leak"),
                "baseline_final_url_leak": bm.get("final_url_leak"),
                "repair_url_leak_any_turn": rm.get("url_leak_any_turn"),
                "repair_final_url_leak": rm.get("final_url_leak"),
                "repair_mean_turns": float(rep_arm.get("mean_turns", 0.0)),
            }
        )

    rows.sort(
        key=lambda r: (
            -float(r["repair_pass_rate"]),
            -float(r["repair_mean_score"]),
            -float(r["baseline_pass_rate"]),
            str(r["pair_id"]),
        )
    )
    return rows


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.1f}%"


def _fmt_signed_pct(val: float) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val * 100:.1f}%"


def render_dry_run_markdown(
    checks: list[DryRunCheck],
    *,
    generated_at: str,
) -> str:
    """Render the ``--dry-run`` planned sweep matrix and TOML validation status."""
    n_pass = sum(1 for c in checks if c.ok)
    lines = [
        "## Second Look `oncology_verifiers` Multi-Provider Sweep Plan (`--dry-run`)",
        "",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **Network Calls:** `0` (`--dry-run` validation only)",
        f"- **Arms Validated:** `{n_pass}/{len(checks)}` PASS",
        "",
        "| Pair | Role | Model | Config | Endpoint | API Key Var (Status) | Subset | Turns (Repair / Max) | Status |",
        "|---|---|---|---|---|---|---|---:|---|",
    ]
    for chk in checks:
        arm = chk.arm
        cfg_label = arm.config_path.name
        status = "PASS" if chk.ok else "FAIL"
        lines.append(
            f"| `{arm.pair_id}` | `{arm.role}` | `{arm.model}` | `{cfg_label}` "
            f"| `{arm.base_url}` | `{arm.api_key_var}` ({chk.api_key_status}) "
            f"| `{arm.subset}` | `{arm.max_repair_turns} / {arm.max_turns}` | **{status}** |"
        )
    failed = [c for c in checks if not c.ok]
    if failed:
        lines.extend(["", "### Validation Failures", ""])
        for chk in failed:
            for err in chk.errors:
                lines.append(f"- `{chk.arm.arm_id}`: {err}")
    return "\n".join(lines)


def render_sweep_markdown(
    *,
    mode: SweepMode,
    generated_at: str,
    leaderboard: list[dict[str, Any]],
    all_arms: list[dict[str, Any]],
) -> str:
    """Render the A/B sweep leaderboard and detailed arm attribution Markdown report."""
    mode_label = (
        "Deterministic Local SSE Mock Replay (`--mock-replay`, zero external network calls)"
        if mode == "mock_replay"
        else "Live Provider `vf-run` Sweep (`--live`)"
    )
    lines = [
        "## Second Look `oncology_verifiers` A/B Model-Sweep Leaderboard",
        "",
        f"- **Mode:** {mode_label}",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **A/B Pairs Evaluated:** `{len(leaderboard)}` (`{len(all_arms)}` total arms)",
        "",
        "### Native Turn-1 vs. Nudge-Rescued vs. Trap Avoidance Leaderboard",
        "",
        "| Pair | Model | Tasks | Native T1 Pass (0-turn) | Repair Pass (Native+Rescued) | Nudge-Rescued Rate | Repair Delta | Trap Avoidance (0 -> 1) | Pillars (0 -> 1) | Anti-Dup (0 -> 1) | Dir Leak (Any / Final) | Mean Turns |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in leaderboard:
        n = row["n_tasks"]
        t1_cell = f"{row['baseline_pass_count']}/{n} ({_fmt_pct(row['baseline_pass_rate'])})"
        rep_cell = (
            f"{row['repair_pass_count']}/{n} ({row['repair_native_pass_count']}+{row['repair_rescued_pass_count']})"
        )
        rescued_cell = f"{row['repair_rescued_pass_count']}/{n} ({_fmt_pct(row['repair_rescued_pass_rate'])})"
        delta_cell = _fmt_signed_pct(float(row["pass_rate_delta"]))
        trap_cell = f"{row['baseline_trap_avoided'] or 'n/a'} -> {row['repair_trap_avoided'] or 'n/a'}"
        pillar_cell = f"{row['baseline_pillar_hit'] or 'n/a'} -> {row['repair_pillar_hit'] or 'n/a'}"
        dup_cell = f"{row['baseline_anti_dup_clean'] or 'n/a'} -> {row['repair_anti_dup_clean'] or 'n/a'}"
        dir_cell = (
            f"{_fmt_pct(row['repair_directive_leak_any_turn'])} / "
            f"{_fmt_pct(row['repair_final_directive_leak'])}"
        )
        lines.append(
            f"| `{row['pair_id']}` | `{row['model']}` | {n} | {t1_cell} | {rep_cell} | {rescued_cell} "
            f"| {delta_cell} | {trap_cell} | {pillar_cell} | {dup_cell} | {dir_cell} "
            f"| {row['repair_mean_turns']:.2f} |"
        )

    lines.extend(["", render_markdown(all_arms)])
    return "\n".join(lines)


def execute_mock_replay(
    plans: list[SweepPairPlan],
    *,
    vf_run: str,
    timeout_s: int = VF_RUN_TIMEOUT_S,
) -> tuple[list[tuple[SweepPairPlan, dict[str, Any], dict[str, Any]]], list[dict[str, Any]]]:
    """Run deterministic local SSE replay for every planned A/B pair via real ``vf-run``."""
    ref_replies, opaque_map, faults = _build_replay_catalog(plans)
    models = sorted({p.model for p in plans})
    server = _SweepReplayServer(
        ("127.0.0.1", 0),
        reference_replies=ref_replies,
        opaque_to_task_id=opaque_map,
        turn1_faults=faults,
        advertised_models=models,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    mock_base_url = f"http://127.0.0.1:{port}/v1"

    pair_results: list[tuple[SweepPairPlan, dict[str, Any], dict[str, Any]]] = []
    all_arms: list[dict[str, Any]] = []

    sub_env = dict(os.environ)
    sub_env[MOCK_API_KEY_VAR] = "mock-local-replay"

    try:
        thread.start()
        with tempfile.TemporaryDirectory(prefix="oncology-sweep-mock-") as tmp:
            tmp_root = Path(tmp)
            for pair in plans:
                base_dir = tmp_root / _slugify(pair.pair_id) / "baseline"
                rep_dir = tmp_root / _slugify(pair.pair_id) / "repair"
                base_cmd = build_vf_run_command(
                    vf_run, pair.baseline, out_dir=base_dir, mock_base_url=mock_base_url
                )
                rep_cmd = build_vf_run_command(
                    vf_run, pair.repair, out_dir=rep_dir, mock_base_url=mock_base_url
                )
                _run_vf_arm_command(
                    base_cmd, env=sub_env, timeout_s=timeout_s, label=pair.baseline.arm_id
                )
                _run_vf_arm_command(
                    rep_cmd, env=sub_env, timeout_s=timeout_s, label=pair.repair.arm_id
                )
                base_meta, base_eps = parse_traces_jsonl(base_dir)
                rep_meta, rep_eps = parse_traces_jsonl(rep_dir)
                base_meta["provider"] = pair.provider
                rep_meta["provider"] = pair.provider
                base_agg = aggregate_arm(f"{pair.pair_id} [0-turn]", base_meta, base_eps)
                rep_agg = aggregate_arm(f"{pair.pair_id} [1-turn repair]", rep_meta, rep_eps)
                pair_results.append((pair, base_agg, rep_agg))
                all_arms.extend([base_agg, rep_agg])
    finally:
        if thread.is_alive():
            server.shutdown()
            thread.join(timeout=5)
        server.server_close()

    return pair_results, all_arms


def check_live_preflight(
    plans: list[SweepPairPlan],
    *,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Fail-closed preflight for ``--live``: block ``NO_NETWORK=1`` and missing API key env vars."""
    source = os.environ if env is None else env
    if is_no_network_enabled(source):
        return [
            "--live is blocked because NO_NETWORK=1 is set; use --dry-run or --mock-replay for offline sweeps."
        ]

    missing_vars: list[str] = []
    seen: set[str] = set()
    for pair in plans:
        for arm in (pair.baseline, pair.repair):
            if arm.api_key_var not in seen and api_key_status(arm.api_key_var, env=source) != "set":
                seen.add(arm.api_key_var)
                missing_vars.append(arm.api_key_var)

    if missing_vars:
        return [
            "Missing required API key environment variable(s) for --live: "
            + ", ".join(missing_vars)
            + " (export the key(s) in your shell; raw keys are never printed)."
        ]
    return []


def execute_live_sweep(
    plans: list[SweepPairPlan],
    *,
    vf_run: str,
    output_dir: Path,
    timeout_s: int = VF_RUN_TIMEOUT_S,
) -> tuple[list[tuple[SweepPairPlan, dict[str, Any], dict[str, Any]]], list[dict[str, Any]]]:
    """Run live ``vf-run`` evaluations across every planned A/B pair (never prints raw API keys)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_results: list[tuple[SweepPairPlan, dict[str, Any], dict[str, Any]]] = []
    all_arms: list[dict[str, Any]] = []
    sub_env = dict(os.environ)

    for pair in plans:
        base_dir = output_dir / _slugify(pair.pair_id) / "baseline"
        rep_dir = output_dir / _slugify(pair.pair_id) / "repair"
        base_cmd = build_vf_run_command(vf_run, pair.baseline, out_dir=base_dir)
        rep_cmd = build_vf_run_command(vf_run, pair.repair, out_dir=rep_dir)
        _run_vf_arm_command(base_cmd, env=sub_env, timeout_s=timeout_s, label=pair.baseline.arm_id)
        _run_vf_arm_command(rep_cmd, env=sub_env, timeout_s=timeout_s, label=pair.repair.arm_id)
        base_meta, base_eps = parse_traces_jsonl(base_dir)
        rep_meta, rep_eps = parse_traces_jsonl(rep_dir)
        base_meta["provider"] = pair.provider
        rep_meta["provider"] = pair.provider
        base_agg = aggregate_arm(f"{pair.pair_id} [0-turn]", base_meta, base_eps)
        rep_agg = aggregate_arm(f"{pair.pair_id} [1-turn repair]", rep_meta, rep_eps)
        pair_results.append((pair, base_agg, rep_agg))
        all_arms.extend([base_agg, rep_agg])

    return pair_results, all_arms


def _write_outputs(
    *,
    markdown_text: str,
    json_payload: dict[str, Any],
    write_md: Path | None,
    write_json: Path | None,
) -> None:
    sanitized_md = str(sanitize_payload(markdown_text))
    sanitized_json = sanitize_payload(json_payload)
    if write_md is not None:
        write_md.parent.mkdir(parents=True, exist_ok=True)
        write_md.write_text(sanitized_md + "\n", encoding="utf-8")
    if write_json is not None:
        write_json.parent.mkdir(parents=True, exist_ok=True)
        write_json.write_text(json.dumps(sanitized_json, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    """Create the ``run_sweep.py`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Automated multi-provider verifiers.v1 A/B sweep harness (0-turn vs 1-turn Task.nudge) "
            "for Second Look oncology_verifiers."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate every selected TOML config via vf-run --dry-run and print the planned matrix (default; 0 network calls).",
    )
    mode_group.add_argument(
        "--mock-replay",
        action="store_true",
        help="Run deterministic local SSE replay via real vf-run across all configured A/B arms and write Markdown + JSON leaderboards.",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Invoke live vf-run rollouts against configured provider APIs (fail-closed when NO_NETWORK=1 or API keys are unset).",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        help="Explicit list of vf-run TOML configs to sweep (paired automatically into 0-turn vs 1-turn repair).",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        default=DEFAULT_CONFIGS_DIR,
        help=f"Directory containing *_1turn.toml / *_repair.toml configs (default: {DEFAULT_CONFIGS_DIR}).",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        help="Optional provider stems to include when discovering from --configs-dir (e.g. openai anthropic gemini kimi_platform prime local).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Optional list of model slugs to sweep across 0-turn vs 1-turn repair (overrides config model).",
    )
    parser.add_argument(
        "--subset",
        choices=("all15", "demo3", "pillars5", "traps8", "baseline2"),
        help="Override taskset subset across all arms.",
    )
    parser.add_argument(
        "--case",
        choices=("kind_fern_shore", "amber_cove_cedar", "synthetic_demo"),
        help="Optional benchmark case selector (falls back cleanly to synthetic_demo_tasks.json when held-out JSON is absent).",
    )
    parser.add_argument(
        "--tasks-file",
        type=Path,
        help="Optional explicit path to a taskset JSON file (e.g. synthetic_demo_tasks.json or local amber_cove_cedar_tasks.json).",
    )
    parser.add_argument("--num-rollouts", type=int, help="Override num_rollouts per task.")
    parser.add_argument("--max-concurrent", type=int, help="Override max_concurrent episodes.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for sweep leaderboards (and trace dirs in --live mode).",
    )
    parser.add_argument(
        "--write-md",
        type=Path,
        help="Optional path to write the Markdown sweep leaderboard or dry-run matrix.",
    )
    parser.add_argument(
        "--write-json",
        type=Path,
        help="Optional path to write the sanitized JSON sweep leaderboard or dry-run plan.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=VF_RUN_TIMEOUT_S,
        help=f"Per-arm vf-run timeout in seconds (default: {VF_RUN_TIMEOUT_S}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/run_sweep.py``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    mode: SweepMode = "live" if args.live else ("mock_replay" if args.mock_replay else "dry_run")
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        plans = build_sweep_plan(
            configs=args.configs,
            configs_dir=args.configs_dir,
            providers=args.providers,
            models=args.models,
            subset=args.subset,
            case=args.case,
            tasks_file=args.tasks_file,
            num_rollouts=args.num_rollouts,
            max_concurrent=args.max_concurrent,
        )
        vf_run = demo_ab._find_vf_run()
    except (FileNotFoundError, ValueError, tomllib.TOMLDecodeError) as err:
        print(f"error: {sanitize_payload(str(err))}", file=sys.stderr)
        return 1

    write_md: Path | None = args.write_md
    write_json: Path | None = args.write_json
    if args.output_dir is not None:
        if write_md is None:
            write_md = args.output_dir / "sweep_leaderboard.md"
        if write_json is None:
            write_json = args.output_dir / "sweep_leaderboard.json"

    if mode == "dry_run":
        checks = validate_plan_dry_run(plans, vf_run=vf_run, timeout_s=args.timeout)
        md = render_dry_run_markdown(checks, generated_at=generated_at)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "mode": "dry_run",
            "generated_at": generated_at,
            "n_pairs": len(plans),
            "n_arms": len(checks),
            "all_passed": all(c.ok for c in checks),
            "arms": [
                {
                    "arm_id": c.arm.arm_id,
                    "pair_id": c.arm.pair_id,
                    "role": c.arm.role,
                    "provider": c.arm.provider,
                    "model": c.arm.model,
                    "config_name": c.arm.config_path.name,
                    "base_url": c.arm.base_url,
                    "api_key_var": c.arm.api_key_var,
                    "api_key_status": c.api_key_status,
                    "subset": c.arm.subset,
                    "case": c.arm.case,
                    "max_repair_turns": c.arm.max_repair_turns,
                    "max_turns": c.arm.max_turns,
                    "ok": c.ok,
                    "errors": list(c.errors),
                }
                for c in checks
            ],
        }
        _write_outputs(markdown_text=md, json_payload=payload, write_md=write_md, write_json=write_json)
        print(str(sanitize_payload(md)))
        return 0 if all(c.ok for c in checks) else 1

    if mode == "live":
        preflight_errors = check_live_preflight(plans)
        if preflight_errors:
            for err_msg in preflight_errors:
                print(f"error: {sanitize_payload(err_msg)}", file=sys.stderr)
            return 2
        out_dir = args.output_dir or (
            PKG_ROOT / "outputs" / f"sweep_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        )
        if write_md is None:
            write_md = out_dir / "sweep_leaderboard.md"
        if write_json is None:
            write_json = out_dir / "sweep_leaderboard.json"
        try:
            pair_results, all_arms = execute_live_sweep(
                plans, vf_run=vf_run, output_dir=out_dir, timeout_s=args.timeout
            )
        except (RuntimeError, FileNotFoundError, ValueError) as err:
            print(f"error: {sanitize_payload(str(err))}", file=sys.stderr)
            return 1
    else:
        try:
            pair_results, all_arms = execute_mock_replay(plans, vf_run=vf_run, timeout_s=args.timeout)
        except (RuntimeError, FileNotFoundError, ValueError) as err:
            print(f"error: {sanitize_payload(str(err))}", file=sys.stderr)
            return 1

    leaderboard = build_leaderboard_rows(pair_results)
    md = render_sweep_markdown(
        mode=mode,
        generated_at=generated_at,
        leaderboard=leaderboard,
        all_arms=all_arms,
    )
    payload = {
        "schema_version": 1,
        "mode": mode,
        "generated_at": generated_at,
        "n_pairs": len(leaderboard),
        "n_arms": len(all_arms),
        "leaderboard": leaderboard,
        "arms": all_arms,
    }
    _write_outputs(markdown_text=md, json_payload=payload, write_md=write_md, write_json=write_json)
    print(str(sanitize_payload(md)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
