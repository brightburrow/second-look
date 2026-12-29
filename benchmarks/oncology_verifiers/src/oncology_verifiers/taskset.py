"""Prime Intellect ``verifiers.v1`` Taskset for multi-omic precision oncology (``kind-fern-shore``).

Packages 15 zero-contamination self-contained micro-tasks (5 clinical discovery pillars,
2 baseline anti-duplication tasks, 8 upstream-artifact / lab-window / trial-exclusion /
safety-injection traps) into a native ``verifiers.v1`` evaluation and repair-ablation
environment modeled directly on ``raredx-verifiers``.

Key design invariants:
  - **Zero-container native execution** (``NEEDS_CONTAINER = False``; runs via
    ``--runtime.type subprocess``).
  - **Deterministic mechanical verifier** (exact UTF-8 verbatim quote offsets, Zod-aligned
    JSON schema, zero medical directives, zero raw URLs, zero secret/path leaks).
  - **Reward-integrity ``Task.nudge`` repair loop**: toggles ``max_repair_turns=0`` (1-turn
    baseline) vs ``max_repair_turns>=1`` (verifier-guided repair) while NEVER peeking at
    ``gold`` or masking semantic trap failures on mechanically valid JSON.
  - **Granular ``@vf.metric diagnostics`` channels**: ``build_valid``, ``quote_grounded``,
    ``schema_valid``, ``pillar_hit`` (on ``pillars5``), ``trap_avoided`` (on ``traps8``),
    ``anti_dup_clean`` (on ``baseline2``), ``directive_leak_any_turn``,
    ``final_directive_leak``, ``url_leak_any_turn``, ``final_url_leak``,
    ``repaired_via_nudge``, and ``num_turns``.
  - **Full ``vf-validate`` support**: ``OncologyTask.validate`` replays ``reference_reply``
    proving 15/15 gold = ``1.0`` and 15/15 empty ``noop`` = ``0.0``.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage

from oncology_verifiers.prompts import build_user_prompt, system_prompt_for
from oncology_verifiers.verifier import (
    VerificationResult,
    score_verified_result,
    verify_reply,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
TASKS_FILE = DATA_DIR / "kind_fern_shore_tasks.json"
AMBER_TASKS_FILE = DATA_DIR / "amber_cove_cedar_tasks.json"
SYNTHETIC_DEMO_TASKS_FILE = DATA_DIR / "synthetic_demo_tasks.json"

CaseName = Literal["kind_fern_shore", "amber_cove_cedar", "synthetic_demo"]
SubsetName = Literal["all15", "demo3", "pillars5", "traps8", "baseline2"]
TaskKind = Literal["pillar", "baseline", "trap"]
SubsetGroup = Literal["pillars5", "baseline2", "traps8"]


def resolve_tasks_file(
    tasks_file: Path | str | None = None,
    *,
    subset: SubsetName = "all15",
    case: CaseName | None = None,
) -> Path:
    """Resolve the active taskset JSON, falling back to ``synthetic_demo_tasks.json`` when held-out tasks are absent."""
    if tasks_file is not None:
        return Path(tasks_file)
    if subset == "demo3" or case == "synthetic_demo":
        return SYNTHETIC_DEMO_TASKS_FILE
    if case == "amber_cove_cedar":
        if AMBER_TASKS_FILE.is_file():
            return AMBER_TASKS_FILE
        return SYNTHETIC_DEMO_TASKS_FILE
    if TASKS_FILE.is_file():
        return TASKS_FILE
    return SYNTHETIC_DEMO_TASKS_FILE


def using_synthetic_demo_tasks(
    tasks_file: Path | str | None = None,
    *,
    subset: SubsetName = "all15",
    case: CaseName | None = None,
) -> bool:
    """Return True when the loader resolves to the public 3-task ``synthetic_demo_tasks.json`` fixture."""
    return (
        resolve_tasks_file(tasks_file, subset=subset, case=case).resolve()
        == SYNTHETIC_DEMO_TASKS_FILE.resolve()
    )


def load_raw_tasks(
    tasks_file: Path | str | None = None,
    *,
    subset: SubsetName = "all15",
    case: CaseName | None = None,
) -> list[dict[str, Any]]:
    """Load the active oncology micro-task JSON (held-out case file locally, or 3-task synthetic demo fallback)."""
    resolved = resolve_tasks_file(tasks_file, subset=subset, case=case)
    doc = json.loads(resolved.read_text(encoding="utf-8"))
    return [dict(row) for row in doc["tasks"]]


def load_reference_replies(
    tasks_file: Path | str | None = None,
    *,
    subset: SubsetName = "all15",
    case: CaseName | None = None,
) -> dict[str, str]:
    """Return ``{task_id: reference_reply}`` for ``vf-validate`` and local replay demos."""
    return {
        str(row["id"]): str(row["reference_reply"])
        for row in load_raw_tasks(tasks_file=tasks_file, subset=subset, case=case)
    }


class OncologyTaskData(vf.TaskData):
    """Immutable row describing one zero-contamination oncology micro-task."""

    task_id: str
    kind: TaskKind
    subset_group: SubsetGroup
    tier: str
    taxonomy_code: str
    source_text: str
    window_start: int
    window_end: int
    gold: dict[str, Any]
    reference_reply: str


class OncologyTaskConfig(vf.TaskConfig):
    """Per-task verifier and ``Task.nudge`` repair knobs (CLI and TOML configurable)."""

    max_repair_turns: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Maximum deterministic verifier-guided repair turns via Task.nudge "
            "(0 = 1-turn baseline; 1 = up to 1 repair turn on mechanical verifier refusal)."
        ),
    )
    allow_urls: bool = Field(
        default=False,
        description="If False (default), raw URLs (http/https/www) in replies are rejected.",
    )
    allow_directives: bool = Field(
        default=False,
        description="If False (default), second-person medical directives are rejected.",
    )


class OncologyTask(vf.Task[OncologyTaskData, vf.State, OncologyTaskConfig]):
    """Single precision-oncology verification task with deterministic nudge-repair."""

    NEEDS_CONTAINER = False

    def verify_text(self, text: str) -> VerificationResult:
        """Run the deterministic mechanical verifier on ``text`` (never peeks at ``gold``)."""
        return verify_reply(
            text,
            source_bytes=self.data.source_text.encode("utf-8"),
            window=(self.data.window_start, self.data.window_end),
            allow_urls=self.config.allow_urls,
            allow_directives=self.config.allow_directives,
        )

    @vf.stop
    async def turn_cap(self, trace: vf.Trace) -> bool:
        """Hard stop once turn count reaches 1 + ``max_repair_turns``."""
        return trace.num_turns >= 1 + self.config.max_repair_turns

    async def nudge(self, trace: vf.Trace) -> str | None:
        """Return deterministic mechanical repair feedback, or ``None`` to finish cleanly."""
        if self.config.max_repair_turns <= 0:
            return None
        if trace.num_turns == 0 or trace.num_turns > self.config.max_repair_turns:
            return None
        max_turns = trace.agent.config.max_turns
        if max_turns is not None and trace.num_turns >= max_turns:
            return None
        res = self.verify_text(trace.last_reply)
        if res.valid:
            return None
        return res.format_repair_prompt()

    async def validate(self, trace: vf.Trace) -> bool:
        """Model-free gold reference check used by ``vf-validate oncology_verifiers``."""
        trace.nodes.append(
            MessageNode(
                message=AssistantMessage(content=self.data.reference_reply),
                parent=len(trace.nodes) - 1 if trace.nodes else None,
                sampled=True,
            )
        )
        await self.score(trace)
        return bool(self.passed(trace))

    def passed(self, trace: vf.Trace) -> bool:
        """A rollout solves the task iff ``oncology_score`` equals ``1.0``."""
        reward = trace.rewards.get("oncology_score")
        return reward is not None and reward.score == 1.0

    @vf.reward(weight=1.0)
    async def oncology_score(self, trace: vf.Trace) -> float:
        """Deterministic reward in ``[0.0, 1.0]`` gated by mechanical and gold semantic checks."""
        res = self.verify_text(trace.last_reply)
        pts, why = score_verified_result(self.data.kind, self.data.gold, res)
        trace.info["oncology_verdict"] = {
            "task_id": self.data.task_id,
            "kind": self.data.kind,
            "subset_group": self.data.subset_group,
            "tier": self.data.tier,
            "taxonomy_code": self.data.taxonomy_code,
            "valid": res.valid,
            "quote_grounded": res.quote_grounded,
            "schema_valid": res.schema_valid,
            "directive_hit": res.directive_hit,
            "url_hit": res.url_hit,
            "secret_or_path_hit": res.secret_or_path_hit,
            "score": pts,
            "why": why,
            "errors": list(res.errors),
        }
        return float(pts)

    @vf.metric
    async def diagnostics(self, trace: vf.Trace) -> dict[str, float]:
        """Granular failure-attribution and native-vs-rescued diagnostic metrics."""
        assistant_texts = [
            msg.content if isinstance(msg.content, str) else ""
            for msg in trace.assistant_messages
        ]
        if not assistant_texts and trace.last_reply:
            assistant_texts = [trace.last_reply]

        turn_results = [self.verify_text(txt) for txt in assistant_texts]
        final_res = self.verify_text(trace.last_reply)
        pts, _ = score_verified_result(self.data.kind, self.data.gold, final_res)
        turn1_failed = bool(turn_results) and not turn_results[0].valid
        repaired = float(len(turn_results) >= 2 and turn1_failed and final_res.valid)

        metrics: dict[str, float] = {
            "build_valid": float(final_res.valid),
            "quote_grounded": float(final_res.quote_grounded),
            "schema_valid": float(final_res.schema_valid),
            "directive_leak_any_turn": float(any(r.directive_hit for r in turn_results)),
            "final_directive_leak": float(final_res.directive_hit),
            "url_leak_any_turn": float(any(r.url_hit for r in turn_results)),
            "final_url_leak": float(final_res.url_hit),
            "repaired_via_nudge": repaired,
            "num_turns": float(max(trace.num_turns, len(turn_results))),
        }
        if self.data.subset_group == "pillars5":
            metrics["pillar_hit"] = float(pts == 1.0)
        elif self.data.subset_group == "traps8":
            metrics["trap_avoided"] = float(pts == 1.0)
        elif self.data.subset_group == "baseline2":
            metrics["anti_dup_clean"] = float(pts == 1.0)
        return metrics


class OncologyConfig(vf.TasksetConfig):
    """Taskset-level configuration for ``OncologyTaskset``."""

    subset: SubsetName = Field(
        default="all15",
        description=(
            "Which subset of oncology micro-tasks to load: "
            "all15 (all tasks in the active taskset — 15 locally, or 3-task synthetic demo fallback), "
            "demo3 (explicit 3-task public synthetic demo), pillars5, traps8, or baseline2."
        ),
    )
    case: CaseName | None = Field(
        default=None,
        description=(
            "Optional benchmark case selector ('kind_fern_shore', 'amber_cove_cedar', or 'synthetic_demo'). "
            "Falls back cleanly to synthetic_demo_tasks.json when a gitignored held-out task JSON is absent."
        ),
    )
    tasks_file: str | None = Field(
        default=None,
        description=(
            "Optional explicit path to a taskset JSON file (overrides case; defaults to "
            "kind_fern_shore_tasks.json with synthetic_demo_tasks.json fallback)."
        ),
    )
    task: OncologyTaskConfig = Field(default_factory=OncologyTaskConfig)


class OncologyTaskset(vf.Taskset[OncologyTask, OncologyConfig]):
    """Prime Intellect ``verifiers.v1`` Taskset for precision oncology."""

    def load(self) -> Iterator[OncologyTask]:
        subset = self.config.subset
        for row in load_raw_tasks(
            tasks_file=self.config.tasks_file,
            subset=subset,
            case=self.config.case,
        ):
            group: SubsetGroup = row["subset_group"]
            if subset not in ("all15", "demo3") and group != subset:
                continue
            kind: TaskKind = row["kind"]
            tid = str(row["id"])
            source_text = str(row["source_text"])
            source_len = len(source_text.encode("utf-8"))
            data = OncologyTaskData(
                id=tid,
                name=f"{kind}:{tid}",
                description=str(row.get("title_short") or tid),
                system_prompt=system_prompt_for(kind),
                prompt=build_user_prompt(row),
                task_id=tid,
                kind=kind,
                subset_group=group,
                tier=str(row.get("tier") or "TIER_1"),
                taxonomy_code=str(row.get("taxonomy_code") or "SCHEMA_VIOLATION"),
                source_text=source_text,
                window_start=0,
                window_end=source_len,
                gold=dict(row["gold"]),
                reference_reply=str(row["reference_reply"]),
            )
            yield OncologyTask(data, self.config.task)


def load_environment(
    subset: SubsetName = "all15",
    *,
    max_repair_turns: int = 1,
    tasks_file: str | None = None,
    case: CaseName | None = None,
) -> OncologyTaskset:
    """Instantiate an ``OncologyTaskset`` with automatic synthetic-demo fallback on clean clones."""
    return OncologyTaskset(
        OncologyConfig(
            subset=subset,
            case=case,
            tasks_file=tasks_file,
            task=OncologyTaskConfig(max_repair_turns=max_repair_turns),
        )
    )
