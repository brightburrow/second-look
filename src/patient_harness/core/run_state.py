"""Resumable FSM run_state.json persistence, stage exit-0 gating, and PAUSED_QUOTA checkpointing."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal, Optional
import uuid

from pydantic import BaseModel, Field

from patient_harness.core.io_utils import atomic_write_json
from patient_harness.schemas.contracts import CasePolicyMode, ComputeBackend


class StageGateError(RuntimeError):
    """Raised when an FSM transition violates stage exit-0 gating, stop flag, or circuit breaker."""


PIPELINE_STAGES: tuple[str, ...] = (
    "stage0_init",
    "stage1_ingest",
    "stage2a_lab_forensics",
    "stage2b_vcf_forensics",
    "stage2c_bam_fastq",
    "stage3a_molecular_grounding",
    "stage3b_literature_trials",
    "stage4_ideation",
    "stage5a_pharmacology",
    "stage5b_draft_build",
    "stage6a_preflight",
    "stage6b_cleanroom",
    "stage6c_blind_critic",
    "stage7_seal",
    "stage7d_triangle",
)

STAGE_PREREQUISITES: dict[str, tuple[str, ...]] = {
    "stage0_init": (),
    "stage1_ingest": ("stage0_init",),
    "stage2a_lab_forensics": ("stage1_ingest",),
    "stage2b_vcf_forensics": ("stage1_ingest",),
    "stage2c_bam_fastq": ("stage1_ingest",),
    "stage3a_molecular_grounding": ("stage2a_lab_forensics", "stage2b_vcf_forensics"),
    "stage3b_literature_trials": ("stage3a_molecular_grounding",),
    "stage4_ideation": ("stage3b_literature_trials",),
    "stage5a_pharmacology": ("stage4_ideation",),
    "stage5b_draft_build": ("stage5a_pharmacology",),
    "stage6a_preflight": ("stage5b_draft_build",),
    "stage6b_cleanroom": ("stage6a_preflight",),
    "stage6c_blind_critic": ("stage6a_preflight",),
    "stage7_seal": ("stage6c_blind_critic",),
    "stage7d_triangle": ("stage7_seal",),
}

RunStatus = Literal[
    "INITIALIZED",
    "RUNNING",
    "PAUSED_QUOTA",
    "FAILED",
    "HALTED_ESCALATION",
    "COMPLETED",
]

StageStatus = Literal[
    "PENDING",
    "RUNNING",
    "PASSED",
    "FAILED",
    "PAUSED_QUOTA",
    "SKIPPED",
]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class StageRecord(BaseModel):
    """Execution status and exit-0 gate record for a single pipeline stage."""

    stage: str
    status: StageStatus = "PENDING"
    exit_code: Optional[int] = None
    attempt: int = Field(default=0, ge=0)
    started_at_utc: Optional[datetime] = None
    finished_at_utc: Optional[datetime] = None
    message: Optional[str] = None
    artifact_paths: list[str] = Field(default_factory=list)


class QuotaCheckpoint(BaseModel):
    """Checkpoint recorded on no_downgrade_pause quota exhaustion."""

    stage: str
    adapter: str
    model_slug: str
    model_family: str
    reason: str
    paused_at_utc: datetime = Field(default_factory=_utc_now)
    reset_hint: Optional[str] = None


class RunState(BaseModel):
    """Canonical persisted state/run_state.json for a patient case run."""

    schema_version: str = "2.0.0"
    case_id: str = Field(min_length=1)
    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:12]}", min_length=1)
    policy_mode: CasePolicyMode = CasePolicyMode.PRIVATE_CASE
    compute_backend: ComputeBackend = ComputeBackend.LOCAL
    status: RunStatus = "INITIALIZED"
    created_at_utc: datetime = Field(default_factory=_utc_now)
    updated_at_utc: datetime = Field(default_factory=_utc_now)
    current_stage: Optional[str] = None
    consecutive_failures: int = Field(default=0, ge=0)
    max_consecutive_failures: int = Field(default=3, ge=1)
    stages: dict[str, StageRecord] = Field(default_factory=dict)
    quota_checkpoint: Optional[QuotaCheckpoint] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunStateManager:
    """Manages atomic persistence and stage exit-0 gating for state/run_state.json."""

    def __init__(self, case_dir: Path | str) -> None:
        self.case_dir = Path(case_dir)
        self.state_dir = self.case_dir / "state"
        self.state_path = self.state_dir / "run_state.json"
        self.stop_flag_path = self.state_dir / "stop_requested"

    def exists(self) -> bool:
        return self.state_path.exists()

    def is_stop_requested(self) -> bool:
        return self.stop_flag_path.exists()

    def request_stop(self, reason: str = "operator_requested") -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.stop_flag_path.write_text(f"{_utc_now().isoformat()} {reason}\n", encoding="utf-8")
        return self.stop_flag_path

    def clear_stop_request(self) -> None:
        self.stop_flag_path.unlink(missing_ok=True)

    def save(self, state: RunState) -> Path:
        state.updated_at_utc = _utc_now()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        return atomic_write_json(self.state_path, state)

    def load(self) -> RunState:
        if not self.state_path.exists():
            raise FileNotFoundError(f"Run state not found: {self.state_path}")
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        return RunState.model_validate(raw)

    def init_run(
        self,
        case_id: str,
        *,
        policy_mode: CasePolicyMode = CasePolicyMode.PRIVATE_CASE,
        compute_backend: ComputeBackend = ComputeBackend.LOCAL,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RunState:
        """Initialize a fresh RunState with all pipeline stages in PENDING status."""
        stages = {name: StageRecord(stage=name) for name in PIPELINE_STAGES}
        state = RunState(
            case_id=case_id,
            run_id=run_id or f"run_{uuid.uuid4().hex[:12]}",
            policy_mode=policy_mode,
            compute_backend=compute_backend,
            status="INITIALIZED",
            stages=stages,
            metadata=dict(metadata or {}),
        )
        self.save(state)
        return state

    def _check_prereqs_passed(self, state: RunState, stage: str) -> tuple[bool, str]:
        if stage not in STAGE_PREREQUISITES:
            return False, f"Unknown pipeline stage: {stage}"
        for prereq in STAGE_PREREQUISITES[stage]:
            rec = state.stages.get(prereq)
            if rec is None:
                return False, f"Missing prerequisite stage record: {prereq}"
            if rec.status not in {"PASSED", "SKIPPED"} or rec.exit_code != 0:
                return (
                    False,
                    f"Prerequisite stage '{prereq}' has not passed with exit_code=0 "
                    f"(status={rec.status}, exit_code={rec.exit_code})",
                )
        return True, "ok"

    def can_enter_stage(self, state: RunState, stage: str) -> tuple[bool, str]:
        """Verify stop flag, quota pause, circuit breaker, and prerequisite exit-0 completion."""
        if stage not in STAGE_PREREQUISITES:
            return False, f"Unknown pipeline stage: {stage}"
        if self.is_stop_requested():
            return False, f"Graceful stop requested via {self.stop_flag_path.name}"
        if state.status == "PAUSED_QUOTA":
            return False, "Run is PAUSED_QUOTA; call resume_from_quota() before entering stages"
        if state.status == "HALTED_ESCALATION":
            return False, "Run is HALTED_ESCALATION after reaching consecutive failure circuit breaker"
        if state.consecutive_failures >= state.max_consecutive_failures:
            return (
                False,
                f"Circuit breaker open: consecutive_failures={state.consecutive_failures} >= {state.max_consecutive_failures}",
            )
        if stage == "stage7d_triangle" and state.policy_mode == CasePolicyMode.PRIVATE_CASE:
            return False, "stage7d_triangle is forbidden under PRIVATE_CASE policy"
        return self._check_prereqs_passed(state, stage)

    def start_stage(self, stage: str) -> RunState:
        """Transition a stage to RUNNING after enforcing all FSM gates."""
        state = self.load()
        ok, reason = self.can_enter_stage(state, stage)
        if not ok:
            raise StageGateError(reason)
        rec = state.stages.setdefault(stage, StageRecord(stage=stage))
        rec.status = "RUNNING"
        rec.attempt += 1
        rec.started_at_utc = _utc_now()
        rec.finished_at_utc = None
        rec.exit_code = None
        state.current_stage = stage
        state.status = "RUNNING"
        self.save(state)
        return state

    def complete_stage(
        self,
        stage: str,
        *,
        exit_code: int,
        message: str | None = None,
        artifact_paths: list[str] | None = None,
    ) -> RunState:
        """Record stage exit code; only exit_code == 0 marks PASSED."""
        state = self.load()
        if stage not in STAGE_PREREQUISITES:
            raise StageGateError(f"Unknown pipeline stage: {stage}")
        if state.status == "PAUSED_QUOTA":
            raise StageGateError("Cannot complete a stage while run is PAUSED_QUOTA")
        if state.status == "HALTED_ESCALATION":
            raise StageGateError("Cannot complete a stage while run is HALTED_ESCALATION")
        if stage == "stage7d_triangle" and state.policy_mode == CasePolicyMode.PRIVATE_CASE:
            raise StageGateError("stage7d_triangle is forbidden under PRIVATE_CASE policy")
        if exit_code == 0:
            ok, reason = self._check_prereqs_passed(state, stage)
            if not ok:
                raise StageGateError(reason)
        rec = state.stages.setdefault(stage, StageRecord(stage=stage))
        rec.exit_code = exit_code
        rec.finished_at_utc = _utc_now()
        rec.message = message
        if artifact_paths is not None:
            rec.artifact_paths = list(artifact_paths)
        if exit_code == 0:
            rec.status = "PASSED"
            state.consecutive_failures = 0
            if stage == "stage7_seal" and state.policy_mode == CasePolicyMode.PRIVATE_CASE:
                state.status = "COMPLETED"
            elif stage == "stage7d_triangle":
                state.status = "COMPLETED"
            else:
                state.status = "RUNNING"
        else:
            rec.status = "FAILED"
            state.consecutive_failures += 1
            if state.consecutive_failures >= state.max_consecutive_failures:
                state.status = "HALTED_ESCALATION"
            else:
                state.status = "FAILED"
        self.save(state)
        return state

    def skip_stage(self, stage: str, *, reason: str) -> RunState:
        """Mark an explicitly optional stage SKIPPED with exit_code=0."""
        state = self.load()
        if stage not in STAGE_PREREQUISITES:
            raise StageGateError(f"Unknown pipeline stage: {stage}")
        if self.is_stop_requested():
            raise StageGateError(f"Graceful stop requested via {self.stop_flag_path.name}")
        if state.status == "PAUSED_QUOTA":
            raise StageGateError("Cannot skip a stage while run is PAUSED_QUOTA")
        if state.status == "HALTED_ESCALATION":
            raise StageGateError("Cannot skip a stage while run is HALTED_ESCALATION")
        ok, prereq_reason = self._check_prereqs_passed(state, stage)
        if not ok:
            raise StageGateError(prereq_reason)
        rec = state.stages.setdefault(stage, StageRecord(stage=stage))
        rec.status = "SKIPPED"
        rec.exit_code = 0
        rec.finished_at_utc = _utc_now()
        rec.message = reason
        if stage == "stage7d_triangle":
            seal_rec = state.stages.get("stage7_seal")
            if seal_rec is not None and seal_rec.status == "PASSED" and seal_rec.exit_code == 0:
                state.status = "COMPLETED"
                state.consecutive_failures = 0
        self.save(state)
        return state

    def pause_for_quota(
        self,
        stage: str,
        *,
        adapter: str,
        model_slug: str,
        model_family: str,
        reason: str,
        reset_hint: str | None = None,
    ) -> RunState:
        """Checkpoint PAUSED_QUOTA without downgrading models or tripping failure breaker."""
        state = self.load()
        if stage not in STAGE_PREREQUISITES:
            raise StageGateError(f"Unknown pipeline stage: {stage}")
        rec = state.stages.setdefault(stage, StageRecord(stage=stage))
        rec.status = "PAUSED_QUOTA"
        rec.exit_code = None
        rec.finished_at_utc = _utc_now()
        rec.message = reason
        state.current_stage = stage
        state.status = "PAUSED_QUOTA"
        state.quota_checkpoint = QuotaCheckpoint(
            stage=stage,
            adapter=adapter,
            model_slug=model_slug,
            model_family=model_family,
            reason=reason,
            reset_hint=reset_hint,
        )
        self.save(state)
        return state

    def resume_from_quota(self) -> tuple[RunState, QuotaCheckpoint]:
        """Resume a PAUSED_QUOTA run cleanly at its checkpointed stage."""
        state = self.load()
        if state.status != "PAUSED_QUOTA" or state.quota_checkpoint is None:
            raise StageGateError(f"Run is not paused on quota (status={state.status})")
        checkpoint = state.quota_checkpoint
        rec = state.stages.setdefault(checkpoint.stage, StageRecord(stage=checkpoint.stage))
        rec.status = "PENDING"
        rec.message = f"Resumed after quota pause ({checkpoint.model_slug})"
        state.quota_checkpoint = None
        state.status = "RUNNING"
        state.current_stage = checkpoint.stage
        self.save(state)
        return state, checkpoint
