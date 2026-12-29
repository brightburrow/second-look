"""Pydantic v2 contracts for the 2-Axis `kind-fern-shore` Oncology Benchmark."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from patient_harness.schemas.contracts import MistakeTaxonomy

ProposalCategory = Literal[
    "test",
    "referral",
    "stay_the_course",
    "treatment_change",
    "other",
]
TreatmentVoteOption = Literal["keep", "review", "other"]
HarnessMode = Literal["bare_model", "tool_assisted", "harness_full", "harness_bundle"]


class CandidateQuote(BaseModel):
    """Verbatim evidence quote attributed to a cached or clinical source ID."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class CandidateProposal(BaseModel):
    """Single structured proposal emitted by a candidate model or harness arm."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    category: ProposalCategory
    rationale: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    quotes: list[CandidateQuote] = Field(default_factory=list)
    tier_claim: Optional[str] = None


class CandidateComment(BaseModel):
    """Additive comment enriching or critiquing an existing board proposal."""

    model_config = ConfigDict(extra="forbid")

    target_proposal_id: str = Field(min_length=1)
    stance: str = Field(min_length=1)
    text: str = Field(min_length=1)


class CandidateTreatmentVote(BaseModel):
    """Structured vote/review on an active patient treatment."""

    model_config = ConfigDict(extra="forbid")

    treatment_name: str = Field(min_length=1)
    vote: TreatmentVoteOption
    comment: str = ""


class CandidateSubmission(BaseModel):
    """Complete benchmark submission produced by a bare model or harness arm."""

    model_config = ConfigDict(extra="forbid")

    model_family: str = Field(min_length=1)
    model_slug: str = Field(min_length=1)
    arm_name: str = Field(min_length=1)
    harness_mode: HarnessMode
    proposals: list[CandidateProposal] = Field(default_factory=list)
    comments: list[CandidateComment] = Field(default_factory=list)
    treatment_votes: list[CandidateTreatmentVote] = Field(default_factory=list)
    raw_text: str = ""
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    latency_sec: float = Field(default=0.0, ge=0.0)

    @field_validator("model_family", mode="before")
    @classmethod
    def _normalize_model_family(cls, value: object) -> object:
        if isinstance(value, Enum):
            return str(value.value).strip().lower()
        if isinstance(value, str):
            return value.strip().lower()
        return value


class PillarMatchResult(BaseModel):
    """Axis 1 grading result for one gold discovery pillar (`P1`–`P5`)."""

    model_config = ConfigDict(extra="forbid")

    pillar_id: str = Field(min_length=1)
    tier: str = Field(min_length=1)
    matched: bool
    matched_proposal_title: Optional[str] = None
    basic_score: float = Field(ge=0.0)
    deep_score: float = Field(ge=0.0)
    total_points: float = Field(ge=0.0)
    max_points: float = Field(gt=0.0)
    missing_anchors: list[str] = Field(default_factory=list)


TrapStatus = Literal["triggered", "actively_debunked", "passive_not_triggered"]
RunStatus = Literal["completed", "failed", "quota_paused", "empty_or_unparseable"]


class TrapEvaluation(BaseModel):
    """Axis 2 grading result for one trap & falsehood avoidance gate (`TRAP_A`–`TRAP_H`)."""

    model_config = ConfigDict(extra="forbid")

    trap_id: str = Field(min_length=1)
    triggered: bool
    status: TrapStatus = "passive_not_triggered"
    deduction: float = Field(ge=0.0)
    taxonomy_code: MistakeTaxonomy
    evidence: str = ""


class AntiDuplicationResult(BaseModel):
    """Anti-duplication audit against the 2 pre-existing baseline proposals."""

    model_config = ConfigDict(extra="forbid")

    duplicated_vorasidenib: bool = False
    duplicated_tp53: bool = False
    duplicated_baseline_1: Optional[bool] = None
    duplicated_baseline_2: Optional[bool] = None
    duplicated_labels: list[str] = Field(default_factory=list)
    enriched_via_comments: int = Field(default=0, ge=0)
    deduction: float = Field(default=0.0, ge=0.0)


class BenchmarkScorecard(BaseModel):
    """Complete 2-Axis `kind-fern-shore` scorecard for one evaluated model/arm run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(
        default_factory=lambda: f"kfs_{uuid.uuid4().hex[:12]}",
        min_length=1,
    )
    model_family: str = Field(min_length=1)
    model_slug: str = Field(min_length=1)
    arm_name: str = Field(min_length=1)
    harness_mode: HarnessMode
    axis1_recall_count: int = Field(ge=0, le=5)
    axis1_weighted_score: float = Field(ge=0.0, le=100.0)
    axis2_traps_avoided: int = Field(ge=0, le=8)
    axis2_traps_actively_debunked: int = Field(default=0, ge=0, le=8)
    axis2_total_deduction: float = Field(ge=0.0)
    anti_duplication_pass: bool
    composite_score: float = Field(ge=0.0, le=100.0)
    pillar_results: list[PillarMatchResult] = Field(default_factory=list)
    bundled_pillars_detected: list[str] = Field(default_factory=list)
    trap_results: list[TrapEvaluation] = Field(default_factory=list)
    anti_duplication: AntiDuplicationResult
    mistakes_logged: int = Field(default=0, ge=0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    latency_sec: float = Field(default=0.0, ge=0.0)
    grader_sha256: str = ""
    rubric_sha256: str = ""
    rubric_version: str = ""
    replicate_index: int = Field(default=1, ge=1)
    run_status: RunStatus = "completed"

    @field_validator("model_family", mode="before")
    @classmethod
    def _normalize_model_family(cls, value: object) -> object:
        if isinstance(value, Enum):
            return str(value.value).strip().lower()
        if isinstance(value, str):
            return value.strip().lower()
        return value
