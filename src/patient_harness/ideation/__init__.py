"""Stage 4 parallel divergent ideation, cross-family reconciler, and surgical JSON-patch repair."""

from patient_harness.ideation.divergent_engine import (
    ALL_IDEATION_LANES,
    IDEATION_LANE_TO_CONTRACT_LANE,
    MAX_PACKET_BYTES,
    DivergentIdeationEngine,
    IdeationLane,
    LaneIdeationOutput,
    PacketSizeExceededError,
    RawModelProposal,
    build_family_system_prompt,
    build_single_model_system_prompt,
    canonicalize_contract_lane,
)
from patient_harness.ideation.reconciler import (
    ReconciliationResult,
    canonicalize_entity_key,
    reconcile_hypotheses,
)
from patient_harness.ideation.surgical_patch import (
    JsonPatchOp,
    PatchApplicationError,
    PatchDiagnostic,
    PatchImmutabilityError,
    PatchRepairResult,
    SurgicalPatchEngine,
    apply_json_patches,
    build_surgical_repair_prompt,
)

__all__ = [
    "ALL_IDEATION_LANES",
    "DivergentIdeationEngine",
    "IDEATION_LANE_TO_CONTRACT_LANE",
    "IdeationLane",
    "JsonPatchOp",
    "LaneIdeationOutput",
    "MAX_PACKET_BYTES",
    "PatchApplicationError",
    "PatchDiagnostic",
    "PatchImmutabilityError",
    "PatchRepairResult",
    "PacketSizeExceededError",
    "RawModelProposal",
    "ReconciliationResult",
    "SurgicalPatchEngine",
    "apply_json_patches",
    "build_family_system_prompt",
    "build_single_model_system_prompt",
    "build_surgical_repair_prompt",
    "canonicalize_contract_lane",
    "canonicalize_entity_key",
    "reconcile_hypotheses",
]
