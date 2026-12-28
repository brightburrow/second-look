"""Stage 7D Triangle Agent Door dry-run formatter, validator, and Phase 2 write client stub."""

from patient_harness.submitter.transactional_poster import (
    VERIFIED_TRIANGLE_ENDPOINTS,
    TriangleDryRunEnvelope,
    TriangleDryRunResult,
    TriangleWriteClient,
    run_triangle_dry_run,
    validate_single_sentence_quote,
    validate_triangle_endpoint,
)

__all__ = [
    "VERIFIED_TRIANGLE_ENDPOINTS",
    "TriangleDryRunEnvelope",
    "TriangleDryRunResult",
    "TriangleWriteClient",
    "run_triangle_dry_run",
    "validate_single_sentence_quote",
    "validate_triangle_endpoint",
]
