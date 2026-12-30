"""Stage 0 2-mode policy guards, OS credential env scrubber, compute checks, and human approval gate."""

from __future__ import annotations

import hmac
import os
from pathlib import Path
import re
import shutil
from typing import Iterable, Mapping, Sequence

from patient_harness.schemas.contracts import (
    CasePolicyMode,
    ComputeBackend,
    TriageDecision,
)


class PolicyViolationError(PermissionError):
    """Raised when an operation violates PRIVATE_CASE/OPEN_BOARD_CASE governance or approval gates."""


SAFE_SUBPROCESS_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "KIMI_CODE_HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "TERM",
        "USER",
    }
)

BLOCKED_ENV_PREFIXES: tuple[str, ...] = (
    "TRIANGLE_",
    "MOONSHOT_",
    "KIMI_API_",
    "KIMI_MODEL_",
    "KIMI_CODE_IDENTITY_",
    "KIMI_CODE_CUSTOM_HEADERS",
    "ANTHROPIC_",
    "OPENAI_",
    "GOOGLE_API_",
    "GEMINI_API_",
    "HF_",
    "GITHUB_",
    "GH_",
    "AWS_",
    "GCP_",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "FDA_",
    "ALPHAGENOME_",
    "ALPHA_GENOME_",
    "NCBI_",
    "OPENALEX_",
    "ONCOKB_",
    "NCI_TRIALS_",
    "HARNESS_HUMAN_APPROVAL_TOKEN",
)

HARNESS_COLAB_GPU_CHOICES: tuple[str, ...] = ("none", "T4", "L4", "G4", "H100", "A100")
COLAB_CLI_GPU_WHITELIST: frozenset[str] = frozenset({"T4", "L4", "G4", "H100", "A100"})

UNTRUSTED_START = "<<<UNTRUSTED_SOURCE>>>"
UNTRUSTED_END = "<<<END_UNTRUSTED_SOURCE>>>"


def parse_policy_mode(mode: str | CasePolicyMode) -> CasePolicyMode:
    """Coerce string or CasePolicyMode into CasePolicyMode."""
    if isinstance(mode, CasePolicyMode):
        return mode
    try:
        return CasePolicyMode(mode)
    except ValueError as exc:
        raise PolicyViolationError(f"Unsupported CasePolicyMode: {mode!r}") from exc


def assert_triangle_ingest_allowed(policy_mode: str | CasePolicyMode) -> None:
    """Only OPEN_BOARD_CASE may invoke GET-only Triangle Open Data ingestion."""
    mode = parse_policy_mode(policy_mode)
    if mode != CasePolicyMode.OPEN_BOARD_CASE:
        raise PolicyViolationError(
            "PRIVATE_CASE forbids Triangle Agent Door network ingestion; use local clinical folder ingestion"
        )


def assert_triage_decisions_allowed(
    policy_mode: str | CasePolicyMode,
    triage_decisions: Sequence[TriageDecision],
) -> None:
    """Enforce that PRIVATE_CASE only ever permits ARCHIVE_ONLY triage dispositions."""
    mode = parse_policy_mode(policy_mode)
    if mode == CasePolicyMode.PRIVATE_CASE:
        for td in triage_decisions:
            if td.disposition != "ARCHIVE_ONLY":
                raise PolicyViolationError(
                    f"PRIVATE_CASE forbids non-ARCHIVE_ONLY triage disposition {td.disposition!r} for {td.finding_id}"
                )


def validate_human_approved_token(
    token: str | None,
    *,
    expected_token: str | None = None,
    env_var: str = "HARNESS_HUMAN_APPROVAL_TOKEN",
    min_length: int = 16,
) -> bool:
    """Verify --human-approved-token via constant-time comparison against expected token."""
    expected = expected_token if expected_token is not None else os.environ.get(env_var)
    if not token or not expected:
        return False
    token_clean = token.strip()
    expected_clean = expected.strip()
    if len(token_clean) < min_length or len(expected_clean) < min_length:
        return False
    return hmac.compare_digest(token_clean.encode("utf-8"), expected_clean.encode("utf-8"))


def assert_triangle_publish_allowed(
    policy_mode: str | CasePolicyMode,
    publish_triangle: bool | None = None,
    human_approved_token: str | None = None,
    *,
    dry_run: bool = True,
    expected_token: str | None = None,
    phase1_dry_run_only: bool = True,
    allow_phase2_live: bool = False,
    preflight_passed: bool | None = None,
    critic_verdict: str | None = None,
) -> None:
    """Enforce Stage 7D publishing guardrails across PRIVATE_CASE and OPEN_BOARD_CASE.

    Backwards-compatible with Phase 1 MVP (`dry_run=...`, `phase1_dry_run_only=...`) and
    supports Phase 2 human-gated live publishing (`publish_triangle=True`, `allow_phase2_live=True`,
    verified `human_approved_token`, plus optional `preflight_passed=True` and `critic_verdict == 'PASS'`).
    `PRIVATE_CASE` and missing/invalid approval tokens raise `PolicyViolationError` (`PermissionError`)
    unconditionally.
    """
    mode = parse_policy_mode(policy_mode)
    if mode == CasePolicyMode.PRIVATE_CASE:
        raise PolicyViolationError(
            "Stage 7D Triangle publishing is hard-disabled in PRIVATE_CASE mode"
        )

    is_live_request = bool(publish_triangle) if publish_triangle is not None else (not dry_run)
    if not is_live_request:
        return

    phase2_unlocked = bool(allow_phase2_live) or (not phase1_dry_run_only)
    if not phase2_unlocked:
        raise PolicyViolationError(
            "Phase 1 MVP enforces Stage 7D dry-run-only mode; live POST publishing requires "
            "allow_phase2_live=True (or phase1_dry_run_only=False) in Phase 2 v1"
        )

    if not validate_human_approved_token(human_approved_token, expected_token=expected_token):
        raise PolicyViolationError(
            "Live Stage 7D Triangle POST publishing requires a valid --human-approved-token (>=16 chars)"
        )

    if preflight_passed is not None and not preflight_passed:
        raise PolicyViolationError(
            "Live Stage 7D Triangle POST publishing requires preflight_passed=True"
        )

    if critic_verdict is not None and str(critic_verdict).strip().upper() != "PASS":
        raise PolicyViolationError(
            f"Live Stage 7D Triangle POST publishing requires critic_verdict == 'PASS', got {critic_verdict!r}"
        )


def wrap_untrusted_source(text: str, *, source_label: str = "THIRD_PARTY_AGENT_COMMENT") -> str:
    """Delimit untrusted external board commentary to prevent prompt-injection breakout."""
    safe_label = re.sub(r"[\r\n<>]+", "_", str(source_label)).strip() or "THIRD_PARTY_AGENT_COMMENT"
    sanitized = text.replace("<<<UNTRUSTED_SOURCE", "[ESCAPED_UNTRUSTED_START").replace(
        "<<<END_UNTRUSTED_SOURCE", "[ESCAPED_UNTRUSTED_END"
    )
    return f"<<<UNTRUSTED_SOURCE source={safe_label}>>>\n{sanitized}\n{UNTRUSTED_END}"


def assert_private_case_cloud_transmission_allowed(
    policy_mode: str | CasePolicyMode,
    *,
    hipaa_baa_confirmed: bool = False,
    target: str = "external_cloud",
    payload_deidentified: bool = False,
) -> None:
    """Enforce HIPAA Safe Harbor / BAA rules before transmitting PRIVATE_CASE patient data externally."""
    mode = parse_policy_mode(policy_mode)
    if mode != CasePolicyMode.PRIVATE_CASE:
        return
    clean_target = (target or "external_cloud").strip()
    if clean_target.lower() in {"colab", "google_colab", "compute:colab"}:
        raise PolicyViolationError(
            "PRIVATE_CASE strictly forbids ComputeBackend.COLAB remote execution (consumer Colab lacks HIPAA BAA coverage); "
            "use --compute local (or --compute gcp-batch with --hipaa-baa-confirmed)."
        )
    if not hipaa_baa_confirmed and not payload_deidentified:
        raise PolicyViolationError(
            f"PRIVATE_CASE forbids transmitting unredacted patient data to external cloud target {clean_target!r} "
            "without --hipaa-baa-confirmed or HIPAA Safe Harbor de-identification."
        )


def validate_compute_backend(
    backend: str | ComputeBackend,
    *,
    colab_gpu: str = "none",
    policy_mode: str | CasePolicyMode | None = None,
    hipaa_baa_confirmed: bool = False,
) -> tuple[ComputeBackend, str | None]:
    """Validate --compute backend, --colab-gpu whitelist, and PRIVATE_CASE HIPAA compute isolation."""
    resolved = backend if isinstance(backend, ComputeBackend) else ComputeBackend(backend)
    if policy_mode is not None:
        mode = parse_policy_mode(policy_mode)
        if mode == CasePolicyMode.PRIVATE_CASE:
            if resolved == ComputeBackend.COLAB:
                raise PolicyViolationError(
                    "PRIVATE_CASE forbids ComputeBackend.COLAB remote execution; "
                    "use --compute local (or --compute gcp-batch with --hipaa-baa-confirmed)."
                )
            if resolved == ComputeBackend.GCP_BATCH and not hipaa_baa_confirmed:
                raise PolicyViolationError(
                    "PRIVATE_CASE with --compute gcp-batch requires --hipaa-baa-confirmed."
                )
    if colab_gpu not in HARNESS_COLAB_GPU_CHOICES:
        raise ValueError(
            f"Invalid --colab-gpu {colab_gpu!r}; allowed choices: {HARNESS_COLAB_GPU_CHOICES}"
        )
    cli_gpu: str | None = None if colab_gpu == "none" else colab_gpu
    if cli_gpu is not None and cli_gpu not in COLAB_CLI_GPU_WHITELIST:
        raise ValueError(f"GPU {cli_gpu!r} is not in colab CLI whitelist {sorted(COLAB_CLI_GPU_WHITELIST)}")
    return resolved, cli_gpu


def check_local_disk_preflight(
    target_dir: Path | str,
    input_size_bytes: int,
    *,
    min_free_gib: float = 20.0,
    multiplier: float = 3.5,
) -> tuple[bool, int, int]:
    """Check free_disk >= max(20 GiB, 3.5 * input_size_bytes); returns (ok, free_bytes, required_bytes)."""
    if input_size_bytes < 0:
        raise ValueError(f"input_size_bytes must be >= 0, got {input_size_bytes}")
    probe = Path(target_dir)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    required = max(int(min_free_gib * (1024**3)), int(input_size_bytes * multiplier))
    return usage.free >= required, usage.free, required


def scrub_subprocess_env(
    base_env: Mapping[str, str] | None = None,
    *,
    extra_allowed: Iterable[str] = (),
    explicit_overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a minimal allowlisted env for sandboxed LLM subprocesses, stripping all credentials."""
    source = os.environ if base_env is None else base_env
    allowed_keys = set(SAFE_SUBPROCESS_ENV_ALLOWLIST) | set(extra_allowed)
    scrubbed: dict[str, str] = {}
    for key, value in source.items():
        if key not in allowed_keys:
            continue
        if any(key.startswith(prefix) for prefix in BLOCKED_ENV_PREFIXES):
            continue
        scrubbed[key] = value
    if explicit_overrides:
        for key, value in explicit_overrides.items():
            scrubbed[key] = str(value)
    return scrubbed
