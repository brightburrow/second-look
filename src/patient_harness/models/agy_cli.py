"""Verified Antigravity CLI (`agy` v1.6.4) adapter exposing Gemini and Claude families."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.models.base import (
    AdapterProfile,
    FailClosedAdapterError,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
    TokenUsage,
    TransientRateLimitError,
    extract_json_from_text,
    run_subprocess_isolated,
    scrub_subprocess_env,
)

AGY_EFFORT_LEVELS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh", "max")
_EFFORT_SUFFIX_RE = re.compile(r"-(none|low|medium|high|xhigh|max)$", re.IGNORECASE)
_ORCHESTRATOR_PREFIX = "gemini-pro-orchestrator"
SUBPROCESS_TIMEOUT_PAD_S: float = 45.0
DEFAULT_MAX_DENIED_RECOVERIES: int = 2
PURE_TEXT_ZERO_TOOL_DIRECTIVE: str = (
    "EXECUTION MODE: PURE_TEXT_ZERO_TOOL. All tools (including Bash/command, file read/write, "
    "web search, and subagents) are disabled and auto-denied in this headless session. "
    "All required evidence is already provided inline below. Do NOT invoke any tool; "
    "reason strictly in text and emit your complete final response directly."
)

_QUOTA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bquota\b.*(?:exhaust|exceed|limit|0%|depleted|reached)", re.IGNORECASE),
    re.compile(r"(?:exhaust|exceed|depleted|reached).*\bquota\b", re.IGNORECASE),
    re.compile(r"usage\s+limit\s+(?:reached|exceeded)", re.IGNORECASE),
    re.compile(r"out\s+of\s+(?:ai\s+)?credits", re.IGNORECASE),
    re.compile(r"ai\s+credits\s+exhausted", re.IGNORECASE),
    re.compile(r"exceeded_current_quota_error", re.IGNORECASE),
    re.compile(r"resource_exhausted.*(?:quota|limit|resets?\s+at)", re.IGNORECASE),
)

_TRANSIENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:http(?:/[12](?:\.\d)?)?|status|code|error)\s*[:=]?\s*(?:429|50[234])\b", re.IGNORECASE),
    re.compile(r"too\s+many\s+requests", re.IGNORECASE),
    re.compile(r"rate\s+limit", re.IGNORECASE),
    re.compile(r"overloaded", re.IGNORECASE),
    re.compile(r"temporarily\s+unavailable", re.IGNORECASE),
)

_RESET_TIME_RE = re.compile(
    r"resets?\s+(?:at|in)\s+([0-9TZ:\-\.+]+)",
    re.IGNORECASE,
)


class AgyQuotaPreflightResult(BaseModel):
    """Structured result of `agy usage --json` preflight check."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    groups: list[dict[str, Any]] = Field(default_factory=list)
    exhausted_groups: list[dict[str, Any]] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


def infer_agy_family(model_slug: str) -> ModelFamily:
    """Infer the canonical `ModelFamily` for an `agy` model slug."""
    slug = (model_slug or "").strip().lower()
    if slug.startswith("gemini-4-helium"):
        raise FailClosedAdapterError(
            f"Invalid Gemini Helium slug '{model_slug}': Gemini Helium has NO '-4-' prefix; "
            "use 'gemini-helium-{low,medium,high,xhigh}'.",
            reason_code="invalid_model_slug",
            adapter="agy_cli",
            model_slug=model_slug,
        )
    if slug.startswith("gemini-"):
        return ModelFamily.GEMINI
    if slug.startswith("claude-"):
        return ModelFamily.CLAUDE
    raise FailClosedAdapterError(
        f"Unsupported or unknown agy model slug '{model_slug}' (expected gemini-* or claude-*)",
        reason_code="unknown_agy_model",
        adapter="agy_cli",
        model_slug=model_slug,
    )


def split_model_effort(slug: str, effort: Optional[str] = None) -> tuple[str, Optional[str]]:
    """Split an effort-suffixed `agy` slug into `(base_model, effort)`.

    Rules enforced from `agy` v1.6.4 verification:
    - Never returns an effort for `gemini-pro-orchestrator*` (`--effort` fails loud with exit 1).
    - Preserves `gemini-helium-*` (rejects mistyped `gemini-4-helium*`).
    - Rejects `xhigh` on `gemini-4-carbon*` (unsupported by `agy models`).
    - Explicit `effort` overrides any suffix on non-orchestrator models.
    """
    raw_slug = (slug or "").strip()
    if not raw_slug:
        raise FailClosedAdapterError(
            "Empty model slug passed to agy adapter",
            reason_code="invalid_model_slug",
            adapter="agy_cli",
        )
    lower_slug = raw_slug.lower()
    if lower_slug.startswith("gemini-4-helium"):
        raise FailClosedAdapterError(
            f"Invalid Gemini Helium slug '{raw_slug}': Gemini Helium has NO '-4-' prefix; "
            "use 'gemini-helium-{low,medium,high,xhigh}'.",
            reason_code="invalid_model_slug",
            adapter="agy_cli",
            model_slug=raw_slug,
        )

    explicit = (effort or "").strip().lower() or None

    if lower_slug.startswith(_ORCHESTRATOR_PREFIX):
        # Orchestrator slugs NEVER accept --effort (verified exit 1 on agy v1.6.4).
        return raw_slug, None

    match = _EFFORT_SUFFIX_RE.search(raw_slug)
    if match:
        base_model = raw_slug[: match.start()]
        suffix_effort = match.group(1).lower()
        resolved_effort: Optional[str] = explicit or suffix_effort
    else:
        base_model = raw_slug
        resolved_effort = explicit

    if resolved_effort is not None:
        if resolved_effort not in AGY_EFFORT_LEVELS:
            raise FailClosedAdapterError(
                f"Invalid agy --effort '{resolved_effort}' (valid: {', '.join(AGY_EFFORT_LEVELS)})",
                reason_code="invalid_effort",
                adapter="agy_cli",
                model_slug=raw_slug,
            )
        if base_model.lower() == "gemini-4-carbon" and resolved_effort == "xhigh":
            raise FailClosedAdapterError(
                "Model 'gemini-4-carbon' does not support 'xhigh' effort (valid: low, medium, high)",
                reason_code="invalid_effort",
                adapter="agy_cli",
                model_slug=raw_slug,
            )

    # Validate family even after splitting.
    infer_agy_family(base_model)
    return base_model, resolved_effort


def parse_last_json_dict(stdout: str) -> Optional[dict[str, Any]]:
    """Scan `stdout` with `json.JSONDecoder().raw_decode` and return the last JSON dict.

    Survives non-JSON preamble notices, warnings, or stray braces printed before
    `agy`'s final JSON envelope.
    """
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass

    decoder = json.JSONDecoder()
    last_dict: Optional[dict[str, Any]] = None
    idx = 0
    while True:
        pos = text.find("{", idx)
        if pos < 0:
            return last_dict
        try:
            obj, end_rel = decoder.raw_decode(text[pos:])
            if isinstance(obj, dict):
                last_dict = obj
                idx = pos + max(1, end_rel)
                continue
        except ValueError:
            pass
        idx = pos + 1


def _safe_nonneg_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
        return int(value)
    return None


def normalize_agy_usage(
    raw_usage: Optional[Mapping[str, Any]],
    num_turns: Optional[int] = None,
) -> TokenUsage:
    """Normalize `agy` usage dictionary into `TokenUsage`.

    CRITICAL: `agy`'s `output_tokens` already includes `thinking_tokens`, and
    `input_tokens` overlaps with `cache_read_tokens`. Never add `thinking_tokens`
    onto `output_tokens`, and prefer `total_tokens` directly whenever present.
    """
    if not isinstance(raw_usage, Mapping):
        turns = _safe_nonneg_int(num_turns) or 0
        return TokenUsage(num_turns=turns)

    inp = _safe_nonneg_int(raw_usage.get("input_tokens")) or 0
    out = _safe_nonneg_int(raw_usage.get("output_tokens")) or 0
    think = _safe_nonneg_int(raw_usage.get("thinking_tokens")) or 0
    cache = _safe_nonneg_int(raw_usage.get("cache_read_tokens")) or 0
    raw_total = _safe_nonneg_int(raw_usage.get("total_tokens"))
    turns = _safe_nonneg_int(num_turns)
    if turns is None:
        turns = _safe_nonneg_int(raw_usage.get("num_turns")) or 0

    if raw_total is not None:
        total = raw_total
    else:
        # Never add thinking_tokens onto output_tokens; fall back to thinking_tokens only if output_tokens == 0.
        effective_out = out if out > 0 else think
        total = inp + effective_out

    return TokenUsage(
        input_tokens=inp,
        output_tokens=out,
        thinking_tokens=think,
        cache_read_tokens=cache,
        total_tokens=total,
        num_turns=turns,
    )


def merge_cumulative_usage(
    prev: Optional[Union[TokenUsage, Mapping[str, Any]]],
    curr: Optional[Union[TokenUsage, Mapping[str, Any]]],
) -> TokenUsage:
    """Merge cumulative token usage across resumed `--conversation` calls via `max()`.

    `agy -p --conversation` returns cumulative session totals rather than per-turn
    deltas. Merging via `max()` prevents double-counting and never adds
    `thinking_tokens` onto `output_tokens`.
    """
    a = prev if isinstance(prev, TokenUsage) else (normalize_agy_usage(prev) if prev is not None else None)
    b = curr if isinstance(curr, TokenUsage) else (normalize_agy_usage(curr) if curr is not None else None)
    if a is None and b is None:
        return TokenUsage()
    if a is None:
        assert b is not None
        return b.model_copy()
    if b is None:
        return a.model_copy()

    input_tokens = max(a.input_tokens, b.input_tokens)
    output_tokens = max(a.output_tokens, b.output_tokens)
    thinking_tokens = max(a.thinking_tokens, b.thinking_tokens)
    cache_read_tokens = max(a.cache_read_tokens, b.cache_read_tokens)
    num_turns = max(a.num_turns, b.num_turns)
    total_tokens = max(a.total_tokens, b.total_tokens)
    if total_tokens == 0 and (input_tokens or output_tokens or thinking_tokens):
        total_tokens = input_tokens + (output_tokens if output_tokens > 0 else thinking_tokens)

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        cache_read_tokens=cache_read_tokens,
        total_tokens=total_tokens,
        num_turns=num_turns,
    )


def _extract_group_remaining_pct(group: Mapping[str, Any]) -> Optional[float]:
    for key in ("remaining_percent", "remainingPercent", "remaining_pct", "remainingPct"):
        val = group.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    for key in ("remaining_fraction", "remainingFraction"):
        val = group.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val) * 100.0
    used_ratio = group.get("used_ratio", group.get("usedRatio"))
    if isinstance(used_ratio, (int, float)) and not isinstance(used_ratio, bool):
        return max(0.0, (1.0 - float(used_ratio)) * 100.0)
    rem = group.get("remaining")
    if isinstance(rem, float) and not isinstance(rem, bool):
        return rem * 100.0 if 0.0 <= rem <= 1.0 else rem
    if isinstance(rem, int) and not isinstance(rem, bool):
        return float(rem)
    return None


def _extract_group_reset_time(group: Mapping[str, Any]) -> Optional[str]:
    for key in ("reset_time", "resetTime", "resets_at", "resetsAt", "next_reset"):
        val = group.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _group_matches_model(group: Mapping[str, Any], model_slug: Optional[str]) -> bool:
    if not model_slug:
        return True
    slug_l = model_slug.strip().lower()
    base_l = split_model_effort(model_slug)[0].lower()
    fam_l = infer_agy_family(model_slug).value.lower()

    models = group.get("models") or group.get("model_slugs") or group.get("modelIds") or []
    if isinstance(models, list) and models:
        for item in models:
            item_l = str(item).strip().lower()
            if item_l in {slug_l, base_l} or base_l in item_l or slug_l in item_l:
                return True
        return False

    name_l = str(group.get("name") or group.get("group") or group.get("id") or "").lower()
    if not name_l:
        return True
    return base_l in name_l or slug_l in name_l or fam_l in name_l


def _make_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        try:
            os.chmod(dirpath, 0o700)
        except OSError:
            pass
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink():
                try:
                    os.chmod(fpath, 0o600)
                except OSError:
                    pass


class AgyCliAdapter:
    """Hardened headless adapter for Google Antigravity CLI (`agy` v1.6.4)."""

    adapter_name: str = "agy_cli"
    supported_families: tuple[ModelFamily, ...] = (ModelFamily.GEMINI, ModelFamily.CLAUDE)

    def __init__(
        self,
        agy_bin: Optional[str] = None,
        *,
        base_env: Optional[Mapping[str, str]] = None,
        timeout_pad_s: float = SUBPROCESS_TIMEOUT_PAD_S,
        use_symlinks_for_ro: bool = False,
        max_denied_recoveries: int = DEFAULT_MAX_DENIED_RECOVERIES,
    ) -> None:
        if timeout_pad_s < 40.0:
            raise ValueError("AgyCliAdapter timeout_pad_s must be >= 40.0s above --print-timeout")
        if max_denied_recoveries < 0:
            raise ValueError("AgyCliAdapter max_denied_recoveries must be >= 0")
        self.agy_bin = agy_bin or shutil.which("agy") or "agy"
        self.base_env = base_env
        self.timeout_pad_s = float(timeout_pad_s)
        self.use_symlinks_for_ro = use_symlinks_for_ro
        self.max_denied_recoveries = int(max_denied_recoveries)
        self._conversation_usage: dict[str, TokenUsage] = {}

    def build_denied_recovery_nudge(self, *, allow_python_exec: bool = False) -> str:
        """Build a bounded read-only sandbox recovery nudge for `--conversation` retries."""
        allowed_clause = (
            "`read_file` on staged workspace files or standalone `python3` commands"
            if allow_python_exec
            else "`read_file` on staged workspace files"
        )
        return (
            "Your last tool call was auto-denied by the read-only sandbox. "
            "Do NOT call `ls`, `cat`, `grep`, `write_file`, shell pipes/chaining, or paths outside the workspace. "
            f"Continue your analysis now using ONLY {allowed_clause}, and emit the required JSON."
        )

    def infer_family(self, model_slug: str) -> ModelFamily:
        return infer_agy_family(model_slug)

    def build_settings(
        self,
        profile: AdapterProfile,
        *,
        scoped_ro_dir: Optional[Union[str, Path]] = None,
        allow_python_exec: bool = False,
        stage: str = "",
    ) -> dict[str, Any]:
        """Build ephemeral `--settings` JSON object pinning exact tool permissions."""
        if profile == AdapterProfile.PURE_TEXT_ZERO_TOOL:
            if allow_python_exec:
                raise FailClosedAdapterError(
                    "allow_python_exec=True is forbidden in PURE_TEXT_ZERO_TOOL profile",
                    reason_code="profile_permission_violation",
                    adapter=self.adapter_name,
                )
            return {"agentMode": "", "toolPermission": "strict"}

        if profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION:
            if not scoped_ro_dir:
                raise FailClosedAdapterError(
                    "SCOPED_READ_ONLY_INSPECTION requires an explicit scoped_ro_dir",
                    reason_code="missing_scoped_ro_dir",
                    adapter=self.adapter_name,
                )
            allow_rules = [f"read_file({scoped_ro_dir})"]
            if allow_python_exec:
                stage_l = (stage or "").strip().lower()
                if not stage_l or ("6b" not in stage_l and "cleanroom" not in stage_l):
                    raise FailClosedAdapterError(
                        f"allow_python_exec=True is strictly restricted to Stage 6B clean-room recomputation "
                        f"(got stage='{stage}')",
                        reason_code="python_exec_stage_violation",
                        adapter=self.adapter_name,
                    )
                allow_rules.append("command(python3)")
            return {
                "agentMode": "",
                "toolPermission": "proceed-in-sandbox",
                "permissions": {"allow": allow_rules},
            }

        raise FailClosedAdapterError(
            f"Unsupported AdapterProfile: {profile}",
            reason_code="unsupported_profile",
            adapter=self.adapter_name,
        )

    def prepare_scoped_ro_dir(
        self,
        scoped_ro_files: Sequence[Union[str, Path]],
        target_dir: Path,
    ) -> list[Path]:
        """Populate an isolated directory with strictly read-only copies/symlinks of allowed artifacts."""
        staged: list[Path] = []
        used_names: set[str] = set()
        for raw_path in scoped_ro_files:
            src = Path(raw_path).resolve()
            if not src.exists():
                raise FailClosedAdapterError(
                    f"Scoped read-only artifact does not exist: {raw_path}",
                    reason_code="missing_scoped_ro_artifact",
                    adapter=self.adapter_name,
                )
            name = src.name
            if name in used_names:
                stem = src.stem
                suffix = src.suffix
                counter = 1
                while f"{stem}_{counter}{suffix}" in used_names:
                    counter += 1
                name = f"{stem}_{counter}{suffix}"
            used_names.add(name)
            dst = target_dir / name

            if self.use_symlinks_for_ro:
                os.symlink(src, dst)
            elif src.is_dir():
                shutil.copytree(src, dst)
                for dirpath, _, filenames in os.walk(dst):
                    for fn in filenames:
                        os.chmod(Path(dirpath) / fn, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            else:
                shutil.copy2(src, dst)
                os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            staged.append(dst)
        return staged

    def build_command(
        self,
        request: ModelRequest,
        *,
        scoped_ro_dir: Optional[Union[str, Path]] = None,
        schema_arg: Optional[str] = None,
    ) -> list[str]:
        """Construct the exact verified `agy` v1.6.4 headless CLI command."""
        base_model, effort = split_model_effort(request.model_slug, request.effort)

        full_prompt = request.prompt
        if not request.conversation_id:
            prefix_parts: list[str] = []
            if request.profile == AdapterProfile.PURE_TEXT_ZERO_TOOL:
                prefix_parts.append(PURE_TEXT_ZERO_TOOL_DIRECTIVE)
            if request.system_prompt:
                prefix_parts.append(request.system_prompt.strip())
            if prefix_parts:
                full_prompt = "\n\n".join(prefix_parts) + f"\n\n{request.prompt}"

        settings = self.build_settings(
            request.profile,
            scoped_ro_dir=scoped_ro_dir,
            allow_python_exec=request.allow_python_exec,
            stage=request.stage,
        )
        print_timeout_s = max(1, int(request.timeout_s))

        cmd: list[str] = [
            self.agy_bin,
            "-p",
            full_prompt,
            "--model",
            base_model,
        ]
        if effort is not None:
            cmd.extend(["--effort", effort])
        cmd.extend(["--output-format", "json"])
        if schema_arg:
            cmd.extend(["--json-schema", schema_arg])
        cmd.extend(
            [
                "--print-timeout",
                f"{print_timeout_s}s",
                "--sandbox",
                "--disable-slash-commands",
                "--no-server",
                "--settings",
                json.dumps(settings, separators=(",", ":")),
            ]
        )
        if request.conversation_id:
            cmd.extend(["--conversation", request.conversation_id])
        return cmd

    def _classify_error_text(
        self,
        combined_text: str,
        model_slug: str,
    ) -> Optional[QuotaPauseError | TransientRateLimitError]:
        if not combined_text:
            return None
        for pattern in _QUOTA_PATTERNS:
            if pattern.search(combined_text):
                reset_match = _RESET_TIME_RE.search(combined_text)
                reset_time = reset_match.group(1) if reset_match else None
                return QuotaPauseError(
                    f"Antigravity quota exhausted for '{model_slug}': {combined_text[:300]}",
                    policy="no_downgrade_pause",
                    window="agy_quota",
                    reset_time=reset_time,
                    guidance="Run `agy usage --json` to verify quota group reset timestamp; do not downgrade.",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                    raw_error=combined_text[:1000],
                )
        for pattern in _TRANSIENT_PATTERNS:
            if pattern.search(combined_text):
                return TransientRateLimitError(
                    f"Transient Antigravity rate limit/overload for '{model_slug}': {combined_text[:300]}",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                    raw_error=combined_text[:1000],
                )
        return None

    def invoke(self, request: ModelRequest) -> ModelResponse:
        """Execute one isolated, env-scrubbed headless `agy -p` turn."""
        if not (request.prompt or "").strip():
            raise FailClosedAdapterError(
                "Empty prompt passed to AgyCliAdapter",
                reason_code="empty_prompt",
                adapter=self.adapter_name,
                model_slug=request.model_slug,
            )

        family = self.infer_family(request.model_slug)
        # Validate model/effort early before allocating temp directories.
        split_model_effort(request.model_slug, request.effort)

        full_prompt_check = (
            f"{request.system_prompt.strip()}\n\n{request.prompt}"
            if (request.system_prompt and not request.conversation_id)
            else request.prompt
        )
        if request.enforce_packet_cap_bytes is not None:
            size_bytes = len(full_prompt_check.encode("utf-8"))
            if size_bytes > request.enforce_packet_cap_bytes:
                raise FailClosedAdapterError(
                    f"Prompt size {size_bytes} bytes exceeds packet cap {request.enforce_packet_cap_bytes} bytes",
                    reason_code="packet_cap_exceeded",
                    adapter=self.adapter_name,
                    model_slug=request.model_slug,
                )

        cwd_path = Path(
            tempfile.mkdtemp(
                prefix="agy_pure_" if request.profile == AdapterProfile.PURE_TEXT_ZERO_TOOL else "agy_ro_"
            )
        )
        schema_dir: Optional[Path] = None
        try:
            scoped_ro_dir: Optional[Path] = None
            if request.profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION:
                scoped_ro_dir = cwd_path
                if request.scoped_ro_files:
                    self.prepare_scoped_ro_dir(request.scoped_ro_files, scoped_ro_dir)

            schema_arg: Optional[str] = None
            if request.json_schema is not None:
                if isinstance(request.json_schema, dict):
                    schema_dir = Path(tempfile.mkdtemp(prefix="agy_schema_"))
                    schema_file = schema_dir / "schema.json"
                    schema_file.write_text(json.dumps(request.json_schema), encoding="utf-8")
                    schema_arg = str(schema_file.resolve())
                elif isinstance(request.json_schema, Path):
                    schema_arg = str(request.json_schema.resolve())
                else:
                    schema_arg = str(request.json_schema)

            env = scrub_subprocess_env(self.base_env, include_kimi_home=False)
            effective_max_denied_recoveries = (
                self.max_denied_recoveries
                if request.profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION
                else 0
            )
            total_budget_s = max(1.0, float(request.timeout_s))
            t_invoke_start = time.monotonic()
            current_request = request
            recovery_attempts = 0
            recovered_denied_actions: list[Any] = []
            cumulative_usage: Optional[TokenUsage] = None
            cumulative_duration_s: float = 0.0

            while True:
                cmd = self.build_command(
                    current_request,
                    scoped_ro_dir=scoped_ro_dir,
                    schema_arg=schema_arg,
                )
                print_timeout_s = max(1, int(current_request.timeout_s))
                subprocess_timeout = print_timeout_s + self.timeout_pad_s

                t0 = time.monotonic()
                try:
                    proc = run_subprocess_isolated(
                        cmd,
                        cwd=str(cwd_path),
                        env=env,
                        timeout=subprocess_timeout,
                        stdin_devnull=True,
                        subprocess_module=subprocess,
                    )
                except subprocess.TimeoutExpired:
                    timeout_meta: dict[str, Any] = {
                        "timeout_expired": True,
                        "timeout_s": subprocess_timeout,
                        "error": f"agy subprocess timed out after {subprocess_timeout:.1f}s",
                    }
                    if recovery_attempts > 0:
                        timeout_meta["denied_recovery_attempts"] = recovery_attempts
                        timeout_meta["recovered_denied_actions"] = recovered_denied_actions
                    return ModelResponse(
                        text="",
                        model_family=family,
                        model_slug=request.model_slug,
                        adapter=self.adapter_name,
                        status="TIMEOUT",
                        usage=cumulative_usage or TokenUsage(),
                        conversation_id=current_request.conversation_id,
                        duration_seconds=max(0.0, time.monotonic() - t_invoke_start),
                        raw_metadata=timeout_meta,
                    )
                except OSError as exc:
                    raise FailClosedAdapterError(
                        f"Failed to spawn agy binary '{self.agy_bin}': {exc}",
                        reason_code="spawn_failed",
                        adapter=self.adapter_name,
                        model_slug=request.model_slug,
                        raw_error=str(exc),
                    ) from exc

                elapsed = max(0.0, time.monotonic() - t0)
                stdout_text = proc.stdout or ""
                stderr_text = proc.stderr or ""
                envelope = parse_last_json_dict(stdout_text)

                if envelope is None:
                    combined = "\n".join(part for part in (stderr_text.strip(), stdout_text.strip()) if part)
                    classified = self._classify_error_text(combined, request.model_slug)
                    if classified is not None:
                        raise classified
                    raise FailClosedAdapterError(
                        f"agy exited with rc={proc.returncode} and emitted no JSON envelope: {combined[:400]}",
                        reason_code="invalid_json_envelope",
                        adapter=self.adapter_name,
                        model_slug=request.model_slug,
                        raw_error=combined[:1000],
                    )

                raw_status = str(envelope.get("status") or "ERROR").strip().upper()
                error_msg = str(envelope.get("error") or "").strip()
                reply_text = str(envelope.get("response") or "").strip()
                conv_id = str(envelope.get("conversation_id") or current_request.conversation_id or "").strip() or None
                duration = envelope.get("duration_seconds")
                duration_s = (
                    float(duration)
                    if isinstance(duration, (int, float))
                    and not isinstance(duration, bool)
                    and math.isfinite(duration)
                    and duration >= 0.0
                    else elapsed
                )
                cumulative_duration_s += max(0.0, duration_s)

                usage = normalize_agy_usage(envelope.get("usage"), envelope.get("num_turns"))
                if conv_id:
                    prev_usage = self._conversation_usage.get(conv_id)
                    usage = merge_cumulative_usage(prev_usage, usage)
                    self._conversation_usage[conv_id] = usage
                elif cumulative_usage is not None:
                    usage = merge_cumulative_usage(cumulative_usage, usage)
                cumulative_usage = usage

                # Rule: status == "WAITING" ALWAYS fails closed (never auto-approve or pretend success).
                if raw_status == "WAITING":
                    raise FailClosedAdapterError(
                        f"agy entered status=WAITING (tool approval blocked under {request.profile.value})",
                        reason_code="agy_waiting_tool_approval",
                        adapter=self.adapter_name,
                        model_slug=request.model_slug,
                        raw_error=error_msg or stderr_text[:500],
                    )

                # Rule: headless `agy -p` auto-denies blocked tools with rc=0, status=SUCCESS, response="",
                # and a non-empty `denied_actions` list. Under SCOPED_READ_ONLY_INSPECTION with a non-empty
                # conversation_id, execute up to `max_denied_recoveries` bounded `--conversation` recovery
                # nudges inside the SAME sandbox & settings before failing closed.
                structured_raw = envelope.get("structured_output")
                has_output = bool(reply_text) or (structured_raw is not None)
                denied_actions = envelope.get("denied_actions")
                has_denied_actions = isinstance(denied_actions, list) and len(denied_actions) > 0
                if has_denied_actions and (not has_output or request.profile == AdapterProfile.PURE_TEXT_ZERO_TOOL):
                    if (
                        request.profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION
                        and not has_output
                        and raw_status == "SUCCESS"
                        and proc.returncode == 0
                        and conv_id
                        and recovery_attempts < effective_max_denied_recoveries
                    ):
                        recovery_attempts += 1
                        recovered_denied_actions.extend(denied_actions)
                        nudge_prompt = self.build_denied_recovery_nudge(
                            allow_python_exec=request.allow_python_exec,
                        )
                        elapsed_total = max(0.0, time.monotonic() - t_invoke_start)
                        remaining_timeout_s = max(1.0, total_budget_s - elapsed_total)
                        current_request = request.model_copy(
                            update={
                                "prompt": nudge_prompt,
                                "conversation_id": conv_id,
                                "timeout_s": remaining_timeout_s,
                            }
                        )
                        continue

                    action_names = ", ".join(
                        str(item.get("display_name") or item.get("action") or item)
                        if isinstance(item, Mapping)
                        else str(item)
                        for item in denied_actions
                    )
                    retry_note = f"denied_recovery_attempts={recovery_attempts}" if recovery_attempts > 0 else ""
                    combined_denied = "\n".join(
                        part
                        for part in (error_msg, stderr_text.strip(), f"denied_actions={action_names}", retry_note)
                        if part
                    )
                    raise FailClosedAdapterError(
                        f"agy auto-denied tool action(s) [{action_names}] under {request.profile.value}",
                        reason_code="agy_denied_actions",
                        adapter=self.adapter_name,
                        model_slug=request.model_slug,
                        raw_error=combined_denied[:1000],
                    )

                # Rule: status == "TIMEOUT" is preserved for returncode in (0, 1).
                if raw_status == "TIMEOUT" and proc.returncode in (0, 1):
                    status_timeout_meta: dict[str, Any] = {
                        "returncode": proc.returncode,
                        "finished_reason": envelope.get("finished_reason"),
                        "error": error_msg,
                    }
                    if recovery_attempts > 0:
                        status_timeout_meta["denied_recovery_attempts"] = recovery_attempts
                        status_timeout_meta["recovered_denied_actions"] = recovered_denied_actions
                    return ModelResponse(
                        text=reply_text,
                        structured_output=envelope.get("structured_output"),
                        model_family=family,
                        model_slug=request.model_slug,
                        adapter=self.adapter_name,
                        status="TIMEOUT",
                        usage=usage,
                        conversation_id=conv_id,
                        duration_seconds=max(0.0, cumulative_duration_s),
                        raw_metadata=status_timeout_meta,
                    )

                # Rule: returncode != 0 MUST reject status == "SUCCESS".
                if raw_status == "SUCCESS" and proc.returncode != 0:
                    combined = "\n".join(part for part in (error_msg, stderr_text.strip()) if part)
                    classified = self._classify_error_text(combined, request.model_slug)
                    if classified is not None:
                        raise classified
                    raise FailClosedAdapterError(
                        f"agy reported status=SUCCESS with non-zero exit code rc={proc.returncode}; rejecting output",
                        reason_code="nonzero_exit_rejected_success",
                        adapter=self.adapter_name,
                        model_slug=request.model_slug,
                        raw_error=combined[:1000],
                    )

                if raw_status != "SUCCESS" or proc.returncode != 0:
                    combined = "\n".join(part for part in (error_msg, stderr_text.strip()) if part)
                    classified = self._classify_error_text(combined, request.model_slug)
                    if classified is not None:
                        raise classified
                    raise FailClosedAdapterError(
                        f"agy invocation failed (status={raw_status}, rc={proc.returncode}): {combined[:400]}",
                        reason_code=f"agy_status_{raw_status.lower()}",
                        adapter=self.adapter_name,
                        model_slug=request.model_slug,
                        raw_error=combined[:1000],
                    )

                structured = envelope.get("structured_output")
                if structured is None and request.json_schema is not None:
                    structured = extract_json_from_text(reply_text)

                if not reply_text and structured is None:
                    combined_empty = "\n".join(part for part in (error_msg, stderr_text.strip()) if part)
                    raise FailClosedAdapterError(
                        f"agy returned status=SUCCESS with empty response and no structured_output",
                        reason_code="agy_empty_response",
                        adapter=self.adapter_name,
                        model_slug=request.model_slug,
                        raw_error=combined_empty[:1000],
                    )

                raw_meta: dict[str, Any] = {
                    "returncode": proc.returncode,
                    "finished_reason": envelope.get("finished_reason"),
                }
                if has_denied_actions:
                    raw_meta["denied_actions"] = denied_actions
                if recovery_attempts > 0:
                    raw_meta["denied_recovery_attempts"] = recovery_attempts
                    raw_meta["recovered_denied_actions"] = recovered_denied_actions

                return ModelResponse(
                    text=reply_text,
                    structured_output=structured,
                    model_family=family,
                    model_slug=request.model_slug,
                    adapter=self.adapter_name,
                    status="SUCCESS",
                    usage=usage,
                    conversation_id=conv_id,
                    duration_seconds=max(0.0, cumulative_duration_s),
                    raw_metadata=raw_meta,
                )
        finally:
            _make_tree_writable(cwd_path)
            shutil.rmtree(cwd_path, ignore_errors=True)
            if schema_dir is not None:
                shutil.rmtree(schema_dir, ignore_errors=True)

    def check_quota_preflight(
        self,
        model_slug: Optional[str] = None,
        *,
        min_remaining_pct: float = 0.0,
        raise_on_exhausted: bool = True,
        timeout_s: float = 30.0,
    ) -> AgyQuotaPreflightResult:
        """Run `agy usage --json` and inspect `.command.data.groups` for quota exhaustion."""
        cmd = [self.agy_bin, "usage", "--json"]
        env = scrub_subprocess_env(self.base_env, include_kimi_home=False)
        try:
            proc = run_subprocess_isolated(
                cmd,
                cwd=os.getcwd(),
                env=env,
                timeout=timeout_s,
                stdin_devnull=True,
                subprocess_module=subprocess,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            err_detail = (
                f"agy usage --json timed out after {timeout_s:.1f}s"
                if isinstance(exc, subprocess.TimeoutExpired)
                else str(exc)
            )
            raise FailClosedAdapterError(
                f"agy usage --json preflight failed: {err_detail}",
                reason_code="quota_preflight_failed",
                adapter=self.adapter_name,
                model_slug=model_slug or "",
                raw_error=err_detail,
            ) from exc

        payload = parse_last_json_dict(proc.stdout or "")
        if proc.returncode != 0 or payload is None:
            combined = "\n".join(part for part in ((proc.stderr or "").strip(), (proc.stdout or "").strip()) if part)
            raise FailClosedAdapterError(
                f"agy usage --json returned rc={proc.returncode} or invalid JSON: {combined[:400]}",
                reason_code="quota_preflight_failed",
                adapter=self.adapter_name,
                model_slug=model_slug or "",
                raw_error=combined[:1000],
            )

        command_block = payload.get("command")
        data_block = command_block.get("data") if isinstance(command_block, Mapping) else None
        raw_groups = data_block.get("groups") if isinstance(data_block, Mapping) else None
        if not isinstance(raw_groups, list):
            raise FailClosedAdapterError(
                "agy usage --json payload missing '.command.data.groups' list",
                reason_code="quota_preflight_schema_error",
                adapter=self.adapter_name,
                model_slug=model_slug or "",
                raw_error=json.dumps(payload)[:1000],
            )

        groups: list[dict[str, Any]] = [dict(g) for g in raw_groups if isinstance(g, Mapping)]
        exhausted: list[dict[str, Any]] = []
        for grp in groups:
            if not _group_matches_model(grp, model_slug):
                continue
            rem_pct = _extract_group_remaining_pct(grp)
            is_exhausted = bool(grp.get("exhausted")) or (rem_pct is not None and rem_pct <= min_remaining_pct)
            if is_exhausted:
                exhausted.append(grp)

        result = AgyQuotaPreflightResult(
            ok=len(exhausted) == 0,
            groups=groups,
            exhausted_groups=exhausted,
            raw=dict(payload),
        )
        if exhausted and raise_on_exhausted:
            first = exhausted[0]
            reset_time = _extract_group_reset_time(first)
            group_name = str(first.get("name") or first.get("group") or "unknown")
            raise QuotaPauseError(
                f"Antigravity quota exhausted for group '{group_name}'"
                + (f" (model='{model_slug}')" if model_slug else "")
                + (f"; resets at {reset_time}" if reset_time else ""),
                policy="no_downgrade_pause",
                window="agy_quota",
                reset_time=reset_time,
                guidance="Wait until reset timestamp shown by `agy usage --json`; do not downgrade models.",
                adapter=self.adapter_name,
                model_slug=model_slug or "",
                details={"exhausted_groups": exhausted},
            )
        return result
