"""Verified `@moonshot-ai/kimi-code` v2.11.1 CLI adapter & `KimiCodeQuotaClassifier`."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.models.base import (
    AdapterError,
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

# Strict Kimi Code subscription alias allowlist (prevents silent K2.8 Preview fallback on typos).
KIMI_CODE_ALLOWED_MODELS: frozenset[str] = frozenset(
    {
        "kimi-code/k3.1-pro",
        "kimi-code/k3.2-flash",
        "kimi-code/k3.1-pro-highspeed",
        "kimi-code/k3",
        "kimi-code/k3-256k",
        "kimi-code/kimi-for-coding",
        "kimi-code/kimi-for-coding-highspeed",
    }
)

# Exact 21 built-in tools in @moonshot-ai/kimi-code v2.11.1 (CRITICAL: bare "*" disables NOTHING!).
KIMI_DISABLED_TOOLS: tuple[str, ...] = (
    "Read",
    "Write",
    "Edit",
    "Grep",
    "Glob",
    "Bash",
    "WebSearch",
    "FetchURL",
    "ExitPlanMode",
    "TodoList",
    "Agent",
    "AgentSwarm",
    "AskUserQuestion",
    "NotifyUser",
    "Skill",
    "TaskList",
    "TaskOutput",
    "TaskStop",
    "CronCreate",
    "CronList",
    "CronDelete",
)
KIMI_CODE_TOOLS_DISABLED_VALUE: str = ",".join(KIMI_DISABLED_TOOLS)

# Hard 2 MB message payload ceiling enforced by Kimi Code.
KIMI_MAX_PAYLOAD_BYTES: int = 2_097_152

# Flags forbidden with `kimi -p` (OptionConflictError or archived legacy Python `kimi-cli` flags).
KIMI_FORBIDDEN_FLAGS: frozenset[str] = frozenset(
    {
        "--yolo",
        "-y",
        "--yes",
        "--auto-approve",
        "--auto",
        "--plan",
        "--print",
        "--wire",
        "--work-dir",
        "--thinking",
        "--max-steps-per-turn",
    }
)

_DEFAULT_QUOTA_GUIDANCE = (
    "Kimi Code CLI exposes no non-interactive usage subcommand; run interactive "
    "`kimi` -> `/usage` or check the Kimi Code Console for exact rolling 5h/monthly reset times. "
    "Do not downgrade models."
)

_QUOTA_WINDOW_MATCHERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("5h", re.compile(r"5-hour\s+usage\s+limit", re.IGNORECASE)),
    ("7d", re.compile(r"weekly\s*\(7-day\)\s*usage\s+limit", re.IGNORECASE)),
    ("monthly", re.compile(r"monthly\s+usage\s+limit", re.IGNORECASE)),
    ("credit", re.compile(r"credit\s+balance\s+is\s+insufficient", re.IGNORECASE)),
    ("extra_usage", re.compile(r"extra\s+usage", re.IGNORECASE)),
    ("quota", re.compile(r"exceeded_current_quota_error", re.IGNORECASE)),
    (
        "usage_limit",
        re.compile(r"you(?:'ve| have) reached (?:your|the|kimi) (?:\(?[\w-]+\)? )*usage limit\b", re.IGNORECASE),
    ),
)

_RISK_CONTROL_RE = re.compile(r"concurrent\s+request\s+limit", re.IGNORECASE)
_FILTERED_RE = re.compile(r"provider\.filtered|considered\s+high\s+risk", re.IGNORECASE)
_TRANSIENT_RE = re.compile(
    r"provider\.rate_limit|provider\.overloaded|we're\s+receiving\s+too\s+many\s+requests|"
    r"engine\s+is\s+currently\s+overloaded|engine_overloaded_error|rate_limit_reached_error",
    re.IGNORECASE,
)
_AUTH_OR_CONFIG_RE = re.compile(
    r"AUTH_LOGIN_REQUIRED|Invalid\s+Authentication|API\s+Key\s+appears\s+to\s+be\s+invalid|"
    r"OptionConflictError|does\s+not\s+have\s+access\s+to|supports\s+only|"
    r"Not\s+found\s+the\s+model|exceeds\s+limit\s+2097152|"
    r"does\s+not\s+support\s+disabled\s+thinking\s+mode|exceeded\s+model\s+token\s+limit|"
    r"account.*disabled",
    re.IGNORECASE,
)

# Module-level lock ensuring max_concurrency=1 across all KimiCodeCliAdapter instances (ToS compliance).
_GLOBAL_KIMI_SEMAPHORE = threading.BoundedSemaphore(1)


def resolve_kimi_bin(
    kimi_bin: Optional[str] = None,
    *,
    kimi_code_home: Optional[str] = None,
    base_env: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve the official `kimi` binary, checking `$KIMI_CODE_HOME/bin/kimi` and `~/.kimi-code/bin/kimi`."""
    if kimi_bin:
        return kimi_bin
    src_env = os.environ if base_env is None else base_env
    which_path = src_env.get("PATH")
    found = shutil.which("kimi", path=which_path) if which_path is not None else shutil.which("kimi")
    if found:
        return found

    candidates: list[Path] = []
    if kimi_code_home:
        candidates.append(Path(kimi_code_home) / "bin" / "kimi")
    env_kimi_home = src_env.get("KIMI_CODE_HOME")
    if env_kimi_home:
        candidates.append(Path(env_kimi_home) / "bin" / "kimi")
    env_home = src_env.get("HOME")
    if env_home:
        candidates.append(Path(env_home) / ".kimi-code" / "bin" / "kimi")
    elif base_env is None:
        candidates.append(Path.home() / ".kimi-code" / "bin" / "kimi")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return "kimi"


class KimiStreamResult(BaseModel):
    """Parsed summary of `kimi -p --output-format stream-json` JSONL stdout."""

    model_config = ConfigDict(extra="forbid")

    text: str = ""
    structured_output: Optional[Any] = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    session_id: Optional[str] = None
    retry_events: list[dict[str, Any]] = Field(default_factory=list)
    error_events: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls_detected: bool = False
    raw_events: list[dict[str, Any]] = Field(default_factory=list)


def _int_or_zero(val: Any) -> int:
    if isinstance(val, bool):
        return 0
    if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
        return int(val)
    return 0


def _extract_usage_from_event(event: Mapping[str, Any]) -> Optional[TokenUsage]:
    raw_usage: Optional[Mapping[str, Any]] = None
    for key in ("usage", "token_usage", "tokens", "stats", "metrics"):
        cand = event.get(key)
        if isinstance(cand, Mapping):
            raw_usage = cand
            break
    if raw_usage is None:
        for container_key in ("message", "data", "result", "meta", "payload", "response"):
            sub = event.get(container_key)
            if isinstance(sub, Mapping):
                for key in ("usage", "token_usage", "tokens", "stats", "metrics"):
                    cand = sub.get(key)
                    if isinstance(cand, Mapping):
                        raw_usage = cand
                        break
            if raw_usage is not None:
                break
    if not isinstance(raw_usage, Mapping):
        return None
    inp = _int_or_zero(
        raw_usage.get(
            "input_tokens",
            raw_usage.get("prompt_tokens", raw_usage.get("input", raw_usage.get("input_other"))),
        )
    )
    out = _int_or_zero(
        raw_usage.get(
            "output_tokens",
            raw_usage.get("completion_tokens", raw_usage.get("output")),
        )
    )
    think = _int_or_zero(raw_usage.get("thinking_tokens", raw_usage.get("reasoning_tokens")))
    cache = _int_or_zero(
        raw_usage.get(
            "cache_read_tokens",
            raw_usage.get("cached_tokens", raw_usage.get("input_cache_read")),
        )
    )
    if inp == 0 and cache > 0:
        inp = cache
    raw_total = raw_usage.get("total_tokens", raw_usage.get("total"))
    has_valid_total = (
        raw_total is not None
        and not isinstance(raw_total, bool)
        and isinstance(raw_total, (int, float))
        and math.isfinite(raw_total)
        and raw_total >= 0
    )
    total = int(raw_total) if has_valid_total else (inp + (out if out > 0 else think))
    if inp == 0 and out == 0 and think == 0 and total == 0:
        return None
    return TokenUsage(
        input_tokens=inp,
        output_tokens=out,
        thinking_tokens=think,
        cache_read_tokens=cache,
        total_tokens=total,
        num_turns=1,
    )


def parse_kimi_stream_json(
    stdout: str,
    *,
    fail_on_tool_calls: bool = True,
    model_slug: str = "",
) -> KimiStreamResult:
    """Parse JSONL output from `kimi -p --output-format stream-json`.

    Extracts the final assistant message without tool calls, aggregates usage
    metadata and `turn.step.retrying` events, and fails closed if any tool calls
    occurred in a zero-tool subprocess.
    """
    raw_events: list[dict[str, Any]] = []
    retry_events: list[dict[str, Any]] = []
    error_events: list[dict[str, Any]] = []
    final_assistant_text = ""
    session_id: Optional[str] = None
    usage = TokenUsage()
    tool_calls_detected = False

    for line in (stdout or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        raw_events.append(obj)

        role = obj.get("role")
        evt_type = obj.get("type")

        evt_usage = _extract_usage_from_event(obj)
        if evt_usage is not None:
            usage = TokenUsage(
                input_tokens=max(usage.input_tokens, evt_usage.input_tokens),
                output_tokens=max(usage.output_tokens, evt_usage.output_tokens),
                thinking_tokens=max(usage.thinking_tokens, evt_usage.thinking_tokens),
                cache_read_tokens=max(usage.cache_read_tokens, evt_usage.cache_read_tokens),
                total_tokens=max(usage.total_tokens, evt_usage.total_tokens),
                num_turns=max(usage.num_turns, evt_usage.num_turns),
            )

        if role == "meta" and evt_type == "turn.step.retrying":
            retry_events.append(obj)
            continue

        if role == "meta" and evt_type == "session.resume_hint":
            sid = obj.get("session_id")
            if isinstance(sid, str) and sid.strip():
                session_id = sid.strip()
            continue

        if evt_type == "error":
            error_events.append(obj)
            continue

        if role == "tool":
            tool_calls_detected = True
            continue

        if role == "assistant":
            tool_calls = obj.get("tool_calls")
            if tool_calls:
                tool_calls_detected = True
                continue
            content = obj.get("content")
            if isinstance(content, str):
                if content.strip():
                    final_assistant_text = content
            elif isinstance(content, list):
                parts = [
                    str(block.get("text", ""))
                    for block in content
                    if isinstance(block, Mapping) and block.get("type") == "text"
                ]
                joined_parts = "".join(parts)
                if joined_parts.strip():
                    final_assistant_text = joined_parts

    if tool_calls_detected and fail_on_tool_calls:
        raise FailClosedAdapterError(
            "Kimi Code CLI attempted a tool call inside a locked zero-tool subprocess",
            reason_code="unexpected_tool_call",
            adapter="kimi_code_cli",
            model_slug=model_slug,
        )

    return KimiStreamResult(
        text=final_assistant_text.strip(),
        usage=usage,
        session_id=session_id,
        retry_events=retry_events,
        error_events=error_events,
        tool_calls_detected=tool_calls_detected,
        raw_events=raw_events,
    )


class KimiCodeQuotaClassifier:
    """Exact error & quota classifier verified against `kimi/errors.ts` (v2.11.1)."""

    adapter_name: str = "kimi_code_cli"

    def classify(
        self,
        returncode: int,
        stderr: str,
        stdout_events: Optional[list[dict[str, Any]]] = None,
        *,
        model_slug: str = "",
    ) -> Optional[AdapterError]:
        """Classify non-zero `kimi -p` exit codes, stderr, and `stream-json` events."""
        events = stdout_events or []
        error_events = [e for e in events if e.get("type") == "error"]
        retry_events = [e for e in events if e.get("role") == "meta" and e.get("type") == "turn.step.retrying"]

        if returncode == 0 and not error_events:
            return None

        primary_texts: list[str] = []
        if (stderr or "").strip():
            primary_texts.append((stderr or "").strip())
        for ev in error_events:
            primary_texts.append(json.dumps(ev))
        primary_text = "\n".join(primary_texts)

        retry_texts: list[str] = []
        for ev in retry_events:
            msg = ev.get("error_message") or ev.get("error_name") or ""
            if msg:
                retry_texts.append(str(msg))
        combined = "\n".join(part for part in (primary_text, *retry_texts) if part)

        # 1. Exit code 4 = session locked by another process -> FailClosedAdapterError.
        if returncode == 4:
            return FailClosedAdapterError(
                f"Kimi Code session is locked by another process (exit 4): {combined[:400]}",
                reason_code="session_locked",
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=combined[:1000],
            )

        # 2. Risk-control throttle ("concurrent request limit") -> FailClosedAdapterError (NOT quota!).
        if _RISK_CONTROL_RE.search(combined):
            return FailClosedAdapterError(
                f"Kimi Code risk-control concurrent request limit triggered; halting without retry: {combined[:400]}",
                reason_code="risk_control_concurrent_limit",
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=combined[:1000],
            )

        # 3. Safety filter (`provider.filtered`) -> FailClosedAdapterError.
        if _FILTERED_RE.search(combined):
            return FailClosedAdapterError(
                f"Kimi Code request rejected by safety filter (provider.filtered): {combined[:400]}",
                reason_code="provider_filtered",
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=combined[:1000],
            )

        # 4. Hard quota exhausted (exit 1 + provider.api_error / exact quota strings) -> QuotaPauseError.
        for window, pattern in _QUOTA_WINDOW_MATCHERS:
            if pattern.search(combined):
                return QuotaPauseError(
                    f"Kimi Code quota exhausted (window={window}) for '{model_slug}': {combined[:400]}",
                    policy="no_downgrade_pause",
                    window=window,
                    reset_time=None,
                    guidance=_DEFAULT_QUOTA_GUIDANCE,
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                    raw_error=combined[:1000],
                )

        # 5. Auth / tier / option conflict / request errors -> FailClosedAdapterError.
        if _AUTH_OR_CONFIG_RE.search(combined):
            return FailClosedAdapterError(
                f"Kimi Code auth/tier/request error (rc={returncode}): {combined[:400]}",
                reason_code="auth_or_request_error",
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=combined[:1000],
            )

        # 6. Transient rate limit or engine overload -> TransientRateLimitError.
        # Avoid misclassifying a later unrelated fatal crash as transient solely because an earlier step retried.
        last_event = events[-1] if events else None
        ended_on_retry = (
            isinstance(last_event, Mapping)
            and last_event.get("role") == "meta"
            and last_event.get("type") == "turn.step.retrying"
        )
        if _TRANSIENT_RE.search(primary_text) or (
            bool(retry_events) and (ended_on_retry or not primary_text)
        ):
            retry_after_s: Optional[float] = None
            status_code: Optional[int] = None
            if retry_events:
                last_retry = retry_events[-1]
                delay_ms = last_retry.get("delay_ms")
                if isinstance(delay_ms, (int, float)) and not isinstance(delay_ms, bool) and delay_ms >= 0:
                    retry_after_s = float(delay_ms) / 1000.0
                sc = last_retry.get("status_code")
                if isinstance(sc, int) and not isinstance(sc, bool):
                    status_code = sc
            return TransientRateLimitError(
                f"Kimi Code transient rate limit / overload (rc={returncode}): {combined[:400]}",
                retry_after_s=retry_after_s,
                status_code=status_code,
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=combined[:1000],
            )

        # 7. Default fail-closed for any unclassified non-zero exit.
        return FailClosedAdapterError(
            f"Kimi Code CLI failed with exit code {returncode}: {combined[:400]}",
            reason_code=f"kimi_exit_{returncode}",
            adapter=self.adapter_name,
            model_slug=model_slug,
            raw_error=combined[:1000],
        )


class KimiCodeCliAdapter:
    """Hardened zero-tool adapter for `@moonshot-ai/kimi-code` v2.11.1 (`kimi -p`).

    Strictly complies with Kimi Code Community Guidelines:
    - Interactive human-initiated single-case runs only (`max_concurrency=1`).
    - Shells out strictly to the authentic official `kimi` CLI (never spoofs
      `User-Agent` or calls `api.kimi.ai/coding/v1` directly).
    """

    adapter_name: str = "kimi_code_cli"
    supported_families: tuple[ModelFamily, ...] = (ModelFamily.KIMI,)

    def __init__(
        self,
        agent_file: Union[str, Path],
        *,
        kimi_bin: Optional[str] = None,
        base_env: Optional[Mapping[str, str]] = None,
        kimi_code_home: Optional[str] = None,
        default_thinking_effort: str = "high",
        max_concurrency: int = 1,
        classifier: Optional[KimiCodeQuotaClassifier] = None,
        concurrency_semaphore: Optional[threading.BoundedSemaphore] = None,
    ) -> None:
        if max_concurrency != 1:
            raise FailClosedAdapterError(
                f"KimiCodeCliAdapter requires max_concurrency=1 for Kimi Code ToS compliance (got {max_concurrency})",
                reason_code="tos_concurrency_violation",
                adapter=self.adapter_name,
            )
        self.max_concurrency: int = 1
        self.kimi_bin = resolve_kimi_bin(
            kimi_bin,
            kimi_code_home=kimi_code_home,
            base_env=base_env,
        )
        self.agent_file = Path(agent_file)
        self.base_env = base_env
        self.kimi_code_home = kimi_code_home
        self.default_thinking_effort = default_thinking_effort.strip().lower()
        self.classifier = classifier or KimiCodeQuotaClassifier()
        self._semaphore = concurrency_semaphore or _GLOBAL_KIMI_SEMAPHORE

    def infer_family(self, model_slug: str) -> ModelFamily:
        self.validate_model_slug(model_slug)
        return ModelFamily.KIMI

    def validate_model_slug(self, model_slug: str) -> str:
        """Enforce the strict subscription model allowlist to prevent silent K2.8 fallback."""
        slug = (model_slug or "").strip()
        if slug not in KIMI_CODE_ALLOWED_MODELS:
            raise FailClosedAdapterError(
                f"Model '{model_slug}' is not in the verified Kimi Code allowlist "
                f"({sorted(KIMI_CODE_ALLOWED_MODELS)}); refusing to risk silent K2.8 fallback.",
                reason_code="model_allowlist_violation",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )
        return slug

    def resolve_agent_file(self) -> Path:
        """Resolve `agent_file` to an absolute path BEFORE spawning in empty temp `cwd`."""
        resolved = self.agent_file.resolve()
        if not resolved.is_absolute() or not resolved.is_file():
            raise FailClosedAdapterError(
                f"Kimi zero-tool --agent-file does not exist: {resolved}",
                reason_code="missing_agent_file",
                adapter=self.adapter_name,
            )
        return resolved

    def build_env(self, thinking_effort: Optional[str] = None) -> dict[str, str]:
        """Build the scrubbed, defense-in-depth zero-tool environment for `kimi -p`."""
        effort = (thinking_effort or self.default_thinking_effort).strip().lower()
        extra = {
            "KIMI_CODE_TOOLS_DISABLED": KIMI_CODE_TOOLS_DISABLED_VALUE,
            "KIMI_LOOP_MAX_STEPS_PER_TURN": "1",
            "KIMI_LOOP_MAX_ATTEMPTS_PER_STEP": "2",
            "KIMI_DISABLE_CRON": "1",
            "KIMI_DISABLE_TELEMETRY": "1",
            "KIMI_CODE_NO_AUTO_UPDATE": "1",
            "KIMI_CODE_WATCH": "0",
            "KIMI_MCP_STARTUP_WAIT_MS": "0",
            "KIMI_CODE_BACKGROUND_PRINT_BACKGROUND_MODE": "exit",
        }
        return scrub_subprocess_env(
            self.base_env,
            include_kimi_home=True,
            kimi_code_home=self.kimi_code_home,
            kimi_thinking_effort=effort,
            extra_env=extra,
        )

    def build_command(
        self,
        model_slug: str,
        *,
        abs_agent_file: Path,
        empty_skills_dir: Path,
    ) -> list[str]:
        """Build exact verified v2.11.1 `kimi -p` headless command (zero conflict/legacy flags)."""
        validated_slug = self.validate_model_slug(model_slug)
        if not abs_agent_file.is_absolute():
            raise FailClosedAdapterError(
                f"--agent-file must be an absolute path before spawning in empty cwd: {abs_agent_file}",
                reason_code="non_absolute_agent_file",
                adapter=self.adapter_name,
                model_slug=validated_slug,
            )
        cmd = [
            self.kimi_bin,
            "-p",
            "--stdin",
            "--output-format",
            "stream-json",
            "-m",
            validated_slug,
            "--agent-file",
            str(abs_agent_file),
            "--skills-dir",
            str(empty_skills_dir),
        ]
        illegal = KIMI_FORBIDDEN_FLAGS.intersection(cmd)
        if illegal:  # pragma: no cover - defensive invariant
            raise FailClosedAdapterError(
                f"Forbidden Kimi CLI flags detected: {sorted(illegal)}",
                reason_code="forbidden_kimi_flag",
                adapter=self.adapter_name,
                model_slug=validated_slug,
            )
        return cmd

    def invoke(self, request: ModelRequest) -> ModelResponse:
        """Execute one isolated, zero-tool `kimi -p --stdin --output-format stream-json` turn."""
        if request.profile != AdapterProfile.PURE_TEXT_ZERO_TOOL:
            raise FailClosedAdapterError(
                "KimiCodeCliAdapter strictly operates in PURE_TEXT_ZERO_TOOL profile only",
                reason_code="profile_permission_violation",
                adapter=self.adapter_name,
                model_slug=request.model_slug,
            )
        if not request.interactive_human_initiated:
            raise FailClosedAdapterError(
                "KimiCodeCliAdapter is restricted to interactive human-initiated runs by Kimi Code "
                "Community Guidelines; route unattended/batch workloads to KimiPlatformApiAdapter.",
                reason_code="tos_interactive_only",
                adapter=self.adapter_name,
                model_slug=request.model_slug,
            )

        validated_slug = self.validate_model_slug(request.model_slug)
        abs_agent_file = self.resolve_agent_file()

        full_prompt = request.prompt
        if request.system_prompt:
            full_prompt = f"{request.system_prompt.strip()}\n\n{request.prompt}"
        if not full_prompt.strip():
            raise FailClosedAdapterError(
                "Empty prompt passed to KimiCodeCliAdapter",
                reason_code="empty_prompt",
                adapter=self.adapter_name,
                model_slug=validated_slug,
            )

        payload_bytes = len(full_prompt.encode("utf-8"))
        if payload_bytes >= KIMI_MAX_PAYLOAD_BYTES:
            raise FailClosedAdapterError(
                f"Prompt payload ({payload_bytes} UTF-8 bytes) exceeds Kimi Code 2 MB hard ceiling "
                f"({KIMI_MAX_PAYLOAD_BYTES} bytes)",
                reason_code="payload_exceeds_2mb",
                adapter=self.adapter_name,
                model_slug=validated_slug,
            )
        if request.enforce_packet_cap_bytes is not None and payload_bytes > request.enforce_packet_cap_bytes:
            raise FailClosedAdapterError(
                f"Prompt payload ({payload_bytes} bytes) exceeds packet cap {request.enforce_packet_cap_bytes} bytes",
                reason_code="packet_cap_exceeded",
                adapter=self.adapter_name,
                model_slug=validated_slug,
            )

        env = self.build_env(thinking_effort=request.effort)
        cwd_path = Path(tempfile.mkdtemp(prefix="kimi_cwd_"))
        skills_dir = Path(tempfile.mkdtemp(prefix="kimi_skills_"))
        try:
            cmd = self.build_command(
                validated_slug,
                abs_agent_file=abs_agent_file,
                empty_skills_dir=skills_dir,
            )

            t0 = time.monotonic()
            with self._semaphore:
                try:
                    proc = run_subprocess_isolated(
                        cmd,
                        cwd=str(cwd_path),
                        env=env,
                        timeout=request.timeout_s,
                        input_text=full_prompt,
                        subprocess_module=subprocess,
                    )
                except subprocess.TimeoutExpired as exc:
                    return ModelResponse(
                        text="",
                        model_family=ModelFamily.KIMI,
                        model_slug=validated_slug,
                        adapter=self.adapter_name,
                        status="TIMEOUT",
                        usage=TokenUsage(),
                        duration_seconds=max(0.0, time.monotonic() - t0),
                        raw_metadata={"timeout_expired": True, "error": str(exc)},
                    )
                except OSError as exc:
                    raise FailClosedAdapterError(
                        f"Failed to spawn kimi binary '{self.kimi_bin}': {exc}",
                        reason_code="spawn_failed",
                        adapter=self.adapter_name,
                        model_slug=validated_slug,
                        raw_error=str(exc),
                    ) from exc

            elapsed = max(0.0, time.monotonic() - t0)
            parsed = parse_kimi_stream_json(
                proc.stdout or "",
                fail_on_tool_calls=True,
                model_slug=validated_slug,
            )

            classified = self.classifier.classify(
                proc.returncode,
                proc.stderr or "",
                parsed.raw_events,
                model_slug=validated_slug,
            )
            if classified is not None:
                raise classified

            structured = None
            if request.json_schema is not None:
                structured = extract_json_from_text(parsed.text)

            if not parsed.text and structured is None:
                raise FailClosedAdapterError(
                    "kimi returned rc=0 with empty assistant response and no structured_output",
                    reason_code="kimi_empty_response",
                    adapter=self.adapter_name,
                    model_slug=validated_slug,
                    raw_error=(proc.stderr or "").strip()[:1000],
                )

            return ModelResponse(
                text=parsed.text,
                structured_output=structured,
                model_family=ModelFamily.KIMI,
                model_slug=validated_slug,
                adapter=self.adapter_name,
                status="SUCCESS",
                usage=parsed.usage,
                conversation_id=parsed.session_id,
                duration_seconds=elapsed,
                retry_events=parsed.retry_events,
                raw_metadata={"returncode": proc.returncode},
            )
        finally:
            shutil.rmtree(cwd_path, ignore_errors=True)
            shutil.rmtree(skills_dir, ignore_errors=True)
