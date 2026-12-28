"""Base types, exceptions, protocol, and subprocess environment scrubbing for multi-LLM adapters."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

try:
    from patient_harness.schemas.contracts import ModelFamily
except ImportError:  # pragma: no cover - fallback when models imported before schemas

    class ModelFamily(str, Enum):
        GEMINI = "gemini"
        KIMI = "kimi"
        CLAUDE = "claude"


class AdapterProfile(str, Enum):
    """Execution sandbox/tool profile for CLI-backed LLM adapters."""

    PURE_TEXT_ZERO_TOOL = "PURE_TEXT_ZERO_TOOL"
    SCOPED_READ_ONLY_INSPECTION = "SCOPED_READ_ONLY_INSPECTION"


SAFE_BASE_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "SSL_CERT_FILE",
    "NO_NETWORK",
)

FORBIDDEN_ENV_EXACT: frozenset[str] = frozenset(
    {
        "TRIANGLE_API_KEY",
        "MOONSHOT_API_KEY",
        "KIMI_API_KEY",
        "KIMI_CODE_CUSTOM_HEADERS",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "HF_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    }
)

FORBIDDEN_ENV_PREFIXES: tuple[str, ...] = (
    "TRIANGLE_",
    "MOONSHOT_",
    "KIMI_MODEL_",
    "KIMI_CODE_IDENTITY_",
    "ANTHROPIC_",
    "OPENAI_",
    "GCP_",
    "GOOGLE_APPLICATION_",
    "AWS_",
)

ALLOWED_KIMI_THINKING_EFFORTS: frozenset[str] = frozenset({"low", "high", "max"})

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_LINE_ANCHORED_FENCE_RE = re.compile(
    r"^[ \t]*```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```[ \t]*(?=\r?\n|$)",
    re.DOTALL | re.MULTILINE | re.IGNORECASE,
)
_REAL_SUBPROCESS_RUN = subprocess.run


class AdapterError(RuntimeError):
    """Base error raised by all multi-LLM adapters."""

    def __init__(
        self,
        message: str,
        *,
        adapter: str = "",
        model_slug: str = "",
        raw_error: str = "",
        retryable: bool = False,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.adapter = adapter
        self.model_slug = model_slug
        self.raw_error = raw_error
        self.retryable = retryable
        self.details: dict[str, Any] = dict(details or {})


class QuotaPauseError(AdapterError):
    """Hard quota exhaustion error enforcing `no_downgrade_pause`.

    Callers and routers MUST checkpoint state and pause rather than silently
    downgrading or switching to a cheaper/alternate model.
    """

    def __init__(
        self,
        message: str,
        *,
        policy: str = "no_downgrade_pause",
        window: str = "unknown",
        reset_time: Optional[str] = None,
        guidance: str = "",
        adapter: str = "",
        model_slug: str = "",
        raw_error: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            adapter=adapter,
            model_slug=model_slug,
            raw_error=raw_error,
            retryable=False,
            details=details,
        )
        self.policy = policy
        self.window = window
        self.reset_time = reset_time
        self.guidance = guidance


class FailClosedAdapterError(AdapterError):
    """Non-retryable adapter violation requiring immediate fail-closed abort."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "fail_closed",
        adapter: str = "",
        model_slug: str = "",
        raw_error: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            adapter=adapter,
            model_slug=model_slug,
            raw_error=raw_error,
            retryable=False,
            details=details,
        )
        self.reason_code = reason_code


class TransientRateLimitError(AdapterError):
    """Retryable rate-limit or server-overload error suitable for bounded backoff."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_s: Optional[float] = None,
        status_code: Optional[int] = None,
        adapter: str = "",
        model_slug: str = "",
        raw_error: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            adapter=adapter,
            model_slug=model_slug,
            raw_error=raw_error,
            retryable=True,
            details=details,
        )
        self.retry_after_s = retry_after_s
        self.status_code = status_code


class TokenUsage(BaseModel):
    """Normalized token accounting across all adapters.

    Note: `output_tokens` already includes `thinking_tokens` on `agy`; callers
    must never add `thinking_tokens` onto `output_tokens`.
    """

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int = Field(default=0, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    num_turns: int = Field(default=0, ge=0)


class ModelRequest(BaseModel):
    """Typed invocation request passed to any `LLMAdapter`."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    model_slug: str
    system_prompt: Optional[str] = None
    effort: Optional[str] = None
    profile: AdapterProfile = AdapterProfile.PURE_TEXT_ZERO_TOOL
    json_schema: Optional[Union[dict[str, Any], str, Path]] = None
    timeout_s: float = Field(default=300.0, gt=0.0)
    conversation_id: Optional[str] = None
    scoped_ro_files: list[Union[str, Path]] = Field(default_factory=list)
    allow_python_exec: bool = False
    max_completion_tokens: int = Field(default=131072, ge=1, le=1_048_576)
    messages: Optional[list[dict[str, Any]]] = None
    stage: str = ""
    interactive_human_initiated: bool = True
    enforce_packet_cap_bytes: Optional[int] = Field(default=None, gt=0)


class ModelResponse(BaseModel):
    """Typed invocation response returned by any `LLMAdapter`."""

    model_config = ConfigDict(extra="forbid")

    text: str
    structured_output: Optional[Any] = None
    reasoning_content: Optional[str] = None
    model_family: ModelFamily
    model_slug: str
    adapter: str
    status: Literal["SUCCESS", "TIMEOUT", "ERROR"] = "SUCCESS"
    usage: TokenUsage = Field(default_factory=TokenUsage)
    conversation_id: Optional[str] = None
    duration_seconds: float = Field(default=0.0, ge=0.0)
    retry_events: list[dict[str, Any]] = Field(default_factory=list)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class LLMAdapter(Protocol):
    """Common structural interface satisfied by all multi-LLM adapters."""

    adapter_name: str
    supported_families: tuple[ModelFamily, ...]

    def invoke(self, request: ModelRequest) -> ModelResponse: ...

    def infer_family(self, model_slug: str) -> ModelFamily: ...


def _is_forbidden_env_key(key: str) -> bool:
    upper = key.upper()
    if upper in FORBIDDEN_ENV_EXACT:
        return True
    return any(upper.startswith(prefix) for prefix in FORBIDDEN_ENV_PREFIXES)


def scrub_subprocess_env(
    base_env: Optional[Mapping[str, str]] = None,
    *,
    include_kimi_home: bool = False,
    kimi_code_home: Optional[str] = None,
    kimi_thinking_effort: Optional[str] = None,
    extra_env: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build an explicitly scrubbed OS environment for sandboxed LLM CLI subprocesses.

    Preserves only minimal safe runtime variables (`PATH`, `HOME`, `TMPDIR`,
    `LANG`, `LC_ALL`, `SSL_CERT_FILE`, `NO_NETWORK`), plus `KIMI_CODE_HOME` when
    `include_kimi_home=True` (or `kimi_code_home` is given) and explicit
    `KIMI_MODEL_THINKING_EFFORT` when `kimi_thinking_effort` is requested.

    Strips all Triangle keys, Moonshot/Kimi API keys, stray `KIMI_MODEL_*`,
    `KIMI_CODE_IDENTITY_*`, `KIMI_CODE_CUSTOM_HEADERS`, `ANTHROPIC_*`,
    `OPENAI_*`, `GCP_*`, `AWS_*`, and any other unallowlisted parent-shell vars.
    """
    src = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for key in SAFE_BASE_ENV_KEYS:
        val = src.get(key)
        if val is not None:
            cleaned[key] = str(val)

    if kimi_code_home is not None:
        cleaned["KIMI_CODE_HOME"] = str(kimi_code_home)
    elif include_kimi_home:
        existing_kimi_home = src.get("KIMI_CODE_HOME")
        if existing_kimi_home:
            cleaned["KIMI_CODE_HOME"] = str(existing_kimi_home)

    if extra_env:
        for key, val in extra_env.items():
            if _is_forbidden_env_key(key):
                raise FailClosedAdapterError(
                    f"Refusing to inject forbidden environment variable '{key}' into LLM subprocess",
                    reason_code="forbidden_env_injection",
                )
            cleaned[key] = str(val)

    if kimi_thinking_effort is not None:
        normalized_effort = kimi_thinking_effort.strip().lower()
        if normalized_effort not in ALLOWED_KIMI_THINKING_EFFORTS:
            raise FailClosedAdapterError(
                f"Invalid Kimi thinking effort '{kimi_thinking_effort}'; "
                f"expected one of {sorted(ALLOWED_KIMI_THINKING_EFFORTS)} (thinking cannot be disabled)",
                reason_code="invalid_kimi_thinking_effort",
            )
        cleaned["KIMI_MODEL_THINKING_EFFORT"] = normalized_effort

    return cleaned


def run_subprocess_isolated(
    cmd: Sequence[str],
    *,
    cwd: str,
    env: Mapping[str, str],
    timeout: float,
    input_text: Optional[str] = None,
    stdin_devnull: bool = False,
    subprocess_module: Any = subprocess,
) -> subprocess.CompletedProcess[str]:
    """Run a CLI subprocess in an isolated process group so timeout kills all grandchildren.

    Preserves 100% compatibility with unit tests that monkeypatch `subprocess.run` on the
    caller's imported `subprocess` module by delegating to `subprocess_module.run` whenever
    it is not the real stdlib `subprocess.run`.
    """
    run_fn = getattr(subprocess_module, "run", None)
    if run_fn is not _REAL_SUBPROCESS_RUN:
        kwargs: dict[str, Any] = {
            "cwd": cwd,
            "env": dict(env),
            "capture_output": True,
            "text": True,
            "timeout": timeout,
        }
        if input_text is not None:
            kwargs["input"] = input_text
        elif stdin_devnull:
            kwargs["stdin"] = subprocess.DEVNULL
        return run_fn(list(cmd), **kwargs)

    popen_cls = getattr(subprocess_module, "Popen", subprocess.Popen)
    stdin_arg = (
        subprocess.PIPE
        if input_text is not None
        else (subprocess.DEVNULL if stdin_devnull else None)
    )
    use_new_session = os.name != "nt"
    proc = popen_cls(
        list(cmd),
        cwd=cwd,
        env=dict(env),
        stdin=stdin_arg,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=use_new_session,
    )

    def _terminate_tree() -> None:
        try:
            if use_new_session:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass

    try:
        stdout, stderr = proc.communicate(input=input_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_tree()
        try:
            stdout, stderr = proc.communicate(timeout=5.0)
        except Exception:
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
            stdout, stderr = "", ""
        raise subprocess.TimeoutExpired(
            cmd=list(cmd),
            timeout=timeout,
            output=stdout,
            stderr=stderr,
        )
    except BaseException:
        _terminate_tree()
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
        raise

    return subprocess.CompletedProcess(
        args=list(cmd),
        returncode=int(proc.returncode if proc.returncode is not None else 0),
        stdout=stdout or "",
        stderr=stderr or "",
    )


def extract_json_from_text(text: str) -> Optional[Any]:
    """Parse raw JSON, fenced JSON (handling inline backticks & multiple blocks), or prose-wrapped JSON."""
    s = (text or "").strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except ValueError:
        pass

    structured_candidates: list[Any] = []
    scalar_candidates: list[Any] = []

    def _record_candidate(val: Any) -> None:
        if isinstance(val, (dict, list)):
            structured_candidates.append(val)
        else:
            scalar_candidates.append(val)

    # 1. Line-anchored fenced blocks first (handles JSON strings containing inline triple backticks).
    for pattern in (_LINE_ANCHORED_FENCE_RE, _FENCED_JSON_RE):
        for match in pattern.finditer(s):
            candidate = match.group(1).strip()
            if not candidate:
                continue
            try:
                _record_candidate(json.loads(candidate))
            except ValueError:
                continue
        if structured_candidates:
            return structured_candidates[-1]

    # 2. Fallback: scan for top-level JSON objects/arrays embedded in unfenced prose.
    # Prefer dict objects over bare lists so trailing citation brackets like `[1]` or `[1, 2]`
    # never clobber an earlier JSON object.
    decoder = json.JSONDecoder()
    prose_dicts: list[dict[str, Any]] = []
    prose_lists: list[list[Any]] = []
    idx = 0
    n = len(s)
    while idx < n:
        next_obj = s.find("{", idx)
        next_arr = s.find("[", idx)
        starts = [p for p in (next_obj, next_arr) if p != -1]
        if not starts:
            break
        start = min(starts)
        try:
            val, end = decoder.raw_decode(s, start)
        except ValueError:
            idx = start + 1
            continue
        if isinstance(val, dict):
            prose_dicts.append(val)
        elif isinstance(val, list):
            prose_lists.append(val)
        idx = end

    if prose_dicts:
        return prose_dicts[-1]
    if prose_lists:
        return prose_lists[-1]
    if scalar_candidates:
        return scalar_candidates[0]
    return None
