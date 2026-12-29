"""Optional Kimi Open Platform API adapter (`https://api.moonshot.ai/v1`) for automated batch/CI."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import ssl
import time
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import urlparse

from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import redact_text, register_runtime_secret
from patient_harness.models.base import (
    AdapterError,
    FailClosedAdapterError,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
    TokenUsage,
    TransientRateLimitError,
    extract_json_from_text,
)

KIMI_PLATFORM_BASE_URL: str = "https://api.moonshot.ai/v1"

# Strict Open Platform K3 allowlist (explicitly excludes deprecated K2 and subscription IDs).
KIMI_PLATFORM_ALLOWED_MODELS: frozenset[str] = frozenset(
    {
        "kimi-k3.1-pro",
        "kimi-k3.1-pro-highspeed",
        "kimi-k3",
    }
)

KIMI_PLATFORM_EFFORT_LEVELS: frozenset[str] = frozenset({"low", "high", "max"})

# Parameters that MUST NEVER be sent on Kimi Open Platform K3 models.
FORBIDDEN_K3_PARAMS: frozenset[str] = frozenset(
    {
        "thinking",
        "temperature",
        "top_p",
        "n",
        "presence_penalty",
        "frequency_penalty",
    }
)

_FORBIDDEN_CODING_HOST_RE = re.compile(r"api\.kimi\.(?:ai|com)/coding", re.IGNORECASE)
_TPD_RE = re.compile(r"tokens?\s+per\s+day|\btpd\b|daily\s+(?:token|quota|limit)", re.IGNORECASE)


def _extract_error_fields(exc: Exception) -> tuple[Optional[int], str, str, dict[str, str]]:
    status_code: Optional[int] = getattr(exc, "status_code", None)
    if not isinstance(status_code, int):
        resp = getattr(exc, "response", None)
        sc = getattr(resp, "status_code", None) if resp is not None else None
        status_code = sc if isinstance(sc, int) else None

    headers: dict[str, str] = {}
    resp = getattr(exc, "response", None)
    raw_headers = getattr(resp, "headers", None) if resp is not None else getattr(exc, "headers", None)
    if isinstance(raw_headers, Mapping):
        headers = {str(k).lower(): str(v) for k, v in raw_headers.items()}

    err_type = ""
    err_msg = str(exc)
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        inner = body.get("error") if isinstance(body.get("error"), Mapping) else body
        err_type = str(inner.get("type") or inner.get("code") or "")
        if inner.get("message"):
            err_msg = str(inner.get("message"))
    if not err_type and hasattr(exc, "type") and isinstance(getattr(exc, "type"), str):
        err_type = getattr(exc, "type")
    return status_code, err_type.strip(), err_msg.strip(), headers


def _parse_retry_after(headers: Mapping[str, str]) -> tuple[Optional[float], Optional[str]]:
    retry_after_raw = headers.get("retry-after")
    reset_raw = headers.get("x-ratelimit-reset")
    retry_after_s: Optional[float] = None
    if retry_after_raw:
        try:
            val = float(retry_after_raw)
            if math.isfinite(val):
                retry_after_s = max(0.0, val)
        except ValueError:
            retry_after_s = None
    if retry_after_s is None and reset_raw:
        try:
            val = float(reset_raw)
            if math.isfinite(val):
                # Heuristic: epoch timestamp vs relative seconds.
                if val > 1_000_000_000:
                    retry_after_s = max(0.0, val - time.time())
                else:
                    retry_after_s = max(0.0, val)
        except ValueError:
            retry_after_s = None
    return retry_after_s, reset_raw or retry_after_raw


def _is_timeout_exception(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    cls_names = [c.__name__.lower() for c in type(exc).__mro__]
    return any("timeout" in name for name in cls_names)


def _is_connection_exception(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, socket.gaierror, ssl.SSLError)):
        return True
    cls_names = [c.__name__.lower() for c in type(exc).__mro__]
    return any(
        tok in name
        for name in cls_names
        for tok in ("apiconnectionerror", "connecterror", "remoteprotocolerror", "readerror", "writeerror", "networkerror")
    )


def classify_platform_error(exc: Exception, *, model_slug: str = "") -> AdapterError:
    """Map Kimi Open Platform API errors to `QuotaPauseError`, `TransientRateLimitError`, or `FailClosedAdapterError`."""
    status_code, err_type, raw_err_msg, raw_headers = _extract_error_fields(exc)
    err_msg = redact_text(raw_err_msg)
    headers = {k: redact_text(v) for k, v in raw_headers.items()}
    err_type_l = err_type.lower()
    err_msg_l = err_msg.lower()
    retry_after_s, reset_hint = _parse_retry_after(headers)

    # 1. Credit/quota exhaustion -> no_downgrade_pause.
    if (
        err_type_l == "exceeded_current_quota_error"
        or "exceeded_current_quota_error" in err_msg_l
        or "credit balance is insufficient" in err_msg_l
    ):
        return QuotaPauseError(
            f"Kimi Open Platform quota exhausted for '{model_slug}': {err_msg[:400]}",
            policy="no_downgrade_pause",
            window="credit",
            reset_time=reset_hint,
            guidance="Top up Kimi Open Platform credits; do not downgrade models.",
            adapter="kimi_platform_api",
            model_slug=model_slug,
            raw_error=err_msg[:1000],
        )

    # 2. TPD (tokens per day) rate_limit_reached_error -> no_downgrade_pause!
    if (err_type_l == "rate_limit_reached_error" or "rate_limit_reached_error" in err_msg_l) and _TPD_RE.search(
        f"{err_type} {err_msg}"
    ):
        return QuotaPauseError(
            f"Kimi Open Platform daily TPD limit reached for '{model_slug}': {err_msg[:400]}",
            policy="no_downgrade_pause",
            window="tpd",
            reset_time=reset_hint,
            guidance="Daily TPD quota reached; pause until reset rather than downgrading models.",
            adapter="kimi_platform_api",
            model_slug=model_slug,
            raw_error=err_msg[:1000],
        )

    # 3. Engine overloaded, RPM/TPM rate limit, or transient timeout/connection error -> TransientRateLimitError.
    if (
        err_type_l in {"engine_overloaded_error", "rate_limit_reached_error"}
        or "engine_overloaded_error" in err_msg_l
        or "rate_limit_reached_error" in err_msg_l
        or "engine is currently overloaded" in err_msg_l
        or status_code in {429, 500, 502, 503, 504}
        or _is_timeout_exception(exc)
        or _is_connection_exception(exc)
    ):
        err_label = err_type or status_code or type(exc).__name__
        return TransientRateLimitError(
            f"Kimi Open Platform transient error (type={err_label}): {err_msg[:400]}",
            retry_after_s=retry_after_s,
            status_code=status_code,
            adapter="kimi_platform_api",
            model_slug=model_slug,
            raw_error=err_msg[:1000],
            details={"headers": dict(headers), "error_type": err_type or type(exc).__name__},
        )

    # 4. Auth / bad request / model / safety errors -> FailClosedAdapterError.
    return FailClosedAdapterError(
        f"Kimi Open Platform error (status={status_code}, type={err_type}): {err_msg[:400]}",
        reason_code=err_type_l or f"platform_http_{status_code or 'error'}",
        adapter="kimi_platform_api",
        model_slug=model_slug,
        raw_error=err_msg[:1000],
    )


def _sanitize_schema_name(raw_name: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw_name or "")).strip("_-")
    return cleaned[:64] if cleaned else "structured_response"


def _build_response_format(json_schema: Any) -> dict[str, Any]:
    if isinstance(json_schema, Mapping):
        if json_schema.get("type") in {"json_schema", "json_object"}:
            return dict(json_schema)
        name = _sanitize_schema_name(json_schema.get("title"))
        return {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "schema": dict(json_schema),
                "strict": True,
            },
        }
    if isinstance(json_schema, Path):
        loaded = json.loads(json_schema.read_text(encoding="utf-8"))
        return _build_response_format(loaded)
    if isinstance(json_schema, str):
        stripped = json_schema.strip()
        is_file = False
        if stripped and not stripped.startswith(("{", "[")):
            try:
                is_file = Path(json_schema).is_file()
            except OSError:
                is_file = False
        if is_file:
            loaded = json.loads(Path(json_schema).read_text(encoding="utf-8"))
            return _build_response_format(loaded)
        loaded = json.loads(json_schema)
        return _build_response_format(loaded)
    raise FailClosedAdapterError(
        f"Unsupported json_schema type for KimiPlatformApiAdapter: {type(json_schema).__name__}",
        reason_code="invalid_json_schema",
        adapter="kimi_platform_api",
    )


def _attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


class KimiPlatformApiAdapter:
    """Pay-as-you-go Kimi Open Platform API adapter (`https://api.moonshot.ai/v1`)."""

    adapter_name: str = "kimi_platform_api"
    supported_families: tuple[ModelFamily, ...] = (ModelFamily.KIMI,)

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str = KIMI_PLATFORM_BASE_URL,
        default_reasoning_effort: str = "max",
        credential_store: Optional[CredentialStore] = None,
        client: Optional[Any] = None,
    ) -> None:
        cleaned_base = (base_url or "").strip().rstrip("/")
        parsed_base = urlparse(cleaned_base)
        if parsed_base.scheme.lower() not in {"http", "https"} or not parsed_base.netloc:
            raise FailClosedAdapterError(
                f"Invalid base_url for KimiPlatformApiAdapter: expected http(s)://host URL",
                reason_code="invalid_base_url",
                adapter=self.adapter_name,
            )
        if parsed_base.username is not None or parsed_base.password is not None:
            raise FailClosedAdapterError(
                "Refusing base_url with embedded credentials for KimiPlatformApiAdapter",
                reason_code="invalid_base_url",
                adapter=self.adapter_name,
            )
        if _FORBIDDEN_CODING_HOST_RE.search(cleaned_base):
            raise FailClosedAdapterError(
                f"Refusing to point KimiPlatformApiAdapter at subscription coding endpoint '{cleaned_base}'; "
                "use KimiCodeCliAdapter for Kimi Code subscriptions or https://api.moonshot.ai/v1 for Open Platform.",
                reason_code="forbidden_subscription_endpoint",
                adapter=self.adapter_name,
            )
        self._credential_store = credential_store
        if api_key is not None:
            resolved_key: Optional[str] = api_key.strip() or None
        else:
            store = credential_store if credential_store is not None else CredentialStore()
            raw_store_key = store.get_key("MOONSHOT_API_KEY")
            resolved_key = raw_store_key.strip() if isinstance(raw_store_key, str) and raw_store_key.strip() else None
        if resolved_key and resolved_key.startswith("sk-kimi-"):
            raise FailClosedAdapterError(
                "Detected Kimi Code subscription key ('sk-kimi-...') passed to KimiPlatformApiAdapter; "
                "Open Platform requires a separate MOONSHOT_API_KEY.",
                reason_code="mismatched_subscription_key",
                adapter=self.adapter_name,
            )
        self.base_url = cleaned_base
        self._api_key = resolved_key
        if resolved_key:
            register_runtime_secret(resolved_key)
        self.default_reasoning_effort = default_reasoning_effort.strip().lower()
        self._client = client
        self._owns_client = client is None

    def close(self) -> None:
        """Close the owned underlying HTTP client if one was created lazily."""
        if self._owns_client and self._client is not None:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self._client = None

    def __enter__(self) -> "KimiPlatformApiAdapter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def infer_family(self, model_slug: str) -> ModelFamily:
        self.validate_model_slug(model_slug)
        return ModelFamily.KIMI

    def validate_model_slug(self, model_slug: str) -> str:
        slug = (model_slug or "").strip()
        if slug not in KIMI_PLATFORM_ALLOWED_MODELS:
            raise FailClosedAdapterError(
                f"Model '{model_slug}' is not in the verified Kimi Open Platform K3 allowlist "
                f"({sorted(KIMI_PLATFORM_ALLOWED_MODELS)}); deprecated K2 and subscription IDs are forbidden.",
                reason_code="model_allowlist_violation",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )
        return slug

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"}:
            raise FailClosedAdapterError(
                "Offline mode active (NO_NETWORK=1): refusing live Kimi Open Platform API call",
                reason_code="no_network_blocked",
                adapter=self.adapter_name,
            )
        if not self._api_key:
            raise FailClosedAdapterError(
                "MOONSHOT_API_KEY is required for KimiPlatformApiAdapter",
                reason_code="missing_api_key",
                adapter=self.adapter_name,
            )
        import openai  # lazy import so tests without network/openai init stay light

        self._client = openai.OpenAI(api_key=self._api_key, base_url=self.base_url)
        self._owns_client = True
        return self._client

    def build_payload(self, request: ModelRequest) -> dict[str, Any]:
        """Build K3-compliant Open Platform streaming request payload.

        Explicitly omits unsupported `thinking` and fixed sampling parameters
        (`temperature`, `top_p`, `n`, `presence_penalty`, `frequency_penalty`).
        """
        model_slug = self.validate_model_slug(request.model_slug)
        effort = (request.effort or self.default_reasoning_effort).strip().lower()
        if effort not in KIMI_PLATFORM_EFFORT_LEVELS:
            raise FailClosedAdapterError(
                f"Invalid Kimi Open Platform reasoning_effort '{effort}'; "
                f"expected one of {sorted(KIMI_PLATFORM_EFFORT_LEVELS)}",
                reason_code="invalid_reasoning_effort",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

        if request.messages is not None:
            messages = [dict(m) for m in request.messages]
            if request.system_prompt and request.system_prompt.strip():
                has_same_system = (
                    bool(messages)
                    and str(messages[0].get("role") or "").strip().lower() == "system"
                    and str(messages[0].get("content") or "").strip() == request.system_prompt.strip()
                )
                if not has_same_system:
                    messages.insert(0, {"role": "system", "content": request.system_prompt})
            if not messages:
                raise FailClosedAdapterError(
                    "Empty messages list passed to KimiPlatformApiAdapter",
                    reason_code="empty_prompt",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )
        else:
            if not (request.prompt or "").strip():
                raise FailClosedAdapterError(
                    "Empty prompt passed to KimiPlatformApiAdapter",
                    reason_code="empty_prompt",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )
            messages = []
            if request.system_prompt:
                messages.append({"role": "system", "content": request.system_prompt})
            messages.append({"role": "user", "content": request.prompt})

        payload: dict[str, Any] = {
            "model": model_slug,
            "messages": messages,
            "reasoning_effort": effort,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": request.max_completion_tokens,
        }
        if request.json_schema is not None:
            payload["response_format"] = _build_response_format(request.json_schema)

        forbidden_present = FORBIDDEN_K3_PARAMS.intersection(payload.keys())
        if forbidden_present:  # pragma: no cover - defensive guard
            raise FailClosedAdapterError(
                f"Forbidden K3 parameters present in Open Platform payload: {sorted(forbidden_present)}",
                reason_code="forbidden_k3_param",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )
        return payload

    def invoke(self, request: ModelRequest) -> ModelResponse:
        """Execute one streaming Kimi Open Platform K3 chat completion call."""
        payload = self.build_payload(request)
        model_slug = payload["model"]

        if request.enforce_packet_cap_bytes is not None:
            size_bytes = len(json.dumps(payload["messages"], ensure_ascii=False).encode("utf-8"))
            if size_bytes > request.enforce_packet_cap_bytes:
                raise FailClosedAdapterError(
                    f"Messages payload ({size_bytes} bytes) exceeds packet cap {request.enforce_packet_cap_bytes} bytes",
                    reason_code="packet_cap_exceeded",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )

        client = self._get_client()
        t0 = time.monotonic()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage = TokenUsage(num_turns=1)
        finish_reason: Optional[str] = None
        stream: Any = None
        try:
            stream = client.chat.completions.create(**payload, timeout=request.timeout_s)

            for chunk in stream:
                choices = _attr_or_key(chunk, "choices") or []
                for choice in choices:
                    fr = _attr_or_key(choice, "finish_reason")
                    if isinstance(fr, str) and fr.strip():
                        finish_reason = fr.strip().lower()
                    delta = _attr_or_key(choice, "delta")
                    if delta is None:
                        continue
                    c_piece = _attr_or_key(delta, "content")
                    if isinstance(c_piece, str):
                        content_parts.append(c_piece)
                    r_piece = _attr_or_key(delta, "reasoning_content")
                    if isinstance(r_piece, str):
                        reasoning_parts.append(r_piece)

                chunk_usage = _attr_or_key(chunk, "usage")
                if chunk_usage is not None:
                    def _usage_int(obj: Any, key: str) -> int:
                        val = _attr_or_key(obj, key, 0)
                        if val is None or isinstance(val, bool):
                            return 0
                        try:
                            fval = float(val)
                            return max(0, int(fval)) if math.isfinite(fval) else 0
                        except (TypeError, ValueError):
                            return 0

                    inp = _usage_int(chunk_usage, "prompt_tokens")
                    out = _usage_int(chunk_usage, "completion_tokens")
                    raw_total = _usage_int(chunk_usage, "total_tokens")
                    total = raw_total if raw_total > 0 else (inp + out)
                    comp_details = _attr_or_key(chunk_usage, "completion_tokens_details")
                    prompt_details = _attr_or_key(chunk_usage, "prompt_tokens_details")
                    think = _usage_int(comp_details, "reasoning_tokens") if comp_details else 0
                    cache = _usage_int(prompt_details, "cached_tokens") if prompt_details else 0
                    usage = TokenUsage(
                        input_tokens=inp,
                        output_tokens=out,
                        thinking_tokens=think,
                        cache_read_tokens=cache,
                        total_tokens=total,
                        num_turns=1,
                    )
        except AdapterError:
            raise
        except Exception as exc:
            if _is_timeout_exception(exc):
                return ModelResponse(
                    text="".join(content_parts).strip(),
                    reasoning_content="".join(reasoning_parts).strip() or None,
                    model_family=ModelFamily.KIMI,
                    model_slug=model_slug,
                    adapter=self.adapter_name,
                    status="TIMEOUT",
                    usage=usage,
                    duration_seconds=max(0.0, time.monotonic() - t0),
                    raw_metadata={
                        "base_url": self.base_url,
                        "stream": True,
                        "timeout_expired": True,
                        "timeout_s": request.timeout_s,
                        "error": redact_text(str(exc))[:500],
                    },
                )
            raise classify_platform_error(exc, model_slug=model_slug) from exc
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        elapsed = max(0.0, time.monotonic() - t0)
        text = "".join(content_parts).strip()
        reasoning_text = "".join(reasoning_parts).strip() or None
        structured = extract_json_from_text(text) if request.json_schema is not None else None

        if finish_reason == "length":
            raise FailClosedAdapterError(
                "Kimi Open Platform response was truncated (finish_reason='length')",
                reason_code="truncated_response",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

        if not text and structured is None:
            raise FailClosedAdapterError(
                "Kimi Open Platform returned empty response content and no structured_output",
                reason_code="kimi_empty_response",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

        raw_meta: dict[str, Any] = {"base_url": self.base_url, "stream": True}
        if finish_reason:
            raw_meta["finish_reason"] = finish_reason
        return ModelResponse(
            text=text,
            structured_output=structured,
            reasoning_content=reasoning_text,
            model_family=ModelFamily.KIMI,
            model_slug=model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=usage,
            duration_seconds=elapsed,
            raw_metadata=raw_meta,
        )
