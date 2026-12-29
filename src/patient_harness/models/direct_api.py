"""Direct cloud provider HTTP API adapters (OpenAI, Anthropic, Google Gemini).

Enables Second Look to call frontier cloud models directly with standard API keys
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`) using
only `httpx` + stdlib — zero `agy` or `kimi` CLI installation required.

Security & reliability invariants:
- Strict `NO_NETWORK=1` fail-closed guard unless an explicit offline `httpx.BaseTransport`
  is injected for unit testing.
- Redirects disabled (`follow_redirects=False`) so credentials can never leak across hops.
- Gemini passes API keys strictly via `x-goog-api-key` HTTP header (NEVER query params).
- Every loaded/explicit API key is registered with `log_redactor`, scrubbed from all error
  messages and metadata via `redact_text`, and never printed or exposed in `__repr__`.
- Quota / rate-limit errors map strictly to `QuotaPauseError(policy="no_downgrade_pause")`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Literal, Mapping, Optional
from urllib.parse import quote, urlencode, urlparse, urlsplit, urlunsplit

import httpx

from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import redact_text, register_runtime_secret
from patient_harness.models.base import (
    AdapterError,
    FailClosedAdapterError,
    LLMAdapter,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    QuotaPauseError,
    TokenUsage,
    extract_json_from_text,
)

OPENAI_DIRECT_DEFAULT_BASE_URL: str = "https://api.openai.com/v1"
ANTHROPIC_DIRECT_DEFAULT_BASE_URL: str = "https://api.anthropic.com"
ANTHROPIC_API_VERSION: str = "2023-06-01"
GEMINI_DIRECT_DEFAULT_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"

DIRECT_API_ADAPTER_NAMES: tuple[str, ...] = (
    "openai_direct",
    "anthropic_direct",
    "gemini_direct",
)

DIRECT_PROVIDER_KEY_NAMES: dict[str, tuple[str, ...]] = {
    "openai_direct": ("OPENAI_API_KEY",),
    "anthropic_direct": ("ANTHROPIC_API_KEY",),
    "gemini_direct": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "kimi_platform_api": ("MOONSHOT_API_KEY",),
}

# Forward-compatible family handle: automatically uses ModelFamily.OPENAI once added to
# schemas/contracts.py, while remaining 100% Pydantic-valid against the 3-family enum today.
_OPENAI_MODEL_FAMILY: ModelFamily = getattr(ModelFamily, "OPENAI", ModelFamily.GEMINI)

_OPENAI_REASONING_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4", "gpt-5", "gpt-6")
_ANTHROPIC_KEY_HEADER: str = "x-api-key"
_GEMINI_KEY_HEADER: str = "x-goog-api-key"
_OPENAI_EFFORT_MAP: dict[str, str] = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}


def _is_no_network_active() -> bool:
    return os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"}


def _scrub_secret_text(text: str, secret: Optional[str] = None) -> str:
    """Redact all known secrets, paths, and explicitly scrub the active API key."""
    if not text:
        return ""
    extra: tuple[str, ...] = (secret,) if secret else ()
    cleaned = redact_text(text, extra_secrets=extra)
    if secret and secret in cleaned:
        cleaned = cleaned.replace(secret, "[REDACTED_SECRET]")
    return cleaned


def _normalize_base_url(raw_url: str, *, adapter_name: str) -> str:
    cleaned = (raw_url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise FailClosedAdapterError(
            f"Invalid base_url for {adapter_name}: expected http(s)://host URL",
            reason_code="invalid_base_url",
            adapter=adapter_name,
        )
    if parsed.username is not None or parsed.password is not None:
        raise FailClosedAdapterError(
            f"Refusing base_url with embedded credentials for {adapter_name}",
            reason_code="invalid_base_url",
            adapter=adapter_name,
        )
    return cleaned


def _lookup_non_secret_setting(
    name: str,
    credential_store: Optional[CredentialStore] = None,
) -> Optional[str]:
    """Read a non-secret configuration variable (e.g. OPENAI_BASE_URL) without registering it as a secret."""
    if credential_store is not None:
        try:
            val, _ = credential_store._lookup_with_source(name)  # noqa: SLF001
            if val:
                return val
        except Exception:
            pass
        return None
    raw = os.environ.get(name)
    if raw and raw.strip():
        return raw.strip()
    return None


def _parse_json_body(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _extract_reset_hint(headers: Mapping[str, str]) -> Optional[str]:
    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    for hdr in (
        "retry-after",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
        "x-ratelimit-reset",
        "anthropic-ratelimit-requests-reset",
        "anthropic-ratelimit-tokens-reset",
    ):
        val = lowered.get(hdr)
        if val:
            return val
    return None


def _load_schema_dict(json_schema: Any, *, adapter_name: str) -> dict[str, Any]:
    if isinstance(json_schema, Mapping):
        return dict(json_schema)
    if isinstance(json_schema, Path):
        loaded = json.loads(json_schema.read_text(encoding="utf-8"))
        if isinstance(loaded, Mapping):
            return dict(loaded)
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
        else:
            loaded = json.loads(json_schema)
        if isinstance(loaded, Mapping):
            return dict(loaded)
    raise FailClosedAdapterError(
        f"Unsupported json_schema type for {adapter_name}: {type(json_schema).__name__}",
        reason_code="invalid_json_schema",
        adapter=adapter_name,
    )


_OPENAI_DETECT_SLUG_RE = re.compile(r"^(?:gpt-|chatgpt-|o[134](?:$|[-._]))")


def _strip_url_query(raw_url: str) -> str:
    parsed = urlsplit(raw_url or "")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _build_openai_response_format(json_schema: Any, *, adapter_name: str) -> dict[str, Any]:
    schema_dict = _load_schema_dict(json_schema, adapter_name=adapter_name)
    if schema_dict.get("type") in {"json_schema", "json_object"}:
        return schema_dict
    raw_name = str(schema_dict.get("title") or "structured_response")
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_name).strip("_-")[:64] or "structured_response"
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "schema": schema_dict,
            "strict": True,
        },
    }


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = int(value)
        return max(0, num)
    except (TypeError, ValueError):
        return default


class _BaseDirectApiAdapter:
    """Shared offline-safe HTTP execution, secret redaction, and lifecycle base."""

    adapter_name: str = ""
    supported_families: tuple[ModelFamily, ...] = ()
    env_key_names: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str,
        credential_store: Optional[CredentialStore] = None,
        transport: Optional[httpx.BaseTransport] = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.base_url: str = _normalize_base_url(base_url, adapter_name=self.adapter_name)
        self._credential_store = credential_store
        self._transport = transport
        self._default_timeout_s = max(1.0, float(timeout_s))
        self._explicit_api_key: Optional[str] = api_key.strip() if isinstance(api_key, str) else None
        if self._explicit_api_key:
            register_runtime_secret(self._explicit_api_key)

    def _resolve_api_key(self, *, model_slug: str) -> str:
        if self._explicit_api_key is not None:
            if not self._explicit_api_key:
                raise FailClosedAdapterError(
                    f"{' or '.join(self.env_key_names)} is required for {self.adapter_name}",
                    reason_code="missing_api_key",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )
            register_runtime_secret(self._explicit_api_key)
            return self._explicit_api_key

        store = self._credential_store if self._credential_store is not None else CredentialStore()
        for key_name in self.env_key_names:
            val = store.get_key(key_name)
            if val:
                register_runtime_secret(val)
                return val

        raise FailClosedAdapterError(
            f"{' or '.join(self.env_key_names)} is required for {self.adapter_name}",
            reason_code="missing_api_key",
            adapter=self.adapter_name,
            model_slug=model_slug,
        )

    def _assert_network_allowed(self, *, model_slug: str) -> None:
        if self._transport is None and _is_no_network_active():
            raise FailClosedAdapterError(
                f"Offline mode active (NO_NETWORK=1): refusing live {self.adapter_name} API call",
                reason_code="no_network_blocked",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

    def _check_packet_cap(
        self,
        request: ModelRequest,
        serialized_input: Any,
        *,
        model_slug: str,
    ) -> None:
        if request.enforce_packet_cap_bytes is not None:
            size_bytes = len(json.dumps(serialized_input, ensure_ascii=False).encode("utf-8"))
            if size_bytes > request.enforce_packet_cap_bytes:
                raise FailClosedAdapterError(
                    f"Request payload ({size_bytes} bytes) exceeds packet cap "
                    f"{request.enforce_packet_cap_bytes} bytes",
                    reason_code="packet_cap_exceeded",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )

    def _post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_s: float,
        secret: str,
        model_slug: str,
    ) -> tuple[Optional[httpx.Response], Optional[str]]:
        """Execute one POST JSON call with `follow_redirects=False` and redacted errors."""
        effective_timeout = timeout_s if math.isfinite(timeout_s) and timeout_s > 0 else self._default_timeout_s
        try:
            with httpx.Client(
                transport=self._transport,
                timeout=effective_timeout,
                follow_redirects=False,
            ) as client:
                response = client.post(url, headers=dict(headers), json=dict(payload))
                return response, None
        except (httpx.TimeoutException, TimeoutError) as exc:
            return None, _scrub_secret_text(str(exc), secret=secret)[:500]
        except httpx.HTTPError as exc:
            safe_err = _scrub_secret_text(str(exc), secret=secret)
            raise FailClosedAdapterError(
                f"{self.adapter_name} HTTP transport error: {safe_err[:400]}",
                reason_code="network_error",
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=safe_err[:1000],
            ) from exc

    def _raise_for_redirect(
        self,
        response: httpx.Response,
        *,
        model_slug: str,
        secret: str,
    ) -> None:
        if 300 <= response.status_code < 400:
            raw_loc = response.headers.get("location", "")
            safe_loc = _scrub_secret_text(_strip_url_query(raw_loc), secret=secret) if raw_loc else ""
            raise FailClosedAdapterError(
                f"{self.adapter_name} refused HTTP {response.status_code} redirect"
                + (f" to {safe_loc}" if safe_loc else ""),
                reason_code="redirect_blocked",
                adapter=self.adapter_name,
                model_slug=model_slug,
                details={"status_code": response.status_code},
            )

    def close(self) -> None:
        """No-op close hook matching `KimiPlatformApiAdapter` context-manager contract."""

    def __enter__(self) -> "_BaseDirectApiAdapter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(adapter_name={self.adapter_name!r}, "
            f"base_url={self.base_url!r}, has_transport={self._transport is not None})"
        )


class OpenAiDirectAdapter(_BaseDirectApiAdapter):
    """Direct OpenAI (and OpenAI-compatible `/chat/completions`) HTTP API adapter."""

    adapter_name: str = "openai_direct"
    supported_families: tuple[ModelFamily, ...] = tuple(
        dict.fromkeys((_OPENAI_MODEL_FAMILY, ModelFamily.GEMINI, ModelFamily.CLAUDE, ModelFamily.KIMI))
    )
    env_key_names: tuple[str, ...] = ("OPENAI_API_KEY",)

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        credential_store: Optional[CredentialStore] = None,
        transport: Optional[httpx.BaseTransport] = None,
        timeout_s: float = 300.0,
        organization: Optional[str] = None,
    ) -> None:
        resolved_base = (
            base_url
            if base_url is not None
            else (_lookup_non_secret_setting("OPENAI_BASE_URL", credential_store) or OPENAI_DIRECT_DEFAULT_BASE_URL)
        )
        super().__init__(api_key=api_key, base_url=resolved_base, credential_store=credential_store, transport=transport, timeout_s=timeout_s)
        self._organization = organization.strip() if isinstance(organization, str) and organization.strip() else None

    def infer_family(self, model_slug: str) -> ModelFamily:
        slug = (model_slug or "").strip()
        if not slug:
            raise FailClosedAdapterError(
                "Model slug cannot be empty for OpenAiDirectAdapter",
                reason_code="invalid_model_slug",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )
        low = slug.lower()
        if low.startswith("claude-"):
            return ModelFamily.CLAUDE
        if low.startswith("kimi") or low.startswith("k3"):
            return ModelFamily.KIMI
        if low.startswith("gemini-"):
            return ModelFamily.GEMINI
        return getattr(ModelFamily, "OPENAI", ModelFamily.GEMINI)

    def build_endpoint_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def build_payload(self, request: ModelRequest) -> dict[str, Any]:
        model_slug = (request.model_slug or "").strip()
        self.infer_family(model_slug)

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
                    "Empty messages list passed to OpenAiDirectAdapter",
                    reason_code="empty_prompt",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )
        else:
            if not (request.prompt or "").strip():
                raise FailClosedAdapterError(
                    "Empty prompt passed to OpenAiDirectAdapter",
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
            "max_completion_tokens": request.max_completion_tokens,
        }
        if request.effort and model_slug.lower().startswith(_OPENAI_REASONING_PREFIXES):
            mapped = _OPENAI_EFFORT_MAP.get(request.effort.strip().lower())
            if mapped:
                payload["reasoning_effort"] = mapped
        if request.json_schema is not None:
            payload["response_format"] = _build_openai_response_format(
                request.json_schema, adapter_name=self.adapter_name
            )
        return payload

    def _raise_for_http_error(
        self,
        response: httpx.Response,
        *,
        model_slug: str,
        secret: str,
    ) -> None:
        status = response.status_code
        body = _parse_json_body(response)
        err_type = ""
        err_code = ""
        raw_msg = response.text or f"HTTP {status}"
        if isinstance(body, Mapping):
            inner = body.get("error") if isinstance(body.get("error"), Mapping) else body
            err_type = str(inner.get("type") or "")
            err_code = str(inner.get("code") or "")
            if inner.get("message"):
                raw_msg = str(inner.get("message"))

        safe_msg = _scrub_secret_text(raw_msg, secret=secret)
        safe_type = _scrub_secret_text(err_type, secret=secret)
        safe_code = _scrub_secret_text(err_code, secret=secret)
        combined_l = f"{safe_type} {safe_code} {safe_msg}".lower()
        reset_hint = _extract_reset_hint(response.headers)

        if (
            status == 429
            or safe_code.lower() in {"insufficient_quota", "rate_limit_exceeded"}
            or safe_type.lower() in {"insufficient_quota", "rate_limit_exceeded", "tokens", "requests"}
            or "insufficient_quota" in combined_l
            or "rate_limit_exceeded" in combined_l
            or "exceeded your current quota" in combined_l
        ):
            raise QuotaPauseError(
                f"OpenAI Direct API quota/rate limit reached for '{model_slug}' (HTTP {status}): {safe_msg[:400]}",
                policy="no_downgrade_pause",
                window="quota" if "quota" in combined_l else "rate_limit",
                reset_time=_scrub_secret_text(reset_hint, secret=secret) if reset_hint else None,
                guidance="Wait for OpenAI quota/rate-limit reset or top up billing; do not downgrade models (no_downgrade_pause).",
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=safe_msg[:1000],
                details={"status_code": status, "error_type": safe_type, "error_code": safe_code},
            )

        reason = (safe_code or safe_type or f"openai_http_{status}").strip().lower()
        raise FailClosedAdapterError(
            f"OpenAI Direct API error (HTTP {status}, code={reason}): {safe_msg[:400]}",
            reason_code=reason,
            adapter=self.adapter_name,
            model_slug=model_slug,
            raw_error=safe_msg[:1000],
            details={"status_code": status},
        )

    def invoke(self, request: ModelRequest) -> ModelResponse:
        payload = self.build_payload(request)
        model_slug = str(payload["model"])
        family = self.infer_family(model_slug)
        self._check_packet_cap(request, payload["messages"], model_slug=model_slug)
        self._assert_network_allowed(model_slug=model_slug)
        token = self._resolve_api_key(model_slug=model_slug)

        headers: dict[str, str] = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "second-look/0.1 (openai-direct)",
        }
        if self._organization:
            headers["OpenAI-Organization"] = self._organization

        t0 = time.monotonic()
        response, timeout_err = self._post_json(
            self.build_endpoint_url(),
            headers=headers,
            payload=payload,
            timeout_s=request.timeout_s,
            secret=token,
            model_slug=model_slug,
        )
        elapsed = max(0.0, time.monotonic() - t0)
        if timeout_err is not None or response is None:
            return ModelResponse(
                text="",
                model_family=family,
                model_slug=model_slug,
                adapter=self.adapter_name,
                status="TIMEOUT",
                usage=TokenUsage(num_turns=1),
                duration_seconds=elapsed,
                raw_metadata={
                    "provider": "openai",
                    "base_url": self.base_url,
                    "timeout_expired": True,
                    "timeout_s": request.timeout_s,
                    "error": timeout_err or "timeout",
                },
            )

        self._raise_for_redirect(response, model_slug=model_slug, secret=token)
        if response.status_code >= 400:
            self._raise_for_http_error(response, model_slug=model_slug, secret=token)

        data = _parse_json_body(response)
        if not isinstance(data, Mapping):
            raise FailClosedAdapterError(
                "OpenAI Direct API returned non-JSON response body",
                reason_code="invalid_json_response",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

        choices = data.get("choices")
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: Optional[str] = None
        if isinstance(choices, list) and choices:
            first = choices[0] if isinstance(choices[0], Mapping) else {}
            raw_fr = first.get("finish_reason")
            if isinstance(raw_fr, str) and raw_fr.strip():
                finish_reason = raw_fr.strip().lower()
            message = first.get("message") if isinstance(first.get("message"), Mapping) else {}
            raw_content = message.get("content")
            if isinstance(raw_content, str):
                content_parts.append(raw_content)
            elif isinstance(raw_content, list):
                for part in raw_content:
                    if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                        content_parts.append(part["text"])
            raw_reasoning = message.get("reasoning_content")
            if isinstance(raw_reasoning, str) and raw_reasoning.strip():
                reasoning_parts.append(raw_reasoning)

        usage_raw = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        inp = _safe_int(usage_raw.get("prompt_tokens"))
        out = _safe_int(usage_raw.get("completion_tokens"))
        total = _safe_int(usage_raw.get("total_tokens"), default=inp + out)
        comp_details = (
            usage_raw.get("completion_tokens_details")
            if isinstance(usage_raw.get("completion_tokens_details"), Mapping)
            else {}
        )
        prompt_details = (
            usage_raw.get("prompt_tokens_details")
            if isinstance(usage_raw.get("prompt_tokens_details"), Mapping)
            else {}
        )
        usage = TokenUsage(
            input_tokens=inp,
            output_tokens=out,
            thinking_tokens=_safe_int(comp_details.get("reasoning_tokens")),
            cache_read_tokens=_safe_int(prompt_details.get("cached_tokens")),
            total_tokens=total,
            num_turns=1,
        )

        text = "".join(content_parts).strip()
        reasoning_text = "".join(reasoning_parts).strip() or None
        structured = extract_json_from_text(text) if request.json_schema is not None else None
        if finish_reason == "length":
            raise FailClosedAdapterError(
                "OpenAI Direct API response was truncated (finish_reason='length')",
                reason_code="truncated_response",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )
        if not text and structured is None:
            raise FailClosedAdapterError(
                "OpenAI Direct API returned empty response content",
                reason_code="openai_empty_response",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

        raw_meta: dict[str, Any] = {
            "provider": "openai",
            "base_url": self.base_url,
            "response_id": data.get("id"),
        }
        if finish_reason:
            raw_meta["finish_reason"] = finish_reason
        return ModelResponse(
            text=text,
            structured_output=structured,
            reasoning_content=reasoning_text,
            model_family=family,
            model_slug=model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=usage,
            duration_seconds=elapsed,
            raw_metadata=raw_meta,
        )


class AnthropicDirectAdapter(_BaseDirectApiAdapter):
    """Direct Anthropic Messages API adapter (`https://api.anthropic.com/v1/messages`)."""

    adapter_name: str = "anthropic_direct"
    supported_families: tuple[ModelFamily, ...] = (ModelFamily.CLAUDE,)
    env_key_names: tuple[str, ...] = ("ANTHROPIC_API_KEY",)

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str = ANTHROPIC_DIRECT_DEFAULT_BASE_URL,
        anthropic_version: str = ANTHROPIC_API_VERSION,
        credential_store: Optional[CredentialStore] = None,
        transport: Optional[httpx.BaseTransport] = None,
        timeout_s: float = 300.0,
        max_tokens_cap: int = 64_000,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, credential_store=credential_store, transport=transport, timeout_s=timeout_s)
        self.anthropic_version = (anthropic_version or ANTHROPIC_API_VERSION).strip()
        self.max_tokens_cap = max(1, int(max_tokens_cap))

    def infer_family(self, model_slug: str) -> ModelFamily:
        slug = (model_slug or "").strip().lower()
        if not slug.startswith("claude-"):
            raise FailClosedAdapterError(
                f"Model '{model_slug}' is not a valid Claude model slug for AnthropicDirectAdapter "
                "(expected prefix 'claude-')",
                reason_code="invalid_model_slug",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )
        return ModelFamily.CLAUDE

    def build_endpoint_url(self) -> str:
        if self.base_url.endswith("/v1/messages"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/messages"
        return f"{self.base_url}/v1/messages"

    def build_payload(self, request: ModelRequest) -> dict[str, Any]:
        model_slug = (request.model_slug or "").strip()
        self.infer_family(model_slug)

        system_parts: list[str] = []
        if request.system_prompt and request.system_prompt.strip():
            system_parts.append(request.system_prompt.strip())

        messages: list[dict[str, Any]] = []
        if request.messages is not None:
            for msg in request.messages:
                role = str(msg.get("role") or "user").strip().lower()
                content = msg.get("content", "")
                if role == "system":
                    if isinstance(content, str) and content.strip():
                        system_parts.append(content.strip())
                else:
                    anth_role = "assistant" if role == "assistant" else "user"
                    messages.append({"role": anth_role, "content": content})
        else:
            if not (request.prompt or "").strip():
                raise FailClosedAdapterError(
                    "Empty prompt passed to AnthropicDirectAdapter",
                    reason_code="empty_prompt",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )
            messages.append({"role": "user", "content": request.prompt})

        if not messages:
            raise FailClosedAdapterError(
                "No user/assistant messages provided to AnthropicDirectAdapter",
                reason_code="empty_prompt",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

        if request.json_schema is not None:
            schema_dict = _load_schema_dict(request.json_schema, adapter_name=self.adapter_name)
            system_parts.append(
                "Return ONLY valid JSON matching this schema:\n"
                + json.dumps(schema_dict, ensure_ascii=False)
            )

        payload: dict[str, Any] = {
            "model": model_slug,
            "max_tokens": min(request.max_completion_tokens, self.max_tokens_cap),
            "messages": messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        return payload

    def _raise_for_http_error(
        self,
        response: httpx.Response,
        *,
        model_slug: str,
        secret: str,
    ) -> None:
        status = response.status_code
        body = _parse_json_body(response)
        err_type = ""
        raw_msg = response.text or f"HTTP {status}"
        if isinstance(body, Mapping):
            inner = body.get("error") if isinstance(body.get("error"), Mapping) else body
            err_type = str(inner.get("type") or "")
            if inner.get("message"):
                raw_msg = str(inner.get("message"))

        safe_msg = _scrub_secret_text(raw_msg, secret=secret)
        safe_type = _scrub_secret_text(err_type, secret=secret)
        combined_l = f"{safe_type} {safe_msg}".lower()
        reset_hint = _extract_reset_hint(response.headers)

        if (
            status in {429, 529}
            or safe_type.lower() in {"rate_limit_error", "overloaded_error"}
            or "overloaded_error" in combined_l
            or "rate_limit_error" in combined_l
            or "credit balance is too low" in combined_l
        ):
            raise QuotaPauseError(
                f"Anthropic Direct API quota/overload reached for '{model_slug}' (HTTP {status}): {safe_msg[:400]}",
                policy="no_downgrade_pause",
                window="overloaded" if (status == 529 or "overloaded" in combined_l) else "rate_limit",
                reset_time=_scrub_secret_text(reset_hint, secret=secret) if reset_hint else None,
                guidance="Pause until Anthropic rate limit or capacity resets; do not downgrade models (no_downgrade_pause).",
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=safe_msg[:1000],
                details={"status_code": status, "error_type": safe_type},
            )

        reason = (safe_type or f"anthropic_http_{status}").strip().lower()
        raise FailClosedAdapterError(
            f"Anthropic Direct API error (HTTP {status}, type={reason}): {safe_msg[:400]}",
            reason_code=reason,
            adapter=self.adapter_name,
            model_slug=model_slug,
            raw_error=safe_msg[:1000],
            details={"status_code": status},
        )

    def invoke(self, request: ModelRequest) -> ModelResponse:
        payload = self.build_payload(request)
        model_slug = str(payload["model"])
        cap_obj = (
            {"system": payload["system"], "messages": payload["messages"]}
            if "system" in payload
            else payload["messages"]
        )
        self._check_packet_cap(request, cap_obj, model_slug=model_slug)
        self._assert_network_allowed(model_slug=model_slug)
        token = self._resolve_api_key(model_slug=model_slug)

        headers: dict[str, str] = {
            _ANTHROPIC_KEY_HEADER: token,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
            "user-agent": "second-look/0.1 (anthropic-direct)",
        }

        t0 = time.monotonic()
        response, timeout_err = self._post_json(
            self.build_endpoint_url(),
            headers=headers,
            payload=payload,
            timeout_s=request.timeout_s,
            secret=token,
            model_slug=model_slug,
        )
        elapsed = max(0.0, time.monotonic() - t0)
        if timeout_err is not None or response is None:
            return ModelResponse(
                text="",
                model_family=ModelFamily.CLAUDE,
                model_slug=model_slug,
                adapter=self.adapter_name,
                status="TIMEOUT",
                usage=TokenUsage(num_turns=1),
                duration_seconds=elapsed,
                raw_metadata={
                    "provider": "anthropic",
                    "base_url": self.base_url,
                    "timeout_expired": True,
                    "timeout_s": request.timeout_s,
                    "error": timeout_err or "timeout",
                },
            )

        self._raise_for_redirect(response, model_slug=model_slug, secret=token)
        if response.status_code >= 400:
            self._raise_for_http_error(response, model_slug=model_slug, secret=token)

        data = _parse_json_body(response)
        if not isinstance(data, Mapping):
            raise FailClosedAdapterError(
                "Anthropic Direct API returned non-JSON response body",
                reason_code="invalid_json_response",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        blocks = data.get("content")
        if isinstance(blocks, list):
            for block in blocks:
                if not isinstance(block, Mapping):
                    continue
                btype = str(block.get("type") or "").lower()
                if btype == "text" and isinstance(block.get("text"), str):
                    content_parts.append(block["text"])
                elif btype == "thinking" and isinstance(block.get("thinking"), str):
                    reasoning_parts.append(block["thinking"])

        usage_raw = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        inp = _safe_int(usage_raw.get("input_tokens"))
        out = _safe_int(usage_raw.get("output_tokens"))
        cache_read = _safe_int(usage_raw.get("cache_read_input_tokens"))
        usage = TokenUsage(
            input_tokens=inp,
            output_tokens=out,
            thinking_tokens=0,
            cache_read_tokens=cache_read,
            total_tokens=inp + out,
            num_turns=1,
        )

        text = "".join(content_parts).strip()
        reasoning_text = "".join(reasoning_parts).strip() or None
        structured = extract_json_from_text(text) if request.json_schema is not None else None
        stop_reason = str(data.get("stop_reason") or "").strip().lower() or None
        if stop_reason == "max_tokens":
            raise FailClosedAdapterError(
                "Anthropic Direct API response was truncated (stop_reason='max_tokens')",
                reason_code="truncated_response",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )
        if not text and structured is None:
            raise FailClosedAdapterError(
                "Anthropic Direct API returned empty response content",
                reason_code="anthropic_empty_response",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )

        raw_meta = {
            "provider": "anthropic",
            "base_url": self.base_url,
            "anthropic_version": self.anthropic_version,
            "response_id": data.get("id"),
        }
        if stop_reason:
            raw_meta["stop_reason"] = stop_reason
        return ModelResponse(
            text=text,
            structured_output=structured,
            reasoning_content=reasoning_text,
            model_family=ModelFamily.CLAUDE,
            model_slug=model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=usage,
            duration_seconds=elapsed,
            raw_metadata=raw_meta,
        )


class GeminiDirectAdapter(_BaseDirectApiAdapter):
    """Direct Google Gemini Generative Language API adapter (`x-goog-api-key` header only)."""

    adapter_name: str = "gemini_direct"
    supported_families: tuple[ModelFamily, ...] = (ModelFamily.GEMINI,)
    env_key_names: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str = GEMINI_DIRECT_DEFAULT_BASE_URL,
        credential_store: Optional[CredentialStore] = None,
        transport: Optional[httpx.BaseTransport] = None,
        timeout_s: float = 300.0,
        max_output_tokens_cap: int = 65_536,
    ) -> None:
        super().__init__(api_key=api_key, base_url=base_url, credential_store=credential_store, transport=transport, timeout_s=timeout_s)
        self.max_output_tokens_cap = max(1, int(max_output_tokens_cap))

    def _clean_model_slug(self, model_slug: str) -> str:
        slug = (model_slug or "").strip()
        if slug.lower().startswith("models/"):
            slug = slug[len("models/") :].strip()
        return slug

    def infer_family(self, model_slug: str) -> ModelFamily:
        slug = self._clean_model_slug(model_slug).lower()
        if not slug.startswith("gemini-"):
            raise FailClosedAdapterError(
                f"Model '{model_slug}' is not a valid Gemini model slug for GeminiDirectAdapter "
                "(expected prefix 'gemini-')",
                reason_code="invalid_model_slug",
                adapter=self.adapter_name,
                model_slug=model_slug,
            )
        return ModelFamily.GEMINI

    def build_endpoint_url(self, model_slug: str) -> str:
        """Build `.../models/{model}:generateContent` with ZERO query parameters."""
        clean_slug = self._clean_model_slug(model_slug)
        self.infer_family(clean_slug)
        encoded_model = quote(clean_slug, safe=".-_")
        return f"{self.base_url}/models/{encoded_model}:generateContent"

    def build_payload(self, request: ModelRequest) -> dict[str, Any]:
        clean_slug = self._clean_model_slug(request.model_slug)
        self.infer_family(clean_slug)

        system_parts: list[str] = []
        if request.system_prompt and request.system_prompt.strip():
            system_parts.append(request.system_prompt.strip())

        contents: list[dict[str, Any]] = []
        if request.messages is not None:
            for msg in request.messages:
                role = str(msg.get("role") or "user").strip().lower()
                content = msg.get("content", "")
                text_val = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                if role == "system":
                    if text_val.strip():
                        system_parts.append(text_val.strip())
                else:
                    gem_role = "model" if role in {"assistant", "model"} else "user"
                    contents.append({"role": gem_role, "parts": [{"text": text_val}]})
        else:
            if not (request.prompt or "").strip():
                raise FailClosedAdapterError(
                    "Empty prompt passed to GeminiDirectAdapter",
                    reason_code="empty_prompt",
                    adapter=self.adapter_name,
                    model_slug=clean_slug,
                )
            contents.append({"role": "user", "parts": [{"text": request.prompt}]})

        if not contents:
            raise FailClosedAdapterError(
                "No user/model contents provided to GeminiDirectAdapter",
                reason_code="empty_prompt",
                adapter=self.adapter_name,
                model_slug=clean_slug,
            )

        generation_config: dict[str, Any] = {
            "maxOutputTokens": min(request.max_completion_tokens, self.max_output_tokens_cap),
        }
        if request.json_schema is not None:
            generation_config["responseMimeType"] = "application/json"
            schema_dict = _load_schema_dict(request.json_schema, adapter_name=self.adapter_name)
            system_parts.append(
                "Return ONLY valid JSON matching this schema:\n"
                + json.dumps(schema_dict, ensure_ascii=False)
            )

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    def _raise_for_http_error(
        self,
        response: httpx.Response,
        *,
        model_slug: str,
        secret: str,
    ) -> None:
        status = response.status_code
        body = _parse_json_body(response)
        err_status = ""
        raw_msg = response.text or f"HTTP {status}"
        if isinstance(body, Mapping):
            inner = body.get("error") if isinstance(body.get("error"), Mapping) else body
            err_status = str(inner.get("status") or "")
            if inner.get("message"):
                raw_msg = str(inner.get("message"))

        safe_msg = _scrub_secret_text(raw_msg, secret=secret)
        safe_status = _scrub_secret_text(err_status, secret=secret)
        combined_l = f"{safe_status} {safe_msg}".lower()
        reset_hint = _extract_reset_hint(response.headers)

        if (
            status == 429
            or safe_status.upper() == "RESOURCE_EXHAUSTED"
            or "resource_exhausted" in combined_l
            or "quota exceeded" in combined_l
            or "rate limit" in combined_l
        ):
            raise QuotaPauseError(
                f"Gemini Direct API quota exhausted for '{model_slug}' (HTTP {status}): {safe_msg[:400]}",
                policy="no_downgrade_pause",
                window="resource_exhausted",
                reset_time=_scrub_secret_text(reset_hint, secret=secret) if reset_hint else None,
                guidance="Pause until Gemini API quota resets; do not downgrade models (no_downgrade_pause).",
                adapter=self.adapter_name,
                model_slug=model_slug,
                raw_error=safe_msg[:1000],
                details={"status_code": status, "error_status": safe_status},
            )

        reason = (safe_status or f"gemini_http_{status}").strip().lower()
        raise FailClosedAdapterError(
            f"Gemini Direct API error (HTTP {status}, status={reason}): {safe_msg[:400]}",
            reason_code=reason,
            adapter=self.adapter_name,
            model_slug=model_slug,
            raw_error=safe_msg[:1000],
            details={"status_code": status},
        )

    def invoke(self, request: ModelRequest) -> ModelResponse:
        clean_slug = self._clean_model_slug(request.model_slug)
        payload = self.build_payload(request)
        endpoint_url = self.build_endpoint_url(clean_slug)
        cap_obj = (
            {"systemInstruction": payload["systemInstruction"], "contents": payload["contents"]}
            if "systemInstruction" in payload
            else payload["contents"]
        )
        self._check_packet_cap(request, cap_obj, model_slug=clean_slug)
        self._assert_network_allowed(model_slug=clean_slug)
        token = self._resolve_api_key(model_slug=clean_slug)

        # Pass Gemini key STRICTLY via header (never URL query parameter).
        headers: dict[str, str] = {
            _GEMINI_KEY_HEADER: token,
            "content-type": "application/json",
            "user-agent": "second-look/0.1 (gemini-direct)",
        }

        t0 = time.monotonic()
        response, timeout_err = self._post_json(
            endpoint_url,
            headers=headers,
            payload=payload,
            timeout_s=request.timeout_s,
            secret=token,
            model_slug=clean_slug,
        )
        elapsed = max(0.0, time.monotonic() - t0)
        if timeout_err is not None or response is None:
            return ModelResponse(
                text="",
                model_family=ModelFamily.GEMINI,
                model_slug=clean_slug,
                adapter=self.adapter_name,
                status="TIMEOUT",
                usage=TokenUsage(num_turns=1),
                duration_seconds=elapsed,
                raw_metadata={
                    "provider": "gemini",
                    "base_url": self.base_url,
                    "timeout_expired": True,
                    "timeout_s": request.timeout_s,
                    "error": timeout_err or "timeout",
                },
            )

        self._raise_for_redirect(response, model_slug=clean_slug, secret=token)
        if response.status_code >= 400:
            self._raise_for_http_error(response, model_slug=clean_slug, secret=token)

        data = _parse_json_body(response)
        if not isinstance(data, Mapping):
            raise FailClosedAdapterError(
                "Gemini Direct API returned non-JSON response body",
                reason_code="invalid_json_response",
                adapter=self.adapter_name,
                model_slug=clean_slug,
            )

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: Optional[str] = None
        candidates = data.get("candidates")
        if isinstance(candidates, list) and candidates:
            first = candidates[0] if isinstance(candidates[0], Mapping) else {}
            raw_fr = first.get("finishReason")
            if isinstance(raw_fr, str) and raw_fr.strip():
                finish_reason = raw_fr.strip().upper()
            content_obj = first.get("content") if isinstance(first.get("content"), Mapping) else {}
            parts = content_obj.get("parts") if isinstance(content_obj.get("parts"), list) else []
            for part in parts:
                if not isinstance(part, Mapping):
                    continue
                txt = part.get("text")
                if not isinstance(txt, str):
                    continue
                if part.get("thought") is True:
                    reasoning_parts.append(txt)
                else:
                    content_parts.append(txt)

        usage_raw = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), Mapping) else {}
        inp = _safe_int(usage_raw.get("promptTokenCount"))
        out = _safe_int(usage_raw.get("candidatesTokenCount"))
        think = _safe_int(usage_raw.get("thoughtsTokenCount"))
        cache = _safe_int(usage_raw.get("cachedContentTokenCount"))
        total = _safe_int(usage_raw.get("totalTokenCount"), default=inp + out + think)
        usage = TokenUsage(
            input_tokens=inp,
            output_tokens=out,
            thinking_tokens=think,
            cache_read_tokens=cache,
            total_tokens=total,
            num_turns=1,
        )

        text = "".join(content_parts).strip()
        reasoning_text = "".join(reasoning_parts).strip() or None
        structured = extract_json_from_text(text) if request.json_schema is not None else None
        if finish_reason == "MAX_TOKENS":
            raise FailClosedAdapterError(
                "Gemini Direct API response was truncated (finishReason='MAX_TOKENS')",
                reason_code="truncated_response",
                adapter=self.adapter_name,
                model_slug=clean_slug,
            )
        if not text and structured is None:
            raise FailClosedAdapterError(
                "Gemini Direct API returned empty response content",
                reason_code="gemini_empty_response",
                adapter=self.adapter_name,
                model_slug=clean_slug,
            )

        raw_meta = {
            "provider": "gemini",
            "base_url": self.base_url,
            "model_version": data.get("modelVersion"),
        }
        if finish_reason:
            raw_meta["finish_reason"] = finish_reason
        return ModelResponse(
            text=text,
            structured_output=structured,
            reasoning_content=reasoning_text,
            model_family=ModelFamily.GEMINI,
            model_slug=clean_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=usage,
            duration_seconds=elapsed,
            raw_metadata=raw_meta,
        )


def detect_direct_api_adapter_for_model(
    model_slug: str,
    *,
    credential_store: Optional[CredentialStore] = None,
) -> Optional[str]:
    """Resolve the direct API adapter name for ``model_slug`` based on prefix & key presence.

    Returns one of ``"gemini_direct"``, ``"anthropic_direct"``, ``"openai_direct"``,
    ``"kimi_platform_api"``, or ``None`` if no matching provider key is available.
    NEVER returns raw API key values.
    """
    slug = (model_slug or "").strip().lower()
    if not slug:
        return None
    if slug.startswith("models/"):
        slug = slug[len("models/") :].strip()

    store = credential_store if credential_store is not None else CredentialStore()

    def _has_any_key(*names: str) -> bool:
        return any(bool(store.get_key(name)) for name in names)

    if slug.startswith("gemini"):
        return "gemini_direct" if _has_any_key("GEMINI_API_KEY", "GOOGLE_API_KEY") else None
    if slug.startswith("claude"):
        return "anthropic_direct" if _has_any_key("ANTHROPIC_API_KEY") else None
    if _OPENAI_DETECT_SLUG_RE.match(slug):
        return "openai_direct" if _has_any_key("OPENAI_API_KEY") else None
    if slug.startswith(("kimi", "k3", "moonshot")):
        return "kimi_platform_api" if _has_any_key("MOONSHOT_API_KEY") else None

    # Allow custom OpenAI-compatible model slugs when both OPENAI_API_KEY & OPENAI_BASE_URL are set.
    if _has_any_key("OPENAI_API_KEY") and _lookup_non_secret_setting("OPENAI_BASE_URL", store):
        return "openai_direct"
    return None


def create_direct_api_adapter(
    adapter_name: str,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    credential_store: Optional[CredentialStore] = None,
    transport: Optional[httpx.BaseTransport] = None,
) -> LLMAdapter:
    """Instantiate one of the direct cloud API adapters by canonical adapter name."""
    norm = (adapter_name or "").strip().lower()
    if norm == "openai_direct":
        return OpenAiDirectAdapter(api_key=api_key, base_url=base_url, credential_store=credential_store, transport=transport)
    if norm == "anthropic_direct":
        kwargs: dict[str, Any] = {
            "credential_store": credential_store,
            "transport": transport,
        }
        if base_url is not None:
            kwargs["base_url"] = base_url
        return AnthropicDirectAdapter(api_key=api_key, **kwargs)
    if norm == "gemini_direct":
        kwargs = {
            "credential_store": credential_store,
            "transport": transport,
        }
        if base_url is not None:
            kwargs["base_url"] = base_url
        return GeminiDirectAdapter(api_key=api_key, **kwargs)
    raise FailClosedAdapterError(
        f"Unknown direct API adapter '{adapter_name}'; expected one of {DIRECT_API_ADAPTER_NAMES}",
        reason_code="unknown_direct_adapter",
        adapter=norm,
    )


def get_direct_api_key_availability(
    *,
    credential_store: Optional[CredentialStore] = None,
) -> dict[str, Literal["FOUND", "MISSING"]]:
    """Return safe FOUND/MISSING presence for direct LLM provider API keys (NEVER raw values)."""
    store = credential_store if credential_store is not None else CredentialStore()
    key_names = (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "MOONSHOT_API_KEY",
    )
    return {
        name: ("FOUND" if bool(store.get_key(name)) else "MISSING")
        for name in key_names
    }


__all__ = [
    "ANTHROPIC_API_VERSION",
    "ANTHROPIC_DIRECT_DEFAULT_BASE_URL",
    "DIRECT_API_ADAPTER_NAMES",
    "DIRECT_PROVIDER_KEY_NAMES",
    "GEMINI_DIRECT_DEFAULT_BASE_URL",
    "OPENAI_DIRECT_DEFAULT_BASE_URL",
    "AnthropicDirectAdapter",
    "GeminiDirectAdapter",
    "OpenAiDirectAdapter",
    "create_direct_api_adapter",
    "detect_direct_api_adapter_for_model",
    "get_direct_api_key_availability",
]
