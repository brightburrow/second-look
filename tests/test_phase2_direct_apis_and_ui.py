"""Offline unit & integration tests for Phase 2 Direct Provider API Adapters and Local Patient UI.

Zero live network calls, zero real API keys, zero secret leaks.
"""

from __future__ import annotations

import base64
import http.client
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx
import pytest

from patient_harness.core.credentials import CredentialStore
from patient_harness.core.log_redactor import (
    clear_runtime_secrets,
    scan_text_for_leaks,
)
from patient_harness.core.run_state import RunStateManager
from patient_harness.models.base import (
    FailClosedAdapterError,
    LLMAdapter,
    ModelFamily,
    ModelRequest,
    QuotaPauseError,
)
from patient_harness.models.direct_api import (
    ANTHROPIC_API_VERSION,
    AnthropicDirectAdapter,
    GeminiDirectAdapter,
    OpenAiDirectAdapter,
    create_direct_api_adapter,
    detect_direct_api_adapter_for_model,
    get_direct_api_key_availability,
)
from patient_harness.pipeline import PipelineResult
from patient_harness.schemas.contracts import CasePolicyMode, ComputeBackend
from patient_harness.ui import (
    SecondLookLocalServer,
    create_local_ui_server,
    sanitize_upload_relpath,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AMBER_DATASET_DIR = REPO_ROOT / "benchmarks" / "amber_cove_cedar" / "dataset"

# Synthetic runtime-constructed fake credentials (never match static leak scanner patterns in source).
FAKE_OPENAI_KEY = "sk-" + "fakeopenai" + "1234567890abcdef"
FAKE_ANTHROPIC_KEY = "sk-ant-" + "fakeclaude" + "1234567890"
FAKE_GEMINI_KEY = "AIzaSy" + "FakeGeminiKey" + "1234567890"
FAKE_GOOGLE_KEY = "AIzaSy" + "FakeGoogleKey" + "0987654321"
FAKE_MOONSHOT_KEY = "sk-" + "fakemoonshot" + "1234567890ab"


@pytest.fixture(autouse=True)
def _isolate_runtime_secrets() -> Any:
    clear_runtime_secrets()
    yield
    clear_runtime_secrets()


def _make_isolated_store(tmp_path: Path, env: dict[str, str] | None = None) -> CredentialStore:
    return CredentialStore(
        project_env_path=tmp_path / "project" / ".env",
        vault_path=tmp_path / "vault" / "credentials.env",
        home_env_path=tmp_path / "home" / ".env",
        environ=dict(env or {}),
    )


def _start_test_server(
    tmp_path: Path,
    *,
    max_upload_bytes: int = 50 * 1024 * 1024,
    credential_store: CredentialStore | None = None,
    http_transport: httpx.BaseTransport | None = None,
    pipeline_runner: Any = None,
) -> tuple[SecondLookLocalServer, threading.Thread, str]:
    runs_dir = tmp_path / "runs"
    server = create_local_ui_server(
        host="127.0.0.1",
        port=0,
        runs_dir=runs_dir,
        repo_root=REPO_ROOT,
        max_upload_bytes=max_upload_bytes,
        credential_store=credential_store,
        http_transport=http_transport,
        pipeline_runner=pipeline_runner,
        quiet=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, server.url


def _stop_test_server(server: SecondLookLocalServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. Direct Cloud API Adapters: OpenAI, Anthropic, Google Gemini
# ---------------------------------------------------------------------------


def test_direct_adapters_satisfy_protocol_and_hide_keys_in_repr() -> None:
    oa = OpenAiDirectAdapter(api_key=FAKE_OPENAI_KEY)
    an = AnthropicDirectAdapter(api_key=FAKE_ANTHROPIC_KEY)
    ge = GeminiDirectAdapter(api_key=FAKE_GEMINI_KEY)

    assert isinstance(oa, LLMAdapter)
    assert isinstance(an, LLMAdapter)
    assert isinstance(ge, LLMAdapter)

    assert oa.adapter_name == "openai_direct"
    assert an.adapter_name == "anthropic_direct"
    assert ge.adapter_name == "gemini_direct"

    assert FAKE_OPENAI_KEY not in repr(oa)
    assert FAKE_ANTHROPIC_KEY not in repr(an)
    assert FAKE_GEMINI_KEY not in repr(ge)


def test_openai_direct_success_usage_custom_base_url_and_json_schema(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test-01",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"finding": "KRAS G12D verified"}',
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 45,
                    "total_tokens": 165,
                    "completion_tokens_details": {"reasoning_tokens": 15},
                    "prompt_tokens_details": {"cached_tokens": 30},
                },
            },
        )

    store = _make_isolated_store(
        tmp_path,
        env={
            "OPENAI_API_KEY": FAKE_OPENAI_KEY,
            "OPENAI_BASE_URL": "https://proxy.example.test/v1/",
        },
    )
    adapter = OpenAiDirectAdapter(
        credential_store=store,
        transport=httpx.MockTransport(handler),
    )
    resp = adapter.invoke(
        ModelRequest(
            prompt="Summarize the genomic finding as JSON.",
            model_slug="o3",
            system_prompt="Be strictly factual.",
            effort="high",
            json_schema={"type": "object", "properties": {"finding": {"type": "string"}}},
        )
    )

    assert seen["url"] == "https://proxy.example.test/v1/chat/completions"
    assert seen["auth"] == f"Bearer {FAKE_OPENAI_KEY}"
    assert seen["body"]["model"] == "o3"
    assert seen["body"]["reasoning_effort"] == "high"
    assert seen["body"]["response_format"]["type"] == "json_schema"

    assert resp.status == "SUCCESS"
    assert resp.adapter == "openai_direct"
    assert resp.model_slug == "o3"
    assert resp.structured_output == {"finding": "KRAS G12D verified"}
    assert resp.usage.input_tokens == 120
    assert resp.usage.output_tokens == 45
    assert resp.usage.thinking_tokens == 15
    assert resp.usage.cache_read_tokens == 30
    assert resp.usage.total_tokens == 165


def test_openai_direct_quota_429_and_auth_401_zero_key_echo() -> None:
    def handler_429(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"retry-after": "60"},
            json={
                "error": {
                    "type": "insufficient_quota",
                    "code": "insufficient_quota",
                    "message": "You exceeded your current quota.",
                }
            },
        )

    oa_429 = OpenAiDirectAdapter(api_key=FAKE_OPENAI_KEY, transport=httpx.MockTransport(handler_429))
    # Verify GPT-6 frontier models forward reasoning_effort in payload
    payload_gpt6 = oa_429.build_payload(ModelRequest(prompt="test", model_slug="gpt-6.3-astra", effort="high"))
    assert payload_gpt6["reasoning_effort"] == "high"
    with pytest.raises(QuotaPauseError) as exc_429:
        oa_429.invoke(ModelRequest(prompt="test", model_slug="gpt-6.3-astra"))
    assert exc_429.value.policy == "no_downgrade_pause"
    assert exc_429.value.adapter == "openai_direct"
    assert exc_429.value.reset_time == "60"

    # Server intentionally echoes the API key in 401 message -> must be completely scrubbed!
    def handler_401(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                    "message": f"Incorrect API key provided: {FAKE_OPENAI_KEY}",
                }
            },
        )

    oa_401 = OpenAiDirectAdapter(api_key=FAKE_OPENAI_KEY, transport=httpx.MockTransport(handler_401))
    with pytest.raises(FailClosedAdapterError) as exc_401:
        oa_401.invoke(ModelRequest(prompt="test", model_slug="o4-mini"))
    assert FAKE_OPENAI_KEY not in str(exc_401.value)
    assert FAKE_OPENAI_KEY not in exc_401.value.raw_error


def test_anthropic_direct_success_headers_quota_529_429_and_401_redaction() -> None:
    seen: dict[str, Any] = {}

    def handler_ok(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["api_key_hdr"] = request.headers.get("x-api-key")
        seen["version_hdr"] = request.headers.get("anthropic-version")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "msg_test_01",
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Checking dose units carefully."},
                    {"type": "text", "text": "Confirmed safe dosing schedule."},
                ],
                "usage": {
                    "input_tokens": 210,
                    "output_tokens": 64,
                    "cache_read_input_tokens": 40,
                },
            },
        )

    adapter = AnthropicDirectAdapter(api_key=FAKE_ANTHROPIC_KEY, transport=httpx.MockTransport(handler_ok))
    resp = adapter.invoke(
        ModelRequest(
            prompt="Check dosing.",
            model_slug="claude-sonnet-4-20250514",
            system_prompt="Clinical precision required.",
            max_completion_tokens=2048,
        )
    )

    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["api_key_hdr"] == FAKE_ANTHROPIC_KEY
    assert seen["version_hdr"] == ANTHROPIC_API_VERSION
    assert seen["body"]["max_tokens"] == 2048
    assert seen["body"]["system"] == "Clinical precision required."

    assert resp.status == "SUCCESS"
    assert resp.model_family == ModelFamily.CLAUDE
    assert resp.adapter == "anthropic_direct"
    assert resp.text == "Confirmed safe dosing schedule."
    assert resp.reasoning_content == "Checking dose units carefully."
    assert resp.usage.input_tokens == 210
    assert resp.usage.output_tokens == 64
    assert resp.usage.cache_read_tokens == 40
    assert resp.usage.total_tokens == 274

    # HTTP 429 rate_limit_error -> QuotaPauseError(no_downgrade_pause)
    an_429 = AnthropicDirectAdapter(api_key=FAKE_ANTHROPIC_KEY, transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                429,
                json={"error": {"type": "rate_limit_error", "message": "Rate limit reached."}},
            )
        ),
    )
    with pytest.raises(QuotaPauseError) as exc_429:
        an_429.invoke(ModelRequest(prompt="test", model_slug="claude-opus-4-20250514"))
    assert exc_429.value.policy == "no_downgrade_pause"

    # HTTP 529 overloaded_error -> QuotaPauseError(no_downgrade_pause)
    an_529 = AnthropicDirectAdapter(api_key=FAKE_ANTHROPIC_KEY, transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                529,
                json={"error": {"type": "overloaded_error", "message": "Anthropic API overloaded."}},
            )
        ),
    )
    with pytest.raises(QuotaPauseError) as exc_529:
        an_529.invoke(ModelRequest(prompt="test", model_slug="claude-opus-4-20250514"))
    assert exc_529.value.policy == "no_downgrade_pause"

    # HTTP 401 echoing key -> FailClosedAdapterError with zero key echo
    an_401 = AnthropicDirectAdapter(api_key=FAKE_ANTHROPIC_KEY, transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                401,
                json={"error": {"type": "authentication_error", "message": f"Bad key {FAKE_ANTHROPIC_KEY}"}},
            )
        ),
    )
    with pytest.raises(FailClosedAdapterError) as exc_401:
        an_401.invoke(ModelRequest(prompt="test", model_slug="claude-sonnet-4-20250514"))
    assert FAKE_ANTHROPIC_KEY not in str(exc_401.value)
    assert FAKE_ANTHROPIC_KEY not in exc_401.value.raw_error


def test_gemini_direct_header_only_auth_success_quota_429_and_401_redaction(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def handler_ok(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["query"] = request.url.query
        seen["goog_hdr"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-pro",
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Internal verification step.", "thought": True},
                                {"text": "Verified lab trend is stable."},
                            ],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 180,
                    "candidatesTokenCount": 52,
                    "thoughtsTokenCount": 28,
                    "cachedContentTokenCount": 10,
                    "totalTokenCount": 260,
                },
            },
        )

    # Verify fallback to GOOGLE_API_KEY when GEMINI_API_KEY is absent
    store = _make_isolated_store(tmp_path, env={"GOOGLE_API_KEY": FAKE_GOOGLE_KEY})
    adapter = GeminiDirectAdapter(
        credential_store=store,
        transport=httpx.MockTransport(handler_ok),
    )
    resp = adapter.invoke(
        ModelRequest(
            prompt="Summarize lab trends.",
            model_slug="gemini-2.5-pro",
            system_prompt="Be concise.",
        )
    )

    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    # CRITICAL: Gemini key MUST be passed strictly via x-goog-api-key header, NEVER in URL query string!
    assert seen["query"] == b""
    assert FAKE_GOOGLE_KEY not in seen["url"]
    assert "key=" not in seen["url"]
    assert seen["goog_hdr"] == FAKE_GOOGLE_KEY

    assert resp.status == "SUCCESS"
    assert resp.model_family == ModelFamily.GEMINI
    assert resp.adapter == "gemini_direct"
    assert resp.text == "Verified lab trend is stable."
    assert resp.reasoning_content == "Internal verification step."
    assert resp.usage.input_tokens == 180
    assert resp.usage.output_tokens == 52
    assert resp.usage.thinking_tokens == 28
    assert resp.usage.cache_read_tokens == 10
    assert resp.usage.total_tokens == 260

    # HTTP 429 RESOURCE_EXHAUSTED -> QuotaPauseError(no_downgrade_pause)
    ge_429 = GeminiDirectAdapter(api_key=FAKE_GEMINI_KEY, transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Resource has been exhausted.",
                    }
                },
            )
        ),
    )
    with pytest.raises(QuotaPauseError) as exc_429:
        ge_429.invoke(ModelRequest(prompt="test", model_slug="gemini-2.5-pro"))
    assert exc_429.value.policy == "no_downgrade_pause"
    assert exc_429.value.adapter == "gemini_direct"

    # HTTP 401 echoing key -> FailClosedAdapterError with zero key echo
    ge_401 = GeminiDirectAdapter(api_key=FAKE_GEMINI_KEY, transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                401,
                json={
                    "error": {
                        "code": 401,
                        "status": "UNAUTHENTICATED",
                        "message": f"API key not valid: {FAKE_GEMINI_KEY}",
                    }
                },
            )
        ),
    )
    with pytest.raises(FailClosedAdapterError) as exc_401:
        ge_401.invoke(ModelRequest(prompt="test", model_slug="gemini-2.5-pro"))
    assert FAKE_GEMINI_KEY not in str(exc_401.value)
    assert FAKE_GEMINI_KEY not in exc_401.value.raw_error


def test_direct_adapters_fail_closed_under_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")

    for adapter, slug in (
        (OpenAiDirectAdapter(api_key=FAKE_OPENAI_KEY), "gpt-4o"),
        (AnthropicDirectAdapter(api_key=FAKE_ANTHROPIC_KEY), "claude-sonnet-4-20250514"),
        (GeminiDirectAdapter(api_key=FAKE_GEMINI_KEY), "gemini-2.5-pro"),
    ):
        with pytest.raises(FailClosedAdapterError) as exc_info:
            adapter.invoke(ModelRequest(prompt="hello", model_slug=slug))
        assert exc_info.value.reason_code == "no_network_blocked"


def test_detect_direct_api_adapter_for_model_and_factory(tmp_path: Path) -> None:
    empty_store = _make_isolated_store(tmp_path, env={})
    assert detect_direct_api_adapter_for_model("gemini-2.5-pro", credential_store=empty_store) is None
    assert detect_direct_api_adapter_for_model("claude-sonnet-4-20250514", credential_store=empty_store) is None
    assert detect_direct_api_adapter_for_model("gpt-4o", credential_store=empty_store) is None
    assert detect_direct_api_adapter_for_model("kimi-k3.1-pro", credential_store=empty_store) is None

    full_store = _make_isolated_store(
        tmp_path,
        env={
            "GOOGLE_API_KEY": FAKE_GOOGLE_KEY,
            "ANTHROPIC_API_KEY": FAKE_ANTHROPIC_KEY,
            "OPENAI_API_KEY": FAKE_OPENAI_KEY,
            "MOONSHOT_API_KEY": FAKE_MOONSHOT_KEY,
        },
    )
    assert detect_direct_api_adapter_for_model("gemini-2.5-pro", credential_store=full_store) == "gemini_direct"
    assert detect_direct_api_adapter_for_model("claude-opus-4-20250514", credential_store=full_store) == "anthropic_direct"
    assert detect_direct_api_adapter_for_model("gpt-4o", credential_store=full_store) == "openai_direct"
    assert detect_direct_api_adapter_for_model("o3-mini", credential_store=full_store) == "openai_direct"
    assert detect_direct_api_adapter_for_model("o4-mini", credential_store=full_store) == "openai_direct"
    assert detect_direct_api_adapter_for_model("kimi-k3.1-pro", credential_store=full_store) == "kimi_platform_api"

    avail = get_direct_api_key_availability(credential_store=full_store)
    assert set(avail.values()) <= {"FOUND", "MISSING"}
    assert avail["GOOGLE_API_KEY"] == "FOUND"
    assert avail["GEMINI_API_KEY"] == "MISSING"
    assert avail["ANTHROPIC_API_KEY"] == "FOUND"
    assert avail["OPENAI_API_KEY"] == "FOUND"
    assert avail["MOONSHOT_API_KEY"] == "FOUND"

    # Factory instantiates each adapter cleanly
    assert isinstance(create_direct_api_adapter("openai_direct", **{"api_key": FAKE_OPENAI_KEY}), OpenAiDirectAdapter)
    assert isinstance(create_direct_api_adapter("anthropic_direct", **{"api_key": FAKE_ANTHROPIC_KEY}), AnthropicDirectAdapter)
    assert isinstance(create_direct_api_adapter("gemini_direct", **{"api_key": FAKE_GEMINI_KEY}), GeminiDirectAdapter)


def test_direct_adapters_edge_cases_custom_model_timeout_and_precedence(tmp_path: Path) -> None:
    # 1. OpenAI-compatible custom model slug + timeout returns TIMEOUT without leaking key
    def handler_custom(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "llama-3.3-70b-instruct"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Custom gateway OK"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    oa_custom = OpenAiDirectAdapter(api_key=FAKE_OPENAI_KEY, base_url="https://vllm.local.test/v1", transport=httpx.MockTransport(handler_custom))
    res_custom = oa_custom.invoke(ModelRequest(prompt="ping", model_slug="llama-3.3-70b-instruct"))
    assert res_custom.status == "SUCCESS"
    assert res_custom.text == "Custom gateway OK"

    def handler_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"Timed out with {FAKE_OPENAI_KEY}", request=request)

    oa_to = OpenAiDirectAdapter(api_key=FAKE_OPENAI_KEY, transport=httpx.MockTransport(handler_timeout))
    res_to = oa_to.invoke(ModelRequest(prompt="ping", model_slug="o1"))
    assert res_to.status == "TIMEOUT"
    assert FAKE_OPENAI_KEY not in str(res_to.raw_metadata)

    # 2. GEMINI_API_KEY takes precedence over GOOGLE_API_KEY when both are present
    seen_hdr: dict[str, str | None] = {}

    def handler_gem(request: httpx.Request) -> httpx.Response:
        seen_hdr["val"] = request.headers.get("x-goog-api-key")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
        )

    both_store = _make_isolated_store(
        tmp_path,
        env={"GEMINI_API_KEY": FAKE_GEMINI_KEY, "GOOGLE_API_KEY": FAKE_GOOGLE_KEY},
    )
    gem = GeminiDirectAdapter(credential_store=both_store, transport=httpx.MockTransport(handler_gem))
    gem.invoke(ModelRequest(prompt="hi", model_slug="gemini-2.5-flash"))
    assert seen_hdr["val"] == FAKE_GEMINI_KEY

    # 3. Missing API key fails closed cleanly
    empty_store = _make_isolated_store(tmp_path, env={})
    no_key_oa = OpenAiDirectAdapter(
        credential_store=empty_store,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
    )
    with pytest.raises(FailClosedAdapterError) as exc_missing:
        no_key_oa.invoke(ModelRequest(prompt="hi", model_slug="gpt-4o"))
    assert exc_missing.value.reason_code == "missing_api_key"


# ---------------------------------------------------------------------------
# 2. Local 127.0.0.1-Only Patient Drag-and-Drop Web UI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "::", "192.168.1.5", "10.0.0.1", "example.com", ""])
def test_local_ui_server_refuses_non_loopback_hosts(tmp_path: Path, bad_host: str) -> None:
    with pytest.raises(ValueError, match="non-loopback|loopback"):
        create_local_ui_server(host=bad_host, port=0, runs_dir=tmp_path / "runs")
    with pytest.raises(ValueError, match="non-loopback|loopback"):
        SecondLookLocalServer((bad_host, 0), runs_dir=tmp_path / "runs")


def test_local_ui_index_html_disclaimer_csrf_and_zero_external_assets(tmp_path: Path) -> None:
    server, thread, base_url = _start_test_server(tmp_path)
    try:
        with httpx.Client(base_url=base_url) as client:
            resp = client.get("/")
        assert resp.status_code == 200
        html_text = resp.text
        assert "Research Software Only — Not Medical Advice / Not a Medical Device" in html_text
        assert server.csrf_token in html_text
        assert "Check My Files First (100% Local, No AI)" in html_text
        assert "Run Second Look" in html_text
        assert "Patient Guide" in html_text
        assert "Clinical Brief" in html_text
        assert "Research Dossier" in html_text
        assert 'webkitdirectory' in html_text
        assert 'value="gemini-4-neon"' in html_text
        assert 'value="claude-opus-5-6"' in html_text
        assert 'value="gpt-6.3-astra"' in html_text
        assert 'id="customModelInput"' in html_text
        # Zero external CDN scripts, stylesheets, or font requests
        lowered = html_text.lower()
        assert '<script src="http' not in lowered
        assert "<script src='http" not in lowered
        assert '<link href="http' not in lowered
        assert "fonts.googleapis" not in lowered
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert "default-src 'none'" in (resp.headers.get("content-security-policy") or "")
    finally:
        _stop_test_server(server, thread)


def test_local_ui_health_never_leaks_secrets(tmp_path: Path) -> None:
    store = _make_isolated_store(
        tmp_path,
        env={
            "OPENAI_API_KEY": FAKE_OPENAI_KEY,
            "ANTHROPIC_API_KEY": FAKE_ANTHROPIC_KEY,
            "GEMINI_API_KEY": FAKE_GEMINI_KEY,
            "MOONSHOT_API_KEY": FAKE_MOONSHOT_KEY,
        },
    )
    server, thread, base_url = _start_test_server(tmp_path, credential_store=store)
    try:
        with httpx.Client(base_url=base_url) as client:
            resp = client.get("/api/health")
        assert resp.status_code == 200
        raw_text = resp.text
        for secret in (FAKE_OPENAI_KEY, FAKE_ANTHROPIC_KEY, FAKE_GEMINI_KEY, FAKE_MOONSHOT_KEY):
            assert secret not in raw_text
        data = resp.json()
        assert data["status"] == "ok"
        assert data["product"] == "Second Look"
        assert data["loopback_only"] is True
        assert set(data["keys"].values()) <= {"FOUND", "MISSING"}
        assert set(data["clis"].values()) <= {"FOUND", "MISSING"}
        assert data["keys"]["OPENAI_API_KEY"] == "FOUND"
        assert data["keys"]["ANTHROPIC_API_KEY"] == "FOUND"
        assert data["keys"]["GEMINI_API_KEY"] == "FOUND"
        assert data["keys"]["FDA_API_KEY"] == "MISSING"
    finally:
        _stop_test_server(server, thread)


def test_local_ui_ingest_check_csrf_and_amber_cove_cedar_113_labs(tmp_path: Path) -> None:
    server, thread, base_url = _start_test_server(tmp_path)
    try:
        with httpx.Client(base_url=base_url) as client:
            # 1. Missing CSRF token -> 403
            r_no_csrf = client.post(
                "/api/ingest-check",
                json={"folder_path": str(AMBER_DATASET_DIR)},
            )
            assert r_no_csrf.status_code == 403

            # 2. Invalid CSRF token -> 403
            r_bad_csrf = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": "wrong-token"},
                json={"folder_path": str(AMBER_DATASET_DIR)},
            )
            assert r_bad_csrf.status_code == 403

            # 3. Valid CSRF token on amber_cove_cedar/dataset -> 200, 113 lab rows, 0 AI calls
            r_ok = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "folder_path": "benchmarks/amber_cove_cedar/dataset",
                    "question": "Which lab trends and trial criteria stand out?",
                },
            )
            assert r_ok.status_code == 200, r_ok.text
            payload = r_ok.json()
            assert payload["status"] == "ok"
            assert payload["ai_calls"] == 0
            assert payload["tokens_in"] == 0
            assert payload["tokens_out"] == 0
            assert payload["ingestion_summary"]["lab_rows_loaded"] == 113
            assert payload["stages_summary"]["stage4_ideation"] == "SKIPPED"
    finally:
        _stop_test_server(server, thread)


def test_local_ui_uploaded_synthetic_files_and_upload_security(tmp_path: Path) -> None:
    # Verify sanitizer strips traversal cleanly
    assert sanitize_upload_relpath("../../etc/passwd") == Path("etc/passwd")
    assert sanitize_upload_relpath("C:\\Windows\\..\\system.ini") == Path("Windows/system.ini")

    labs_csv = (
        "date,test_name,value,unit,abnormal_flag,ref_low,ref_high,facility\n"
        "2026-02-01,Hemoglobin,12.4,g/dL,,11.5,15.5,Bayview Lab\n"
        "2026-04-10,ALT,31,U/L,,7,40,Bayview Lab\n"
        "2026-04-10,Creatinine,0.9,mg/dL,,0.6,1.2,Bayview Lab\n"
    ).encode("utf-8")
    meds_csv = (
        "medication,dose,status,start_date,notes\n"
        "Olaparib,300 mg BID,ACTIVE,2026-01-15,Maintenance\n"
    ).encode("utf-8")
    note_md = b"# Clinic Note\nPatient stable with ECOG 1.\n"

    server, thread, base_url = _start_test_server(tmp_path, max_upload_bytes=1024 * 64)
    try:
        with httpx.Client(base_url=base_url) as client:
            # 1. JSON base64 upload including traversal attempt in filename -> safely staged under _ui_uploads
            r_json_up = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "case_id": "synthetic-upload-case",
                    "question": "Check my uploaded labs and meds.",
                    "files": [
                        {
                            "filename": "../../escape_attempt/labs.csv",
                            "content_base64": base64.b64encode(labs_csv).decode("ascii"),
                        },
                        {
                            "filename": "medications.csv",
                            "content_base64": base64.b64encode(meds_csv).decode("ascii"),
                        },
                        {
                            "filename": "clinic_note.md",
                            "content_base64": base64.b64encode(note_md).decode("ascii"),
                        },
                    ],
                },
            )
            assert r_json_up.status_code == 200, r_json_up.text
            data = r_json_up.json()
            assert data["ai_calls"] == 0
            assert data["case_id"] == "synthetic-upload-case"
            assert data["ingestion_summary"]["lab_rows_loaded"] == 3
            assert data["ingestion_summary"]["medications_loaded"] >= 1
            # Confirm nothing escaped _ui_uploads
            uploads_root = tmp_path / "runs" / "_ui_uploads"
            assert uploads_root.is_dir()
            assert not (tmp_path / "escape_attempt").exists()

            # 2. Standard multipart/form-data upload works cleanly too
            r_mp = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                data={"case_id": "synthetic-multipart-case"},
                files=[
                    ("files", ("labs.csv", labs_csv, "text/csv")),
                    ("files", ("medications.csv", meds_csv, "text/csv")),
                ],
            )
            assert r_mp.status_code == 200, r_mp.text
            mp_data = r_mp.json()
            assert mp_data["ingestion_summary"]["lab_rows_loaded"] == 3

            # 3. Upload size cap enforced -> 413
            oversized = b"A" * (70 * 1024)
            r_big = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "files": [
                        {
                            "filename": "huge.txt",
                            "content_base64": base64.b64encode(oversized).decode("ascii"),
                        }
                    ]
                },
            )
            assert r_big.status_code == 413
    finally:
        _stop_test_server(server, thread)


def test_local_ui_run_job_polling_and_artifact_traversal_blocked(tmp_path: Path) -> None:
    def _fake_pipeline_runner(**kwargs: Any) -> PipelineResult:
        runs_dir = Path(kwargs["runs_dir"])
        case_id = str(kwargs.get("case_id_override") or "demo-ui-case")
        run_dir = runs_dir / case_id
        final_dir = run_dir / "final"
        figs_dir = final_dir / "figures"
        figs_dir.mkdir(parents=True, exist_ok=True)

        # Write real RunState on disk to verify live run_state.json tracking
        sm = RunStateManager(run_dir)
        sm.init_run(case_id, policy_mode=CasePolicyMode.PRIVATE_CASE, compute_backend=ComputeBackend.LOCAL)
        sm.start_stage("stage0_init")
        sm.complete_stage("stage0_init", exit_code=0, message="ok")

        (final_dir / "channel_c_patient_guide.md").write_text(
            "# Patient Guide\nYour key questions for clinic.\n", encoding="utf-8"
        )
        (final_dir / "channel_a_clinical_brief.md").write_text(
            "# Clinical Brief\nVerified lab trajectory.\n", encoding="utf-8"
        )
        (final_dir / "channel_b_frontier_dossier.md").write_text(
            "# Research Dossier\nMechanistic evidence summary.\n", encoding="utf-8"
        )
        (final_dir / "channel_c_patient_guide.pdf").write_bytes(b"%PDF-1.4\n%fake-pdf\n")
        (final_dir / "case_ledger.json").write_text('{"secret_check": "blocked"}', encoding="utf-8")
        # Minimal valid PNG signature header
        (figs_dir / "lab_trajectory.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-png-bytes")

        return PipelineResult(
            case_id=case_id,
            run_id="run_ui_test_01",
            policy_mode=CasePolicyMode.PRIVATE_CASE,
            compute_backend=ComputeBackend.LOCAL,
            status="COMPLETED",
            run_dir=str(run_dir),
            final_dir=str(final_dir),
            preflight_passed=True,
            blind_critic_verdict="PASS",
            stages_summary={"stage0_init": "PASSED", "stage7_seal": "PASSED"},
            ingestion_summary={"files_found": 3, "lab_rows_loaded": 12},
            tokens_in=500,
            tokens_out=250,
        )

    server, thread, base_url = _start_test_server(tmp_path, pipeline_runner=_fake_pipeline_runner)
    try:
        parsed_base = urlparse(base_url)
        with httpx.Client(base_url=base_url) as client:
            # Missing CSRF on /api/run -> 403
            assert client.post("/api/run", json={"folder_path": str(AMBER_DATASET_DIR)}).status_code == 403

            # Launch background run
            r_start = client.post(
                "/api/run",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "folder_path": str(AMBER_DATASET_DIR),
                    "question": "What should I ask my doctor?",
                    "model": "gemini-2.5-pro",
                },
            )
            assert r_start.status_code == 202, r_start.text
            job_id = r_start.json()["job_id"]

            # Poll until COMPLETED
            job_data: dict[str, Any] = {}
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                r_job = client.get(f"/api/jobs/{job_id}")
                assert r_job.status_code == 200
                job_data = r_job.json()
                if job_data.get("status") == "COMPLETED":
                    break
                time.sleep(0.05)

            assert job_data["status"] == "COMPLETED"
            assert "Your key questions for clinic." in job_data["reports"]["patient_guide"]
            assert "Verified lab trajectory." in job_data["reports"]["clinical_brief"]
            assert "Mechanistic evidence summary." in job_data["reports"]["research_dossier"]
            art_names = {a["name"] for a in job_data["artifacts"]}
            assert "channel_c_patient_guide.pdf" in art_names
            assert "figures/lab_trajectory.png" in art_names
            # .json files must NOT be exposed in downloadable artifacts list
            assert "case_ledger.json" not in art_names

            # Valid .md, .pdf, and .png artifact downloads succeed
            r_md = client.get(f"/api/jobs/{job_id}/artifact/channel_c_patient_guide.md")
            assert r_md.status_code == 200
            assert "text/markdown" in r_md.headers["content-type"]

            r_pdf = client.get(f"/api/jobs/{job_id}/artifact/channel_c_patient_guide.pdf")
            assert r_pdf.status_code == 200
            assert r_pdf.headers["content-type"] == "application/pdf"

            r_png = client.get(f"/api/jobs/{job_id}/artifact/figures/lab_trajectory.png")
            assert r_png.status_code == 200
            assert r_png.headers["content-type"] == "image/png"

            # Disallowed extension (.json) blocked with 403
            r_json = client.get(f"/api/jobs/{job_id}/artifact/case_ledger.json")
            assert r_json.status_code == 403

            # Encoded and double-encoded path traversal blocked with 403
            r_enc = client.get(f"/api/jobs/{job_id}/artifact/%2e%2e/%2e%2e/etc/passwd")
            assert r_enc.status_code in {403, 404}
            assert r_enc.status_code == 403

            r_denc = client.get(f"/api/jobs/{job_id}/artifact/%252e%252e/%252e%252e/etc/passwd")
            assert r_denc.status_code == 403

            # Client-normalized traversal via httpx -> 403/404
            r_norm = client.get(f"/api/jobs/{job_id}/artifact/../../etc/passwd")
            assert r_norm.status_code in {403, 404}

        # Raw un-normalized HTTP request with literal `../../etc/passwd` -> strictly 403!
        conn = http.client.HTTPConnection(parsed_base.hostname or "127.0.0.1", parsed_base.port or 80, timeout=5)
        try:
            conn.request("GET", f"/api/jobs/{job_id}/artifact/../../etc/passwd")
            raw_resp = conn.getresponse()
            raw_resp.read()
            assert raw_resp.status in {403, 404}
            assert raw_resp.status == 403
        finally:
            conn.close()

        # Symlink inside final/ pointing outside runs_dir -> strictly 403!
        outside_file = tmp_path / "outside_secret.md"
        outside_file.write_text("# Private outside file\n", encoding="utf-8")
        symlink_path = tmp_path / "runs" / job_id / "final" / "escaped_link.md"
        symlink_path.symlink_to(outside_file)
        with httpx.Client(base_url=base_url) as client:
            r_sym = client.get(f"/api/jobs/{job_id}/artifact/escaped_link.md")
            assert r_sym.status_code == 403
    finally:
        _stop_test_server(server, thread)


def test_local_ui_ingest_check_url_and_join_txt_offline(tmp_path: Path) -> None:
    # Local synthetic folder referenced by join.txt
    data_dir = tmp_path / "patient_records"
    data_dir.mkdir()
    (data_dir / "labs.csv").write_text(
        "date,test_name,value,unit\n2026-03-01,Hemoglobin,13.1,g/dL\n",
        encoding="utf-8",
    )
    join_file = tmp_path / "join.txt"
    join_file.write_text(
        f"case_id: join-ui-case\nfolder: {data_dir}\nquestion: Summarize hemoglobin.\n",
        encoding="utf-8",
    )

    def mock_web_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://public-case.example.org/records.json":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "about": "Stage III colon cancer",
                    "question": "Are there KRAS-targeted trials?",
                    "results": [
                        {"name": "CEA", "unit": "ng/mL", "points": [{"at": "2026-05-01", "value": "3.4"}]}
                    ],
                },
            )
        return httpx.Response(404)

    server, thread, base_url = _start_test_server(
        tmp_path,
        http_transport=httpx.MockTransport(mock_web_handler),
    )
    try:
        with httpx.Client(base_url=base_url) as client:
            r_join = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={"join_txt": str(join_file)},
            )
            assert r_join.status_code == 200, r_join.text
            assert r_join.json()["case_id"] == "join-ui-case"
            assert r_join.json()["ingestion_summary"]["lab_rows_loaded"] == 1

            r_url = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={"url": "https://public-case.example.org/records.json"},
            )
            assert r_url.status_code == 200, r_url.text
            assert r_url.json()["ai_calls"] == 0
            assert r_url.json()["ingestion_summary"]["lab_rows_loaded"] >= 1
    finally:
        _stop_test_server(server, thread)


# ---------------------------------------------------------------------------
# 3. Zero-Leak Static Audit Across All Newly Created Phase 2 Files
# ---------------------------------------------------------------------------


def test_phase2_new_files_have_zero_secret_or_home_path_leaks() -> None:
    targets = [
        REPO_ROOT / "src" / "patient_harness" / "models" / "direct_api.py",
        REPO_ROOT / "src" / "patient_harness" / "ui" / "__init__.py",
        REPO_ROOT / "src" / "patient_harness" / "ui" / "server.py",
        REPO_ROOT / "tests" / "test_phase2_direct_apis_and_ui.py",
    ]
    all_findings = []
    for fpath in targets:
        text = fpath.read_text(encoding="utf-8")
        all_findings.extend(scan_text_for_leaks(text, source=str(fpath.relative_to(REPO_ROOT)), check_paths=True))
    assert all_findings == [], f"Unexpected secret/path leak findings: {all_findings}"


def test_local_ui_regressions_vc01_vc04_vc12_vc30_vc31_vc36(tmp_path: Path) -> None:
    import time
    from patient_harness.schemas.contracts import CasePolicyMode, ComputeBackend
    from patient_harness.pipeline import PipelineResult
    from patient_harness.ui.server import _discover_job_reports_and_artifacts, render_index_html

    # VC-36 & VC-30: script breakout escaping, default model option, nullish-coalescing escHtml
    rendered = render_index_html("tok</script><script>x")
    assert "tok<\\/script>" in rendered
    assert 'value="gemini-4-neon-xhigh"' in rendered
    assert 'value="gemini-4-neon"' in rendered
    assert "String(str ?? \"\")" in rendered

    # Unverified drafts must NEVER be surfaced as finished reports by default.
    runs_dir = tmp_path / "runs_fallback"
    job_dir = runs_dir / "case_fb"
    (job_dir / "final").mkdir(parents=True)
    (job_dir / "drafts").mkdir(parents=True)
    (job_dir / "drafts" / "channel_c_patient_guide.md").write_text("# Draft Guide\n", encoding="utf-8")
    reports, artifacts = _discover_job_reports_and_artifacts("job_fb", job_dir, runs_dir)
    assert reports == {}
    assert artifacts == []
    d_reports, d_artifacts = _discover_job_reports_and_artifacts(
        "job_fb", job_dir, runs_dir, allow_drafts=True
    )
    assert "patient_guide" in d_reports
    assert any(a["name"] == "channel_c_patient_guide.md" for a in d_artifacts)

    gate = threading.Event()
    seen_kwargs: list[dict[str, Any]] = []

    def slow_runner(**kwargs: Any) -> PipelineResult:
        seen_kwargs.append(dict(kwargs))
        if not kwargs.get("ingest_only"):
            gate.wait(timeout=3.0)
        return PipelineResult(
            case_id=str(kwargs.get("case_id_override") or "ui-case"),
            run_id="run_test",
            policy_mode=CasePolicyMode.PRIVATE_CASE,
            compute_backend=ComputeBackend.LOCAL,
            status="COMPLETED",
            run_dir=str(tmp_path / "runs" / "ui-case"),
            ingestion_summary={"lab_rows_loaded": 0},
            stages_summary={},
            preflight_passed=False,
            tokens_in=0,
            tokens_out=0,
        )

    server, thread, base_url = _start_test_server(tmp_path, pipeline_runner=slow_runner)
    try:
        with httpx.Client(base_url=base_url) as client:
            # VC-01: non-loopback Host rejected (403)
            r_host = client.get("/api/health", headers={"Host": "evil.example.com"})
            assert r_host.status_code == 403

            # VC-01: cross-origin / null Origin rejected on POST (403)
            r_origin = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token, "Origin": "https://evil.example.com"},
                json={"folder_path": str(AMBER_DATASET_DIR)},
            )
            assert r_origin.status_code == 403
            r_null = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token, "Origin": "null"},
                json={"folder_path": str(AMBER_DATASET_DIR)},
            )
            assert r_null.status_code == 403

            # VC-01: restricted system file rejected (403)
            r_etc = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={"input_source": "/etc/passwd"},
            )
            assert r_etc.status_code == 403

            # VC-12: staged upload dir cleaned up after /api/ingest-check
            r_up = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "files": [{"filename": "note.txt", "text": "hello"}],
                },
            )
            assert r_up.status_code == 200, r_up.text
            uploads_root = tmp_path / "runs" / "_ui_uploads"
            assert not uploads_root.exists() or list(uploads_root.iterdir()) == []

            # VC-04: string "false" parsed as False + VC-31: 409 on active duplicate case_id + VC-12 cleanup
            r_run1 = client.post(
                "/api/run",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "case_id": "dup-case-01",
                    "files": [{"filename": "note.txt", "text": "hello"}],
                    "multi_model": "false",
                    "ingest_only": "0",
                    "live_bio_pull": "no",
                },
            )
            assert r_run1.status_code == 202, r_run1.text
            r_run2 = client.post(
                "/api/run",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "case_id": "dup-case-01",
                    "files": [{"filename": "note2.txt", "text": "world"}],
                },
            )
            assert r_run2.status_code == 409
            gate.set()
            job_id = r_run1.json()["job_id"]
            for _ in range(50):
                st = client.get(f"/api/jobs/{job_id}").json()["status"]
                if st == "COMPLETED":
                    break
                time.sleep(0.05)
            assert seen_kwargs[-1]["single_model"] is True
            assert seen_kwargs[-1]["ingest_only"] is False
            assert seen_kwargs[-1]["live_bio_pull"] is False
            assert not uploads_root.exists() or list(uploads_root.iterdir()) == []
    finally:
        gate.set()
        _stop_test_server(server, thread)


def test_local_ui_debug_regressions_separator_regex_csrf_cleanup_and_symlinks(tmp_path: Path) -> None:
    import re
    from patient_harness.ui.server import _is_forbidden_local_input, _parse_multipart_form, render_index_html

    # 1. Markdown table separator regex must NOT be mangled to `(2,)` by Python f-string
    html_out = render_index_html("tok123")
    assert "-(2,)" not in html_out
    assert "/^:?-{2,}:?$/.test" in html_out

    # 2. Empty browser file input in multipart/form-data must be ignored
    empty_mp = (
        b"--B\r\n"
        b'Content-Disposition: form-data; name="files"; filename=""\r\n'
        b"Content-Type: application/octet-stream\r\n\r\n\r\n"
        b"--B--\r\n"
    )
    _fields, files = _parse_multipart_form("multipart/form-data; boundary=B", empty_mp)
    assert files == []

    # 3. Repo .env must be refused as local input
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    env_file = fake_repo / ".env"
    env_file.write_text("DUMMY=1\n", encoding="utf-8")
    assert _is_forbidden_local_input(env_file, repo_root=fake_repo) is True

    # 4. Non-ASCII CSRF header -> 403 (not 500 TypeError) & staged uploads cleaned up on validation error
    server, thread, base_url = _start_test_server(tmp_path)
    try:
        parsed_base = urlparse(base_url)
        conn = http.client.HTTPConnection(parsed_base.hostname or "127.0.0.1", parsed_base.port or 80, timeout=5)
        try:
            conn.request(
                "POST",
                "/api/ingest-check",
                body=b"{}",
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": "2",
                    "X-Second-Look-Token": "\xffbad",
                },
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 403
        finally:
            conn.close()

        with httpx.Client(base_url=base_url) as client:
            r_bad_case = client.post(
                "/api/ingest-check",
                headers={"X-Second-Look-Token": server.csrf_token},
                json={
                    "case_id": "../escape",
                    "files": [{"filename": "phi.txt", "text": "sensitive"}],
                },
            )
            assert r_bad_case.status_code == 400
            uploads_root = tmp_path / "runs" / "_ui_uploads"
            assert not uploads_root.exists() or list(uploads_root.iterdir()) == []

            # 5. Symlinked final/ directory escaping run_dir -> 403
            outside_dir = tmp_path / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "leak.md").write_text("# secret\n", encoding="utf-8")
            job_run_dir = tmp_path / "runs" / "sym-job-01"
            job_run_dir.mkdir(parents=True)
            (job_run_dir / "final").symlink_to(outside_dir)
            meta_file = tmp_path / "runs" / "_ui_jobs" / "sym-job-01.json"
            meta_file.parent.mkdir(parents=True, exist_ok=True)
            meta_file.write_text(json.dumps({"job_id": "sym-job-01", "case_id": "sym-job-01", "status": "COMPLETED"}), encoding="utf-8")
            r_sym_dir = client.get("/api/jobs/sym-job-01/artifact/leak.md")
            assert r_sym_dir.status_code == 403
            r_job_snap = client.get("/api/jobs/sym-job-01")
            assert r_job_snap.status_code == 200
            assert r_job_snap.json()["artifacts"] == []
            assert r_job_snap.json()["reports"] == {}
    finally:
        _stop_test_server(server, thread)


def test_ui_blocks_unverified_drafts_and_stale_final_and_pipeline_archives_prior_final(
    tmp_path: Path,
) -> None:
    from patient_harness.pipeline import PipelineHooks, run_pipeline
    from patient_harness.ui.server import render_index_html

    # HTML/JS explicitly renders an unverified-draft notice when reports_verified is False
    html_text = render_index_html("tok_test")
    assert "No verified final reports were published" in html_text
    assert "unverified_drafts_available" in html_text

    runs_dir = tmp_path / "runs"
    jobs_dir = runs_dir / "_ui_jobs"
    jobs_dir.mkdir(parents=True)

    # Case 1: HALTED_ESCALATION with unverified drafts/ -> hidden from viewer & 403 on download
    d_run = runs_dir / "halted-drafts-case"
    (d_run / "drafts").mkdir(parents=True)
    (d_run / "drafts" / "channel_c_patient_guide.md").write_text("# Unverified Draft\n", encoding="utf-8")
    (jobs_dir / "halted-drafts-case.json").write_text(
        json.dumps(
            {
                "job_id": "halted-drafts-case",
                "case_id": "halted-drafts-case",
                "status": "HALTED_ESCALATION",
                "preflight_passed": False,
                "error_message": "Stage 6A failed",
            }
        ),
        encoding="utf-8",
    )

    # Case 2: FAILED re-run with stale final/ left on disk -> hidden from viewer & 403 on download
    s_run = runs_dir / "stale-final-case"
    (s_run / "final").mkdir(parents=True)
    (s_run / "final" / "channel_c_patient_guide.md").write_text("# Old Verified Report\n", encoding="utf-8")
    (jobs_dir / "stale-final-case.json").write_text(
        json.dumps(
            {
                "job_id": "stale-final-case",
                "case_id": "stale-final-case",
                "status": "FAILED",
                "preflight_passed": False,
                "error_message": "Re-run crashed in Stage 2",
            }
        ),
        encoding="utf-8",
    )

    # Case 3: COMPLETED metadata whose final/case_ledger.json records preflight passed=False -> blocked
    p_run = runs_dir / "bad-preflight-case"
    (p_run / "final").mkdir(parents=True)
    (p_run / "final" / "channel_c_patient_guide.md").write_text("# Bad Report\n", encoding="utf-8")
    (p_run / "final" / "case_ledger.json").write_text(
        json.dumps({"preflight_report": {"passed": False}}),
        encoding="utf-8",
    )
    (jobs_dir / "bad-preflight-case.json").write_text(
        json.dumps(
            {
                "job_id": "bad-preflight-case",
                "case_id": "bad-preflight-case",
                "status": "COMPLETED",
            }
        ),
        encoding="utf-8",
    )

    server, thread, base_url = _start_test_server(tmp_path)
    try:
        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            r1 = client.get("/api/jobs/halted-drafts-case")
            assert r1.status_code == 200
            j1 = r1.json()
            assert j1["reports"] == {}
            assert j1["artifacts"] == []
            assert j1["reports_verified"] is False
            assert j1["reports_source"] == "none"
            assert j1["unverified_drafts_available"] is True
            assert client.get("/api/jobs/halted-drafts-case/artifact/channel_c_patient_guide.md").status_code == 403

            r2 = client.get("/api/jobs/stale-final-case")
            assert r2.status_code == 200
            j2 = r2.json()
            assert j2["reports"] == {}
            assert j2["artifacts"] == []
            assert j2["reports_verified"] is False
            assert client.get("/api/jobs/stale-final-case/artifact/channel_c_patient_guide.md").status_code == 403

            r3 = client.get("/api/jobs/bad-preflight-case")
            assert r3.status_code == 200
            j3 = r3.json()
            assert j3["reports"] == {}
            assert j3["artifacts"] == []
            assert j3["reports_verified"] is False
            assert client.get("/api/jobs/bad-preflight-case/artifact/channel_c_patient_guide.md").status_code == 403
    finally:
        _stop_test_server(server, thread)

    # Case 4: Pipeline non-resume re-run archives existing final/ and drafts/ before running Stage 1
    case_id = "rerun-archive-case"
    prior_run_dir = runs_dir / case_id
    (prior_run_dir / "final").mkdir(parents=True)
    (prior_run_dir / "final" / "channel_c_patient_guide.md").write_text("# Prior Sealed\n", encoding="utf-8")
    (prior_run_dir / "drafts").mkdir(parents=True)
    (prior_run_dir / "drafts" / "channel_c_patient_guide.md").write_text("# Prior Draft\n", encoding="utf-8")

    # Minimal offline bundle + failing Stage 1 hook
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps({"case_id": case_id, "documents": []}), encoding="utf-8")
    case_yaml = tmp_path / "case.yaml"
    case_yaml.write_text(f"case_id: {case_id}\npolicy_mode: PRIVATE_CASE\n", encoding="utf-8")

    def _fail_stage1(_cfg: Any, _bundle: Any) -> Any:
        raise RuntimeError("Simulated Stage 1 failure on re-run")

    with pytest.raises(RuntimeError, match="Simulated Stage 1 failure"):
        run_pipeline(
            case_yaml,
            runs_dir=runs_dir,
            offline_bundle_path=bundle_path,
            resume=False,
            hooks=PipelineHooks(stage1_ingest=_fail_stage1),
        )

    assert not (prior_run_dir / "final").exists()
    archived_finals = list((prior_run_dir / "archive").glob("*/final/channel_c_patient_guide.md"))
    archived_drafts = list((prior_run_dir / "archive").glob("*/drafts/channel_c_patient_guide.md"))
    assert len(archived_finals) == 1
    assert archived_finals[0].read_text(encoding="utf-8") == "# Prior Sealed\n"
    assert len(archived_drafts) == 1
