"""Offline unit tests for `ToolAssistedLocalOpenAIAdapter` and LM Studio launcher."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import subprocess
import threading
from typing import Any

import pytest

from patient_harness.models.base import AdapterProfile, ModelRequest
from patient_harness.models.local_openai_tool import (
    LMSTUDIO_LLAMA_SERVER_TOKEN,
    LocalServerError,
    ToolAssistedLocalOpenAIAdapter,
    detect_served_model,
    expand_launch_argv,
    find_lmstudio_llama_server,
    http_json,
    is_loopback_url,
    strip_thinking,
)


class _ScriptedOpenAIServer:
    """In-process stdlib loopback HTTP server mocking `/v1/chat/completions` & `/api/v0/models`."""

    def __init__(
        self,
        replies: list[tuple[int, dict[str, Any]]],
        *,
        models: list[str] | None = None,
        lmstudio_models: list[dict[str, Any]] | None = None,
    ) -> None:
        self.replies = list(replies)
        self.models = list(models or ["test-local-model"])
        self.lmstudio_models = lmstudio_models
        self.requests: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_ScriptedOpenAIServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    self._send(200, {"data": [{"id": m} for m in parent.models]})
                    return
                if self.path == "/api/v0/models" and parent.lmstudio_models is not None:
                    self._send(200, {"data": parent.lmstudio_models})
                    return
                self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length).decode("utf-8")
                parent.requests.append(json.loads(body))
                if not parent.replies:
                    self._send(500, {"error": "script exhausted"})
                    return
                code, reply = parent.replies.pop(0)
                self._send(code, reply)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def test_strip_thinking_handles_xml_bracket_and_unclosed_tags() -> None:
    assert strip_thinking("<think>scratch\nnotes</think>\n{\"ok\": true}") == '{"ok": true}'
    assert strip_thinking("<thought>abc</thought>{\"ok\": 1}") == '{"ok": 1}'
    assert strip_thinking("[THINK]nemochonk chain[/THINK]\n{\"ok\": 2}") == '{"ok": 2}'
    assert strip_thinking("prefix</think>{\"ok\": 3}") == '{"ok": 3}'
    assert strip_thinking("{\"ok\": 4}<think>trailing cut") == '{"ok": 4}'


def test_find_lmstudio_llama_server_picks_highest_semantic_version(tmp_path: Path) -> None:
    backends = tmp_path / ".lmstudio" / "extensions" / "backends"
    v_old = backends / "llama.cpp-mac-arm64-2.87.1" / "llama-server"
    v_mid = backends / "llama.cpp-mac-arm64-2.9.0" / "llama-server"
    v_new = backends / "llama.cpp-mac-arm64-2.91.0" / "llama-server"
    for fp in (v_old, v_mid, v_new):
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fp.chmod(fp.stat().st_mode | stat.S_IXUSR)

    found = find_lmstudio_llama_server(home=str(tmp_path))
    assert found == str(v_new)

    argv = expand_launch_argv(
        [LMSTUDIO_LLAMA_SERVER_TOKEN, "-m", "~/models/test.gguf", "--flag=~/x"],
        home=str(tmp_path),
    )
    assert argv == [str(v_new), "-m", f"{tmp_path}/models/test.gguf", f"--flag={tmp_path}/x"]


def test_no_network_blocks_non_loopback_but_allows_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_NETWORK", "1")
    assert is_loopback_url("http://127.0.0.1:8083/v1")
    assert is_loopback_url("http://localhost:1234/v1")
    assert not is_loopback_url("https://api.example.com/v1")
    with pytest.raises(LocalServerError, match="NO_NETWORK=1"):
        http_json("https://api.example.com/v1/models")


def test_detect_served_model_uses_lmstudio_api_v0() -> None:
    lm_models = [
        {"id": "downloaded-not-loaded", "type": "llm", "state": "not-loaded"},
        {"id": "embed-model", "type": "embeddings", "state": "loaded"},
        {"id": "active-chat-model", "type": "llm", "state": "loaded"},
    ]
    with _ScriptedOpenAIServer([], lmstudio_models=lm_models) as srv:
        assert detect_served_model(srv.base_url) == "active-chat-model"


def test_tool_assisted_local_adapter_executes_tools_and_reasoning_fallback(tmp_path: Path) -> None:
    scoped_dir = tmp_path / "scoped_case"
    scoped_dir.mkdir()
    baseline = scoped_dir / "case_baseline.json"
    baseline.write_text('{"case_id": "synthetic-1", "note": "exact quote line"}\n', encoding="utf-8")

    # Stub subprocess to intercept bio_query / case_query cleanly offline
    recorded_cmds: list[list[str]] = []

    class FakeSubprocess:
        TimeoutExpired = subprocess.TimeoutExpired

        @staticmethod
        def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            recorded_cmds.append(list(cmd))
            if "bio-query" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout='{"source":"ctgov","status":"RECRUITING"}', stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout='{"action":"abnormal_trends","items":[]}', stderr="")

    replies: list[tuple[int, dict[str, Any]]] = [
        # Turn 1a: server rejects reasoning_effort -> adapter retries cleanly without it
        (400, {"error": "Unsupported parameter: reasoning_effort"}),
        # Turn 1b: model calls case_query, bio_query, and read_case_file (plus a blocked path traversal)
        (
            200,
            {
                "model": "muse-glimmer-1.5-q4-dflash2",
                "usage": {"prompt_tokens": 200, "completion_tokens": 80, "prompt_tokens_details": {"cached_tokens": 50}},
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Let me inspect trends and verify the trial.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "case_query",
                                        "arguments": json.dumps({"action": "abnormal_trends"}),
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "bio_query",
                                        "arguments": json.dumps({"source": "ctgov", "query": "NCT01234567", "full": True}),
                                    },
                                },
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {
                                        "name": "read_case_file",
                                        "arguments": json.dumps({"relative_path": "case_baseline.json"}),
                                    },
                                },
                                {
                                    "id": "call_4",
                                    "type": "function",
                                    "function": {
                                        "name": "read_case_file",
                                        "arguments": json.dumps({"relative_path": "../secret.json"}),
                                    },
                                },
                            ],
                        },
                    }
                ],
            },
        ),
        # Turn 2: model emits final JSON wrapped in <think> tags
        (
            200,
            {
                "model": "muse-glimmer-1.5-q4-dflash2",
                "usage": {"prompt_tokens": 350, "completion_tokens": 120},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '<think>final check</think>{"proposals": [], "comments": [], "treatment_votes": []}',
                        },
                    }
                ],
            },
        ),
    ]

    with _ScriptedOpenAIServer(replies) as srv:
        adapter = ToolAssistedLocalOpenAIAdapter(
            base_url=srv.base_url,
            harness_bin="/fake/second-look",
            subprocess_module=FakeSubprocess,
        )
        req = ModelRequest(
            prompt="Analyze patient record.",
            model_slug="muse-glimmer-1.5-q4-dflash2",
            effort="high",
            profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
            scoped_ro_files=[baseline],
            timeout_s=60.0,
        )
        resp = adapter.invoke(req)

    assert resp.status == "SUCCESS"
    assert resp.adapter == "openai_local"
    assert resp.structured_output == {"proposals": [], "comments": [], "treatment_votes": []}
    assert resp.usage.input_tokens == 550
    assert resp.usage.output_tokens == 200
    assert resp.usage.cache_read_tokens == 50
    assert resp.usage.num_turns == 2
    assert resp.raw_metadata["tool_calls_count"] == 4
    assert len(resp.retry_events) == 1
    assert resp.retry_events[0]["event"] == "dropped_unsupported_reasoning_effort"

    # First request carried reasoning_effort="high", second dropped it cleanly, and
    # temperature defaulted to None (honoring server GGUF-native sampling)
    assert srv.requests[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in srv.requests[1]
    assert "temperature" not in srv.requests[0]

    # Third request (after tool calls) preserved reasoning_content on assistant turn
    # AND sent BOTH tool_call_id AND name for every tool message
    assistant_msgs = [m for m in srv.requests[2]["messages"] if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].get("reasoning_content") == "Let me inspect trends and verify the trial."
    tool_msgs = [m for m in srv.requests[2]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 4
    assert [(m["tool_call_id"], m["name"]) for m in tool_msgs] == [
        ("call_1", "case_query"),
        ("call_2", "bio_query"),
        ("call_3", "read_case_file"),
        ("call_4", "read_case_file"),
    ]
    assert "exact quote line" in tool_msgs[2]["content"]
    assert "ERROR:" in tool_msgs[3]["content"]
    assert len(recorded_cmds) == 2
    assert "--full" in recorded_cmds[1]


def test_bare_mode_omits_tools_and_nudges_once_for_json() -> None:
    replies: list[tuple[int, dict[str, Any]]] = [
        (
            200,
            {
                "model": "nemochonk-nano-95b-iq3xxs-mtp",
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "I need to summarize."}}],
            },
        ),
        (
            200,
            {
                "model": "nemochonk-nano-95b-iq3xxs-mtp",
                "usage": {"prompt_tokens": 140, "completion_tokens": 30},
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"proposals": []}'}}],
            },
        ),
    ]
    with _ScriptedOpenAIServer(replies) as srv:
        adapter = ToolAssistedLocalOpenAIAdapter(base_url=srv.base_url)
        req = ModelRequest(
            prompt="Bare prompt",
            model_slug="nemochonk-nano-95b-iq3xxs-mtp",
            effort="high",
            profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
            timeout_s=30.0,
        )
        resp = adapter.invoke(req)

    assert "tools" not in srv.requests[0]
    assert srv.requests[0]["reasoning_effort"] == "high"
    assert resp.structured_output == {"proposals": []}
    assert resp.retry_events and resp.retry_events[0]["event"] == "nudge_for_strict_json"


def test_benchmark_runners_instantiate_local_openai_adapters() -> None:
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from benchmarks.amber_cove_cedar.runner import _instantiate_adapter as acc_inst
    from benchmarks.kind_fern_shore.runner import _instantiate_bare_adapter as kfs_inst
    from benchmarks.synthetic_holdout.runner import _instantiate_adapter as ho_inst

    for fn in (kfs_inst, acc_inst, ho_inst):
        for name in ("openai_local", "lmstudio"):
            a1 = fn(name, tool_assisted=True)
            a2 = fn(name, tool_assisted=False)
            assert isinstance(a1, ToolAssistedLocalOpenAIAdapter)
            assert isinstance(a2, ToolAssistedLocalOpenAIAdapter)
