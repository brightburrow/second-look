"""T19 [MVP] Offline mocked unit & contract test suite for the 3-family multi-LLM adapter & router layer.

Covers every invariant across `base.py`, `agy_cli.py`, `kimi_cli.py`,
`kimi_platform.py`, and `router.py` with zero live network or CLI calls.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from patient_harness.models import (
    FORBIDDEN_K3_PARAMS,
    KIMI_CODE_ALLOWED_MODELS,
    KIMI_CODE_TOOLS_DISABLED_VALUE,
    KIMI_DISABLED_TOOLS,
    KIMI_FORBIDDEN_FLAGS,
    KIMI_MAX_PAYLOAD_BYTES,
    KIMI_PLATFORM_ALLOWED_MODELS,
    SUBPROCESS_TIMEOUT_PAD_S,
    AdapterProfile,
    AgyCliAdapter,
    FailClosedAdapterError,
    KimiCodeCliAdapter,
    KimiCodeQuotaClassifier,
    KimiPlatformApiAdapter,
    LLMAdapter,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    ModelRouter,
    QuotaPauseError,
    TokenUsage,
    TransientRateLimitError,
    classify_platform_error,
    merge_cumulative_usage,
    normalize_agy_usage,
    parse_kimi_stream_json,
    parse_last_json_dict,
    scrub_subprocess_env,
    split_model_effort,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Base env scrubber & protocol contracts
# ---------------------------------------------------------------------------


def test_scrub_subprocess_env_preserves_safe_and_strips_secrets() -> None:
    dirty_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/Users/tester",
        "TMPDIR": "/tmp",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "SSL_CERT_FILE": "/etc/ssl/cert.pem",
        "KIMI_CODE_HOME": "/Users/tester/.kimi-code",
        # Forbidden secrets & overrides:
        "TRIANGLE_API_KEY": "tak_secret_123",
        "MOONSHOT_API_KEY": "sk-moonshot-secret",
        "KIMI_API_KEY": "sk-kimi-secret",
        "KIMI_MODEL_NAME": "evil-override",
        "KIMI_MODEL_API_KEY": "sk-override",
        "KIMI_MODEL_THINKING_EFFORT": "off",
        "KIMI_CODE_IDENTITY_DEVICE_ID": "spoofed-device",
        "KIMI_CODE_CUSTOM_HEADERS": '{"User-Agent":"spoof"}',
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "OPENAI_API_KEY": "sk-openai-secret",
        "GCP_PROJECT": "secret-proj",
        "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/sa.json",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "AWS_ACCESS_KEY_ID": "AKIA_TEST",
        "GEMINI_API_KEY": "AIzaSySecret",
        "UNRELATED_PRIVATE_VAR": "should_be_stripped",
    }

    # Agy-style scrub (no KIMI_CODE_HOME, no thinking effort)
    agy_env = scrub_subprocess_env(dirty_env, include_kimi_home=False)
    assert agy_env == {
        "PATH": "/usr/bin:/bin",
        "HOME": "/Users/tester",
        "TMPDIR": "/tmp",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "SSL_CERT_FILE": "/etc/ssl/cert.pem",
    }
    for forbidden in (
        "TRIANGLE_API_KEY",
        "MOONSHOT_API_KEY",
        "KIMI_API_KEY",
        "KIMI_CODE_HOME",
        "KIMI_MODEL_NAME",
        "KIMI_MODEL_API_KEY",
        "KIMI_MODEL_THINKING_EFFORT",
        "KIMI_CODE_IDENTITY_DEVICE_ID",
        "KIMI_CODE_CUSTOM_HEADERS",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GCP_PROJECT",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "GEMINI_API_KEY",
        "UNRELATED_PRIVATE_VAR",
    ):
        assert forbidden not in agy_env

    # Kimi-style scrub (preserves KIMI_CODE_HOME + explicit KIMI_MODEL_THINKING_EFFORT only)
    kimi_env = scrub_subprocess_env(
        dirty_env,
        include_kimi_home=True,
        kimi_thinking_effort="high",
    )
    assert kimi_env["KIMI_CODE_HOME"] == "/Users/tester/.kimi-code"
    assert kimi_env["KIMI_MODEL_THINKING_EFFORT"] == "high"
    assert "KIMI_MODEL_NAME" not in kimi_env
    assert "KIMI_MODEL_API_KEY" not in kimi_env
    assert "KIMI_CODE_IDENTITY_DEVICE_ID" not in kimi_env
    assert "TRIANGLE_API_KEY" not in kimi_env
    assert "MOONSHOT_API_KEY" not in kimi_env
    assert "KIMI_API_KEY" not in kimi_env

    # Disabling Kimi thinking is rejected fail-closed
    with pytest.raises(FailClosedAdapterError):
        scrub_subprocess_env(dirty_env, include_kimi_home=True, kimi_thinking_effort="off")

    # Smuggling forbidden vars via extra_env is rejected fail-closed
    with pytest.raises(FailClosedAdapterError):
        scrub_subprocess_env(dirty_env, extra_env={"KIMI_CODE_IDENTITY_SPOOF": "1"})


def test_adapters_satisfy_llm_adapter_protocol(tmp_path: Path) -> None:
    agent_md = tmp_path / "agent.md"
    agent_md.write_text("---\nname: test\ntools: []\nsubagents: []\n---\nJSON only.\n", encoding="utf-8")

    assert isinstance(AgyCliAdapter(agy_bin="agy"), LLMAdapter)
    assert isinstance(KimiCodeCliAdapter(agent_file=agent_md, kimi_bin="kimi"), LLMAdapter)
    assert isinstance(KimiPlatformApiAdapter(api_key="ms-test-key"), LLMAdapter)


# ---------------------------------------------------------------------------
# 2. AgyCliAdapter (`agy` v1.6.4) contracts
# ---------------------------------------------------------------------------


def test_agy_split_model_effort_rules() -> None:
    assert split_model_effort("gemini-4-neon-xhigh") == ("gemini-4-neon", "xhigh")
    assert split_model_effort("gemini-4-neon-low") == ("gemini-4-neon", "low")
    assert split_model_effort("gemini-4-neon-low", "high") == ("gemini-4-neon", "high")
    assert split_model_effort("claude-opus-5-5-high") == ("claude-opus-5-5", "high")
    assert split_model_effort("claude-sonnet-5-5-medium") == ("claude-sonnet-5-5", "medium")
    # Preserve gemini-helium-* (NO -4- prefix!)
    assert split_model_effort("gemini-helium-high") == ("gemini-helium", "high")
    assert split_model_effort("gemini-helium-xhigh") == ("gemini-helium", "xhigh")

    # Orchestrator NEVER gets --effort even if caller requests one
    assert split_model_effort("gemini-pro-orchestrator") == ("gemini-pro-orchestrator", None)
    assert split_model_effort("gemini-pro-orchestrator-neon") == ("gemini-pro-orchestrator-neon", None)
    assert split_model_effort("gemini-pro-orchestrator-neon", "high") == ("gemini-pro-orchestrator-neon", None)

    adapter = AgyCliAdapter(agy_bin="/usr/local/bin/agy")
    orch_cmd = adapter.build_command(
        ModelRequest(prompt="test", model_slug="gemini-pro-orchestrator-neon", effort="high")
    )
    assert "--effort" not in orch_cmd
    assert "gemini-pro-orchestrator-neon" in orch_cmd

    # Reject mistyped gemini-4-helium-* and unsupported gemini-4-carbon-xhigh
    with pytest.raises(FailClosedAdapterError, match="NO '-4-'"):
        split_model_effort("gemini-4-helium-high")
    with pytest.raises(FailClosedAdapterError, match="xhigh"):
        split_model_effort("gemini-4-carbon-xhigh")


def test_agy_parse_last_json_dict_survives_preambles() -> None:
    noisy_stdout = (
        "Notice: starting embedded server {not valid json}\n"
        '{"event":"boot","ok":true}\n'
        "Warning: cache cold\n"
        '{"conversation_id":"conv-9","status":"SUCCESS","response":"final answer","usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}\n'
    )
    parsed = parse_last_json_dict(noisy_stdout)
    assert parsed is not None
    assert parsed["status"] == "SUCCESS"
    assert parsed["conversation_id"] == "conv-9"
    assert parsed["response"] == "final answer"
    assert parse_last_json_dict("no json here") is None


def test_agy_usage_accounting_and_cumulative_max_merge() -> None:
    # Verified agy v1.6.4 envelope example: output_tokens (657) already includes thinking_tokens (616),
    # cache_read_tokens (8113) overlaps input_tokens (10415), total_tokens = 11072.
    u1 = normalize_agy_usage(
        {
            "input_tokens": 10415,
            "output_tokens": 657,
            "thinking_tokens": 616,
            "cache_read_tokens": 8113,
            "total_tokens": 11072,
        },
        num_turns=1,
    )
    assert u1.output_tokens == 657  # thinking_tokens NOT added onto output_tokens
    assert u1.thinking_tokens == 616
    assert u1.total_tokens == 11072

    # When total_tokens is absent, still never add thinking_tokens onto output_tokens
    u_no_total = normalize_agy_usage(
        {"input_tokens": 1000, "output_tokens": 300, "thinking_tokens": 250, "cache_read_tokens": 800}
    )
    assert u_no_total.total_tokens == 1300

    # Resumed --conversation call returns cumulative totals; merge uses max(), NEVER sums!
    u2 = normalize_agy_usage(
        {
            "input_tokens": 12000,
            "output_tokens": 950,
            "thinking_tokens": 800,
            "cache_read_tokens": 9500,
            "total_tokens": 12950,
        },
        num_turns=2,
    )
    merged = merge_cumulative_usage(u1, u2)
    assert merged.input_tokens == 12000
    assert merged.output_tokens == 950
    assert merged.thinking_tokens == 800
    assert merged.cache_read_tokens == 9500
    assert merged.total_tokens == 12950
    assert merged.num_turns == 2


def test_agy_profile_a_pure_text_zero_tool_command_env_and_timeout_padding() -> None:
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["cwd"] = kwargs["cwd"]
        captured["cwd_contents"] = list(Path(kwargs["cwd"]).iterdir())
        captured["env"] = kwargs["env"]
        captured["timeout"] = kwargs["timeout"]
        envelope = {
            "conversation_id": "conv-1",
            "status": "SUCCESS",
            "response": '{"ok": true}',
            "structured_output": {"ok": True},
            "duration_seconds": 1.2,
            "num_turns": 1,
            "usage": {"input_tokens": 100, "output_tokens": 40, "thinking_tokens": 30, "total_tokens": 140},
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=f"Notice: boot\n{json.dumps(envelope)}", stderr="")

    adapter = AgyCliAdapter(
        agy_bin="/usr/local/bin/agy",
        base_env={"PATH": "/usr/bin", "HOME": "/Users/test", "TRIANGLE_API_KEY": "tak_leak"},
    )
    req = ModelRequest(
        prompt="Analyze packet",
        system_prompt="Return JSON only.",
        model_slug="gemini-4-neon-xhigh",
        profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
        json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
        timeout_s=120.0,
    )

    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=fake_run):
        resp = adapter.invoke(req)

    assert resp.status == "SUCCESS"
    assert resp.model_family == ModelFamily.GEMINI
    assert resp.structured_output == {"ok": True}
    assert resp.usage.total_tokens == 140
    assert captured["cwd_contents"] == []  # Strictly empty temp cwd
    assert "TRIANGLE_API_KEY" not in captured["env"]
    assert captured["timeout"] >= 120.0 + 40.0
    assert captured["timeout"] == 120.0 + SUBPROCESS_TIMEOUT_PAD_S

    cmd = captured["cmd"]
    assert cmd[0] == "/usr/local/bin/agy"
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "gemini-4-neon"
    assert "--effort" in cmd and cmd[cmd.index("--effort") + 1] == "xhigh"
    assert "--output-format" in cmd and cmd[cmd.index("--output-format") + 1] == "json"
    assert "--json-schema" in cmd
    assert "--print-timeout" in cmd and cmd[cmd.index("--print-timeout") + 1] == "120s"
    assert "--sandbox" in cmd
    assert "--disable-slash-commands" in cmd
    assert "--no-server" in cmd
    settings_json = cmd[cmd.index("--settings") + 1]
    assert json.loads(settings_json) == {"agentMode": "", "toolPermission": "strict"}

    # Timeout padding < 40s is rejected
    with pytest.raises(ValueError):
        AgyCliAdapter(timeout_pad_s=15.0)


def test_agy_profile_b_scoped_read_only_and_stage6b_python_exec_gate(tmp_path: Path) -> None:
    allowed_pdf = tmp_path / "draft_channel_a.pdf"
    allowed_pdf.write_bytes(b"%PDF-1.4 mock")
    secret_sibling = tmp_path / "pipeline_secret.py"
    secret_sibling.write_text("SECRET = 'do_not_expose'\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cwd = Path(kwargs["cwd"])
        captured["cmd"] = cmd
        captured["cwd"] = str(cwd)
        captured["files"] = sorted(p.name for p in cwd.iterdir())
        copied = cwd / "draft_channel_a.pdf"
        captured["is_readonly"] = (copied.stat().st_mode & stat.S_IWUSR) == 0
        envelope = {"status": "SUCCESS", "response": "VERDICT: PASS", "num_turns": 1, "usage": {"total_tokens": 50}}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

    adapter = AgyCliAdapter(agy_bin="agy", base_env={"PATH": "/usr/bin", "HOME": "/Users/test"})

    # Stage 6C read-only visual audit: ONLY read_file(<scoped_ro_dir>), NO command(python3)
    req_6c = ModelRequest(
        prompt="Audit PDF visually",
        model_slug="claude-opus-5-5-high",
        profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
        scoped_ro_files=[allowed_pdf],
        allow_python_exec=False,
        stage="stage6c",
    )
    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=fake_run):
        resp_6c = adapter.invoke(req_6c)
    assert resp_6c.status == "SUCCESS"
    assert resp_6c.model_family == ModelFamily.CLAUDE
    assert captured["files"] == ["draft_channel_a.pdf"]
    assert "pipeline_secret.py" not in captured["files"]
    assert captured["is_readonly"] is True
    settings_6c = json.loads(captured["cmd"][captured["cmd"].index("--settings") + 1])
    assert settings_6c == {
        "agentMode": "",
        "toolPermission": "proceed-in-sandbox",
        "permissions": {"allow": [f"read_file({captured['cwd']})"]},
    }

    # Stage 6B clean-room recompute: adds command(python3)
    req_6b = ModelRequest(
        prompt="Recompute headline numbers",
        model_slug="claude-sonnet-5-5-high",
        profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
        scoped_ro_files=[allowed_pdf],
        allow_python_exec=True,
        stage="stage6b",
    )
    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=fake_run):
        adapter.invoke(req_6b)
    settings_6b = json.loads(captured["cmd"][captured["cmd"].index("--settings") + 1])
    assert settings_6b["permissions"]["allow"] == [f"read_file({captured['cwd']})", "command(python3)"]

    # Stage 6C MUST NOT allow allow_python_exec=True
    with pytest.raises(FailClosedAdapterError, match="Stage 6B"):
        adapter.invoke(
            ModelRequest(
                prompt="Sneaky exec",
                model_slug="claude-opus-5-5-high",
                profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
                scoped_ro_files=[allowed_pdf],
                allow_python_exec=True,
                stage="stage6c",
            )
        )

    # Profile A MUST NOT allow allow_python_exec=True
    with pytest.raises(FailClosedAdapterError):
        adapter.invoke(
            ModelRequest(
                prompt="Sneaky exec",
                model_slug="gemini-4-neon-xhigh",
                profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
                allow_python_exec=True,
            )
        )


def test_agy_exit_code_waiting_timeout_and_quota_preflight() -> None:
    adapter = AgyCliAdapter(agy_bin="agy", base_env={"PATH": "/usr/bin", "HOME": "/Users/test"})
    req = ModelRequest(prompt="test", model_slug="gemini-4-neon-xhigh")

    # 1. returncode != 0 REJECTS status == "SUCCESS"
    with patch(
        "patient_harness.models.agy_cli.subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["agy"], 1, stdout=json.dumps({"status": "SUCCESS", "response": "fake ok"}), stderr="crash"
        ),
    ):
        with pytest.raises(FailClosedAdapterError) as exc_info:
            adapter.invoke(req)
        assert exc_info.value.reason_code == "nonzero_exit_rejected_success"

    # 2. status == "WAITING" raises FailClosedAdapterError
    with patch(
        "patient_harness.models.agy_cli.subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["agy"], 0, stdout=json.dumps({"status": "WAITING", "response": ""}), stderr=""
        ),
    ):
        with pytest.raises(FailClosedAdapterError) as exc_info:
            adapter.invoke(req)
        assert exc_info.value.reason_code == "agy_waiting_tool_approval"

    # 2b. Headless auto-denied tool (`rc=0, status=SUCCESS, response="", denied_actions=[...]`) fails closed
    with patch(
        "patient_harness.models.agy_cli.subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["agy"],
            0,
            stdout=json.dumps(
                {
                    "status": "SUCCESS",
                    "response": "",
                    "denied_actions": [{"action": "command", "display_name": "Bash"}],
                }
            ),
            stderr='agy: no output produced — a tool required the "command" permission',
        ),
    ):
        with pytest.raises(FailClosedAdapterError) as exc_info:
            adapter.invoke(req)
        assert exc_info.value.reason_code == "agy_denied_actions"
        assert "Bash" in str(exc_info.value)

    # 2c. Empty SUCCESS response without structured_output fails closed
    with patch(
        "patient_harness.models.agy_cli.subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["agy"], 0, stdout=json.dumps({"status": "SUCCESS", "response": ""}), stderr=""
        ),
    ):
        with pytest.raises(FailClosedAdapterError) as exc_info:
            adapter.invoke(req)
        assert exc_info.value.reason_code == "agy_empty_response"

    # 2d. PURE_TEXT_ZERO_TOOL injects explicit zero-tool directive on first turn, not on --conversation resume
    cmd_first = adapter.build_command(
        ModelRequest(prompt="Analyze case", model_slug="gemini-helium-xhigh", profile=AdapterProfile.PURE_TEXT_ZERO_TOOL)
    )
    assert "PURE_TEXT_ZERO_TOOL" in cmd_first[cmd_first.index("-p") + 1]
    cmd_resume = adapter.build_command(
        ModelRequest(
            prompt="Continue",
            model_slug="gemini-helium-xhigh",
            profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
            conversation_id="conv-42",
        )
    )
    assert "PURE_TEXT_ZERO_TOOL" not in cmd_resume[cmd_resume.index("-p") + 1]

    # 3. status == "TIMEOUT" preserved for BOTH rc == 0 and rc == 1
    for rc in (0, 1):
        with patch(
            "patient_harness.models.agy_cli.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["agy"], rc, stdout=json.dumps({"status": "TIMEOUT", "response": "partial"}), stderr=""
            ),
        ):
            resp = adapter.invoke(req)
            assert resp.status == "TIMEOUT"
            assert resp.raw_metadata["returncode"] == rc

    # 4. Quota exhaustion during invoke raises QuotaPauseError (no_downgrade_pause)
    with patch(
        "patient_harness.models.agy_cli.subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["agy"],
            1,
            stdout=json.dumps(
                {
                    "status": "ERROR",
                    "error": "Model quota exhausted; resets at 2027-01-01T21:53:51Z",
                }
            ),
            stderr="",
        ),
    ):
        with pytest.raises(QuotaPauseError) as q_exc:
            adapter.invoke(req)
        assert q_exc.value.policy == "no_downgrade_pause"
        assert q_exc.value.reset_time == "2027-01-01T21:53:51Z"

    # 5. check_quota_preflight() parses `.command.data.groups`
    usage_ok_payload = {
        "command": {
            "name": "usage",
            "data": {
                "groups": [
                    {
                        "name": "gemini-4-neon",
                        "models": ["gemini-4-neon-xhigh"],
                        "remaining_percent": 42.0,
                        "reset_time": "2027-01-01T21:53:51Z",
                    }
                ]
            },
        }
    }
    with patch(
        "patient_harness.models.agy_cli.subprocess.run",
        return_value=subprocess.CompletedProcess(["agy", "usage", "--json"], 0, stdout=json.dumps(usage_ok_payload), stderr=""),
    ):
        preflight = adapter.check_quota_preflight(model_slug="gemini-4-neon-xhigh")
        assert preflight.ok is True
        assert len(preflight.groups) == 1

    usage_exhausted_payload = {
        "command": {
            "name": "usage",
            "data": {
                "groups": [
                    {
                        "name": "claude-opus-5-5",
                        "models": ["claude-opus-5-5-high"],
                        "remaining_percent": 0.0,
                        "reset_time": "2027-01-02T05:00:00Z",
                    }
                ]
            },
        }
    }
    with patch(
        "patient_harness.models.agy_cli.subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["agy", "usage", "--json"], 0, stdout=json.dumps(usage_exhausted_payload), stderr=""
        ),
    ):
        with pytest.raises(QuotaPauseError) as qp:
            adapter.check_quota_preflight(model_slug="claude-opus-5-5-high")
        assert qp.value.policy == "no_downgrade_pause"
        assert qp.value.reset_time == "2027-01-02T05:00:00Z"


def test_agy_scoped_ro_denied_actions_recovery_and_fail_closed_boundaries(tmp_path: Path) -> None:
    staged_doc = tmp_path / "case_baseline.json"
    staged_doc.write_text('{"case": "synthetic"}', encoding="utf-8")

    # (a) SCOPED_READ_ONLY_INSPECTION recovers cleanly on Turn 2 via --conversation nudge
    #     inside the SAME scoped_ro_dir & --settings, merging cumulative usage with max().
    calls: list[dict[str, Any]] = []
    envelopes = iter(
        [
            {
                "conversation_id": "conv-recover-1",
                "status": "SUCCESS",
                "response": "",
                "num_turns": 1,
                "duration_seconds": 16.0,
                "denied_actions": [{"action": "command", "display_name": "Bash"}],
                "usage": {
                    "input_tokens": 10000,
                    "output_tokens": 250,
                    "thinking_tokens": 200,
                    "cache_read_tokens": 5000,
                    "total_tokens": 10250,
                },
            },
            {
                "conversation_id": "conv-recover-1",
                "status": "SUCCESS",
                "response": '{"verdict": "RECOVERED"}',
                "structured_output": {"verdict": "RECOVERED"},
                "num_turns": 3,
                "duration_seconds": 42.5,
                "denied_actions": None,
                "usage": {
                    "input_tokens": 14500,
                    "output_tokens": 900,
                    "thinking_tokens": 150,  # Lower than Turn 1 -> max() preserves 200!
                    "cache_read_tokens": 11000,
                    "total_tokens": 15400,
                },
            },
        ]
    )

    def _fake_recover_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"cmd": list(cmd), "cwd": kwargs["cwd"], "cwd_exists": Path(kwargs["cwd"]).is_dir()})
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(next(envelopes)), stderr="")

    adapter = AgyCliAdapter(agy_bin="/usr/local/bin/agy", base_env={"PATH": "/usr/bin", "HOME": "/Users/test"})
    assert adapter.max_denied_recoveries == 2
    req_ro = ModelRequest(
        prompt="Inspect staged workspace and return JSON.",
        model_slug="claude-opus-5-5-high",
        profile=AdapterProfile.SCOPED_READ_ONLY_INSPECTION,
        scoped_ro_files=[staged_doc],
        timeout_s=300.0,
    )
    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=_fake_recover_run):
        resp = adapter.invoke(req_ro)

    assert len(calls) == 2
    assert resp.status == "SUCCESS"
    assert resp.structured_output == {"verdict": "RECOVERED"}
    assert resp.conversation_id == "conv-recover-1"
    # Cumulative usage merged via max(), NEVER double-counted!
    assert resp.usage.input_tokens == 14500
    assert resp.usage.output_tokens == 900
    assert resp.usage.thinking_tokens == 200
    assert resp.usage.cache_read_tokens == 11000
    assert resp.usage.total_tokens == 15400
    assert resp.usage.num_turns == 3
    assert resp.duration_seconds == pytest.approx(58.5)
    assert resp.raw_metadata["denied_recovery_attempts"] == 1
    assert len(resp.raw_metadata["recovered_denied_actions"]) == 1

    # Turn 2 MUST run in the exact same scoped_ro_dir with the exact same --settings + --conversation
    assert calls[0]["cwd"] == calls[1]["cwd"]
    assert not Path(calls[0]["cwd"]).exists()  # Cleaned up in finally
    cmd1, cmd2 = calls[0]["cmd"], calls[1]["cmd"]
    assert "--conversation" not in cmd1
    assert cmd2[cmd2.index("--conversation") + 1] == "conv-recover-1"
    assert cmd1[cmd1.index("--settings") + 1] == cmd2[cmd2.index("--settings") + 1]
    nudge_text = cmd2[cmd2.index("-p") + 1]
    assert "auto-denied by the read-only sandbox" in nudge_text
    assert "`ls`" in nudge_text and "`cat`" in nudge_text and "`write_file`" in nudge_text
    assert "`read_file`" in nudge_text

    # (b1) Fails closed (`agy_denied_actions`) when bounded retries are exhausted (1 initial + 2 retries = 3 calls)
    exhaust_calls: list[list[str]] = []

    def _always_denied_with_conv(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        exhaust_calls.append(list(cmd))
        env_out = {
            "conversation_id": "conv-stubborn",
            "status": "SUCCESS",
            "response": "",
            "num_turns": len(exhaust_calls),
            "denied_actions": [{"action": "command", "display_name": "Bash"}],
            "usage": {"input_tokens": 5000, "output_tokens": 100, "total_tokens": 5100},
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(env_out), stderr="")

    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=_always_denied_with_conv):
        with pytest.raises(FailClosedAdapterError) as exc_exhaust:
            adapter.invoke(req_ro)
    assert exc_exhaust.value.reason_code == "agy_denied_actions"
    assert len(exhaust_calls) == 3  # Turn 1 + 2 bounded retries
    assert "--conversation" not in exhaust_calls[0]
    assert exhaust_calls[1][exhaust_calls[1].index("--conversation") + 1] == "conv-stubborn"
    assert exhaust_calls[2][exhaust_calls[2].index("--conversation") + 1] == "conv-stubborn"

    # (b2) Fails closed immediately (1 call) when conversation_id is missing/empty
    no_conv_calls: list[list[str]] = []

    def _denied_without_conv(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        no_conv_calls.append(list(cmd))
        env_out = {
            "conversation_id": "",
            "status": "SUCCESS",
            "response": "",
            "denied_actions": [{"action": "write_file", "display_name": "Write"}],
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(env_out), stderr="")

    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=_denied_without_conv):
        with pytest.raises(FailClosedAdapterError) as exc_noconv:
            adapter.invoke(req_ro)
    assert exc_noconv.value.reason_code == "agy_denied_actions"
    assert len(no_conv_calls) == 1

    # (b3) Negative max_denied_recoveries rejected; max_denied_recoveries=0 fails on Turn 1 even with conversation_id
    with pytest.raises(ValueError, match="max_denied_recoveries"):
        AgyCliAdapter(max_denied_recoveries=-1)

    zero_retry_adapter = AgyCliAdapter(
        agy_bin="agy",
        base_env={"PATH": "/usr/bin", "HOME": "/Users/test"},
        max_denied_recoveries=0,
    )
    zero_calls: list[list[str]] = []

    def _denied_for_zero(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        zero_calls.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "conversation_id": "conv-no-retry",
                    "status": "SUCCESS",
                    "response": "",
                    "denied_actions": [{"action": "command", "display_name": "Bash"}],
                }
            ),
            stderr="",
        )

    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=_denied_for_zero):
        with pytest.raises(FailClosedAdapterError) as exc_zero:
            zero_retry_adapter.invoke(req_ro)
    assert exc_zero.value.reason_code == "agy_denied_actions"
    assert len(zero_calls) == 1

    # (c) PURE_TEXT_ZERO_TOOL MUST still fail closed immediately on Turn 1 even with a valid conversation_id
    pure_calls: list[list[str]] = []

    def _pure_denied(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        pure_calls.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "conversation_id": "conv-pure-denied",
                    "status": "SUCCESS",
                    "response": "",
                    "denied_actions": [{"action": "command", "display_name": "Bash"}],
                }
            ),
            stderr="",
        )

    req_pure = ModelRequest(
        prompt="Pure text analysis",
        model_slug="claude-opus-5-5-high",
        profile=AdapterProfile.PURE_TEXT_ZERO_TOOL,
    )
    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=_pure_denied):
        with pytest.raises(FailClosedAdapterError) as exc_pure:
            adapter.invoke(req_pure)
    assert exc_pure.value.reason_code == "agy_denied_actions"
    assert len(pure_calls) == 1


# ---------------------------------------------------------------------------
# 3. KimiCodeCliAdapter (`@moonshot-ai/kimi-code` v2.11.1) & KimiCodeQuotaClassifier
# ---------------------------------------------------------------------------


def test_kimi_cli_allowlist_blocks_typos_and_k2_fallback(tmp_path: Path) -> None:
    agent_md = tmp_path / "kimi_agent.md"
    agent_md.write_text("---\nname: zt\ntools: []\nsubagents: []\n---\nJSON only.\n", encoding="utf-8")
    adapter = KimiCodeCliAdapter(agent_file=agent_md, kimi_bin="kimi")

    assert len(KIMI_CODE_ALLOWED_MODELS) == 7
    for slug in KIMI_CODE_ALLOWED_MODELS:
        assert adapter.validate_model_slug(slug) == slug

    for bad_slug in (
        "kimi-code/k3.1-proo",
        "kimi-code/k3.1-pro[1m]",
        "k3.1-pro",
        "kimi-k3.1-pro",
        "kimi-k2.5",
        "kimi-code/k2.8-preview",
    ):
        with pytest.raises(FailClosedAdapterError) as exc:
            adapter.validate_model_slug(bad_slug)
        assert exc.value.reason_code == "model_allowlist_violation"


def test_kimi_cli_resolves_default_kimi_code_home_binary_when_not_on_path(tmp_path: Path) -> None:
    agent_md = tmp_path / "kimi_agent.md"
    agent_md.write_text("---\nname: zt\ntools: []\nsubagents: []\n---\nJSON only.\n", encoding="utf-8")

    fake_home = tmp_path / "fake_home"
    kimi_exe = fake_home / ".kimi-code" / "bin" / "kimi"
    kimi_exe.parent.mkdir(parents=True)
    kimi_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    kimi_exe.chmod(0o755)

    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()

    # Non-login PATH without ~/.kimi-code/bin resolves ~/.kimi-code/bin/kimi cleanly
    adapter = KimiCodeCliAdapter(
        agent_file=agent_md,
        base_env={"PATH": str(empty_bin), "HOME": str(fake_home)},
    )
    assert adapter.kimi_bin == str(kimi_exe)

    # Explicit kimi_code_home takes precedence over HOME/.kimi-code
    custom_home = tmp_path / "custom_kimi_home"
    custom_exe = custom_home / "bin" / "kimi"
    custom_exe.parent.mkdir(parents=True)
    custom_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    custom_exe.chmod(0o755)
    adapter_custom = KimiCodeCliAdapter(
        agent_file=agent_md,
        kimi_code_home=str(custom_home),
        base_env={"PATH": str(empty_bin), "HOME": str(fake_home)},
    )
    assert adapter_custom.kimi_bin == str(custom_exe)


def test_kimi_cli_command_abs_agent_path_21_tools_env_and_stream_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Create agent_file via a RELATIVE path to prove it resolves to absolute BEFORE spawning in empty temp cwd!
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    agent_md = cfg_dir / "kimi_zero_tool_agent.md"
    agent_md.write_text("---\nname: zt\ntools: []\nsubagents: []\n---\nJSON only.\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["cwd"] = kwargs["cwd"]
        captured["cwd_contents"] = list(Path(kwargs["cwd"]).iterdir())
        captured["env"] = kwargs["env"]
        captured["input"] = kwargs["input"]
        stream_lines = [
            json.dumps({"role": "meta", "type": "system.version", "version": "2.11.1"}),
            json.dumps(
                {
                    "role": "meta",
                    "type": "turn.step.retrying",
                    "failed_attempt": 1,
                    "next_attempt": 2,
                    "max_attempts": 2,
                    "delay_ms": 1500,
                    "error_name": "APIProviderRateLimitError",
                    "status_code": 429,
                }
            ),
            json.dumps(
                {
                    "role": "assistant",
                    "content": '{"hypotheses": ["vorasidenib_soc"]}',
                    "usage": {"input_tokens": 500, "output_tokens": 120, "thinking_tokens": 90, "total_tokens": 620},
                }
            ),
            json.dumps({"role": "meta", "type": "session.resume_hint", "session_id": "sess-42"}),
        ]
        return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(stream_lines) + "\n", stderr="")

    dirty_env = {
        "PATH": "/usr/bin",
        "HOME": "/Users/test",
        "KIMI_CODE_HOME": "/Users/test/.kimi-code",
        "KIMI_API_KEY": "sk-kimi-leak",
        "MOONSHOT_API_KEY": "ms-leak",
        "TRIANGLE_API_KEY": "tak_leak",
        "KIMI_MODEL_NAME": "hijack",
        "KIMI_CODE_IDENTITY_DEVICE_ID": "spoof",
        "ANTHROPIC_API_KEY": "sk-ant-leak",
        "OPENAI_API_KEY": "sk-openai-leak",
    }

    adapter = KimiCodeCliAdapter(
        agent_file=Path("config/kimi_zero_tool_agent.md"),  # relative!
        kimi_bin="/usr/local/bin/kimi",
        base_env=dirty_env,
    )
    req = ModelRequest(
        prompt="Generate Stage 4 proposals",
        model_slug="kimi-code/k3.1-pro",
        effort="high",
        json_schema={"type": "object"},
    )
    with patch("patient_harness.models.kimi_cli.subprocess.run", side_effect=fake_run):
        resp = adapter.invoke(req)

    assert resp.status == "SUCCESS"
    assert resp.model_family == ModelFamily.KIMI
    assert resp.structured_output == {"hypotheses": ["vorasidenib_soc"]}
    assert resp.conversation_id == "sess-42"
    assert resp.usage.total_tokens == 620
    assert len(resp.retry_events) == 1
    assert resp.retry_events[0]["type"] == "turn.step.retrying"

    # Verify empty cwd and resolved absolute --agent-file
    assert captured["cwd_contents"] == []
    cmd = captured["cmd"]
    assert cmd[:5] == ["/usr/local/bin/kimi", "-p", "--stdin", "--output-format", "stream-json"]
    assert cmd[cmd.index("-m") + 1] == "kimi-code/k3.1-pro"
    agent_arg = Path(cmd[cmd.index("--agent-file") + 1])
    assert agent_arg.is_absolute()
    assert agent_arg == agent_md.resolve()
    assert "--skills-dir" in cmd
    assert KIMI_FORBIDDEN_FLAGS.isdisjoint(cmd)

    # Verify exact 21-tool KIMI_CODE_TOOLS_DISABLED (never "*") and scrubbed env
    env = captured["env"]
    assert len(KIMI_DISABLED_TOOLS) == 21
    assert env["KIMI_CODE_TOOLS_DISABLED"] == KIMI_CODE_TOOLS_DISABLED_VALUE
    assert env["KIMI_CODE_TOOLS_DISABLED"] != "*"
    assert "*" not in env["KIMI_CODE_TOOLS_DISABLED"]
    assert env["KIMI_LOOP_MAX_STEPS_PER_TURN"] == "1"
    assert env["KIMI_DISABLE_CRON"] == "1"
    assert env["KIMI_DISABLE_TELEMETRY"] == "1"
    assert env["KIMI_CODE_NO_AUTO_UPDATE"] == "1"
    assert env["KIMI_MODEL_THINKING_EFFORT"] == "high"
    assert env["KIMI_CODE_HOME"] == "/Users/test/.kimi-code"
    for leaked in (
        "KIMI_API_KEY",
        "MOONSHOT_API_KEY",
        "TRIANGLE_API_KEY",
        "KIMI_MODEL_NAME",
        "KIMI_CODE_IDENTITY_DEVICE_ID",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ):
        assert leaked not in env


def test_kimi_cli_2mb_guard_tool_calls_tos_and_max_concurrency_1(tmp_path: Path) -> None:
    agent_md = tmp_path / "agent.md"
    agent_md.write_text("---\nname: zt\ntools: []\nsubagents: []\n---\nJSON only.\n", encoding="utf-8")

    # max_concurrency != 1 rejected for ToS compliance
    with pytest.raises(FailClosedAdapterError) as exc:
        KimiCodeCliAdapter(agent_file=agent_md, max_concurrency=2)
    assert exc.value.reason_code == "tos_concurrency_violation"

    sem = threading.BoundedSemaphore(1)
    adapter = KimiCodeCliAdapter(agent_file=agent_md, kimi_bin="kimi", concurrency_semaphore=sem)

    # 2 MB payload guard
    oversized = "A" * KIMI_MAX_PAYLOAD_BYTES
    with pytest.raises(FailClosedAdapterError) as exc:
        adapter.invoke(ModelRequest(prompt=oversized, model_slug="kimi-code/k3.1-pro"))
    assert exc.value.reason_code == "payload_exceeds_2mb"

    # Non-interactive batch mode rejected on Kimi Code subscription
    with pytest.raises(FailClosedAdapterError) as exc:
        adapter.invoke(
            ModelRequest(prompt="batch job", model_slug="kimi-code/k3.1-pro", interactive_human_initiated=False)
        )
    assert exc.value.reason_code == "tos_interactive_only"

    # Tool calls in stream-json fail closed
    bad_stream = json.dumps(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "id": "tc1", "function": {"name": "Bash", "arguments": "{}"}}],
        }
    )
    with pytest.raises(FailClosedAdapterError) as exc:
        parse_kimi_stream_json(bad_stream, fail_on_tool_calls=True)
    assert exc.value.reason_code == "unexpected_tool_call"

    # Concurrency semaphore serializes simultaneous threads so max active == 1
    active = 0
    max_active = 0
    lock = threading.Lock()

    def slow_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"role": "assistant", "content": "ok"}) + "\n", stderr=""
        )

    with patch("patient_harness.models.kimi_cli.subprocess.run", side_effect=slow_run):
        threads = [
            threading.Thread(
                target=lambda: adapter.invoke(ModelRequest(prompt="p", model_slug="kimi-code/k3.1-pro"))
            )
            for _ in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert max_active == 1


def test_kimi_code_quota_classifier_exact_matrix() -> None:
    clf = KimiCodeQuotaClassifier()

    # 1. Hard quota strings (exit 1 + provider.api_error) -> QuotaPauseError (no_downgrade_pause)
    quota_cases = [
        ("provider.api_error: You've reached your 5-hour usage limit", "5h"),
        ("provider.api_error: You've reached your weekly (7-day) usage limit", "7d"),
        ("provider.api_error: You've reached your monthly usage limit for this billing cycle", "monthly"),
        ("provider.api_error: Your credit balance is insufficient", "credit"),
        ("provider.api_error: Your organization's Extra Usage balance has run out", "extra_usage"),
        ("provider.api_error: You've reached the Extra Usage limit set for your account", "extra_usage"),
        ("provider.api_error: exceeded_current_quota_error (429)", "quota"),
    ]
    for stderr_msg, expected_window in quota_cases:
        err = clf.classify(1, stderr_msg, model_slug="kimi-code/k3.1-pro")
        assert isinstance(err, QuotaPauseError), f"Expected QuotaPauseError for: {stderr_msg}"
        assert err.policy == "no_downgrade_pause"
        assert err.window == expected_window

    # 2. Risk-control throttle -> FailClosedAdapterError (NOT quota, NOT transient!)
    err_rc = clf.classify(1, "provider.rate_limit: You've reached your concurrent request limit")
    assert isinstance(err_rc, FailClosedAdapterError)
    assert err_rc.reason_code == "risk_control_concurrent_limit"

    # 3. Exit 4 session lock -> FailClosedAdapterError
    err_lock = clf.classify(
        4,
        "session locked",
        stdout_events=[{"type": "error", "code": "SESSION_LOCKED", "message": "locked"}],
    )
    assert isinstance(err_lock, FailClosedAdapterError)
    assert err_lock.reason_code == "session_locked"

    # 4. Safety filter (`provider.filtered`) -> FailClosedAdapterError
    err_filt = clf.classify(1, "provider.filtered: The request was rejected because it was considered high risk")
    assert isinstance(err_filt, FailClosedAdapterError)
    assert err_filt.reason_code == "provider_filtered"

    # 5. Transient rate limit / overload -> TransientRateLimitError
    for transient_msg in (
        "provider.rate_limit: We're receiving too many requests",
        "provider.overloaded: The engine is currently overloaded",
    ):
        err_tr = clf.classify(
            1,
            transient_msg,
            stdout_events=[
                {"role": "meta", "type": "turn.step.retrying", "delay_ms": 2500, "status_code": 429}
            ],
        )
        assert isinstance(err_tr, TransientRateLimitError)
        assert err_tr.retry_after_s == pytest.approx(2.5)
        assert err_tr.status_code == 429


# ---------------------------------------------------------------------------
# 4. KimiPlatformApiAdapter (`https://api.moonshot.ai/v1`)
# ---------------------------------------------------------------------------


def test_kimi_platform_allowlist_payload_omissions_and_streaming() -> None:
    captured_kwargs: dict[str, Any] = {}

    class FakeCompletions:
        def create(self, **kwargs: Any) -> list[Any]:
            captured_kwargs.update(kwargs)
            return [
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=None, reasoning_content="step 1; "))],
                    usage=None,
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content='{"verdict": "PASS"}', reasoning_content="done")
                        )
                    ],
                    usage=SimpleNamespace(
                        prompt_tokens=200,
                        completion_tokens=80,
                        total_tokens=280,
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=50),
                        prompt_tokens_details=SimpleNamespace(cached_tokens=100),
                    ),
                ),
            ]

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    adapter = KimiPlatformApiAdapter(api_key="ms-payg-key", client=fake_client)

    # Strict allowlist blocks deprecated K2 and subscription IDs
    assert KIMI_PLATFORM_ALLOWED_MODELS == frozenset({"kimi-k3.1-pro", "kimi-k3.1-pro-highspeed", "kimi-k3"})
    for bad in ("kimi-k2.5", "kimi-k2-thinking", "moonshot-v1-128k", "kimi-code/k3.1-pro", "kimi-k3.2-flash"):
        with pytest.raises(FailClosedAdapterError):
            adapter.validate_model_slug(bad)

    # Rejects subscription coding endpoint and sk-kimi- keys
    with pytest.raises(FailClosedAdapterError):
        KimiPlatformApiAdapter(api_key="ms-key", base_url="https://api.kimi.ai/coding/v1")
    with pytest.raises(FailClosedAdapterError):
        KimiPlatformApiAdapter(api_key="sk-kimi-subscription-key")

    req = ModelRequest(
        prompt="Score candidate",
        model_slug="kimi-k3.1-pro",
        effort="max",
        json_schema={"title": "ScoreOut", "type": "object", "properties": {"verdict": {"type": "string"}}},
        interactive_human_initiated=False,  # Batch/CI allowed on Open Platform!
    )
    resp = adapter.invoke(req)

    assert resp.status == "SUCCESS"
    assert resp.model_family == ModelFamily.KIMI
    assert resp.structured_output == {"verdict": "PASS"}
    assert resp.reasoning_content == "step 1; done"
    assert resp.usage.input_tokens == 200
    assert resp.usage.output_tokens == 80
    assert resp.usage.thinking_tokens == 50
    assert resp.usage.cache_read_tokens == 100
    assert resp.usage.total_tokens == 280

    # Explicitly OMITS thinking and fixed sampling params
    assert FORBIDDEN_K3_PARAMS.isdisjoint(captured_kwargs.keys())
    for forbidden_param in ("thinking", "temperature", "top_p", "n", "presence_penalty", "frequency_penalty"):
        assert forbidden_param not in captured_kwargs
    assert captured_kwargs["reasoning_effort"] == "max"
    assert captured_kwargs["stream"] is True
    assert captured_kwargs["response_format"]["type"] == "json_schema"


def test_kimi_platform_error_classification() -> None:
    class MockApiError(Exception):
        def __init__(self, msg: str, status_code: int, body: dict[str, Any], headers: dict[str, str] | None = None):
            super().__init__(msg)
            self.status_code = status_code
            self.body = body
            self.response = SimpleNamespace(status_code=status_code, headers=headers or {})

    # 1. exceeded_current_quota_error -> QuotaPauseError
    err1 = classify_platform_error(
        MockApiError(
            "quota exceeded",
            429,
            {"error": {"type": "exceeded_current_quota_error", "message": "Your credit balance is insufficient"}},
        ),
        model_slug="kimi-k3.1-pro",
    )
    assert isinstance(err1, QuotaPauseError)
    assert err1.policy == "no_downgrade_pause"

    # 2. TPD rate_limit_reached_error -> QuotaPauseError (window="tpd")
    err2 = classify_platform_error(
        MockApiError(
            "daily limit",
            429,
            {"error": {"type": "rate_limit_reached_error", "message": "Reached tokens per day (TPD) limit"}},
            headers={"X-RateLimit-Reset": "3600"},
        ),
        model_slug="kimi-k3.1-pro",
    )
    assert isinstance(err2, QuotaPauseError)
    assert err2.window == "tpd"
    assert err2.reset_time == "3600"

    # 3. engine_overloaded_error & RPM/TPM rate_limit_reached_error -> TransientRateLimitError respecting Retry-After
    err3 = classify_platform_error(
        MockApiError(
            "overloaded",
            503,
            {"error": {"type": "engine_overloaded_error", "message": "The engine is currently overloaded"}},
            headers={"Retry-After": "12"},
        ),
        model_slug="kimi-k3.1-pro",
    )
    assert isinstance(err3, TransientRateLimitError)
    assert err3.retry_after_s == pytest.approx(12.0)

    err4 = classify_platform_error(
        MockApiError(
            "rpm limit",
            429,
            {"error": {"type": "rate_limit_reached_error", "message": "RPM limit exceeded"}},
            headers={"X-RateLimit-Reset": "7.5"},
        ),
        model_slug="kimi-k3.1-pro",
    )
    assert isinstance(err4, TransientRateLimitError)
    assert err4.retry_after_s == pytest.approx(7.5)


# ---------------------------------------------------------------------------
# 5. ModelRouter: config/models.yaml loading, Stage 4 parallel, disjoint 3rd-family critic, no_downgrade_pause
# ---------------------------------------------------------------------------


class _FakeAdapter:
    def __init__(self, adapter_name: str, supported: tuple[ModelFamily, ...], *, fail_with: Exception | None = None):
        self.adapter_name = adapter_name
        self.supported_families = supported
        self.fail_with = fail_with
        self.calls: list[ModelRequest] = []

    def infer_family(self, model_slug: str) -> ModelFamily:
        if model_slug.startswith("gemini"):
            return ModelFamily.GEMINI
        if model_slug.startswith("claude"):
            return ModelFamily.CLAUDE
        return ModelFamily.KIMI

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.calls.append(request)
        if self.fail_with is not None:
            raise self.fail_with
        fam = self.infer_family(request.model_slug)
        return ModelResponse(
            text=f"reply from {request.model_slug}",
            model_family=fam,
            model_slug=request.model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, num_turns=1),
        )


def test_router_loads_repo_models_yaml_and_enforces_disjoint_3rd_family_critic() -> None:
    models_yaml = REPO_ROOT / "config" / "models.yaml"
    fake_agy = _FakeAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE))
    fake_kimi = _FakeAdapter("kimi_code_cli", (ModelFamily.KIMI,))
    fake_plat = _FakeAdapter("kimi_platform_api", (ModelFamily.KIMI,))

    router = ModelRouter.from_yaml(
        models_yaml,
        adapters={"agy_cli": fake_agy, "kimi_code_cli": fake_kimi, "kimi_platform_api": fake_plat},
    )
    assert router.on_quota_exhausted == "no_downgrade_pause"
    assert router.roles["stage4_gemini"].model_slug == "gemini-4-neon-xhigh"
    assert router.roles["stage4_kimi"].model_slug == "kimi-code/k3.1-pro"
    assert router.roles["stage4_kimi_batch"].model_slug == "kimi-k3.1-pro"
    assert router.roles["stage6c_critic"].model_slug == "claude-opus-5-5-high"

    # Stage 4 parallel ideation runs Gemini + Kimi
    s4 = router.run_stage4_ideation("Clinical packet JSON")
    assert set(s4.proposing_families) == {ModelFamily.GEMINI, ModelFamily.KIMI}
    assert s4.responses[ModelFamily.GEMINI].model_slug == "gemini-4-neon-xhigh"
    assert s4.responses[ModelFamily.KIMI].model_slug == "kimi-code/k3.1-pro"

    # Stage 6C blind critic selects strictly disjoint 3rd family: Claude
    critic_resp = router.run_stage6c_blind_critic(
        "Critique hypotheses",
        proposing_families=s4.proposing_families,
    )
    assert critic_resp.model_family == ModelFamily.CLAUDE
    assert critic_resp.model_slug == "claude-opus-5-5-high"

    # Self-grading attempts MUST raise ValueError unconditionally!
    with pytest.raises(ValueError, match="Self-grading violation"):
        router.select_blind_critic([ModelFamily.GEMINI, ModelFamily.CLAUDE])
    with pytest.raises(ValueError, match="Self-grading violation"):
        router.select_blind_critic([ModelFamily.GEMINI, ModelFamily.KIMI], requested_critic_family=ModelFamily.GEMINI)
    with pytest.raises(ValueError, match="Self-grading violation"):
        router.run_stage6c_blind_critic("Critique", proposing_families=[ModelFamily.CLAUDE])
    with pytest.raises(ValueError, match="Self-grading violation"):
        router.select_blind_critic([ModelFamily.GEMINI, ModelFamily.KIMI, ModelFamily.CLAUDE])


def test_router_enforces_no_downgrade_pause_without_fallback() -> None:
    # Config attempting downgrade policy is rejected at construction
    with pytest.raises(ValueError, match="no_downgrade_pause"):
        ModelRouter(config={"on_quota_exhausted": "downgrade_to_flash"})

    # Stage 4 QuotaPauseError propagates immediately with ZERO fallback/downgrade calls
    quota_err = QuotaPauseError("5-hour usage limit", policy="no_downgrade_pause", window="5h")
    fake_agy = _FakeAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE))
    fake_kimi_exhausted = _FakeAdapter("kimi_code_cli", (ModelFamily.KIMI,), fail_with=quota_err)
    fake_plat = _FakeAdapter("kimi_platform_api", (ModelFamily.KIMI,))

    router = ModelRouter(
        adapters={"agy_cli": fake_agy, "kimi_code_cli": fake_kimi_exhausted, "kimi_platform_api": fake_plat}
    )
    with pytest.raises(QuotaPauseError) as exc:
        router.run_stage4_ideation("Packet")
    assert exc.value.policy == "no_downgrade_pause"
    assert len(fake_kimi_exhausted.calls) == 1
    assert len(fake_plat.calls) == 0  # NEVER silently switched to another adapter/model!

    # Stage 6C QuotaPauseError also propagates with zero downgrade
    claude_quota_err = QuotaPauseError("Claude Opus quota exhausted", policy="no_downgrade_pause")
    fake_agy_exhausted = _FakeAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE), fail_with=claude_quota_err)
    router_6c = ModelRouter(adapters={"agy_cli": fake_agy_exhausted})
    with pytest.raises(QuotaPauseError):
        router_6c.run_stage6c_blind_critic(
            "Critique",
            proposing_families=[ModelFamily.GEMINI, ModelFamily.KIMI],
        )
    assert len(fake_agy_exhausted.calls) == 1
    assert fake_agy_exhausted.calls[0].model_slug == "claude-opus-5-5-high"


def test_integration_contracts_identity_resumed_agy_kimi_invoke_and_batch_router(tmp_path: Path) -> None:
    # 1. ModelFamily imported by models package is the exact canonical contracts.ModelFamily
    from patient_harness.schemas.contracts import ModelFamily as ContractsModelFamily

    assert ModelFamily is ContractsModelFamily

    # 2. AgyCliAdapter resumed --conversation merges cumulative usage via max() across invoke() calls
    #    and cleans up isolated temp cwd in finally
    seen_cwds: list[Path] = []
    turn_envelopes = iter(
        [
            {
                "conversation_id": "conv-resumed",
                "status": "SUCCESS",
                "response": "turn 1",
                "num_turns": 1,
                "usage": {
                    "input_tokens": 10000,
                    "output_tokens": 500,
                    "thinking_tokens": 400,
                    "cache_read_tokens": 7000,
                    "total_tokens": 10500,
                },
            },
            {
                "conversation_id": "conv-resumed",
                "status": "SUCCESS",
                "response": "turn 2",
                "num_turns": 2,
                "usage": {
                    "input_tokens": 11500,
                    "output_tokens": 820,
                    "thinking_tokens": 650,
                    "cache_read_tokens": 9000,
                    "total_tokens": 12320,
                },
            },
        ]
    )

    def fake_resumed_agy(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cwds.append(Path(kwargs["cwd"]))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(next(turn_envelopes)), stderr="")

    agy = AgyCliAdapter(agy_bin="agy", base_env={"PATH": "/usr/bin", "HOME": "/Users/test"}, use_symlinks_for_ro=True)
    with patch("patient_harness.models.agy_cli.subprocess.run", side_effect=fake_resumed_agy):
        r1 = agy.invoke(ModelRequest(prompt="turn 1", model_slug="gemini-4-neon-xhigh"))
        r2 = agy.invoke(
            ModelRequest(prompt="fix field", model_slug="gemini-4-neon-xhigh", conversation_id=r1.conversation_id)
        )
    assert r2.usage.total_tokens == 12320  # max(), NOT 10500 + 12320!
    assert r2.usage.output_tokens == 820  # thinking_tokens NOT added onto output_tokens
    assert all(not p.exists() for p in seen_cwds)  # Temp cwds cleaned up

    # 3. KimiCodeCliAdapter.invoke() with real repo config/kimi_zero_tool_agent.md propagates QuotaPauseError on exit 1
    real_agent_md = REPO_ROOT / "config" / "kimi_zero_tool_agent.md"
    assert real_agent_md.is_file()
    kimi = KimiCodeCliAdapter(agent_file=real_agent_md, kimi_bin="kimi", base_env={"PATH": "/usr/bin", "HOME": "/tmp"})
    with patch(
        "patient_harness.models.kimi_cli.subprocess.run",
        return_value=subprocess.CompletedProcess(
            ["kimi"],
            1,
            stdout="",
            stderr="provider.api_error: You've reached your 5-hour usage limit",
        ),
    ):
        with pytest.raises(QuotaPauseError) as qp:
            kimi.invoke(ModelRequest(prompt="test", model_slug="kimi-code/k3.1-pro"))
        assert qp.value.window == "5h"
        assert qp.value.policy == "no_downgrade_pause"

    # 4. KimiPlatformApiAdapter preserves multi-turn reasoning_content & maps raised TPD error to QuotaPauseError
    captured_msgs: list[dict[str, Any]] = []

    class TpdError(Exception):
        status_code = 429
        body = {"error": {"type": "rate_limit_reached_error", "message": "Exceeded tokens per day limit"}}
        response = SimpleNamespace(status_code=429, headers={"X-RateLimit-Reset": "86400"})

    class FailingCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_msgs.extend(kwargs["messages"])
            raise TpdError("daily TPD limit")

    plat = KimiPlatformApiAdapter(
        api_key="ms-key",
        client=SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions())),
    )
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer", "reasoning_content": "thought chain"},
        {"role": "user", "content": "follow-up"},
    ]
    with pytest.raises(QuotaPauseError) as plat_qp:
        plat.invoke(ModelRequest(prompt="", model_slug="kimi-k3.1-pro", messages=history))
    assert plat_qp.value.window == "tpd"
    assert captured_msgs[1]["reasoning_content"] == "thought chain"

    # 5. ModelRouter batch/CI Stage 4 routes Kimi to KimiPlatformApiAdapter (`kimi-k3.1-pro`)
    fake_agy = _FakeAdapter("agy_cli", (ModelFamily.GEMINI, ModelFamily.CLAUDE))
    fake_kimi = _FakeAdapter("kimi_code_cli", (ModelFamily.KIMI,))
    fake_plat = _FakeAdapter("kimi_platform_api", (ModelFamily.KIMI,))
    router = ModelRouter.from_yaml(
        REPO_ROOT / "config" / "models.yaml",
        adapters={"agy_cli": fake_agy, "kimi_code_cli": fake_kimi, "kimi_platform_api": fake_plat},
    )
    batch_s4 = router.run_stage4_ideation(
        "Batch benchmark packet",
        use_kimi_platform=True,
        interactive_human_initiated=False,
    )
    assert batch_s4.responses[ModelFamily.KIMI].model_slug == "kimi-k3.1-pro"
    assert batch_s4.responses[ModelFamily.KIMI].adapter == "kimi_platform_api"
    assert len(fake_kimi.calls) == 0
    assert len(fake_plat.calls) == 1

