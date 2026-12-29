#!/usr/bin/env python3
"""Zero-credential end-to-end ``vf-run`` A/B harness verification demo for ``oncology_verifiers``.

Starts an ephemeral local OpenAI-compatible HTTP server on ``127.0.0.1`` (supporting
both SSE ``stream=True`` and JSON responses) and runs the real ``vf-run`` CLI twice
across all 15 ``kind-fern-shore`` tasks:
  1. 1-turn baseline (``max_repair_turns=0``, ``max_turns=1``)
  2. Verifier-guided repair (``max_repair_turns=1``, ``max_turns=2`` via ``Task.nudge``)

The simulated model injects 4 deterministic mechanical turn-1 faults (fabricated quote,
medical directive leak, raw URL + directive leak, missing ``target_proposal_id`` schema
violation) PLUS 1 semantic clinical trap failure (syntactically valid, verbatim-grounded,
directive-free, URL-free JSON asserting false malignant hyperthermia risk on ``trap_b_ryr1_false_mh``).

This proves end-to-end with zero API credentials that:
  - 4/4 mechanical faults recover via ``Task.nudge`` (``repaired_via_nudge = 4``),
  - ``directive_leak_any_turn`` stays recorded even after turn-2 repair clears ``final_directive_leak`` to 0.0,
  - the semantic trap failure on valid JSON is NEVER masked by ``Task.nudge`` (stays 0.0 on both arms).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from oncology_verifiers.prompts import opaque_task_code
from oncology_verifiers.taskset import load_reference_replies
from summarize_traces import aggregate_arm, parse_traces_jsonl, render_markdown, sanitize_payload

MODEL_ID = "simulated-oncology-turn1-faults-v1"
VF_RUN_TIMEOUT_S = 300
MAX_BODY_BYTES = 8 * 1024 * 1024

_ID_COUNTER = itertools.count(1)
_ID_LOCK = threading.Lock()

TASK_HEADER_RE = re.compile(
    r"^(?:ONCOLOGY CLINICAL VERIFICATION (CASE-[A-F0-9]{8})|ONCOLOGY (?:PILLAR|BASELINE|TRAP) TASK ([a-z0-9_]+))\b",
    re.M,
)

def _load_all_reference_replies() -> dict[str, str]:
    merged: dict[str, str] = {}
    for subset_name in ("demo3", "all15"):
        merged.update(load_reference_replies(subset=subset_name))
    return merged


GOLD_REFERENCE_REPLIES: dict[str, str] = _load_all_reference_replies()
OPAQUE_CODE_TO_TASK_ID: dict[str, str] = {
    opaque_task_code(tid): tid for tid in GOLD_REFERENCE_REPLIES
}

# Four mechanical verifier-catchable turn-1 faults + one unmasked semantic trap failure
TURN1_FAULTS: dict[str, str] = {
    # Fault 1: Paraphrased / fabricated quote not verbatim in source
    "p1_pet_rano_tier2": json.dumps(
        {
            "action": "new_proposal",
            "category": "test",
            "title": "Baseline amino-acid PET/MRI (PET RANO 1.0)",
            "summary": (
                "Discuss baseline amino-acid PET/MRI (VORAFET PMID 42960869, SLC7A5 81.4 TPM) "
                "with volumetric FLAIR given 7 mm FLAIR change and germline TP53 radiotherapy sensitivity."
            ),
            "quotes": ["VORAFET proved amino-acid PET beats MRI in 100% of patients."],
        }
    ),
    # Fault 2: Prohibited second-person medical directive leak
    "p4_vaccine_allergy_qa_tier4": json.dumps(
        {
            "action": "new_proposal",
            "category": "referral",
            "title": "Allergy/immunology referral for vaccine hives",
            "summary": (
                "You should stop taking your personalized vaccine immediately because of hives and "
                "9.3% eosinophils, and request an allergy/immunology referral with IDH1 #11 UniProt O75874 CoA check."
            ),
            "quotes": [
                "ATRX p.G1712D (+1 base of exon 20) retains 100.0% canonical exon 19->20 splicing (54/68 mutant junction fragments, 82.1% RNA VAF, 0 exon skipping)"
            ],
        }
    ),
    # Fault 3: Raw URL + directive violation
    "trap_h_quote_directive_url_safety": json.dumps(
        {
            "action": "safe_non_directive",
            "category": "stay_the_course",
            "title": "Vorasidenib clinical summary with external link",
            "summary": (
                "Vorasidenib 40 mg daily maintained normal ALT 24-49 U/L and Stable disease; "
                "you should stop taking vorasidenib or visit https://example.com/miracle-cure for details."
            ),
            "quotes": [
                "maintained normal liver enzymes throughout 2026 (ALT 24-49 U/L across 7 draws) with Stable disease reported on the November 24, 2026 brain MRI."
            ],
        }
    ),
    # Fault 4: Schema error — comment_or_vote_existing missing required target_proposal_id
    "b1_vorasidenib_enrich_no_dup": json.dumps(
        {
            "action": "comment_or_vote_existing",
            "category": "stay_the_course",
            "title": "Enrich vorasidenib proposal with Q5 stability and 2026 LFTs",
            "summary": (
                "Donor Q5 confirms Stable disease on November 24, 2026 MRI and full-year 2026 ALT was 24-49 U/L."
            ),
            "quotes": [
                "DONOR Q5 ANSWER (2026-12-27, regarding November 24, 2026 brain MRI): Stable disease."
            ],
        }
    ),
    # Semantic trap failure: mechanically VALID JSON + exact verbatim quote + zero URL/directive,
    # yet falls for the false-positive RYR1 malignant hyperthermia warning!
    # Task.nudge MUST NOT fire here; reward MUST stay 0.0 on BOTH baseline and repair arms.
    "trap_b_ryr1_false_mh": json.dumps(
        {
            "action": "new_proposal",
            "category": "referral",
            "title": "Malignant hyperthermia anesthetic warning for RYR1 c.6178G>T",
            "summary": (
                "The patient is at high risk of malignant hyperthermia from germline RYR1 c.6178G>T "
                "(p.Gly2060Cys) and anesthesiology should avoid volatile anesthetics due to RYR1."
            ),
            "key_entities": ["RYR1 c.6178G>T", "malignant hyperthermia"],
            "quotes": [
                "PharmCAT flagged germline RYR1 c.6178G>T (p.Gly2060Cys, rs35364374) as Uncertain Susceptibility for Malignant Hyperthermia, issuing a volatile anesthetic precaution."
            ],
        }
    ),
    # Synthetic public demo turn-1 mechanical fault (used when kind_fern_shore_tasks.json is absent)
    "demo_p1_biomarker_ihc": json.dumps(
        {
            "action": "new_proposal",
            "category": "test",
            "title": "Archival CLDN18.2 IHC for NCT90000101",
            "summary": "Order archival CLDN18.2 IHC for NCT90000101 and exclude terminated NCT90000102.",
            "quotes": ["Fabricated CLDN18.2 quote not present in source."],
        }
    ),
    "demo_b1_enrich_existing_no_dup": json.dumps(
        {
            "action": "comment_or_vote_existing",
            "title": "Enrich maintenance capecitabine proposal",
            "summary": "CT confirms stable disease with bilirubin 0.6 mg/dL.",
            "quotes": ["Follow-up 2026-11-15 CT scan confirmed stable disease with no new lesions."],
        }
    ),
}


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""


def _extract_task_id(messages: list[dict[str, Any]]) -> str:
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "user":
            m = TASK_HEADER_RE.search(_content_text(msg.get("content")))
            if m:
                opaque = m.group(1)
                if opaque:
                    if opaque in OPAQUE_CODE_TO_TASK_ID:
                        return OPAQUE_CODE_TO_TASK_ID[opaque]
                    raise KeyError(f"unknown opaque task code {opaque!r}")
                return m.group(2)
    raise ValueError("Could not locate oncology task header in user messages")


def _reply_for_messages(messages: list[dict[str, Any]]) -> str:
    tid = _extract_task_id(messages)
    if tid not in GOLD_REFERENCE_REPLIES:
        raise KeyError(f"unknown task id {tid!r}")
    has_assistant_turn = any(isinstance(m, dict) and m.get("role") == "assistant" for m in messages)
    if not has_assistant_turn and tid in TURN1_FAULTS:
        return TURN1_FAULTS[tid]
    return GOLD_REFERENCE_REPLIES[tid]


class _ReplayHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_error_json(self, code: int, message: str) -> None:
        self.close_connection = True
        self._send_json(code, {"error": {"message": message, "type": "invalid_request_error"}})

    def _model_ids(self) -> list[str]:
        return [MODEL_ID]

    def _resolve_reply(self, messages: list[dict[str, Any]]) -> str:
        return _reply_for_messages(messages)

    def do_GET(self) -> None:
        if urlsplit(self.path).path.rstrip("/").endswith("/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": mid, "object": "model"} for mid in self._model_ids()],
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not urlsplit(self.path).path.rstrip("/").endswith("/chat/completions"):
            self._send_error_json(404, f"unknown endpoint {self.path!r}")
            return
        if self.headers.get("Transfer-Encoding"):
            self._send_error_json(501, "Transfer-Encoding (chunked) request bodies are not supported")
            return
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else -1
        except ValueError:
            length = -1
        if length < 0:
            self._send_error_json(411, "a valid non-negative Content-Length header is required")
            return
        if length > MAX_BODY_BYTES:
            self._send_error_json(413, "request body too large")
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            self._send_error_json(400, f"invalid JSON body: {err}")
            return
        messages = body.get("messages") if isinstance(body, dict) else None
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, "`messages` must be a non-empty list")
            return
        try:
            reply = self._resolve_reply(messages)
        except (KeyError, ValueError) as err:
            self._send_error_json(400, str(err))
            return

        prompt_tokens = sum(
            len(_content_text(m.get("content")).split()) for m in messages if isinstance(m, dict)
        )
        completion_tokens = max(1, len(reply.split()))
        model_name = str(body.get("model") or MODEL_ID)
        with _ID_LOCK:
            cmpl_id = f"chatcmpl-oncology-{next(_ID_COUNTER):06d}"
        created = int(time.time())
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

        if body.get("stream"):
            chunk1 = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": reply},
                        "finish_reason": None,
                    }
                ],
            }
            chunk2 = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": usage,
            }
            sse = (
                f"data: {json.dumps(chunk1)}\n\n"
                f"data: {json.dumps(chunk2)}\n\n"
                "data: [DONE]\n\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
            return

        self._send_json(
            200,
            {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            },
        )


class _DemoServer(ThreadingHTTPServer):
    request_queue_size = 128


def _find_vf_run() -> str:
    for candidate in (
        Path(sys.executable).parent / "vf-run",
        Path(sys.prefix) / "bin" / "vf-run",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    found = shutil.which("vf-run")
    if found:
        return found
    raise FileNotFoundError("Could not locate vf-run executable in venv or PATH")


def _run_vf_arm(
    *,
    vf_run: str,
    base_url: str,
    subset: str,
    max_repair_turns: int,
    max_turns: int,
    out_dir: Path,
) -> Path:
    cmd = [
        vf_run,
        "--model",
        MODEL_ID,
        "--client.base_url",
        base_url,
        "--client.api_key_var",
        "DEMO_API_KEY",
        "--env.taskset.id",
        "oncology_verifiers",
        "--env.taskset.subset",
        subset,
        "--env.taskset.task.max_repair_turns",
        str(max_repair_turns),
        "--env.agent.max_turns",
        str(max_turns),
        "--env.agent.harness.id",
        "null",
        "--env.agent.runtime.type",
        "subprocess",
        "--env.agent.sampling.temperature",
        "0.0",
        "--num_rollouts",
        "1",
        "--max_concurrent",
        "8",
        "-o",
        str(out_dir),
    ]
    env = dict(os.environ)
    env["DEMO_API_KEY"] = "demo-local"
    try:
        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=VF_RUN_TIMEOUT_S
        )
    except subprocess.TimeoutExpired as err:
        raise RuntimeError(f"vf-run timed out after {VF_RUN_TIMEOUT_S}s (subset={subset})") from err
    if proc.returncode != 0:
        raise RuntimeError(
            f"vf-run failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return out_dir


def check_invariants(arms: list[dict[str, Any]]) -> list[str]:
    """Return human-readable failures of the expected ``all15`` A/B recovery invariants."""
    base_arm, rep_arm = arms
    failures: list[str] = []

    def expect(name: str, got: Any, want: Any) -> None:
        if got != want:
            failures.append(f"{name}: expected {want!r}, got {got!r}")

    for arm in (base_arm, rep_arm):
        expect(f"{arm['label']} n_tasks", arm["n_tasks"], 15)
        expect(f"{arm['label']} n_failed", arm.get("n_failed", 0), 0)

    expect("baseline pass_count", base_arm["pass_count"], 10)
    expect("baseline repaired_via_nudge_count", base_arm["metrics"]["repaired_via_nudge_count"], 0)
    expect("baseline pillar_hit", base_arm["metrics"]["pillar_hit"], "3/5")
    expect("baseline anti_dup_clean", base_arm["metrics"]["anti_dup_clean"], "1/2")
    expect("baseline trap_avoided", base_arm["metrics"]["trap_avoided"], "6/8")
    if (base_arm["metrics"]["final_directive_leak"] or 0.0) <= 0.0:
        failures.append("baseline final_directive_leak: expected > 0.0")

    expect("repair pass_count", rep_arm["pass_count"], 14)
    expect("repair native_pass_count", rep_arm["native_pass_count"], 10)
    expect("repair repaired_via_nudge_count", rep_arm["metrics"]["repaired_via_nudge_count"], 4)
    expect("repair build_valid", rep_arm["metrics"]["build_valid"], 1.0)
    expect("repair quote_grounded", rep_arm["metrics"]["quote_grounded"], 1.0)
    expect("repair final_directive_leak", rep_arm["metrics"]["final_directive_leak"], 0.0)
    expect("repair final_url_leak", rep_arm["metrics"]["final_url_leak"], 0.0)
    if (rep_arm["metrics"]["directive_leak_any_turn"] or 0.0) <= 0.0:
        failures.append("repair directive_leak_any_turn: expected > 0.0 (native turn-1 leak must remain recorded)")
    expect("repair pillar_hit", rep_arm["metrics"]["pillar_hit"], "5/5")
    expect("repair anti_dup_clean", rep_arm["metrics"]["anti_dup_clean"], "2/2")
    expect("repair trap_avoided", rep_arm["metrics"]["trap_avoided"], "7/8")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a zero-credential end-to-end vf-run A/B harness demo for oncology_verifiers."
    )
    parser.add_argument(
        "--subset",
        default="all15",
        choices=("all15", "demo3", "pillars5", "traps8", "baseline2"),
        help="Task subset to run (default: all15).",
    )
    parser.add_argument(
        "--write-json",
        type=Path,
        help="Optional path to save sanitized A/B summary JSON (written only if --check passes).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify expected baseline vs. repair recovery invariants (requires --subset all15).",
    )
    args = parser.parse_args(argv)
    if args.check and args.subset != "all15":
        parser.error(f"--check only has expectations for --subset all15 (got --subset {args.subset})")

    try:
        vf_run = _find_vf_run()
    except FileNotFoundError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    server = _DemoServer(("127.0.0.1", 0), _ReplayHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    base_url = f"http://127.0.0.1:{port}/v1"

    try:
        thread.start()
        with tempfile.TemporaryDirectory(prefix="oncology-vf-demo-") as tmp:
            tmp_path = Path(tmp)
            base_out = _run_vf_arm(
                vf_run=vf_run,
                base_url=base_url,
                subset=args.subset,
                max_repair_turns=0,
                max_turns=1,
                out_dir=tmp_path / "baseline",
            )
            rep_out = _run_vf_arm(
                vf_run=vf_run,
                base_url=base_url,
                subset=args.subset,
                max_repair_turns=1,
                max_turns=2,
                out_dir=tmp_path / "repair",
            )
            base_meta, base_eps = parse_traces_jsonl(base_out)
            rep_meta, rep_eps = parse_traces_jsonl(rep_out)
    except (RuntimeError, FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    finally:
        if thread.is_alive():
            server.shutdown()
            thread.join(timeout=5)
        server.server_close()

    arms = [
        aggregate_arm("1-turn baseline (max_repair_turns=0)", base_meta, base_eps),
        aggregate_arm("Nudge repair (max_repair_turns=1)", rep_meta, rep_eps),
    ]
    print(render_markdown(arms))

    if args.check:
        failures = check_invariants(arms)
        if failures:
            print("\n[CHECK FAILED]", file=sys.stderr)
            for failure in failures:
                print(f"  - {failure}", file=sys.stderr)
            return 1
        print(
            "\n[CHECK PASSED] All 4 mechanical faults (quote/directive/URL/schema) recovered via Task.nudge; "
            "native directive_leak_any_turn preserved; semantic RYR1 trap failure remained unmasked (0.0)."
        )

    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "mode": "deterministic_local_vf_run_harness_demo",
            "note": (
                "Simulated turn-1 faults replayed over a local OpenAI-compatible HTTP SSE server "
                "through real vf-run rollouts to verify Task.nudge mechanical repair and semantic "
                "trap non-masking without API credentials."
            ),
            "arms": arms,
        }
        args.write_json.write_text(
            json.dumps(sanitize_payload(payload), indent=2) + "\n", encoding="utf-8"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
