"""Local 127.0.0.1-only patient drag-and-drop web UI server for `second-look ui`.

Pure Python stdlib `ThreadingHTTPServer` + self-contained accessible HTML/CSS/JS
(zero external CDNs, zero external fonts/scripts/analytics, zero new pip deps).

Security guardrails:
- Hard-refuses any non-loopback bind host (only `127.0.0.1`, `localhost`, `::1`).
- Per-process random CSRF token (`secrets.token_urlsafe(24)`) embedded into `/` and
  required via `X-Second-Look-Token` header on EVERY `POST` endpoint (`403` otherwise).
- Strict `50 MB` upload cap and sanitized upload staging strictly under
  `runs_dir / "_ui_uploads" / <job_id>` (zero path traversal).
- Artifact downloads strictly restricted to `.md`, `.pdf`, and `.png` inside the job's
  `final/` or `drafts/` directory (path traversal blocked with `403`/`404`).
- Health endpoint returns ONLY `FOUND`/`MISSING` status — NEVER raw API keys or secrets.
"""

from __future__ import annotations

import base64
import binascii
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import default as email_default_policy
import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import posixpath
import re
import secrets
import shutil
import socket
import threading
from typing import Any, Callable, Mapping, Optional
from urllib.parse import unquote, urlparse
import uuid
import webbrowser

import httpx

from patient_harness import __version__ as SECOND_LOOK_VERSION
from patient_harness.core.credentials import CredentialStore
from patient_harness.core.io_utils import atomic_write_bytes, atomic_write_json
from patient_harness.core.log_redactor import redact_obj, redact_text
from patient_harness.core.run_state import RunStateManager
from patient_harness.ingest.universal_loader import UnsafeUrlError, ZipSlipError
from patient_harness.models.direct_api import get_direct_api_key_availability
from patient_harness.pipeline import PipelineResult, run_pipeline

ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024  # 50 MB
ALLOWED_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset({".md", ".pdf", ".png"})

_VALID_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_SEG_RE = re.compile(r"[^A-Za-z0-9._-]+")

_HEALTH_KEY_NAMES: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "MOONSHOT_API_KEY",
    "FDA_API_KEY",
    "NCBI_API_KEY",
    "OPENALEX_API_KEY",
    "ALPHAGENOME_API_KEY",
    "TRIANGLE_API_KEY",
)

_HEALTH_CLI_NAMES: tuple[str, ...] = (
    "agy",
    "kimi",
    "tesseract",
    "samtools",
)

_CONTENT_TYPE_BY_EXT: dict[str, str] = {
    ".md": "text/markdown; charset=utf-8",
    ".pdf": "application/pdf",
    ".png": "image/png",
}

_REPORT_CHANNEL_FILES: dict[str, str] = {
    "patient_guide": "channel_c_patient_guide.md",
    "clinical_brief": "channel_a_clinical_brief.md",
    "research_dossier": "channel_b_frontier_dossier.md",
}


class _PayloadTooLargeError(ValueError):
    """Raised when an HTTP request body or decoded upload exceeds `max_upload_bytes`."""


class _BadRequestError(ValueError):
    """Raised on malformed client request payloads."""


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_loopback_host(host: str) -> str:
    """Ensure the UI server only ever binds to a local loopback interface."""
    if not isinstance(host, str):
        raise ValueError(f"Host must be a loopback string, got {type(host).__name__}")
    cleaned = host.strip().lower()
    if cleaned not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind Second Look local UI to non-loopback host {host!r}; "
            f"only {sorted(ALLOWED_LOOPBACK_HOSTS)} are permitted to protect patient privacy."
        )
    return cleaned


def _validate_safe_id(raw_id: str, *, field_name: str = "id") -> str:
    cleaned = (raw_id or "").strip()
    if not cleaned or ".." in cleaned or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise _BadRequestError(f"Invalid {field_name}: {raw_id!r}")
    if not _VALID_ID_RE.fullmatch(cleaned):
        raise _BadRequestError(f"Invalid {field_name}: {raw_id!r}")
    return cleaned


def sanitize_upload_relpath(raw_name: str, *, fallback: str = "uploaded_file.dat") -> Path:
    """Sanitize a client-supplied upload filename/relative path with zero path traversal."""
    normalized = (raw_name or "").replace("\x00", "").replace("\\", "/").strip()
    # Strip Windows drive letter prefix if present (e.g. C:/foo -> foo)
    normalized = re.sub(r"^[A-Za-z]:", "", normalized)
    raw_parts = [p for p in normalized.split("/") if p not in {"", "."}]

    safe_parts: list[str] = []
    for seg in raw_parts:
        if seg == ".." or ".." in seg:
            # Never allow parent directory traversal segments.
            continue
        cleaned = _SAFE_SEG_RE.sub("_", seg).strip(".")
        if not cleaned or cleaned in {".", ".."}:
            continue
        safe_parts.append(cleaned[:120])

    if not safe_parts:
        return Path(fallback)

    # Cap nesting depth to keep staged upload layout shallow and predictable.
    if len(safe_parts) > 4:
        safe_parts = [*safe_parts[:3], safe_parts[-1]]

    return Path(*safe_parts)


def _stage_uploaded_files(
    upload_root: Path,
    files: list[tuple[str, bytes]],
    *,
    max_upload_bytes: int,
) -> list[str]:
    """Write validated, sanitized uploaded files strictly inside `upload_root`."""
    upload_root.mkdir(parents=True, exist_ok=True)
    root_resolved = upload_root.resolve()
    total_bytes = 0
    staged_relpaths: list[str] = []

    for idx, (raw_name, data) in enumerate(files, start=1):
        total_bytes += len(data)
        if total_bytes > max_upload_bytes:
            shutil.rmtree(upload_root, ignore_errors=True)
            raise _PayloadTooLargeError(
                f"Uploaded files exceed maximum allowed size of {max_upload_bytes // (1024 * 1024)} MB."
            )
        rel_path = sanitize_upload_relpath(raw_name, fallback=f"upload_{idx}.dat")
        target = (root_resolved / rel_path).resolve()
        if not target.is_relative_to(root_resolved) or target == root_resolved:
            shutil.rmtree(upload_root, ignore_errors=True)
            raise _BadRequestError(f"Unsafe upload path rejected: {raw_name!r}")

        # Avoid overwriting duplicate filenames in the same upload batch.
        if target.exists():
            stem = target.stem
            suffix = target.suffix
            counter = 1
            while target.exists():
                candidate = (target.parent / f"{stem}_{counter}{suffix}").resolve()
                if not candidate.is_relative_to(root_resolved):
                    raise _BadRequestError("Unsafe upload filename deduplication target.")
                target = candidate
                counter += 1

        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(target, data)
        staged_relpaths.append(target.relative_to(root_resolved).as_posix())

    return staged_relpaths


def _parse_multipart_form(
    content_type: str,
    body: bytes,
) -> tuple[dict[str, str], list[tuple[str, bytes]]]:
    """Parse `multipart/form-data` using pure Python stdlib `email.parser` (no `cgi`)."""
    raw_message = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1", errors="ignore")
        + body
    )
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_message)
    if not msg.is_multipart():
        raise _BadRequestError("Malformed multipart/form-data payload.")

    fields: dict[str, str] = {}
    files: list[tuple[str, bytes]] = []
    for part in msg.iter_parts():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        filename = part.get_param("filename", header="content-disposition")
        payload = part.get_payload(decode=True)
        if payload is None:
            payload = b""
        if filename is not None:
            files.append((str(filename), bytes(payload)))
        elif name is not None:
            fields[str(name)] = bytes(payload).decode("utf-8", errors="replace").strip()
    return fields, files


def _build_health_payload(credential_store: Optional[CredentialStore] = None) -> dict[str, Any]:
    """Return safe local key & CLI availability (`FOUND`/`MISSING` ONLY — NEVER raw secrets)."""
    store = credential_store if credential_store is not None else CredentialStore()
    direct_keys = get_direct_api_key_availability(credential_store=store)
    keys_status: dict[str, str] = {}
    for name in _HEALTH_KEY_NAMES:
        if name in direct_keys:
            keys_status[name] = direct_keys[name]
        else:
            keys_status[name] = "FOUND" if bool(store.get_key(name)) else "MISSING"

    cli_status: dict[str, str] = {
        cli_name: ("FOUND" if shutil.which(cli_name) is not None else "MISSING")
        for cli_name in _HEALTH_CLI_NAMES
    }

    gemini_direct = (
        "FOUND"
        if (keys_status["GEMINI_API_KEY"] == "FOUND" or keys_status["GOOGLE_API_KEY"] == "FOUND")
        else "MISSING"
    )
    claude_direct = keys_status["ANTHROPIC_API_KEY"]
    openai_direct = keys_status["OPENAI_API_KEY"]
    kimi_direct = keys_status["MOONSHOT_API_KEY"]

    providers = {
        "gemini": {
            "status": "FOUND" if (gemini_direct == "FOUND" or cli_status["agy"] == "FOUND") else "MISSING",
            "direct_api": gemini_direct,
            "cli": cli_status["agy"],
        },
        "claude": {
            "status": "FOUND" if (claude_direct == "FOUND" or cli_status["agy"] == "FOUND") else "MISSING",
            "direct_api": claude_direct,
            "cli": cli_status["agy"],
        },
        "openai": {
            "status": openai_direct,
            "direct_api": openai_direct,
        },
        "kimi": {
            "status": "FOUND" if (kimi_direct == "FOUND" or cli_status["kimi"] == "FOUND") else "MISSING",
            "direct_api": kimi_direct,
            "cli": cli_status["kimi"],
        },
    }

    return redact_obj(
        {
            "status": "ok",
            "product": "Second Look",
            "version": SECOND_LOOK_VERSION,
            "loopback_only": True,
            "keys": keys_status,
            "clis": cli_status,
            "providers": providers,
        }
    )


def _discover_job_reports_and_artifacts(
    job_id: str,
    run_dir: Path,
    runs_dir: Path,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Read report Markdown texts and list safe downloadable artifacts strictly inside `run_dir`."""
    runs_resolved = runs_dir.resolve()
    run_resolved = run_dir.resolve()
    if not run_resolved.is_relative_to(runs_resolved) or not run_resolved.is_dir():
        return {}, []

    final_dir = run_resolved / "final"
    drafts_dir = run_resolved / "drafts"
    active_dir = final_dir if final_dir.is_dir() else (drafts_dir if drafts_dir.is_dir() else None)
    if active_dir is None:
        return {}, []

    reports: dict[str, str] = {}
    for tab_key, fname in _REPORT_CHANNEL_FILES.items():
        fpath = (active_dir / fname).resolve()
        if fpath.is_relative_to(active_dir.resolve()) and fpath.is_file():
            try:
                reports[tab_key] = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

    artifacts: list[dict[str, Any]] = []
    active_resolved = active_dir.resolve()
    candidates: list[Path] = []
    for p in sorted(active_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in ALLOWED_ARTIFACT_EXTENSIONS:
            candidates.append(p)
    figs_dir = active_dir / "figures"
    if figs_dir.is_dir():
        for p in sorted(figs_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED_ARTIFACT_EXTENSIONS:
                candidates.append(p)

    for p in candidates:
        resolved = p.resolve()
        if not resolved.is_relative_to(active_resolved):
            continue
        rel = resolved.relative_to(active_resolved).as_posix()
        ext = resolved.suffix.lower()
        kind = "markdown" if ext == ".md" else ("pdf" if ext == ".pdf" else "figure")
        try:
            size_b = resolved.stat().st_size
        except OSError:
            size_b = 0
        artifacts.append(
            {
                "name": rel,
                "kind": kind,
                "url": f"/api/jobs/{job_id}/artifact/{rel}",
                "size_bytes": size_b,
            }
        )

    return reports, artifacts


def _resolve_safe_artifact_file(
    run_dir: Path,
    runs_dir: Path,
    raw_filename: str,
) -> tuple[int, Optional[Path], str]:
    """Resolve an artifact path strictly inside `run_dir/final` or `run_dir/drafts`.

    Returns `(http_status, path_or_none, error_message)`.
    """
    runs_resolved = runs_dir.resolve()
    run_resolved = run_dir.resolve()
    if not run_resolved.is_relative_to(runs_resolved):
        return HTTPStatus.FORBIDDEN, None, "Job workspace outside allowed runs_dir."

    # Inspect raw, once-decoded, and twice-decoded values to catch encoded traversal.
    decoded_once = unquote(raw_filename)
    decoded_twice = unquote(decoded_once)
    for variant in (raw_filename, decoded_once, decoded_twice):
        if (
            not variant
            or "\x00" in variant
            or "\\" in variant
            or variant.startswith("/")
            or re.match(r"^[A-Za-z]:", variant)
            or ".." in variant.split("/")
            or ".." in variant
        ):
            return HTTPStatus.FORBIDDEN, None, "Path traversal rejected."

    rel_norm = posixpath.normpath(decoded_once)
    if rel_norm in {"", ".", ".."} or rel_norm.startswith(("../", "/")):
        return HTTPStatus.FORBIDDEN, None, "Path traversal rejected."

    rel_parts = [p for p in rel_norm.split("/") if p]
    if not rel_parts or len(rel_parts) > 2:
        return HTTPStatus.FORBIDDEN, None, "Unsupported artifact path depth."
    if len(rel_parts) == 2 and rel_parts[0] != "figures":
        return HTTPStatus.FORBIDDEN, None, "Only top-level deliverables and figures/ are accessible."

    ext = Path(rel_parts[-1]).suffix.lower()
    if ext not in ALLOWED_ARTIFACT_EXTENSIONS:
        return (
            HTTPStatus.FORBIDDEN,
            None,
            f"Disallowed artifact extension {ext!r}; only .md, .pdf, and .png are served.",
        )

    for sub in ("final", "drafts"):
        base_dir = run_resolved / sub
        if not base_dir.is_dir():
            continue
        base_resolved = base_dir.resolve()
        search_candidates = [base_resolved.joinpath(*rel_parts)]
        # Convenience: allow bare `<name>.png` to resolve inside `figures/<name>.png`.
        if len(rel_parts) == 1 and ext == ".png":
            search_candidates.append(base_resolved / "figures" / rel_parts[0])
        for cand in search_candidates:
            try:
                cand_resolved = cand.resolve()
            except OSError:
                continue
            if not cand_resolved.is_relative_to(base_resolved):
                return HTTPStatus.FORBIDDEN, None, "Artifact escapes allowed deliverable folder."
            if cand_resolved.is_file():
                return HTTPStatus.OK, cand_resolved, ""

    return HTTPStatus.NOT_FOUND, None, "Artifact not found."


def render_index_html(csrf_token: str) -> str:
    """Render the self-contained, zero-CDN, accessible single-page patient UI."""
    escaped_token_attr = html.escape(csrf_token, quote=True)
    js_token_literal = json.dumps(csrf_token)
    version_safe = html.escape(SECOND_LOOK_VERSION)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="second-look-token" content="{escaped_token_attr}">
<title>Second Look — Local Research Workbench</title>
<style>
  :root {{
    --bg: #f6f8f7;
    --surface: #ffffff;
    --surface-soft: #f0f4f3;
    --border: #d5dfdc;
    --text: #162623;
    --muted: #4b615d;
    --accent: #0f5f5c;
    --accent-hover: #0b4a48;
    --accent-soft: #e3f1ef;
    --warn-bg: #fff8e6;
    --warn-border: #e5b74a;
    --warn-text: #5c3d00;
    --danger-bg: #fdeeee;
    --danger-border: #d97777;
    --danger-text: #7a1c1c;
    --ok-bg: #eaf7ee;
    --ok-border: #5aa573;
    --ok-text: #154e28;
    --radius: 12px;
    --shadow: 0 2px 10px rgba(15, 45, 42, 0.06);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
  }}
  .disclaimer-banner {{
    background: var(--warn-bg);
    border-bottom: 2px solid var(--warn-border);
    color: var(--warn-text);
    padding: 12px 20px;
    text-align: center;
    font-size: 0.95rem;
  }}
  .disclaimer-banner strong {{
    font-weight: 700;
  }}
  header {{
    max-width: 1020px;
    margin: 22px auto 12px;
    padding: 0 20px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }}
  .brand h1 {{
    margin: 0;
    font-size: 1.65rem;
    color: var(--accent);
    letter-spacing: -0.02em;
  }}
  .brand p {{
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 0.95rem;
  }}
  .privacy-pill {{
    background: var(--accent-soft);
    color: var(--accent);
    border: 1px solid #b8dcd7;
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.85rem;
    font-weight: 600;
  }}
  main {{
    max-width: 1020px;
    margin: 0 auto 48px;
    padding: 0 20px;
    display: grid;
    gap: 20px;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 22px;
  }}
  .card h2 {{
    margin: 0 0 12px;
    font-size: 1.15rem;
    color: var(--text);
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 12px;
    margin-bottom: 16px;
  }}
  .tab-btn {{
    appearance: none;
    background: var(--surface-soft);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 15px;
    font-size: 0.92rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .tab-btn[aria-selected="true"] {{
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
  }}
  .tab-btn:focus-visible, button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {{
    outline: 3px solid #2b8a85;
    outline-offset: 2px;
  }}
  .tab-panel[hidden] {{ display: none; }}
  .dropzone {{
    border: 2px dashed #9cb7b2;
    border-radius: 10px;
    background: var(--surface-soft);
    padding: 26px 20px;
    text-align: center;
    transition: background 0.15s ease, border-color 0.15s ease;
  }}
  .dropzone.dragover {{
    background: var(--accent-soft);
    border-color: var(--accent);
  }}
  .dropzone p {{
    margin: 0 0 12px;
    color: var(--muted);
  }}
  .file-buttons {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px;
    margin-bottom: 8px;
  }}
  .btn {{
    appearance: none;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid transparent;
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }}
  .btn-primary {{
    background: var(--accent);
    color: #ffffff;
  }}
  .btn-primary:hover {{ background: var(--accent-hover); }}
  .btn-secondary {{
    background: var(--surface);
    color: var(--accent);
    border-color: var(--accent);
  }}
  .btn-secondary:hover {{ background: var(--accent-soft); }}
  .btn-subtle {{
    background: var(--surface);
    color: var(--text);
    border-color: var(--border);
    padding: 7px 12px;
    font-size: 0.88rem;
  }}
  .btn:disabled {{
    opacity: 0.55;
    cursor: not-allowed;
  }}
  .field {{
    margin-top: 14px;
  }}
  .field label {{
    display: block;
    font-weight: 600;
    font-size: 0.92rem;
    margin-bottom: 6px;
  }}
  .field input[type="text"],
  .field input[type="url"],
  .field textarea,
  .field select {{
    width: 100%;
    padding: 10px 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 0.95rem;
    font-family: inherit;
    background: #ffffff;
    color: var(--text);
  }}
  .field textarea {{
    min-height: 82px;
    resize: vertical;
  }}
  .hint {{
    margin: 5px 0 0;
    font-size: 0.85rem;
    color: var(--muted);
  }}
  .controls-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-top: 16px;
  }}
  @media (max-width: 720px) {{
    .controls-grid {{ grid-template-columns: 1fr; }}
  }}
  .actions {{
    margin-top: 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
  }}
  .file-list {{
    margin-top: 12px;
    text-align: left;
    font-size: 0.88rem;
    color: var(--text);
    max-height: 150px;
    overflow-y: auto;
    padding: 0;
    list-style: none;
  }}
  .file-list li {{
    padding: 4px 8px;
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 6px;
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
  }}
  .status-box {{
    padding: 14px 16px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface-soft);
    margin-bottom: 14px;
  }}
  .status-box.ok {{
    background: var(--ok-bg);
    border-color: var(--ok-border);
    color: var(--ok-text);
  }}
  .status-box.error {{
    background: var(--danger-bg);
    border-color: var(--danger-border);
    color: var(--danger-text);
  }}
  .status-box.warn {{
    background: var(--warn-bg);
    border-color: var(--warn-border);
    color: var(--warn-text);
  }}
  .summary-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-top: 12px;
  }}
  .metric {{
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .metric .label {{
    font-size: 0.78rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .metric .value {{
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--accent);
    margin-top: 2px;
  }}
  .stage-list {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
  }}
  .stage-pill {{
    font-size: 0.8rem;
    padding: 4px 9px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: #ffffff;
  }}
  .stage-pill.PASSED {{ background: var(--ok-bg); border-color: var(--ok-border); color: var(--ok-text); }}
  .stage-pill.RUNNING {{ background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }}
  .stage-pill.FAILED {{ background: var(--danger-bg); border-color: var(--danger-border); color: var(--danger-text); }}
  .stage-pill.PAUSED_QUOTA {{ background: var(--warn-bg); border-color: var(--warn-border); color: var(--warn-text); }}
  .report-body {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 18px;
    background: #ffffff;
    min-height: 160px;
    max-height: 540px;
    overflow-y: auto;
  }}
  .report-body h1, .report-body h2, .report-body h3 {{
    color: var(--accent);
    margin-top: 1em;
  }}
  .report-body pre {{
    background: var(--surface-soft);
    padding: 10px;
    border-radius: 6px;
    overflow-x: auto;
  }}
  .report-body table {{
    border-collapse: collapse;
    width: 100%;
    margin: 10px 0;
  }}
  .report-body th, .report-body td {{
    border: 1px solid var(--border);
    padding: 6px 8px;
    text-align: left;
  }}
  .artifact-links {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
  }}
  .artifact-links a {{
    display: inline-block;
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface-soft);
    color: var(--accent);
    text-decoration: none;
    font-size: 0.88rem;
    font-weight: 600;
  }}
  .artifact-links a:hover {{ background: var(--accent-soft); }}
  .provider-badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
    font-size: 0.8rem;
  }}
  .provider-badge {{
    padding: 3px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface-soft);
  }}
  .provider-badge.FOUND {{
    background: var(--ok-bg);
    border-color: var(--ok-border);
    color: var(--ok-text);
  }}
</style>
</head>
<body>
  <div class="disclaimer-banner" role="alert">
    <strong>Research Software Only — Not Medical Advice / Not a Medical Device.</strong>
    Use Second Look strictly to organize records and prepare informed questions for your oncologist or care team.
  </div>

  <header>
    <div class="brand">
      <h1>Second Look</h1>
      <p>Private, local-first oncology record organizer &amp; research workbench (v{version_safe})</p>
    </div>
    <div class="privacy-pill" aria-label="Loopback privacy indicator">
      127.0.0.1 Local Only &middot; Zero Tracking
    </div>
  </header>

  <main>
    <section class="card" aria-labelledby="input-heading">
      <h2 id="input-heading">1. Choose Your Records</h2>

      <div class="tabs" role="tablist" aria-label="Record input methods">
        <button type="button" class="tab-btn" role="tab" id="tab-folder" aria-selected="true" aria-controls="panel-folder" data-tab="folder">
          1. Drop/Select Folder or Files
        </button>
        <button type="button" class="tab-btn" role="tab" id="tab-url" aria-selected="false" aria-controls="panel-url" data-tab="url">
          2. Website URL
        </button>
        <button type="button" class="tab-btn" role="tab" id="tab-join" aria-selected="false" aria-controls="panel-join" data-tab="join">
          3. join.txt
        </button>
      </div>

      <div id="panel-folder" class="tab-panel" role="tabpanel" aria-labelledby="tab-folder">
        <div id="dropzone" class="dropzone" tabindex="0" aria-label="Drag and drop medical records folder or files here">
          <p><strong>Drag &amp; drop a folder or medical record files here</strong> (PDFs, lab CSVs, medication lists, notes, VCFs, ZIPs &mdash; up to 50 MB)</p>
          <div class="file-buttons">
            <label class="btn btn-secondary" for="folderInput">Select Folder</label>
            <input id="folderInput" type="file" webkitdirectory multiple hidden>
            <label class="btn btn-subtle" for="filesInput">Select Files</label>
            <input id="filesInput" type="file" multiple hidden>
            <button type="button" id="clearFilesBtn" class="btn btn-subtle" hidden>Clear Selection</button>
          </div>
          <p class="hint" id="selectedSummary">No files staged yet. Or enter a local folder path below.</p>
          <ul id="fileList" class="file-list" aria-live="polite"></ul>
        </div>
        <div class="field">
          <label for="folderPathInput">Or paste a local folder path on this computer</label>
          <input id="folderPathInput" type="text" placeholder="e.g. ~/Downloads/my-records">
        </div>
      </div>

      <div id="panel-url" class="tab-panel" role="tabpanel" aria-labelledby="tab-url" hidden>
        <div class="field">
          <label for="websiteUrlInput">Public Case Website URL (strictly read-only GET)</label>
          <input id="websiteUrlInput" type="url" placeholder="https://www.trianglehealth.com/opendata/your-case">
        </div>
        <div class="field">
          <label for="urlPageCodeInput">Optional Page Code (if the page asks for one)</label>
          <input id="urlPageCodeInput" type="text" placeholder="Optional access code">
        </div>
      </div>

      <div id="panel-join" class="tab-panel" role="tabpanel" aria-labelledby="tab-join" hidden>
        <div class="field">
          <label for="joinTxtInput">join.txt Local Path or Public URL</label>
          <input id="joinTxtInput" type="text" placeholder="e.g. ~/Downloads/join.txt or https://example.org/case/join.txt">
        </div>
        <div class="field">
          <label for="joinPageCodeInput">Optional Page Code</label>
          <input id="joinPageCodeInput" type="text" placeholder="Optional access code">
        </div>
      </div>

      <div class="field">
        <label for="questionInput">Your Plain-English Question (optional)</label>
        <textarea id="questionInput" placeholder="Example: Which biomarker tests, clinical trials, or safety checks should I discuss with my oncologist?"></textarea>
      </div>

      <div class="controls-grid">
        <div class="field" style="margin-top:0;">
          <label for="modelSelect">AI Model (used only when you click Run Second Look)</label>
          <select id="modelSelect">
            <option value="gemini-2.5-pro">Gemini (gemini-2.5-pro)</option>
            <option value="claude-sonnet-4-20250514">Claude (claude-sonnet-4-20250514)</option>
            <option value="gpt-4o">OpenAI (gpt-4o)</option>
            <option value="kimi-k3.1-pro">Kimi (kimi-k3.1-pro)</option>
          </select>
          <div id="providerBadges" class="provider-badges" aria-live="polite"></div>
        </div>
        <div class="field" style="margin-top:0;">
          <label for="caseIdInput">Optional Case Label</label>
          <input id="caseIdInput" type="text" placeholder="Auto-detected from your files if left blank">
          <p class="hint">All files stay inside your local runs directory.</p>
        </div>
      </div>

      <div class="actions">
        <button type="button" id="ingestCheckBtn" class="btn btn-secondary">
          Check My Files First (100% Local, No AI)
        </button>
        <button type="button" id="runBtn" class="btn btn-primary">
          Run Second Look
        </button>
      </div>
    </section>

    <section class="card" aria-labelledby="status-heading">
      <h2 id="status-heading">2. Live Status &amp; Local Record Summary</h2>
      <div id="statusBox" class="status-box" role="status" aria-live="polite">
        Ready. Start with <strong>Check My Files First</strong> to verify your PDFs, labs, medications, and genetic files locally with zero AI calls.
      </div>
      <div id="summaryGrid" class="summary-grid" hidden></div>
      <div id="stageList" class="stage-list" hidden></div>
      <div id="warningsBox" class="status-box warn" hidden style="margin-top:12px;"></div>
    </section>

    <section class="card" aria-labelledby="reports-heading">
      <h2 id="reports-heading">3. Generated Reports &amp; Downloads</h2>
      <div class="tabs" role="tablist" aria-label="Report views">
        <button type="button" class="tab-btn" role="tab" id="rtab-patient" aria-selected="true" data-report="patient_guide">
          Patient Guide
        </button>
        <button type="button" class="tab-btn" role="tab" id="rtab-clinical" aria-selected="false" data-report="clinical_brief">
          Clinical Brief
        </button>
        <button type="button" class="tab-btn" role="tab" id="rtab-research" aria-selected="false" data-report="research_dossier">
          Research Dossier
        </button>
      </div>
      <div id="reportBody" class="report-body">
        <p style="color:#4b615d;">Reports will appear here once a Second Look run completes.</p>
      </div>
      <div id="artifactLinks" class="artifact-links"></div>
    </section>
  </main>

<script>
(function() {{
  const CSRF_TOKEN = {js_token_literal};
  let activeTab = "folder";
  let activeReportTab = "patient_guide";
  let stagedFiles = [];
  let latestReports = {{}};
  let pollTimer = null;

  const dropzone = document.getElementById("dropzone");
  const folderInput = document.getElementById("folderInput");
  const filesInput = document.getElementById("filesInput");
  const clearFilesBtn = document.getElementById("clearFilesBtn");
  const selectedSummary = document.getElementById("selectedSummary");
  const fileList = document.getElementById("fileList");
  const statusBox = document.getElementById("statusBox");
  const summaryGrid = document.getElementById("summaryGrid");
  const stageList = document.getElementById("stageList");
  const warningsBox = document.getElementById("warningsBox");
  const reportBody = document.getElementById("reportBody");
  const artifactLinks = document.getElementById("artifactLinks");
  const ingestCheckBtn = document.getElementById("ingestCheckBtn");
  const runBtn = document.getElementById("runBtn");
  const providerBadges = document.getElementById("providerBadges");

  function escHtml(str) {{
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }}

  function renderMarkdownSafe(mdText) {{
    const lines = String(mdText || "").split(/\\r?\\n/);
    const out = [];
    let inList = false;
    let inCode = false;
    for (const rawLine of lines) {{
      if (rawLine.trim().startsWith("```")) {{
        if (inList) {{ out.push("</ul>"); inList = false; }}
        if (!inCode) {{ out.push("<pre><code>"); inCode = true; }}
        else {{ out.push("</code></pre>"); inCode = false; }}
        continue;
      }}
      if (inCode) {{
        out.push(escHtml(rawLine) + "\\n");
        continue;
      }}
      const line = rawLine.trim();
      if (!line) {{
        if (inList) {{ out.push("</ul>"); inList = false; }}
        continue;
      }}
      if (line.startsWith("### ")) {{
        if (inList) {{ out.push("</ul>"); inList = false; }}
        out.push("<h3>" + inlineMd(line.slice(4)) + "</h3>");
      }} else if (line.startsWith("## ")) {{
        if (inList) {{ out.push("</ul>"); inList = false; }}
        out.push("<h2>" + inlineMd(line.slice(3)) + "</h2>");
      }} else if (line.startsWith("# ")) {{
        if (inList) {{ out.push("</ul>"); inList = false; }}
        out.push("<h1>" + inlineMd(line.slice(2)) + "</h1>");
      }} else if (line.startsWith("- ") || line.startsWith("* ")) {{
        if (!inList) {{ out.push("<ul>"); inList = true; }}
        out.push("<li>" + inlineMd(line.slice(2)) + "</li>");
      }} else {{
        if (inList) {{ out.push("</ul>"); inList = false; }}
        out.push("<p>" + inlineMd(line) + "</p>");
      }}
    }}
    if (inList) out.push("</ul>");
    if (inCode) out.push("</code></pre>");
    return out.join("\\n");
  }}

  function inlineMd(text) {{
    let s = escHtml(text);
    s = s.replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    return s;
  }}

  function setStatus(msg, kind) {{
    statusBox.className = "status-box" + (kind ? " " + kind : "");
    statusBox.textContent = msg;
  }}

  function renderSummary(summary) {{
    if (!summary || typeof summary !== "object") {{
      summaryGrid.hidden = true;
      return;
    }}
    const cards = [
      ["Files Found", summary.files_found ?? 0],
      ["PDFs Read", summary.pdfs_extracted ?? 0],
      ["PDFs Needing OCR", summary.pdfs_needing_ocr ?? 0],
      ["Lab Rows", summary.lab_rows_loaded ?? 0],
      ["Analytes", summary.lab_analytes_harmonized ?? 0],
      ["Medications", summary.medications_loaded ?? 0],
      ["VCF Files", summary.vcf_files_found ?? 0],
      ["Variants Audited", summary.verified_variants_count ?? 0]
    ];
    summaryGrid.innerHTML = cards.map(
      ([label, val]) => '<div class="metric"><div class="label">' + escHtml(label) +
        '</div><div class="value">' + escHtml(val) + '</div></div>'
    ).join("");
    summaryGrid.hidden = false;

    const warns = Array.isArray(summary.warnings) ? summary.warnings : [];
    const flags = Array.isArray(summary.lab_red_flags) ? summary.lab_red_flags : [];
    if (warns.length || flags.length) {{
      const parts = [];
      if (flags.length) parts.push("Lab red flags: " + flags.join(" | "));
      if (warns.length) parts.push("Notes: " + warns.join(" | "));
      warningsBox.textContent = parts.join(" — ");
      warningsBox.hidden = false;
    }} else {{
      warningsBox.hidden = true;
    }}
  }}

  function renderStages(stages) {{
    if (!stages || typeof stages !== "object" || !Object.keys(stages).length) {{
      stageList.hidden = true;
      return;
    }}
    stageList.innerHTML = Object.entries(stages).map(([name, st]) =>
      '<span class="stage-pill ' + escHtml(st) + '">' + escHtml(name) + ': ' + escHtml(st) + '</span>'
    ).join("");
    stageList.hidden = false;
  }}

  function renderReportView() {{
    const text = latestReports[activeReportTab];
    if (!text) {{
      reportBody.innerHTML = '<p style="color:#4b615d;">No report available for this tab yet.</p>';
    }} else {{
      reportBody.innerHTML = renderMarkdownSafe(text);
    }}
  }}

  function renderArtifacts(artifacts) {{
    if (!Array.isArray(artifacts) || !artifacts.length) {{
      artifactLinks.innerHTML = "";
      return;
    }}
    artifactLinks.innerHTML = artifacts.map((art) =>
      '<a href="' + escHtml(art.url) + '" target="_blank" rel="noopener noreferrer">' +
      escHtml(art.name) + ' (' + escHtml(art.kind.toUpperCase()) + ')</a>'
    ).join("");
  }}

  function updateStagedFilesUi() {{
    if (!stagedFiles.length) {{
      selectedSummary.textContent = "No files staged yet. Or enter a local folder path below.";
      fileList.innerHTML = "";
      clearFilesBtn.hidden = true;
      return;
    }}
    let total = 0;
    for (const f of stagedFiles) total += f.file.size;
    const mb = (total / (1024 * 1024)).toFixed(2);
    selectedSummary.textContent = stagedFiles.length + " file(s) ready (" + mb + " MB)";
    clearFilesBtn.hidden = false;
    fileList.innerHTML = stagedFiles.slice(0, 50).map((item) =>
      '<li><span>' + escHtml(item.relPath) + '</span><span>' + Math.max(1, Math.round(item.file.size / 1024)) + ' KB</span></li>'
    ).join("");
  }}

  function addFilesFromList(list) {{
    for (const f of Array.from(list || [])) {{
      const rel = f.webkitRelativePath && f.webkitRelativePath.trim() ? f.webkitRelativePath : f.name;
      stagedFiles.push({{ relPath: rel, file: f }});
    }}
    updateStagedFilesUi();
  }}

  async function readEntryRecursive(entry, prefix) {{
    if (entry.isFile) {{
      await new Promise((resolve) => {{
        entry.file((file) => {{
          stagedFiles.push({{ relPath: prefix ? prefix + "/" + file.name : file.name, file }});
          resolve();
        }}, () => resolve());
      }});
    }} else if (entry.isDirectory) {{
      const reader = entry.createReader();
      await new Promise((resolve) => {{
        const readBatch = () => {{
          reader.readEntries(async (entries) => {{
            if (!entries.length) {{ resolve(); return; }}
            for (const child of entries) {{
              await readEntryRecursive(child, prefix ? prefix + "/" + entry.name : entry.name);
            }}
            readBatch();
          }}, () => resolve());
        }};
        readBatch();
      }});
    }}
  }}

  document.querySelectorAll('[data-tab]').forEach((btn) => {{
    btn.addEventListener("click", () => {{
      activeTab = btn.getAttribute("data-tab");
      document.querySelectorAll('[data-tab]').forEach((b) => {{
        const selected = b.getAttribute("data-tab") === activeTab;
        b.setAttribute("aria-selected", selected ? "true" : "false");
        const panel = document.getElementById(b.getAttribute("aria-controls"));
        if (panel) panel.hidden = !selected;
      }});
    }});
  }});

  document.querySelectorAll('[data-report]').forEach((btn) => {{
    btn.addEventListener("click", () => {{
      activeReportTab = btn.getAttribute("data-report");
      document.querySelectorAll('[data-report]').forEach((b) => {{
        b.setAttribute("aria-selected", b.getAttribute("data-report") === activeReportTab ? "true" : "false");
      }});
      renderReportView();
    }});
  }});

  folderInput.addEventListener("change", (e) => addFilesFromList(e.target.files));
  filesInput.addEventListener("change", (e) => addFilesFromList(e.target.files));
  clearFilesBtn.addEventListener("click", () => {{
    stagedFiles = [];
    folderInput.value = "";
    filesInput.value = "";
    updateStagedFilesUi();
  }});

  dropzone.addEventListener("dragover", (e) => {{
    e.preventDefault();
    dropzone.classList.add("dragover");
  }});
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", async (e) => {{
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const items = e.dataTransfer && e.dataTransfer.items;
    if (items && items.length && typeof items[0].webkitGetAsEntry === "function") {{
      for (const item of Array.from(items)) {{
        const entry = item.webkitGetAsEntry();
        if (entry) await readEntryRecursive(entry, "");
      }}
      updateStagedFilesUi();
    }} else if (e.dataTransfer && e.dataTransfer.files) {{
      addFilesFromList(e.dataTransfer.files);
    }}
  }});

  async function fileToBase64(file) {{
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {{
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }}
    return btoa(binary);
  }}

  async function buildRequestPayload() {{
    const payload = {{
      question: document.getElementById("questionInput").value.trim() || null,
      case_id: document.getElementById("caseIdInput").value.trim() || null,
      model: document.getElementById("modelSelect").value
    }};
    if (activeTab === "folder") {{
      const folderPath = document.getElementById("folderPathInput").value.trim();
      if (folderPath) payload.folder_path = folderPath;
      if (stagedFiles.length) {{
        payload.files = [];
        for (const item of stagedFiles) {{
          payload.files.push({{
            filename: item.relPath,
            content_base64: await fileToBase64(item.file)
          }});
        }}
      }}
    }} else if (activeTab === "url") {{
      payload.url = document.getElementById("websiteUrlInput").value.trim() || null;
      payload.page_code = document.getElementById("urlPageCodeInput").value.trim() || null;
    }} else if (activeTab === "join") {{
      payload.join_txt = document.getElementById("joinTxtInput").value.trim() || null;
      payload.page_code = document.getElementById("joinPageCodeInput").value.trim() || null;
    }}
    return payload;
  }}

  async function runIngestCheck() {{
    ingestCheckBtn.disabled = true;
    runBtn.disabled = true;
    setStatus("Checking your files locally (zero AI calls)...", "");
    try {{
      const payload = await buildRequestPayload();
      const resp = await fetch("/api/ingest-check", {{
        method: "POST",
        headers: {{
          "Content-Type": "application/json",
          "X-Second-Look-Token": CSRF_TOKEN
        }},
        body: JSON.stringify(payload)
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        setStatus("Check failed: " + (data.error || resp.statusText), "error");
        return;
      }}
      setStatus(
        "Local check complete for '" + data.case_id + "' — 0 AI calls made.",
        "ok"
      );
      renderSummary(data.ingestion_summary);
      renderStages(data.stages_summary);
    }} catch (err) {{
      setStatus("Request error: " + String(err), "error");
    }} finally {{
      ingestCheckBtn.disabled = false;
      runBtn.disabled = false;
    }}
  }}

  async function pollJob(jobId) {{
    try {{
      const resp = await fetch("/api/jobs/" + encodeURIComponent(jobId));
      const data = await resp.json();
      if (!resp.ok) {{
        setStatus("Job status error: " + (data.error || resp.statusText), "error");
        return;
      }}
      renderSummary(data.ingestion_summary);
      renderStages(data.stages_summary);
      if (data.reports) {{
        latestReports = data.reports;
        renderReportView();
      }}
      if (data.artifacts) {{
        renderArtifacts(data.artifacts);
      }}
      const st = data.status || "RUNNING";
      if (st === "COMPLETED") {{
        setStatus("Second Look completed for '" + (data.case_id || jobId) + "'.", "ok");
        ingestCheckBtn.disabled = false;
        runBtn.disabled = false;
        return;
      }}
      if (st === "PAUSED_QUOTA") {{
        setStatus("Paused on provider quota (no_downgrade_pause): " + (data.paused_reason || "Wait for reset."), "warn");
        ingestCheckBtn.disabled = false;
        runBtn.disabled = false;
        return;
      }}
      if (st === "FAILED" || st === "HALTED_ESCALATION") {{
        setStatus("Run stopped: " + (data.error_message || st), "error");
        ingestCheckBtn.disabled = false;
        runBtn.disabled = false;
        return;
      }}
      setStatus("Running Second Look (" + (data.current_stage || st) + ")...", "");
      pollTimer = window.setTimeout(() => pollJob(jobId), 1500);
    }} catch (err) {{
      setStatus("Polling error: " + String(err), "error");
      ingestCheckBtn.disabled = false;
      runBtn.disabled = false;
    }}
  }}

  async function startFullRun() {{
    if (pollTimer) {{ window.clearTimeout(pollTimer); pollTimer = null; }}
    ingestCheckBtn.disabled = true;
    runBtn.disabled = true;
    setStatus("Starting Second Look run...", "");
    try {{
      const payload = await buildRequestPayload();
      const resp = await fetch("/api/run", {{
        method: "POST",
        headers: {{
          "Content-Type": "application/json",
          "X-Second-Look-Token": CSRF_TOKEN
        }},
        body: JSON.stringify(payload)
      }});
      const data = await resp.json();
      if (!resp.ok) {{
        setStatus("Could not start run: " + (data.error || resp.statusText), "error");
        ingestCheckBtn.disabled = false;
        runBtn.disabled = false;
        return;
      }}
      setStatus("Job " + data.job_id + " queued — tracking live progress...", "");
      pollJob(data.job_id);
    }} catch (err) {{
      setStatus("Request error: " + String(err), "error");
      ingestCheckBtn.disabled = false;
      runBtn.disabled = false;
    }}
  }}

  async function loadHealth() {{
    try {{
      const resp = await fetch("/api/health");
      if (!resp.ok) return;
      const data = await resp.json();
      const provs = data.providers || {{}};
      providerBadges.innerHTML = Object.entries(provs).map(([name, info]) =>
        '<span class="provider-badge ' + escHtml(info.status) + '">' +
        escHtml(name.toUpperCase()) + ': ' + escHtml(info.status) + '</span>'
      ).join("");
    }} catch (_err) {{
      // Offline / transient health load error ignored cleanly.
    }}
  }}

  ingestCheckBtn.addEventListener("click", runIngestCheck);
  runBtn.addEventListener("click", startFullRun);
  loadHealth();
}})();
</script>
</body>
</html>
"""


class SecondLookLocalServer(ThreadingHTTPServer):
    """Loopback-only threaded HTTP server hosting the Second Look local patient UI."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        runs_dir: Path | str = Path("runs"),
        repo_root: Optional[Path | str] = None,
        csrf_token: Optional[str] = None,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        credential_store: Optional[CredentialStore] = None,
        http_transport: Optional[httpx.BaseTransport] = None,
        pipeline_runner: Optional[Callable[..., PipelineResult]] = None,
        quiet: bool = True,
    ) -> None:
        host, port = server_address
        clean_host = validate_loopback_host(host)
        if clean_host == "::1":
            self.address_family = socket.AF_INET6
        self.bind_host: str = clean_host
        self.runs_dir: Path = Path(runs_dir).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.repo_root: Path = (
            Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
        )
        self.csrf_token: str = csrf_token if csrf_token is not None else secrets.token_urlsafe(24)
        self.max_upload_bytes: int = max(1, int(max_upload_bytes))
        self.credential_store: Optional[CredentialStore] = credential_store
        self.http_transport: Optional[httpx.BaseTransport] = http_transport
        self.pipeline_runner: Callable[..., PipelineResult] = pipeline_runner or run_pipeline
        self.quiet: bool = bool(quiet)
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_threads: list[threading.Thread] = []
        super().__init__((clean_host, int(port)), SecondLookRequestHandler)

    @property
    def bound_port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        host_disp = f"[{self.bind_host}]" if ":" in self.bind_host else self.bind_host
        return f"http://{host_disp}:{self.bound_port}/"

    def _job_meta_path(self, job_id: str) -> Path:
        return self.runs_dir / "_ui_jobs" / f"{job_id}.json"

    def _persist_job_meta(self, record: Mapping[str, Any]) -> None:
        safe_rec = redact_obj(dict(record))
        meta_path = self._job_meta_path(str(record["job_id"]))
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(meta_path, safe_rec)

    def resolve_local_input_path(self, raw_path: Optional[str]) -> Optional[Path]:
        if raw_path is None:
            return None
        cleaned = str(raw_path).strip()
        if not cleaned:
            return None
        if "://" in cleaned:
            return None
        candidate = Path(cleaned).expanduser()
        if candidate.exists():
            return candidate
        repo_cand = self.repo_root / cleaned
        if repo_cand.exists():
            return repo_cand
        return candidate

    def launch_background_job(
        self,
        *,
        job_id: str,
        case_id: str,
        pipeline_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        run_dir = (self.runs_dir / case_id).resolve()
        if not run_dir.is_relative_to(self.runs_dir):
            raise _BadRequestError(f"Case workspace escapes runs_dir for case_id={case_id!r}")

        initial_record: dict[str, Any] = {
            "job_id": job_id,
            "case_id": case_id,
            "status": "QUEUED",
            "current_stage": "stage0_init",
            "created_at_utc": _utc_iso(),
            "updated_at_utc": _utc_iso(),
            "stages_summary": {},
            "ingestion_summary": {},
            "paused_stage": None,
            "paused_reason": None,
            "error_message": None,
            "tokens_in": 0,
            "tokens_out": 0,
        }
        with self._jobs_lock:
            self._jobs[job_id] = dict(initial_record)
        self._persist_job_meta(initial_record)

        def _worker() -> None:
            with self._jobs_lock:
                self._jobs[job_id]["status"] = "RUNNING"
                self._jobs[job_id]["updated_at_utc"] = _utc_iso()
                snap = dict(self._jobs[job_id])
            self._persist_job_meta(snap)

            try:
                result = self.pipeline_runner(**pipeline_kwargs)
                updated: dict[str, Any] = {
                    "job_id": job_id,
                    "case_id": result.case_id,
                    "run_id": result.run_id,
                    "policy_mode": result.policy_mode.value,
                    "status": result.status,
                    "current_stage": None,
                    "updated_at_utc": _utc_iso(),
                    "stages_summary": dict(result.stages_summary),
                    "ingestion_summary": redact_obj(dict(result.ingestion_summary)),
                    "preflight_passed": bool(result.preflight_passed),
                    "blind_critic_verdict": result.blind_critic_verdict,
                    "paused_stage": result.paused_stage,
                    "paused_reason": redact_text(result.paused_reason) if result.paused_reason else None,
                    "error_message": redact_text(result.error_message) if result.error_message else None,
                    "tokens_in": int(result.tokens_in),
                    "tokens_out": int(result.tokens_out),
                }
            except Exception as exc:
                updated = {
                    "job_id": job_id,
                    "case_id": case_id,
                    "status": "FAILED",
                    "current_stage": None,
                    "updated_at_utc": _utc_iso(),
                    "error_message": redact_text(str(exc))[:500],
                }

            with self._jobs_lock:
                self._jobs[job_id].update(updated)
                final_snap = dict(self._jobs[job_id])
            self._persist_job_meta(final_snap)

        thread = threading.Thread(target=_worker, name=f"second-look-{job_id}", daemon=True)
        with self._jobs_lock:
            self._job_threads = [t for t in self._job_threads if t.is_alive()]
            self._job_threads.append(thread)
        thread.start()
        return initial_record

    def get_job_snapshot(self, job_id: str) -> Optional[dict[str, Any]]:
        clean_id = _validate_safe_id(job_id, field_name="job_id")
        with self._jobs_lock:
            record = dict(self._jobs[clean_id]) if clean_id in self._jobs else None

        if record is None:
            meta_path = self._job_meta_path(clean_id)
            if meta_path.is_file():
                try:
                    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        record = loaded
                except (OSError, ValueError):
                    record = None

        case_id = str(record.get("case_id") or clean_id) if record is not None else clean_id
        run_dir = (self.runs_dir / case_id).resolve()
        if not run_dir.is_relative_to(self.runs_dir):
            return None

        state_mgr = RunStateManager(run_dir)
        disk_state = state_mgr.load() if state_mgr.exists() else None
        if record is None and disk_state is None:
            return None

        payload: dict[str, Any] = dict(record or {"job_id": clean_id, "case_id": case_id})
        if disk_state is not None:
            disk_stages = {k: rec.status for k, rec in disk_state.stages.items()}
            if not payload.get("stages_summary"):
                payload["stages_summary"] = disk_stages
            elif payload.get("status") in {"QUEUED", "RUNNING"}:
                payload["stages_summary"] = disk_stages
                payload["current_stage"] = disk_state.current_stage
            payload.setdefault("run_id", disk_state.run_id)
            payload.setdefault("policy_mode", disk_state.policy_mode.value)
            if record is None:
                payload["status"] = disk_state.status
                payload["current_stage"] = disk_state.current_stage
            if disk_state.quota_checkpoint is not None:
                payload.setdefault("paused_stage", disk_state.quota_checkpoint.stage)
                payload.setdefault("paused_reason", redact_text(disk_state.quota_checkpoint.reason))

        if not payload.get("ingestion_summary"):
            ing_path = run_dir / "state" / "ingestion_summary.json"
            if ing_path.is_file():
                try:
                    loaded_ing = json.loads(ing_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_ing, dict):
                        payload["ingestion_summary"] = loaded_ing
                except (OSError, ValueError):
                    pass

        reports, artifacts = _discover_job_reports_and_artifacts(clean_id, run_dir, self.runs_dir)
        payload["reports"] = reports
        payload["artifacts"] = artifacts
        return redact_obj(payload)


class SecondLookRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the local Second Look patient UI and JSON API."""

    server: SecondLookLocalServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        if not getattr(self.server, "quiet", True):
            super().log_message(format, *args)

    def _send_common_security_headers(self, *, is_html: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        if is_html:
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "img-src 'self' data: blob:; connect-src 'self'; font-src 'none'; "
                "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            )

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        *,
        content_type: str,
        extra_headers: Optional[Mapping[str, str]] = None,
        is_html: bool = False,
    ) -> None:
        self.send_response(int(status))
        self._send_common_security_headers(is_html=is_html)
        if int(status) >= 400:
            self.close_connection = True
            self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        safe_payload = redact_obj(payload)
        encoded = json.dumps(safe_payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, encoded, content_type="application/json; charset=utf-8")

    def _verify_csrf(self) -> bool:
        provided = (self.headers.get("X-Second-Look-Token") or "").strip()
        if not provided or not secrets.compare_digest(provided, self.server.csrf_token):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Forbidden: missing or invalid X-Second-Look-Token CSRF header."},
            )
            return False
        return True

    def _read_request_body(self) -> bytes:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len.strip())
        except ValueError as exc:
            raise _BadRequestError("Invalid Content-Length header.") from exc
        if length < 0:
            raise _BadRequestError("Negative Content-Length header.")
        # Allow base64 JSON envelope overhead on top of max_upload_bytes when > 64 KB.
        max_raw = (
            int(self.server.max_upload_bytes * 1.4) + 1_048_576
            if self.server.max_upload_bytes >= 65_536
            else self.server.max_upload_bytes * 2
        )
        if length > max_raw:
            raise _PayloadTooLargeError(
                f"Request body exceeds upload cap ({self.server.max_upload_bytes} bytes)."
            )
        if length == 0:
            return b""
        return self.rfile.read(length)

    def _parse_input_payload(self, *, upload_job_id: str) -> dict[str, Any]:
        """Parse JSON or multipart/form-data request and stage any uploaded files safely."""
        content_type = (self.headers.get("Content-Type") or "application/json").strip()
        body = self._read_request_body()
        ct_main = content_type.split(";", 1)[0].strip().lower()

        fields: dict[str, Any] = {}
        raw_files: list[tuple[str, bytes]] = []

        if ct_main == "multipart/form-data":
            fields, raw_files = _parse_multipart_form(content_type, body)
        else:
            if not body:
                raise _BadRequestError("Request body cannot be empty.")
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise _BadRequestError(f"Malformed JSON request body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise _BadRequestError("JSON payload must be an object.")
            fields = parsed
            uploaded_list = parsed.get("files") if isinstance(parsed.get("files"), list) else parsed.get("uploaded_files")
            if isinstance(uploaded_list, list):
                decoded_total = 0
                for idx, entry in enumerate(uploaded_list, start=1):
                    if not isinstance(entry, Mapping):
                        raise _BadRequestError(f"Uploaded file item #{idx} must be an object.")
                    fname = str(entry.get("filename") or entry.get("name") or f"upload_{idx}.dat")
                    if entry.get("content_base64") is not None:
                        b64_str = str(entry["content_base64"])
                        try:
                            file_bytes = base64.b64decode(b64_str, validate=True)
                        except (binascii.Error, ValueError) as exc:
                            raise _BadRequestError(
                                f"Invalid base64 encoding for uploaded file {fname!r}."
                            ) from exc
                    elif entry.get("text") is not None:
                        file_bytes = str(entry["text"]).encode("utf-8")
                    elif entry.get("content") is not None:
                        file_bytes = str(entry["content"]).encode("utf-8")
                    else:
                        raise _BadRequestError(
                            f"Uploaded file {fname!r} must include 'content_base64' or 'text'."
                        )
                    decoded_total += len(file_bytes)
                    if decoded_total > self.server.max_upload_bytes:
                        raise _PayloadTooLargeError(
                            f"Uploaded files exceed maximum size ({self.server.max_upload_bytes} bytes)."
                        )
                    raw_files.append((fname, file_bytes))

        staged_dir: Optional[Path] = None
        staged_names: list[str] = []
        if raw_files:
            staged_dir = self.server.runs_dir / "_ui_uploads" / upload_job_id
            staged_names = _stage_uploaded_files(
                staged_dir,
                raw_files,
                max_upload_bytes=self.server.max_upload_bytes,
            )

        def _opt_str(*keys: str) -> Optional[str]:
            for k in keys:
                val = fields.get(k)
                if val is not None and str(val).strip():
                    return str(val).strip()
            return None

        folder_raw = _opt_str("folder_path", "folder")
        url_raw = _opt_str("url", "source_url")
        join_raw = _opt_str("join_txt", "join_txt_path")
        input_src_raw = _opt_str("input_source", "source")
        question = _opt_str("question", "patient_question")
        page_code = _opt_str("page_code")
        policy_mode = _opt_str("policy", "policy_mode")
        model_slug = _opt_str("model", "model_slug")
        case_id_raw = _opt_str("case_id")
        if case_id_raw is not None:
            case_id_raw = _validate_safe_id(case_id_raw, field_name="case_id")

        resolved_folder: Optional[Path] = None
        if staged_dir is not None:
            resolved_folder = staged_dir
        elif folder_raw is not None:
            resolved_folder = self.server.resolve_local_input_path(folder_raw)

        resolved_join: Optional[str | Path] = None
        if join_raw is not None:
            if "://" in join_raw:
                resolved_join = join_raw
            else:
                resolved_join = self.server.resolve_local_input_path(join_raw)

        resolved_input_src: Optional[str | Path] = None
        if input_src_raw is not None:
            if "://" in input_src_raw:
                resolved_input_src = input_src_raw
            else:
                resolved_input_src = self.server.resolve_local_input_path(input_src_raw)

        if not any(x is not None for x in (resolved_folder, url_raw, resolved_join, resolved_input_src)):
            raise _BadRequestError(
                "Please provide uploaded files, a folder_path, a website url, or a join_txt source."
            )

        return {
            "folder_path": resolved_folder,
            "source_url": url_raw,
            "join_txt_path": resolved_join,
            "input_source": resolved_input_src,
            "patient_question_override": question,
            "page_code": page_code,
            "policy_mode_override": policy_mode,
            "case_id_override": case_id_raw,
            "model_slug_override": model_slug,
            "multi_model": bool(fields.get("multi_model", False)),
            "ingest_only": bool(fields.get("ingest_only", False)),
            "live_bio_pull": bool(fields.get("live_bio_pull", False)),
            "staged_files": staged_names,
        }

    def do_GET(self) -> None:  # noqa: N802
        raw_path = self.path
        parsed = urlparse(raw_path)
        path = parsed.path

        if path in {"/", "/index.html"}:
            page = render_index_html(self.server.csrf_token).encode("utf-8")
            self._send_bytes(
                HTTPStatus.OK,
                page,
                content_type="text/html; charset=utf-8",
                is_html=True,
            )
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, _build_health_payload(self.server.credential_store))
            return

        # Reject any raw traversal attempt inside /api/jobs/.../artifact/... immediately.
        if path.startswith("/api/jobs/"):
            rest = path[len("/api/jobs/") :]
            if "/artifact/" in rest:
                job_id_part, raw_artifact = rest.split("/artifact/", 1)
                # Also check raw_path directly before any URL normalization.
                raw_after_jobs = raw_path.split("?", 1)[0]
                if "/.." in raw_after_jobs or "%2e%2e" in raw_after_jobs.lower():
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Path traversal rejected."})
                    return
                self._handle_get_artifact(job_id_part, raw_artifact)
                return

            if "/" not in rest and rest:
                self._handle_get_job(rest)
                return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

    def _handle_get_job(self, raw_job_id: str) -> None:
        try:
            snap = self.server.get_job_snapshot(raw_job_id)
        except _BadRequestError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": redact_text(str(exc))})
            return
        if snap is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job {raw_job_id!r} not found."})
            return
        self._send_json(HTTPStatus.OK, snap)

    def _handle_get_artifact(self, raw_job_id: str, raw_filename: str) -> None:
        try:
            clean_job_id = _validate_safe_id(raw_job_id, field_name="job_id")
        except _BadRequestError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": redact_text(str(exc))})
            return

        snap = self.server.get_job_snapshot(clean_job_id)
        if snap is None:
            # Still reject explicit path traversal with 403 even if job_id doesn't exist.
            decoded_check = unquote(unquote(raw_filename))
            if ".." in raw_filename or ".." in decoded_check or "\\" in decoded_check:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Path traversal rejected."})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Job {clean_job_id!r} not found."})
            return

        case_id = str(snap.get("case_id") or clean_job_id)
        run_dir = self.server.runs_dir / case_id
        status_code, resolved_path, err_msg = _resolve_safe_artifact_file(
            run_dir,
            self.server.runs_dir,
            raw_filename,
        )
        if status_code != HTTPStatus.OK or resolved_path is None:
            self._send_json(status_code, {"error": err_msg})
            return

        try:
            data = resolved_path.read_bytes()
        except OSError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Artifact could not be read."})
            return

        ext = resolved_path.suffix.lower()
        ctype = _CONTENT_TYPE_BY_EXT.get(ext, "application/octet-stream")
        safe_dl_name = re.sub(r"[^A-Za-z0-9._-]+", "_", resolved_path.name)
        self._send_bytes(
            HTTPStatus.OK,
            data,
            content_type=ctype,
            extra_headers={"Content-Disposition": f'inline; filename="{safe_dl_name}"'},
        )

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in {"/api/ingest-check", "/api/run"}:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
            return

        if not self._verify_csrf():
            return

        if path == "/api/ingest-check":
            self._handle_ingest_check()
            return
        self._handle_run()

    def _handle_ingest_check(self) -> None:
        upload_id = f"ingest_{uuid.uuid4().hex[:12]}"
        try:
            parsed = self._parse_input_payload(upload_job_id=upload_id)
            result = self.server.pipeline_runner(
                input_source=parsed["input_source"],
                folder_path=parsed["folder_path"],
                source_url=parsed["source_url"],
                join_txt_path=parsed["join_txt_path"],
                case_id_override=parsed["case_id_override"],
                patient_question_override=parsed["patient_question_override"],
                policy_mode_override=parsed["policy_mode_override"],
                page_code=parsed["page_code"],
                ingest_only=True,
                http_transport=self.server.http_transport,
                runs_dir=self.server.runs_dir,
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "ai_calls": 0,
                    "case_id": result.case_id,
                    "run_id": result.run_id,
                    "policy_mode": result.policy_mode.value,
                    "ingestion_summary": result.ingestion_summary,
                    "stages_summary": result.stages_summary,
                    "staged_files": parsed["staged_files"],
                    "tokens_in": int(result.tokens_in),
                    "tokens_out": int(result.tokens_out),
                },
            )
        except _PayloadTooLargeError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": redact_text(str(exc))})
        except (_BadRequestError, UnsafeUrlError, ZipSlipError, FileNotFoundError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": redact_text(str(exc))})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": redact_text(str(exc))[:500]})

    def _handle_run(self) -> None:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        try:
            parsed = self._parse_input_payload(upload_job_id=job_id)
            effective_case_id = parsed["case_id_override"] or job_id
            pipeline_kwargs: dict[str, Any] = {
                "input_source": parsed["input_source"],
                "folder_path": parsed["folder_path"],
                "source_url": parsed["source_url"],
                "join_txt_path": parsed["join_txt_path"],
                "case_id_override": effective_case_id,
                "patient_question_override": parsed["patient_question_override"],
                "policy_mode_override": parsed["policy_mode_override"],
                "page_code": parsed["page_code"],
                "ingest_only": bool(parsed["ingest_only"]),
                "http_transport": self.server.http_transport,
                "runs_dir": self.server.runs_dir,
                "model_slug_override": parsed["model_slug_override"],
                "single_model": not bool(parsed["multi_model"]),
                "live_bio_pull": bool(parsed["live_bio_pull"]),
            }
            self.server.launch_background_job(
                job_id=job_id,
                case_id=effective_case_id,
                pipeline_kwargs=pipeline_kwargs,
            )
            self._send_json(
                HTTPStatus.ACCEPTED,
                {
                    "status": "accepted",
                    "job_id": job_id,
                    "case_id": effective_case_id,
                    "poll_url": f"/api/jobs/{job_id}",
                    "staged_files": parsed["staged_files"],
                },
            )
        except _PayloadTooLargeError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": redact_text(str(exc))})
        except (_BadRequestError, UnsafeUrlError, ZipSlipError, FileNotFoundError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": redact_text(str(exc))})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": redact_text(str(exc))[:500]})


def create_local_ui_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    runs_dir: Path | str = Path("runs"),
    repo_root: Optional[Path | str] = None,
    *,
    csrf_token: Optional[str] = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    credential_store: Optional[CredentialStore] = None,
    http_transport: Optional[httpx.BaseTransport] = None,
    pipeline_runner: Optional[Callable[..., PipelineResult]] = None,
    quiet: bool = True,
) -> SecondLookLocalServer:
    """Create a loopback-only `SecondLookLocalServer` instance."""
    clean_host = validate_loopback_host(host)
    return SecondLookLocalServer(
        (clean_host, int(port)),
        runs_dir=runs_dir,
        repo_root=repo_root,
        csrf_token=csrf_token,
        max_upload_bytes=max_upload_bytes,
        credential_store=credential_store,
        http_transport=http_transport,
        pipeline_runner=pipeline_runner,
        quiet=quiet,
    )


def serve_local_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    runs_dir: Path | str = Path("runs"),
    repo_root: Optional[Path | str] = None,
    *,
    open_browser: bool = False,
    quiet: bool = False,
) -> None:
    """Start the local 127.0.0.1-only Second Look web UI and serve until Ctrl-C."""
    server = create_local_ui_server(
        host=host,
        port=port,
        runs_dir=runs_dir,
        repo_root=repo_root,
        quiet=quiet,
    )
    print(f"Second Look local UI listening at {server.url} (loopback-only; press Ctrl-C to stop)")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(server.url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


__all__ = [
    "ALLOWED_ARTIFACT_EXTENSIONS",
    "ALLOWED_LOOPBACK_HOSTS",
    "MAX_UPLOAD_BYTES",
    "SecondLookLocalServer",
    "SecondLookRequestHandler",
    "create_local_ui_server",
    "render_index_html",
    "sanitize_upload_relpath",
    "serve_local_ui",
    "validate_loopback_host",
]
