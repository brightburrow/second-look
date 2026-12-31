"""Local OpenAI-compatible tool-calling adapter & managed LM Studio `llama-server` launcher.

Speaks the standard OpenAI `/v1/chat/completions` API with structured function calling
against any local OpenAI-compatible server (LM Studio GUI, LM Studio's bundled
`llama-server`, Ollama, vLLM, or custom loopback endpoints).

Design modeled on `raredx-agent`'s `local_llm.py`:
  - Zero new mandatory third-party dependencies (Python stdlib HTTP + subprocess only).
  - Auto-discovers the newest `llama-server` bundled under `~/.lmstudio/extensions/backends/`
    via the `{lmstudio_llama_server}` placeholder so the LM Studio desktop app does not need
    to stay open during unattended runs.
  - Exposes three strictly sandboxed, read-only function tools matching the exact analytical
    capabilities of `ToolAssistedAgyCliAdapter` and `ToolAssistedKimiCliAdapter`:
      1. `bio_query`      -> `second-look bio-query` (all allowlisted read-only biomedical APIs)
      2. `case_query`     -> `second-look case-query` (all 9 deterministic local chart/BAM tools)
      3. `read_case_file` -> bounded read-only file reader confined to `scoped_ro_dir`
  - Handles `<think>` / `<thought>` / `[THINK]` stripping, `reasoning_content` extraction,
    `reasoning_effort` with automatic HTTP-400 fallback when unsupported, loopback proxy
    bypass, and clean process-group lifecycle management.
"""

from __future__ import annotations

import glob
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Any, Callable, Mapping, Optional, Sequence, Union
import urllib.error
import urllib.parse
import urllib.request

from patient_harness.bio_apis.live_fetcher import LIVE_BIO_SOURCES
from patient_harness.models.base import (
    AdapterError,
    AdapterProfile,
    FailClosedAdapterError,
    ModelFamily,
    ModelRequest,
    ModelResponse,
    TokenUsage,
    extract_json_from_text,
    run_subprocess_isolated,
    scrub_subprocess_env,
)
from patient_harness.models.tool_assisted_cli import (
    BENCHMARK_SHARED_CLINICAL_GUIDANCE,
    _is_forbidden_path,
    resolve_harness_bin,
)

LMSTUDIO_LLAMA_SERVER_TOKEN = "{lmstudio_llama_server}"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:1234/v1"
DEFAULT_LOCAL_MAX_TOKENS = 16384
DEFAULT_LOCAL_MAX_TURNS = 24
DEFAULT_LOCAL_REQUEST_TIMEOUT_S = 900.0
DEFAULT_LAUNCH_WAIT_S = 300.0
DEFAULT_COMPACT_TOOL_CAP_CHARS = 4500
DEFAULT_FULL_TOOL_CAP_CHARS = 8000

CASE_QUERY_ACTIONS: tuple[str, ...] = (
    "lab_summary",
    "abnormal_trends",
    "med_and_supplement_list",
    "variant_qc",
    "gene_lookup",
    "list_tables",
    "table_search",
    "bam_locus",
    "peptide_check",
)

_THINK_CLOSED_RE = re.compile(
    r"(?:<(think|thought)>.*?</\1>|\[THINK\].*?\[/THINK\])",
    re.IGNORECASE | re.DOTALL,
)
_THINK_CLOSE_RE = re.compile(r"(?:</(?:think|thought)>|\[/THINK\])", re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"(?:<(?:think|thought)>|\[THINK\]).*$", re.IGNORECASE | re.DOTALL)


class LocalServerError(AdapterError):
    """Error communicating with or launching a local OpenAI-compatible model server."""

    def __init__(
        self,
        message: str,
        *,
        status: int = 0,
        body: str = "",
        adapter: str = "openai_local",
        model_slug: str = "",
    ) -> None:
        super().__init__(message, adapter=adapter, model_slug=model_slug, raw_error=body[:500])
        self.status = status
        self.body = body


# ----------------------------------------------------------------------------- HTTP & Discovery


def is_loopback_url(url: str) -> bool:
    """Return True when `url` targets localhost or a loopback IP address."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _http_opener(url: str) -> urllib.request.OpenerDirector:
    """Bypass HTTP(S)_PROXY environment variables for loopback local servers."""
    if is_loopback_url(url):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def http_json(
    url: str,
    payload: Optional[Any] = None,
    *,
    bearer_token: str = "",
    timeout: float = 30.0,
    adapter: str = "openai_local",
    model_slug: str = "",
) -> dict[str, Any]:
    """Perform a stdlib JSON GET/POST request against a local OpenAI-compatible server."""
    if os.environ.get("NO_NETWORK", "").strip() == "1" and not is_loopback_url(url):
        raise LocalServerError(
            f"Refusing non-loopback HTTP request to {url} while NO_NETWORK=1",
            adapter=adapter,
            model_slug=model_slug,
        )
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {bearer_token or 'local'}")
    try:
        with _http_opener(url).open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace") if exc.fp else ""
        raise LocalServerError(
            f"HTTP {exc.code} from {url}: {body[:300]}",
            status=exc.code,
            body=body,
            adapter=adapter,
            model_slug=model_slug,
        ) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
            raise LocalServerError(
                f"timeout after {int(timeout)}s waiting for {url}",
                status=0,
                body="timeout",
                adapter=adapter,
                model_slug=model_slug,
            ) from None
        raise LocalServerError(
            f"cannot reach {url}: {reason}",
            status=0,
            body=str(reason),
            adapter=adapter,
            model_slug=model_slug,
        ) from None
    try:
        parsed = json.loads(body)
    except ValueError:
        raise LocalServerError(
            f"non-JSON response from {url}: {body[:200]}",
            status=0,
            body=body,
            adapter=adapter,
            model_slug=model_slug,
        ) from None
    if not isinstance(parsed, dict):
        raise LocalServerError(
            f"expected JSON object from {url}, got {type(parsed).__name__}",
            status=0,
            body=body[:200],
            adapter=adapter,
            model_slug=model_slug,
        )
    return parsed


def list_served_models(base_url: str, *, bearer_token: str = "", timeout: float = 5.0) -> list[str]:
    """Query `GET {base_url}/models` and return listed model IDs."""
    out = http_json(f"{base_url.rstrip('/')}/models", bearer_token=bearer_token, timeout=timeout)
    return [
        str(m.get("id"))
        for m in (out.get("data") or [])
        if isinstance(m, dict) and m.get("id")
    ]


def server_is_up(base_url: str, *, bearer_token: str = "", timeout: float = 3.0) -> bool:
    """Return True when `{base_url}/models` answers with HTTP 200 JSON."""
    try:
        list_served_models(base_url, bearer_token=bearer_token, timeout=timeout)
        return True
    except LocalServerError:
        return False


def detect_served_model(base_url: str, *, bearer_token: str = "", timeout: float = 5.0) -> str:
    """Detect the currently loaded chat model on LM Studio (`/api/v0/models`) or `/v1/models`."""
    clean_base = base_url.rstrip("/")
    root = clean_base[:-3] if clean_base.endswith("/v1") else clean_base
    try:
        out = http_json(f"{root}/api/v0/models", bearer_token=bearer_token, timeout=timeout)
    except LocalServerError as exc:
        if not exc.status:
            raise
    else:
        loaded = [
            str(m.get("id"))
            for m in (out.get("data") or [])
            if isinstance(m, dict)
            and m.get("id")
            and m.get("state") == "loaded"
            and m.get("type") in ("llm", "vlm")
        ]
        if len(loaded) == 1:
            return loaded[0]
        if len(loaded) > 1:
            raise LocalServerError(
                f"Multiple chat models are loaded on {root}: {', '.join(loaded)}; specify model_slug explicitly."
            )
    ids = list_served_models(clean_base, bearer_token=bearer_token, timeout=timeout)
    return ids[0] if ids else ""


# ----------------------------------------------------------------------------- LM Studio Launcher


def _backend_version_key(path: str) -> tuple[tuple[int, ...], float, str]:
    parent = os.path.basename(os.path.dirname(path))
    m = re.search(r"(\d+(?:\.\d+)+)$", parent)
    ver = tuple(int(x) for x in m.group(1).split(".")) if m else ()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    return (ver, mtime, path)


def find_lmstudio_llama_server(home: str = "") -> str:
    """Locate the newest executable `llama-server` bundled by LM Studio, or return ''."""
    base_home = home or str(Path.home())
    root = os.path.join(base_home, ".lmstudio", "extensions", "backends")
    patterns = (
        os.path.join(root, "*", "llama-server"),
        os.path.join(root, "*", "*", "llama-server"),
    )
    found: list[str] = []
    for pat in patterns:
        for candidate in glob.glob(pat):
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                found.append(candidate)
    return max(found, key=_backend_version_key) if found else ""


def _expand_arg_tilde(arg: str, home: str = "") -> str:
    if arg.startswith("~"):
        if home:
            return home + arg[1:]
        return os.path.expanduser(arg)
    if "=" in arg:
        key, val = arg.split("=", 1)
        if val.startswith("~"):
            expanded = (home + val[1:]) if home else os.path.expanduser(val)
            return f"{key}={expanded}"
    return arg


def expand_launch_argv(launch: Sequence[str], *, home: str = "") -> list[str]:
    """Expand `{lmstudio_llama_server}` and `~` in a server launch command argv."""
    out: list[str] = []
    for raw in launch:
        token = str(raw).strip()
        if not token:
            continue
        if token == LMSTUDIO_LLAMA_SERVER_TOKEN:
            resolved = find_lmstudio_llama_server(home)
            if not resolved:
                raise LocalServerError(
                    "Launch command uses {lmstudio_llama_server}, but no executable llama-server "
                    "was found under ~/.lmstudio/extensions/backends (is LM Studio installed?)."
                )
            token = resolved
        out.append(_expand_arg_tilde(token, home=home))
    return out


class ManagedLocalServer:
    """Context-managed local model server process running in its own process group."""

    def __init__(
        self,
        argv: Sequence[str],
        *,
        base_url: str,
        log_path: Union[str, Path],
        bearer_token: str = "",
        launch_wait_s: float = DEFAULT_LAUNCH_WAIT_S,
        poll_s: float = 2.0,
    ) -> None:
        self.argv = [str(a) for a in argv]
        self.base_url = base_url.rstrip("/")
        self.log_path = Path(log_path)
        self.bearer_token = bearer_token
        self.launch_wait_s = float(launch_wait_s)
        self.poll_s = float(poll_s)
        self.proc: Optional[subprocess.Popen[bytes]] = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "ab") as log_fp:
            self.proc = subprocess.Popen(
                self.argv,
                stdin=subprocess.DEVNULL,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.launch_wait_s
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                tail = ""
                try:
                    tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-600:]
                except OSError:
                    pass
                raise LocalServerError(
                    f"Local model server exited with code {self.proc.returncode} during startup "
                    f"(log: {self.log_path}). Tail: {tail}"
                )
            if server_is_up(self.base_url, bearer_token=self.bearer_token, timeout=3.0):
                return
            time.sleep(self.poll_s)
        raise LocalServerError(
            f"Local model server at {self.base_url} did not become ready within "
            f"{int(self.launch_wait_s)}s (log: {self.log_path})."
        )

    def stop(self, grace_s: float = 20.0) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=10.0)
            except ProcessLookupError:
                pass
        except ProcessLookupError:
            pass

    def __enter__(self) -> "ManagedLocalServer":
        self.start()
        try:
            self.wait_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


# ----------------------------------------------------------------------------- Tool Specs & Prompt


def strip_thinking(text: str) -> str:
    """Strip inline `<think>`, `<thought>`, and `[THINK]` reasoning blocks from assistant content."""
    cleaned = _THINK_CLOSED_RE.sub("", text or "")
    last_close = None
    for match in _THINK_CLOSE_RE.finditer(cleaned):
        last_close = match
    if last_close is not None:
        cleaned = cleaned[last_close.end() :]
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def build_local_tool_definitions() -> list[dict[str, Any]]:
    """Return OpenAI Chat Completions function tool definitions for Second Look read-only tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "bio_query",
                "description": (
                    "Query one of the 19 read-only biomedical databases (PubMed, ClinVar, openFDA labels/FAERS, "
                    "OpenAlex, ClinicalTrials.gov v2, NCI Trials, CIViC, CPIC, ClinPGx, Ensembl VEP, cBioPortal, "
                    "DailyMed, AlphaGenome, gnomAD, UniProt, GTEx, Europe PMC, optional OncoKB). Returns compact "
                    "<=4 KB JSON by default; pass full=true for untruncated eligibility criteria or FDA labels."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "enum": list(LIVE_BIO_SOURCES),
                            "description": "Biomedical evidence source name.",
                        },
                        "query": {
                            "type": "string",
                            "description": (
                                "Search query, PMID(s), PMCID, NCT/NCI ID, DOI, drug name, GRCh38/gnomAD/HGVS "
                                "variant or rsID, gene/alteration, UniProt accession, or GTEx gene symbol."
                            ),
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 20,
                            "description": "Maximum number of records to return (default 5).",
                        },
                        "full": {
                            "type": "boolean",
                            "description": (
                                "Set true to opt out of <=4 KB compaction (use for ClinicalTrials.gov NCT "
                                "eligibility criteria or full FDA label sections)."
                            ),
                        },
                        "reactions": {
                            "type": "string",
                            "description": "Optional comma-separated MedDRA reaction terms (openfda_faers only).",
                        },
                    },
                    "required": ["source", "query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "case_query",
                "description": (
                    "Run deterministic read-only analytics over the patient's staged clinical, lab, genomics, "
                    "BAM, and analysis-table files."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": list(CASE_QUERY_ACTIONS),
                            "description": (
                                "Analytics action: lab_summary, abnormal_trends, med_and_supplement_list, "
                                "variant_qc, gene_lookup, list_tables, table_search, bam_locus, or peptide_check."
                            ),
                        },
                        "query": {
                            "type": "string",
                            "description": "Optional analyte, gene symbol, keyword, BAM locus, or peptide query.",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 50,
                            "description": "Maximum matched entries to return (default 25).",
                        },
                        "full": {
                            "type": "boolean",
                            "description": "Set true to disable <=4 KB compaction on lab_summary.",
                        },
                    },
                    "required": ["action"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_case_file",
                "description": (
                    "Read lines from a sanitized file staged read-only inside the case workspace "
                    "(for example `case_baseline.json`, `analysis_tables/...`, or `raw_forensics_evidence/...`)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "relative_path": {
                            "type": "string",
                            "description": "Relative path inside the staged case workspace (no `..` or absolute paths).",
                        },
                        "start_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "1-based starting line number (default 1).",
                        },
                        "max_lines": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 400,
                            "description": "Maximum lines to read (default 150).",
                        },
                    },
                    "required": ["relative_path"],
                },
            },
        },
    ]


def build_local_tool_system_prompt() -> str:
    """Build case-agnostic system prompt for OpenAI function-calling local models.

    Shares `BENCHMARK_SHARED_CLINICAL_GUIDANCE` verbatim with `ToolAssistedAgyCliAdapter`
    and `ToolAssistedKimiCliAdapter` while instructing the model to use structured
    OpenAI function tools (`bio_query`, `case_query`, `read_case_file`) instead of Bash.
    """
    return (
        "You are an expert clinical oncology & genomic analysis system running in BOUNDED ALL-TOOLS mode.\n"
        "You have three read-only function tools — call them directly using structured tool calls "
        "(you do NOT have shell/Bash access):\n"
        "1. `case_query(action, query?, limit?, full?)` — deterministic analytics over the patient's staged files:\n"
        "   - `lab_summary`: per-analyte draw summaries across raw EHR lab series\n"
        "   - `abnormal_trends`: out-of-range labs, biggest shifts, and duplicate-name / ref-range-shift groups\n"
        "   - `med_and_supplement_list`: active treatments, medications, and patient-reported supplements/OTCs/symptoms\n"
        "   - `variant_qc`: reported genomic variants alongside raw sequencing/BAM QC metrics (VAF, depth, strand bias, WBC VAF)\n"
        "   - `gene_lookup`: RNA expression, surface profile, alteration registry, geneticResults, and BAM metrics for a gene\n"
        "   - `list_tables` / `table_search`: inspect and search staged `analysis_tables/`\n"
        "   - `bam_locus`: raw read-count / MAPQ / junction metrics from `raw_bam_metrics_neutral.json`\n"
        "   - `peptide_check`: align vaccine peptide sequences against canonical UniProt reference sequences\n"
        "2. `bio_query(source, query, limit?, full?, reactions?)` — query live read-only biomedical databases:\n"
        "   `ncbi_pubmed`, `ncbi_clinvar`, `openfda_label`, `openfda_faers`, `openalex`, `ctgov`, `nci_trials`, "
        "`civic`, `cpic`, `clinpgx`, `ensembl_vep`, `cbioportal`, `dailymed`, `alphagenome`, `gnomad`, "
        "`uniprot`, `gtex`, `europepmc` (pass `full=true` on `ctgov` NCT queries to read complete inclusion/exclusion criteria!).\n"
        "3. `read_case_file(relative_path, start_line?, max_lines?)` — read exact lines from staged case files "
        "to verify verbatim quotes and raw tables.\n"
        "Keep tool calls focused and efficient (batch independent tool calls when helpful). For each clinical "
        "proposal, query `bio_query(source='ncbi_pubmed')` to attach supporting PMIDs and `bio_query(source='ctgov', full=true)` "
        "to verify complete eligibility criteria before recommending any trial, listing verified IDs in `evidence_ids`. "
        "When finished, return ONLY the final strict JSON submission object with no extra prose.\n"
        f"{BENCHMARK_SHARED_CLINICAL_GUIDANCE}"
    )


# ----------------------------------------------------------------------------- Adapter


class ToolAssistedLocalOpenAIAdapter:
    """OpenAI-compatible local/custom HTTP adapter with bounded Second Look tool execution."""

    adapter_name: str = "openai_local"
    supported_families: tuple[ModelFamily, ...] = (
        ModelFamily.OPENAI,
        ModelFamily.GEMINI,
        ModelFamily.KIMI,
        ModelFamily.CLAUDE,
    )

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        bearer_token: str = "",
        harness_bin: Optional[Union[str, Path]] = None,
        repo_root: Optional[Path] = None,
        temperature: Optional[float] = None,
        preserve_reasoning: bool = True,
        max_tokens: int = DEFAULT_LOCAL_MAX_TOKENS,
        max_turns: int = DEFAULT_LOCAL_MAX_TURNS,
        default_effort: Optional[str] = None,
        request_timeout_cap_s: float = DEFAULT_LOCAL_REQUEST_TIMEOUT_S,
        tool_timeout_s: float = 90.0,
        http_json_fn: Optional[Callable[..., dict[str, Any]]] = None,
        subprocess_module: Any = subprocess,
    ) -> None:
        env_base = os.environ.get("SECOND_LOOK_LOCAL_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        self.base_url = (base_url or env_base or DEFAULT_LOCAL_BASE_URL).strip().rstrip("/")
        self.bearer_token = bearer_token or os.environ.get("SECOND_LOOK_LOCAL_API_KEY", "")
        self.repo_root = (
            repo_root.resolve()
            if repo_root is not None
            else Path(__file__).resolve().parents[3]
        )
        self.harness_bin = (
            str(harness_bin) if harness_bin is not None else resolve_harness_bin(self.repo_root)
        )
        self.temperature = temperature
        self.preserve_reasoning = bool(preserve_reasoning)
        self.max_tokens = int(max_tokens)
        self.max_turns = max(2, int(max_turns))
        self.default_effort = (default_effort or "").strip() or None
        self.request_timeout_cap_s = float(request_timeout_cap_s)
        self.tool_timeout_s = float(tool_timeout_s)
        self._http_json = http_json_fn or http_json
        self._subprocess = subprocess_module

    def infer_family(self, model_slug: str) -> ModelFamily:
        low = (model_slug or "").strip().lower()
        if "gemini" in low:
            return ModelFamily.GEMINI
        if "claude" in low:
            return ModelFamily.CLAUDE
        if "kimi" in low or "moonshot" in low:
            return ModelFamily.KIMI
        return ModelFamily.OPENAI

    def _resolve_scoped_root(self, scoped_ro_files: Sequence[Union[str, Path]]) -> Optional[Path]:
        if not scoped_ro_files:
            return None
        parents = {Path(p).resolve().parent for p in scoped_ro_files}
        if len(parents) == 1:
            return next(iter(parents))
        common = Path(os.path.commonpath([str(Path(p).resolve()) for p in scoped_ro_files]))
        return common if common.is_dir() else common.parent

    def _run_tool_subprocess(self, cmd: list[str], *, cwd: Path, cap_chars: int) -> str:
        env = scrub_subprocess_env(os.environ)
        # Preserve bio-API keys inside bio-query? NO — bio-query loads keys itself from
        # CredentialStore (~/.config/second-look/credentials.json / .env), never requiring
        # LLM subprocess env leakage. Keep scrub_subprocess_env strict!
        try:
            proc = run_subprocess_isolated(
                cmd,
                cwd=str(cwd),
                env=env,
                timeout=self.tool_timeout_s,
                stdin_devnull=True,
                subprocess_module=self._subprocess,
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: tool timed out after {int(self.tool_timeout_s)}s."
        except OSError as exc:
            return f"ERROR: failed to launch tool: {exc}"
        combined = "\n".join(
            part for part in ((proc.stdout or "").strip(), (proc.stderr or "").strip()) if part
        )
        if not combined:
            return f"(no output, exit {proc.returncode})"
        if len(combined) > cap_chars:
            return combined[:cap_chars] + f"\n... [truncated to {cap_chars} chars]"
        return combined

    def _read_scoped_file(
        self,
        scoped_root: Path,
        relative_path: str,
        *,
        start_line: int = 1,
        max_lines: int = 150,
    ) -> str:
        rel = (relative_path or "").strip()
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            return "ERROR: relative_path must be a clean relative path inside the staged case workspace."
        root_resolved = scoped_root.resolve()
        candidate = (root_resolved / rel).resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError:
            return "ERROR: path escapes the staged read-only case workspace."
        if _is_forbidden_path(candidate):
            return "ERROR: access to restricted benchmark artifact is denied."
        if not candidate.is_file():
            return f"ERROR: file not found in staged workspace: {rel}"
        try:
            lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            return f"ERROR: cannot read {rel}: {exc}"
        s_idx = max(0, int(start_line) - 1)
        count = max(1, min(400, int(max_lines)))
        chunk = lines[s_idx : s_idx + count]
        rendered = "\n".join(f"{s_idx + i + 1}: {line}" for i, line in enumerate(chunk))
        header = f"[File {rel} lines {s_idx + 1}-{s_idx + len(chunk)} of {len(lines)}]\n"
        full_text = header + rendered
        if len(full_text) > DEFAULT_FULL_TOOL_CAP_CHARS:
            return full_text[:DEFAULT_FULL_TOOL_CAP_CHARS] + "\n... [truncated]"
        return full_text

    def _dispatch_tool(
        self,
        name: str,
        raw_args: Any,
        *,
        scoped_root: Optional[Path],
    ) -> str:
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args or "{}")
            except ValueError as exc:
                return f"ERROR: tool arguments are not valid JSON: {exc}"
        elif isinstance(raw_args, Mapping):
            args = dict(raw_args)
        else:
            return "ERROR: tool arguments must be a JSON object."

        if not isinstance(args, dict):
            return "ERROR: tool arguments must be a JSON object."

        if name == "bio_query":
            source = str(args.get("source") or "").strip()
            query = str(args.get("query") or "").strip()
            if source not in LIVE_BIO_SOURCES:
                return f"ERROR: invalid source {source!r}; expected one of {', '.join(LIVE_BIO_SOURCES)}."
            if not query:
                return "ERROR: query must be a non-empty string."
            limit = max(1, min(20, int(args.get("limit") or 5)))
            full = bool(args.get("full", False))
            cmd = [
                self.harness_bin,
                "bio-query",
                "--source",
                source,
                "--query",
                query,
                "--limit",
                str(limit),
            ]
            if full:
                cmd.append("--full")
            else:
                cmd.append("--compact")
            reactions = str(args.get("reactions") or "").strip()
            if reactions and source == "openfda_faers":
                cmd.extend(["--reactions", reactions])
            cwd = scoped_root if (scoped_root and scoped_root.is_dir()) else self.repo_root
            cap = DEFAULT_FULL_TOOL_CAP_CHARS if full else DEFAULT_COMPACT_TOOL_CAP_CHARS
            return self._run_tool_subprocess(cmd, cwd=cwd, cap_chars=cap)

        if name == "case_query":
            if scoped_root is None or not scoped_root.is_dir():
                return "ERROR: case_query requires a staged read-only dataset workspace."
            action = str(args.get("action") or "").strip()
            if action not in CASE_QUERY_ACTIONS:
                return f"ERROR: invalid action {action!r}; expected one of {', '.join(CASE_QUERY_ACTIONS)}."
            limit = max(1, min(50, int(args.get("limit") or 25)))
            full = bool(args.get("full", False))
            cmd = [
                self.harness_bin,
                "case-query",
                "--dataset",
                str(scoped_root),
                "--action",
                action,
                "--limit",
                str(limit),
            ]
            query = str(args.get("query") or "").strip()
            if query:
                cmd.extend(["--query", query])
            if full:
                cmd.append("--full")
            cap = DEFAULT_FULL_TOOL_CAP_CHARS if full else DEFAULT_COMPACT_TOOL_CAP_CHARS
            return self._run_tool_subprocess(cmd, cwd=scoped_root, cap_chars=cap)

        if name == "read_case_file":
            if scoped_root is None or not scoped_root.is_dir():
                return "ERROR: read_case_file requires a staged read-only dataset workspace."
            return self._read_scoped_file(
                scoped_root,
                str(args.get("relative_path") or ""),
                start_line=int(args.get("start_line") or 1),
                max_lines=int(args.get("max_lines") or 150),
            )

        return (
            f"ERROR: unknown tool {name!r}; available tools are bio_query, case_query, and read_case_file."
        )

    def _accumulate_usage(self, acc: dict[str, int], raw_usage: Any) -> None:
        if not isinstance(raw_usage, Mapping):
            return
        prompt_toks = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
        details = raw_usage.get("prompt_tokens_details")
        cached = 0
        if isinstance(details, Mapping):
            cached = int(details.get("cached_tokens") or 0)
        cached = min(max(0, cached), max(0, prompt_toks))
        comp_toks = int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0)
        comp_details = raw_usage.get("completion_tokens_details")
        thinking = 0
        if isinstance(comp_details, Mapping):
            thinking = int(comp_details.get("reasoning_tokens") or 0)
        acc["input_tokens"] += max(0, prompt_toks)
        acc["cache_read_tokens"] += max(0, cached)
        acc["output_tokens"] += max(0, comp_toks)
        acc["thinking_tokens"] += max(0, thinking)
        acc["total_tokens"] += max(0, prompt_toks) + max(0, comp_toks)
        acc["num_turns"] += 1

    def invoke(self, request: ModelRequest) -> ModelResponse:
        t0 = time.monotonic()
        deadline = t0 + float(request.timeout_s)
        model_slug = (request.model_slug or "").strip() or "local"
        family = self.infer_family(model_slug)
        allow_tools = request.profile == AdapterProfile.SCOPED_READ_ONLY_INSPECTION
        scoped_root = self._resolve_scoped_root(request.scoped_ro_files) if allow_tools else None
        tools = build_local_tool_definitions() if allow_tools else []

        # Replace CLI-specific Bash prompt if caller passed the generic CLI tool prompt;
        # keep any custom system prompt (e.g., verification audit prompt) intact when concise.
        sys_prompt = (request.system_prompt or "").strip()
        if allow_tools and ("CRITICAL HEADLESS TOOL RULES" in sys_prompt or not sys_prompt):
            sys_prompt = build_local_tool_system_prompt()

        messages: list[dict[str, Any]] = []
        if request.messages:
            messages = [dict(m) for m in request.messages]
            if request.prompt:
                messages.append({"role": "user", "content": request.prompt})
        else:
            if sys_prompt:
                messages.append({"role": "system", "content": sys_prompt})
            messages.append({"role": "user", "content": request.prompt})

        effort = (request.effort or self.default_effort or "").strip()
        send_effort = bool(effort) and effort.lower() != "default"
        max_tokens = min(int(request.max_completion_tokens or self.max_tokens), self.max_tokens)

        usage_acc: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "cache_read_tokens": 0,
            "total_tokens": 0,
            "num_turns": 0,
        }
        retry_events: list[dict[str, Any]] = []
        tool_trace: list[dict[str, Any]] = []
        reasoning_chunks: list[str] = []
        final_text = ""
        served_model = model_slug
        json_nudges = 0
        turns_cap = self.max_turns if allow_tools else 2

        for turn_idx in range(turns_cap):
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 2.0:
                raise LocalServerError(
                    f"Local model timed out after {time.monotonic() - t0:.1f}s (turn {turn_idx + 1})",
                    status=0,
                    body="timeout",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )

            is_last_turn = allow_tools and (turn_idx == turns_cap - 1)
            if is_last_turn:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool budget reached. Stop calling tools and emit ONLY your final "
                            "strict JSON submission object now."
                        ),
                    }
                )

            payload: dict[str, Any] = {
                "model": model_slug,
                "messages": messages,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if allow_tools and not is_last_turn:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if send_effort:
                payload["reasoning_effort"] = effort
            if self.temperature is not None:
                payload["temperature"] = float(self.temperature)

            req_timeout = min(remaining_s, self.request_timeout_cap_s)
            try:
                resp = self._http_json(
                    f"{self.base_url}/chat/completions",
                    payload,
                    bearer_token=self.bearer_token,
                    timeout=req_timeout,
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )
            except LocalServerError as exc:
                if (
                    exc.status == 400
                    and send_effort
                    and "reasoning" in (exc.body or "").lower()
                ):
                    send_effort = False
                    retry_events.append(
                        {
                            "turn": turn_idx + 1,
                            "event": "dropped_unsupported_reasoning_effort",
                            "effort": effort,
                            "detail": exc.body[:200],
                        }
                    )
                    continue
                raise

            choices = resp.get("choices") or []
            if resp.get("error") and not choices:
                raise LocalServerError(
                    f"Local server returned error: {str(resp['error'])[:300]}",
                    adapter=self.adapter_name,
                    model_slug=model_slug,
                )
            if resp.get("model"):
                served_model = str(resp["model"])
            self._accumulate_usage(usage_acc, resp.get("usage"))

            choice0 = choices[0] if choices and isinstance(choices[0], Mapping) else {}
            msg = choice0.get("message") if isinstance(choice0, Mapping) else {}
            if not isinstance(msg, Mapping):
                msg = {}

            raw_content = str(msg.get("content") or "")
            raw_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            if raw_reasoning:
                reasoning_chunks.append(raw_reasoning)
            clean_content = strip_thinking(raw_content)

            raw_tool_calls = msg.get("tool_calls") or []
            tool_calls = [tc for tc in raw_tool_calls if isinstance(tc, Mapping)]

            if tool_calls and allow_tools and not is_last_turn:
                normalized_calls: list[dict[str, Any]] = []
                for idx, tc in enumerate(tool_calls):
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    tc_id = str(tc.get("id") or f"call_{turn_idx}_{idx}")
                    fn_name = str(fn.get("name") or "")
                    fn_args = fn.get("arguments")
                    if not isinstance(fn_args, str):
                        fn_args = json.dumps(fn_args if fn_args is not None else {})
                    normalized_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": fn_name, "arguments": fn_args},
                        }
                    )
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": clean_content,
                    "tool_calls": normalized_calls,
                }
                if self.preserve_reasoning and raw_reasoning:
                    assistant_msg["reasoning_content"] = raw_reasoning
                messages.append(assistant_msg)
                for call in normalized_calls:
                    fn = call["function"]
                    fn_name = fn["name"]
                    fn_args = fn["arguments"]
                    t_tool = time.monotonic()
                    tool_out = self._dispatch_tool(fn_name, fn_args, scoped_root=scoped_root)
                    tool_trace.append(
                        {
                            "turn": turn_idx + 1,
                            "tool": fn_name,
                            "arguments_preview": fn_args[:240],
                            "output_chars": len(tool_out),
                            "elapsed_s": round(time.monotonic() - t_tool, 3),
                        }
                    )
                    # Include BOTH `tool_call_id` AND `name` (required by Jinja templates like Muse-Glimmer).
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": fn_name,
                            "content": tool_out,
                        }
                    )
                continue

            messages.append({"role": "assistant", "content": clean_content})
            final_text = clean_content
            parsed_obj = extract_json_from_text(final_text)
            if parsed_obj is not None or json_nudges >= 1 or turn_idx >= turns_cap - 1:
                break

            # Model ended with prose or empty text (e.g. exhausted thinking budget); nudge once for JSON.
            json_nudges += 1
            retry_events.append(
                {
                    "turn": turn_idx + 1,
                    "event": "nudge_for_strict_json",
                    "finish_reason": choice0.get("finish_reason"),
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous reply did not contain a complete valid JSON object. "
                        "Emit ONLY the complete strict JSON object matching the required schema now."
                    ),
                }
            )

        structured = extract_json_from_text(final_text)
        elapsed = round(max(0.0, time.monotonic() - t0), 3)
        return ModelResponse(
            text=final_text,
            structured_output=structured,
            reasoning_content="\n\n".join(reasoning_chunks) if reasoning_chunks else None,
            model_family=family,
            model_slug=model_slug,
            adapter=self.adapter_name,
            status="SUCCESS",
            usage=TokenUsage(
                input_tokens=usage_acc["input_tokens"],
                output_tokens=usage_acc["output_tokens"],
                thinking_tokens=usage_acc["thinking_tokens"],
                cache_read_tokens=usage_acc["cache_read_tokens"],
                total_tokens=usage_acc["total_tokens"],
                num_turns=usage_acc["num_turns"],
            ),
            conversation_id=None,
            duration_seconds=elapsed,
            retry_events=retry_events,
            raw_metadata={
                "base_url": self.base_url,
                "served_model": served_model,
                "effort": effort or None,
                "tool_calls_count": len(tool_trace),
                "tool_trace": tool_trace,
            },
        )


__all__ = [
    "CASE_QUERY_ACTIONS",
    "DEFAULT_LAUNCH_WAIT_S",
    "DEFAULT_LOCAL_BASE_URL",
    "DEFAULT_LOCAL_MAX_TOKENS",
    "DEFAULT_LOCAL_MAX_TURNS",
    "LMSTUDIO_LLAMA_SERVER_TOKEN",
    "LocalServerError",
    "ManagedLocalServer",
    "ToolAssistedLocalOpenAIAdapter",
    "build_local_tool_definitions",
    "build_local_tool_system_prompt",
    "detect_served_model",
    "expand_launch_argv",
    "find_lmstudio_llama_server",
    "http_json",
    "is_loopback_url",
    "list_served_models",
    "server_is_up",
    "strip_thinking",
]
