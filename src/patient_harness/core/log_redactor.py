"""Global secret and local-path redactor plus zero-leak workspace/text/git scanner."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Any, Iterable, Sequence
from urllib.parse import quote

from patient_harness.core.phi_redactor import redact_clinical_phi


_RUNTIME_SECRETS_LOCK = threading.Lock()
_RUNTIME_SECRETS: set[str] = set()
_EXC_FORMATTER = logging.Formatter()
_GLOBAL_FILTER_LOCK = threading.Lock()
_GLOBAL_REDACT_FILTER: "RedactingLogFilter | None" = None
_ORIG_LOGGER_ADD_HANDLER = logging.Logger.addHandler
_ADD_HANDLER_HOOKED = False


SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("triangle_api_key", re.compile(r"\btak_[A-Za-z0-9_-]{6,}\b")),
    ("kimi_secret_key", re.compile(r"\bsk-kimi-[A-Za-z0-9_-]{6,}\b")),
    ("anthropic_secret_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{6,}\b")),
    ("openai_or_moonshot_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("google_api_key", re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|AIzaSy[0-9A-Za-z_-]{10,})\b")),
    ("github_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,})\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+(?!\[REDACTED(?::[A-Za-z0-9_]+|_[A-Za-z0-9_]+)?\])[A-Za-z0-9._~+/=-]{8,}")),
    (
        "query_string_api_key",
        re.compile(
            r"(?i)(?:(?<![(\w])(?:api_key|apikey)=|(?<=[?&])(?:access_token|token)=)"
            r"(?!self\.|None\b|True\b|False\b|\[REDACTED(?::[A-Za-z0-9_]+|_[A-Za-z0-9_]+)?\])"
            r"[^&\s\"',)]+"
        ),
    ),
    (
        "secret_env_assignment",
        re.compile(
            r"\b(?:(?:FDA|ALPHAGENOME|ALPHA_GENOME|NCBI|OPENALEX|MOONSHOT|TRIANGLE|KIMI|ANTHROPIC|OPENAI|GEMINI|GOOGLE|ONCOKB|NCI_TRIALS)_API_KEY|HF_TOKEN|HARNESS_HUMAN_APPROVAL_TOKEN)"
            r"\s*[:=]\s*"
            r"(?:"
            r"\"(?!None\"|True\"|False\"|\[REDACTED(?::[A-Za-z0-9_]+|_[A-Za-z0-9_]+)?\]\")[^\"\r\n]{4,}\""
            r"|'(?!None'|True'|False'|\[REDACTED(?::[A-Za-z0-9_]+|_[A-Za-z0-9_]+)?\]')[^'\r\n]{4,}'"
            r"|(?!None\b|True\b|False\b|\[REDACTED(?::[A-Za-z0-9_]+|_[A-Za-z0-9_]+)?\])[A-Za-z0-9._~+/=-]{4,}"
            r")"
        ),
    ),
    (
        "json_secret_env_assignment",
        re.compile(
            r"(?P<kq>['\"])(?P<key>(?:FDA|ALPHAGENOME|ALPHA_GENOME|NCBI|OPENALEX|MOONSHOT|TRIANGLE|KIMI|ANTHROPIC|OPENAI|GEMINI|GOOGLE|ONCOKB|NCI_TRIALS)_API_KEY|HF_TOKEN|HARNESS_HUMAN_APPROVAL_TOKEN)(?P=kq)"
            r"\s*:\s*(?P<vq>['\"])(?!None\b|True\b|False\b|\[REDACTED(?::[A-Za-z0-9_]+|_[A-Za-z0-9_]+)?\])[^'\"\r\n]{4,}(?P=vq)"
        ),
    ),
    (
        "api_key_header",
        re.compile(
            r"(?i)(?P<kq>['\"]?)(?<![\w-])(?P<hdr>x-goog-api-key|x-api-key|api-key|x-page-code)\b(?P=kq)"
            r"\s*(?P<sep>[:=])\s*"
            r"(?P<vq>['\"]?)(?!None\b|True\b|False\b|\[REDACTED(?::[A-Za-z0-9_]+|_[A-Za-z0-9_]+)?\])"
            r"[A-Za-z0-9._~+/=-]{4,}(?P=vq)"
        ),
    ),
)

PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("macos_home_path", re.compile(r"/Users/[A-Za-z0-9._-]+(?:/[^\s\"'`<>|)\],;]*)?")),
    ("linux_home_path", re.compile(r"/home/[A-Za-z0-9._-]+(?:/[^\s\"'`<>|)\],;]*)?")),
    ("windows_home_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"'`<>|)\],;]+(?:\\[^\s\"'`<>|)\],;]*)?")),
)

DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".bam",
        ".bai",
        ".cram",
        ".gz",
        ".bz2",
        ".xz",
        ".zip",
        ".tar",
        ".pyc",
        ".so",
        ".dylib",
        ".whl",
    }
)


@dataclass(frozen=True)
class LeakFinding:
    """Single secret or local-path leak finding with masked excerpt."""

    source: str
    line_number: int
    pattern_name: str
    masked_excerpt: str


def _mask_match(raw: str) -> str:
    if len(raw) <= 8:
        return "[REDACTED]"
    return f"{raw[:4]}...[REDACTED:{len(raw)}chars]"


def register_runtime_secret(value: str | None) -> bool:
    """Register a loaded secret value so it is dynamically scrubbed from logs, text, and leak scans."""
    if not value or not isinstance(value, str):
        return False
    cleaned = value.strip()
    if len(cleaned) < 6:
        return False
    with _RUNTIME_SECRETS_LOCK:
        is_new = cleaned not in _RUNTIME_SECRETS
        _RUNTIME_SECRETS.add(cleaned)
    return is_new


def clear_runtime_secrets() -> None:
    """Clear dynamically registered runtime secrets (primarily for isolated unit tests)."""
    with _RUNTIME_SECRETS_LOCK:
        _RUNTIME_SECRETS.clear()


def get_runtime_secrets() -> tuple[str, ...]:
    """Return registered runtime secrets sorted longest-first for deterministic redaction."""
    with _RUNTIME_SECRETS_LOCK:
        return tuple(sorted(_RUNTIME_SECRETS, key=len, reverse=True))


def register_loaded_credentials(store: Any | None = None) -> int:
    """Register all active credential values from a CredentialStore with the global redactor."""
    active_store = store
    if active_store is None:
        from patient_harness.core.credentials import CredentialStore

        active_store = CredentialStore(auto_register_redactor=False)
    values = active_store.get_all_loaded_secret_values()
    count = 0
    for val in values:
        if register_runtime_secret(val):
            count += 1
    return count


def _home_path_pattern() -> re.Pattern[str] | None:
    home = os.path.expanduser("~")
    if not home or home in {"/", "~"}:
        return None
    return re.compile(re.escape(home) + r"(?:/[^\s\"'`<>|)\],;]*)?")


def redact_text(
    text: str,
    extra_secrets: Sequence[str] = (),
    *,
    redact_phi: bool = False,
    known_names: Sequence[str] = (),
) -> str:
    """Strip secrets, API tokens, Bearer headers, query-string keys, env assignments, local HOME paths, and optional HIPAA PHI."""
    if not text:
        return text
    redacted = text
    combined_secrets: list[str] = []
    seen_secrets: set[str] = set()
    for secret in (*get_runtime_secrets(), *extra_secrets):
        if secret and len(secret) >= 4 and secret not in seen_secrets:
            seen_secrets.add(secret)
            combined_secrets.append(secret)
    combined_secrets.sort(key=len, reverse=True)
    for secret in combined_secrets:
        redacted = redacted.replace(secret, "[REDACTED_SECRET]")
        encoded = quote(secret, safe="")
        if encoded != secret and len(encoded) >= 6:
            redacted = redacted.replace(encoded, "[REDACTED_SECRET]")
    for name, pattern in SECRET_PATTERNS:
        if name == "bearer_token":
            redacted = pattern.sub("Bearer [REDACTED]", redacted)
        elif name == "query_string_api_key":
            redacted = pattern.sub(
                lambda m: m.group(0).split("=", 1)[0] + "=[REDACTED]",
                redacted,
            )
        elif name == "secret_env_assignment":
            redacted = pattern.sub(
                lambda m: m.group(0).split("=")[0].split(":")[0].strip() + "=[REDACTED]",
                redacted,
            )
        elif name == "json_secret_env_assignment":
            redacted = pattern.sub(
                lambda m: (
                    f"{m.group('kq')}{m.group('key')}{m.group('kq')}: "
                    f"{m.group('vq')}[REDACTED]{m.group('vq')}"
                ),
                redacted,
            )
        elif name == "api_key_header":
            redacted = pattern.sub(
                lambda m: (
                    f"{m.group('kq')}{m.group('hdr')}{m.group('kq')}"
                    f"{': ' if m.group('sep') == ':' else '='}"
                    f"{m.group('vq')}[REDACTED]{m.group('vq')}"
                ),
                redacted,
            )
        else:
            redacted = pattern.sub(f"[REDACTED:{name}]", redacted)
    home_pat = _home_path_pattern()
    if home_pat is not None:
        redacted = home_pat.sub("[REDACTED_HOME]", redacted)
    for _, pattern in PATH_PATTERNS:
        redacted = pattern.sub("[REDACTED_HOME]", redacted)
    if redact_phi:
        redacted = redact_clinical_phi(redacted, known_names=known_names)
    return redacted


def redact_obj(
    obj: Any,
    extra_secrets: Sequence[str] = (),
    *,
    redact_phi: bool = False,
    known_names: Sequence[str] = (),
) -> Any:
    """Recursively redact strings (including dict keys) inside dicts, lists, and tuples."""
    if isinstance(obj, str):
        return redact_text(
            obj,
            extra_secrets=extra_secrets,
            redact_phi=redact_phi,
            known_names=known_names,
        )
    if isinstance(obj, dict):
        return {
            (
                redact_text(
                    k,
                    extra_secrets=extra_secrets,
                    redact_phi=redact_phi,
                    known_names=known_names,
                )
                if isinstance(k, str)
                else k
            ): redact_obj(
                v,
                extra_secrets=extra_secrets,
                redact_phi=redact_phi,
                known_names=known_names,
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [
            redact_obj(
                v,
                extra_secrets=extra_secrets,
                redact_phi=redact_phi,
                known_names=known_names,
            )
            for v in obj
        ]
    if isinstance(obj, tuple):
        return tuple(
            redact_obj(
                v,
                extra_secrets=extra_secrets,
                redact_phi=redact_phi,
                known_names=known_names,
            )
            for v in obj
        )
    return obj


class RedactingLogFilter(logging.Filter):
    """Logging filter that redacts secrets and HOME paths from every log record."""

    def __init__(self, extra_secrets: Sequence[str] = ()) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._extra_secrets: tuple[str, ...] = tuple(dict.fromkeys(s for s in extra_secrets if s))

    def add_extra_secrets(self, extra_secrets: Sequence[str]) -> None:
        cleaned = [s for s in extra_secrets if s]
        if not cleaned:
            return
        with self._lock:
            self._extra_secrets = tuple(dict.fromkeys((*self._extra_secrets, *cleaned)))

    def _snapshot_extra_secrets(self) -> tuple[str, ...]:
        with self._lock:
            return self._extra_secrets

    def filter(self, record: logging.LogRecord) -> bool:
        extra = self._snapshot_extra_secrets()
        try:
            rendered = record.getMessage()
            record.msg = redact_text(rendered, extra_secrets=extra)
            record.args = ()
        except Exception:
            record.msg = redact_text(str(record.msg), extra_secrets=extra)
            record.args = ()
        if record.exc_info:
            has_exc = not isinstance(record.exc_info, tuple) or record.exc_info[0] is not None
            if has_exc:
                try:
                    exc_rendered = _EXC_FORMATTER.formatException(record.exc_info)
                except Exception:
                    exc_rendered = str(record.exc_info)
                record.exc_text = redact_text(exc_rendered, extra_secrets=extra)
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact_text(record.exc_text, extra_secrets=extra)
        if record.stack_info:
            record.stack_info = redact_text(str(record.stack_info), extra_secrets=extra)
        if isinstance(record.pathname, str) and record.pathname:
            record.pathname = redact_text(record.pathname, extra_secrets=extra)
        return True


def _attach_filter_once(target: logging.Filterer, log_filter: logging.Filter) -> None:
    if log_filter not in target.filters:
        target.addFilter(log_filter)


def install_global_log_redactor(
    logger: logging.Logger | None = None,
    extra_secrets: Sequence[str] = (),
) -> RedactingLogFilter:
    """Attach RedactingLogFilter to the target logger (root + all/future handlers by default)."""
    global _GLOBAL_REDACT_FILTER, _ADD_HANDLER_HOOKED
    if logger is None:
        with _GLOBAL_FILTER_LOCK:
            if _GLOBAL_REDACT_FILTER is None:
                _GLOBAL_REDACT_FILTER = RedactingLogFilter(extra_secrets=extra_secrets)
            elif extra_secrets:
                _GLOBAL_REDACT_FILTER.add_extra_secrets(extra_secrets)
            log_filter = _GLOBAL_REDACT_FILTER

            if not _ADD_HANDLER_HOOKED:
                def _redacting_add_handler(self_logger: logging.Logger, hdlr: logging.Handler) -> None:
                    gf = _GLOBAL_REDACT_FILTER
                    if gf is not None:
                        _attach_filter_once(hdlr, gf)
                    _ORIG_LOGGER_ADD_HANDLER(self_logger, hdlr)

                logging.Logger.addHandler = _redacting_add_handler  # type: ignore[method-assign]
                _ADD_HANDLER_HOOKED = True

        root = logging.getLogger()
        _attach_filter_once(root, log_filter)
        if logging.lastResort is not None:
            _attach_filter_once(logging.lastResort, log_filter)
        for handler in list(root.handlers):
            _attach_filter_once(handler, log_filter)
        for existing in list(logging.root.manager.loggerDict.values()):
            if isinstance(existing, logging.Logger):
                for handler in list(existing.handlers):
                    _attach_filter_once(handler, log_filter)
        return log_filter

    existing_filter = next(
        (f for f in logger.filters if isinstance(f, RedactingLogFilter)),
        None,
    )
    if existing_filter is not None and not extra_secrets:
        log_filter = existing_filter
    else:
        log_filter = RedactingLogFilter(extra_secrets=extra_secrets)
        _attach_filter_once(logger, log_filter)
    for handler in list(logger.handlers):
        _attach_filter_once(handler, log_filter)
    return log_filter


_FAST_SECRET_HINT_RE = re.compile(
    r"(?i)(?:tak_|sk-|aiza|ghp_|github_pat_|hf_|bearer\s|api[_-]?key|access_token=|token=|x-page-code|hf_token|harness_human_approval_token)"
)
_FAST_PATH_HINT_RE = re.compile(r"(?:/Users/|/home/|:\\Users\\)")


def scan_text_for_leaks(
    text: str,
    source: str = "<text>",
    *,
    check_paths: bool = True,
) -> list[LeakFinding]:
    """Scan a text blob for leaked secrets, bearer headers, and local HOME paths."""
    if not text:
        return []
    findings: list[LeakFinding] = []
    patterns: list[tuple[str, re.Pattern[str]]] = list(SECRET_PATTERNS)
    home_str: str | None = None
    if check_paths:
        patterns.extend(PATH_PATTERNS)
        home_pat = _home_path_pattern()
        if home_pat is not None:
            patterns.append(("current_home_path", home_pat))
            raw_home = os.path.expanduser("~")
            if raw_home and raw_home not in {"/", "~"}:
                home_str = raw_home

    runtime_secrets = get_runtime_secrets()
    runtime_probes: list[tuple[str, str]] = []
    for secret in runtime_secrets:
        runtime_probes.append((secret, "registered_runtime_secret"))
        encoded = quote(secret, safe="")
        if encoded != secret and len(encoded) >= 6:
            runtime_probes.append((encoded, "registered_runtime_secret_urlencoded"))

    seen: set[tuple[int, str, int]] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line:
            continue
        for probe, probe_name in runtime_probes:
            pos = line.find(probe)
            if pos != -1:
                key = (lineno, probe_name, pos)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        LeakFinding(
                            source=source,
                            line_number=lineno,
                            pattern_name=probe_name,
                            masked_excerpt="[REDACTED_RUNTIME_SECRET]",
                        )
                    )
        has_secret_hint = _FAST_SECRET_HINT_RE.search(line) is not None
        has_path_hint = check_paths and (
            _FAST_PATH_HINT_RE.search(line) is not None
            or (home_str is not None and home_str in line)
        )
        if not has_secret_hint and not has_path_hint:
            continue
        for pat_name, pattern in patterns:
            for match in pattern.finditer(line):
                key = (lineno, pat_name, match.start())
                if key in seen:
                    continue
                seen.add(key)
                findings.append(
                    LeakFinding(
                        source=source,
                        line_number=lineno,
                        pattern_name=pat_name,
                        masked_excerpt=_mask_match(match.group(0)),
                    )
                )
    return findings


def scan_workspace_for_leaks(
    root: Path | str,
    *,
    exclude_dirs: Iterable[str] = DEFAULT_EXCLUDE_DIRS,
    include_paths: Sequence[str] | None = None,
    check_paths: bool = True,
) -> list[LeakFinding]:
    """Scan text files in a workspace directory for secret or local-path leaks."""
    base = Path(root)
    excluded = set(exclude_dirs)
    findings: list[LeakFinding] = []

    if include_paths:
        targets = [base / rel for rel in include_paths if (base / rel).exists()]
    else:
        targets = [base]

    def _scan_file(file_path: Path) -> None:
        if file_path.suffix.lower() in BINARY_EXTENSIONS:
            return
        try:
            raw = file_path.read_bytes()
        except OSError:
            return
        if b"\x00" in raw[:4096]:
            return
        text = raw.decode("utf-8", errors="replace")
        rel = str(file_path.relative_to(base)) if file_path.is_relative_to(base) else str(file_path)
        findings.extend(scan_text_for_leaks(text, source=rel, check_paths=check_paths))

    def _is_excluded_dir(dirname: str) -> bool:
        if dirname in excluded:
            return True
        if "results" in excluded and (
            dirname.startswith("results_")
            or dirname in {"runs", "live_bio_cache", "_fetcher_cache", "http_cache"}
        ):
            return True
        return False

    for target in targets:
        if target.is_file():
            _scan_file(target)
        elif target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if not _is_excluded_dir(d))
                for fname in sorted(filenames):
                    _scan_file(Path(dirpath) / fname)
    return findings


def scan_git_history_for_leaks(
    repo_root: Path | str,
    *,
    pathspecs: Sequence[str] | None = None,
    check_paths: bool = True,
) -> list[LeakFinding]:
    """Scan git log -p diffs for leaked secrets or local HOME paths (safe on unborn repos)."""
    root = Path(repo_root)
    if not (root / ".git").exists():
        return []
    head_check = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if head_check.returncode != 0:
        return []
    cmd = ["git", "-C", str(root), "log", "-p", "--no-color"]
    if pathspecs:
        cmd.append("--")
        cmd.extend(pathspecs)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=120,
    )
    if proc.returncode != 0:
        return []
    return scan_text_for_leaks(proc.stdout, source="git-log-p", check_paths=check_paths)
