"""Universal, patient-first Stage 1 multi-modal input loader.

Supports all 3 patient-facing input methods in a 100% case-agnostic, security-hardened
manner using only stdlib plus existing ``httpx``, ``pymupdf``, and ``pydantic``:

1. **Local folder of files** (or single clinical file / safe ``.zip`` archive): PDFs,
   CSV/TSV lab & medication exports (including Triangle 11-column CSV), TXT/MD notes,
   Triangle/benchmark JSON (flat or nested ``brief``), FHIR R4 Bundle JSON, VCF/genomics
   archives, ``question.txt``/``question.md``, ``analysis_tables/``, ``bio_cache/``, and
   ``raw_bam_metrics_neutral.json``.
2. **Public website URL** (``http://`` or ``https://``): Triangle Health Open Data case
   pages (``trianglehealth.com/opendata/<slug>``), direct file URLs (``.json``, ``.csv``,
   ``.tsv``, ``.txt``, ``.md``, ``.pdf``, ``.zip``), or general public HTML case pages.
3. **``join.txt`` onboarding / manifest file** (local file path OR public ``http(s)://.../join.txt``
   URL): supports both structured key-value headers and prose agent-onboarding text.

Security invariants:
- Strictly ``GET``-only HTTP (never ``POST``/``PUT``/``PATCH``/``DELETE``).
- SSRF guard rejects non-HTTP(S) schemes, loopback, private, link-local, multicast,
  reserved, unspecified, and ``*.local``/``localhost`` targets — including on redirects.
- Honors ``NO_NETWORK=1`` cleanly unless an explicit offline ``httpx.BaseTransport`` is passed.
- API keys are NEVER forwarded to non-``trianglehealth.com`` domains or leaked in summaries.
- Zip extraction enforces strict zip-slip containment and cumulative uncompressed byte caps.
- Shell commands appearing in ``join.txt`` are treated strictly as inert text (never executed).
- Untrusted external HTML prose is delimited via ``<<<UNTRUSTED_SOURCE>>>`` wrappers.
"""

from __future__ import annotations

import base64
import binascii
from html.parser import HTMLParser
import ipaddress
import json
import math
import os
from pathlib import Path
import posixpath
import re
import shutil
import socket
import tempfile
from typing import Any, Literal, Mapping, Optional, Sequence
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
import zipfile

import httpx
from pydantic import BaseModel, ConfigDict, Field

from patient_harness.core.credentials import format_source_display
from patient_harness.core.io_utils import atomic_write_bytes
from patient_harness.core.log_redactor import redact_text
from patient_harness.core.policy import parse_policy_mode, wrap_untrusted_source
from patient_harness.ingest.clinical_folder_adapter import (
    MANIFEST_FILENAMES,
    SIDECAR_EXTENSIONS,
    ExtractedClinicalDocument,
    ingest_clinical_folder,
    is_junk_file,
)
from patient_harness.ingest.clinical_parsers import (
    build_imaging_timeline_and_comparability,
    extract_ngs_pdf_metadata,
)
from patient_harness.ingest.lab_normalizer import parse_lab_date
from patient_harness.schemas.contracts import CasePolicyMode

InputSourceKind = Literal["folder", "website", "join_txt", "case_yaml", "single_file"]
IngestedSourceKind = Literal["folder", "website", "join_txt", "single_file"]

MAX_DOWNLOAD_BYTES_DEFAULT: int = 50 * 1024 * 1024  # 50 MB
MAX_TEXT_DOWNLOAD_BYTES_DEFAULT: int = 10 * 1024 * 1024  # 10 MB
MAX_ZIP_UNCOMPRESSED_BYTES_DEFAULT: int = 100 * 1024 * 1024  # 100 MB
MAX_WEB_DATA_LINKS_DEFAULT: int = 8
MAX_FHIR_ATTACHMENT_DECODE_BYTES: int = 2 * 1024 * 1024  # 2 MB

SINGLE_CLINICAL_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".json", ".csv", ".tsv", ".txt", ".md", ".vcf", ".xml", ".docx", ".xlsx", ".dcm", ".dicom"}
)
DIRECT_DOWNLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {".json", ".csv", ".tsv", ".txt", ".md", ".pdf", ".zip", ".vcf", ".xml", ".docx", ".xlsx", ".dcm", ".dicom"}
)
WEB_LINK_DATA_EXTENSIONS: frozenset[str] = frozenset(
    {".json", ".csv", ".tsv", ".txt", ".md", ".pdf", ".xml", ".docx", ".xlsx"}
)
QUESTION_FILENAMES: frozenset[str] = frozenset(
    {"question.txt", "question.md", "my_question.txt", "patient_question.txt"}
)
GENERIC_FOLDER_NAMES: frozenset[str] = frozenset(
    {
        "dataset",
        "data",
        "records",
        "clinical_records",
        "files",
        "input",
        "inputs",
        "patient",
        "case",
        "web_downloads",
        "single_file",
        "extracted_zips",
        "export",
        "exports",
    }
)
SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "token",
        "access_token",
        "key",
        "secret",
        "code",
        "page_code",
        "password",
        "passwd",
        "auth",
        "authorization",
        "signature",
        "sig",
    }
)

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "ip6-localhost",
        "ip6-loopback",
        "broadcasthost",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
    }
)
_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
    ".arpa",
)

_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_TRIANGLE_OPENDATA_PATH_RE = re.compile(r"^/opendata/([A-Za-z0-9][A-Za-z0-9._-]*)/?$", re.IGNORECASE)
_TRIANGLE_AGENT_DOOR_PAGE_RE = re.compile(
    r"^/api/research/v1/agent-door/pages/([A-Za-z0-9][A-Za-z0-9._-]*)(?:/.*)?$",
    re.IGNORECASE,
)
_URL_EXTRACT_RE = re.compile(r"(?:https?|ftp|file|gopher)://[^\s<>\"'`)\]},;]+", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_SHELL_CMD_LINE_RE = re.compile(
    r"^\s*(?:\$\s+\S|(?:curl|wget|git|bash|sh|zsh|python3?|pip3?|uv|npm|npx|chmod|chown|rm|sudo|eval|exec|cat|sed|awk|scp|rsync)\s+(?:-{1,2}[A-Za-z]|[/'\"$`~]|https?://|\w+\s*=\s*|clone\b|install\b|run\b|-c\b))",
    re.IGNORECASE,
)
_KV_LINE_RE = re.compile(r"^\s*([a-zA-Z][a-zA-Z0-9_-]{1,32})\s*[:=]\s*(.*?)\s*$")
_PAGE_CODE_PROSE_RE = re.compile(
    r"(?i)(?:x-page-code|page[_\s-]*code|access[_\s-]*code)\s*[:=]\s*['\"]?([A-Za-z0-9._-]{3,64})['\"]?"
)
_LOCAL_PATH_TOKEN_RE = re.compile(
    r"(?:^|[\s(`\"'])(\./[A-Za-z0-9._/\-]+|[A-Za-z0-9._\-]+/[A-Za-z0-9._/\-]+|[A-Za-z0-9._\-]+\.(?:pdf|json|csv|tsv|txt|md|vcf|vcf\.gz|zip|xml|docx|xlsx|dcm|dicom))(?=[\s)`\"',;:]|$)",
    re.IGNORECASE,
)

_TRIANGLE_SECTION_KEYS: frozenset[str] = frozenset(
    {
        "about",
        "question",
        "conditions",
        "medications",
        "geneticResults",
        "documents",
        "timeline",
        "results",
        "dnaFiles",
        "ownFiles",
        "treatments",
        "board",
        "donor_qa",
    }
)
_TRIANGLE_STRONG_KEYS: frozenset[str] = frozenset(
    {"geneticResults", "dnaFiles", "ownFiles", "donor_qa", "brief"}
)

_LAB_NAME_ALIASES: tuple[str, ...] = (
    "test_name",
    "analyte",
    "lab_test",
    "component",
    "test",
    "assay",
    "biomarker",
    "parameter",
    "name",
    "lab",
)
_LAB_VALUE_ALIASES: tuple[str, ...] = (
    "value",
    "result",
    "value_num",
    "value_raw",
    "numeric_value",
    "result_value",
    "measurement",
)
_LAB_DATE_ALIASES: tuple[str, ...] = (
    "draw_date",
    "collected_date",
    "collection_date",
    "collected",
    "date",
    "at",
    "specimen_date",
    "result_date",
    "timestamp",
)
_LAB_UNIT_ALIASES: tuple[str, ...] = ("unit", "units", "unit_canonical", "uom")
_LAB_FLAG_ALIASES: tuple[str, ...] = ("abnormal_flag", "flag", "abnormal", "interpretation", "status_flag")
_LAB_LOW_ALIASES: tuple[str, ...] = ("ref_low", "low", "reference_low", "lower_limit", "normal_low")
_LAB_HIGH_ALIASES: tuple[str, ...] = ("ref_high", "high", "reference_high", "upper_limit", "normal_high")
_LAB_FACILITY_ALIASES: tuple[str, ...] = ("performing_lab", "facility", "lab_name", "laboratory", "site", "source_lab", "lab")

_MED_STRONG_NAME_ALIASES: tuple[str, ...] = (
    "medication",
    "drug",
    "med_name",
    "drug_name",
    "medication_name",
    "rx_name",
    "agent",
    "treatment",
)
_MED_DOSE_ALIASES: tuple[str, ...] = ("dose_and_schedule", "dose", "dosage", "strength", "regimen", "schedule", "sig")
_MED_STATUS_ALIASES: tuple[str, ...] = ("status", "med_status", "state")
_MED_START_ALIASES: tuple[str, ...] = ("start_date", "started", "start", "date_started", "begin_date")
_MED_END_ALIASES: tuple[str, ...] = ("end_date", "stopped", "end", "stop_date", "discontinued_date")
_MED_HOLD_ALIASES: tuple[str, ...] = ("hold_dates", "hold_date", "held_date", "held_dates", "date_held")
_MED_RESTART_ALIASES: tuple[str, ...] = (
    "restart_dates",
    "restart_date",
    "restarted_date",
    "resumed_date",
    "date_restarted",
)
_MED_NOTE_ALIASES: tuple[str, ...] = ("source_note", "notes", "note", "indication", "reason", "comments")

_JOIN_KV_KEY_MAP: dict[str, str] = {
    "case_id": "case_id",
    "case": "case_id",
    "slug": "case_id",
    "question": "question",
    "patient_question": "question",
    "ask": "question",
    "policy": "policy",
    "policy_mode": "policy",
    "page_code": "page_code",
    "code": "page_code",
    "access_code": "page_code",
    "folder": "folders",
    "folders": "folders",
    "records_dir": "folders",
    "data_dir": "folders",
    "clinical_folder": "folders",
    "dir": "folders",
    "directory": "folders",
    "file": "files",
    "files": "files",
    "attachment": "files",
    "attachments": "files",
    "url": "urls",
    "urls": "urls",
    "case_url": "urls",
    "website": "urls",
    "web_url": "urls",
    "page_url": "urls",
    "opendata_url": "urls",
    "json_url": "data_urls",
    "data_url": "data_urls",
    "csv_url": "data_urls",
    "export_url": "data_urls",
    "api_base": "agent_door_urls",
    "agent_door_url": "agent_door_urls",
    "api_url": "agent_door_urls",
}

_CONTENT_TYPE_TO_EXT: dict[str, str] = {
    "application/json": ".json",
    "text/json": ".json",
    "application/fhir+json": ".json",
    "application/xml": ".xml",
    "text/xml": ".xml",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/dicom": ".dcm",
    "text/csv": ".csv",
    "application/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "text/tsv": ".tsv",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "application/pdf": ".pdf",
    "application/zip": ".zip",
    "application/x-zip-compressed": ".zip",
}


class UnsafeUrlError(ValueError):
    """Raised when a URL fails scheme, hostname, IP, or SSRF safety validation."""


class ZipSlipError(ValueError):
    """Raised when a ZIP archive contains a path traversal or unsafe symlink member."""


class ParsedJoinTxt(BaseModel):
    """Structured parse output from a local or remote ``join.txt`` onboarding/manifest file."""

    model_config = ConfigDict(extra="forbid")

    raw_text: str
    case_id: Optional[str] = None
    question: Optional[str] = None
    policy: Optional[str] = None
    page_code: Optional[str] = None
    folders: list[str] = Field(default_factory=list)
    files: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    explicit_urls: list[str] = Field(default_factory=list)
    triangle_urls: list[str] = Field(default_factory=list)
    agent_door_urls: list[str] = Field(default_factory=list)
    data_urls: list[str] = Field(default_factory=list)
    key_values: dict[str, str] = Field(default_factory=dict)
    ignored_commands: list[str] = Field(default_factory=list)
    rejected_urls: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class UniversalIngestResult(BaseModel):
    """Unified Stage 1 ingestion result directly consumable by ``pipeline.py``."""

    model_config = ConfigDict(extra="forbid")

    source_kind: IngestedSourceKind
    source_display: str
    inferred_case_id: str
    recommended_policy_mode: CasePolicyMode
    bundle: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal helpers: slugification, safe display, summary builders, HTTP GET
# ---------------------------------------------------------------------------


def _empty_summary() -> dict[str, Any]:
    return {
        "files_found": 0,
        "pdfs_extracted": 0,
        "pdfs_needing_ocr": 0,
        "ocr_applied_files": [],
        "lab_rows_loaded": 0,
        "medications_loaded": 0,
        "vcf_files_found": 0,
        "json_files_loaded": 0,
        "zip_archives_extracted": 0,
        "web_pages_fetched": 0,
        "ccda_files_parsed": 0,
        "docx_files_parsed": 0,
        "xlsx_files_parsed": 0,
        "dicom_headers_parsed": 0,
        "ngs_pdf_metadata_extracted": 0,
        "ccda_problems_loaded": 0,
        "ccda_allergies_loaded": 0,
        "ccda_procedures_loaded": 0,
        "ccda_vitals_loaded": 0,
        "imaging_timeline": [],
        "imaging_comparability_hints": [],
        "ngs_pdf_metadata": [],
        "vitals_summary": {},
        "warnings": [],
    }


def _slugify_case_id(raw: Optional[str], fallback: str = "patient-case") -> str:
    text = (raw or "").strip().lower()
    text = re.sub(r"[^a-z0-9-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    return (text or fallback)[:64]


def _is_no_network_active() -> bool:
    return os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"}


def _is_triangle_domain(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    return host == "trianglehealth.com" or host.endswith(".trianglehealth.com")


def _extract_triangle_slug(url: str) -> Optional[str]:
    if not _is_triangle_domain(url):
        return None
    parsed = urlparse(url)
    path = parsed.path or ""
    m = _TRIANGLE_OPENDATA_PATH_RE.match(path)
    if m:
        return m.group(1)
    m2 = _TRIANGLE_AGENT_DOOR_PAGE_RE.match(path)
    if m2:
        return m2.group(1)
    return None


def _safe_display_url(url: str, *, extra_secrets: Sequence[str] = ()) -> str:
    """Return a clean display URL with sensitive query parameters & secrets scrubbed."""
    try:
        parsed = urlparse(url)
        if parsed.query:
            redacted_pairs: list[tuple[str, str]] = []
            for k, v in parse_qsl(parsed.query, keep_blank_values=True):
                if k.strip().lower() in SENSITIVE_QUERY_KEYS:
                    redacted_pairs.append((k, "[REDACTED]"))
                else:
                    redacted_pairs.append((k, v))
            query_str = urlencode(redacted_pairs, doseq=True)
        else:
            query_str = ""
        # Strip any userinfo defensively
        netloc = parsed.hostname or ""
        if ":" in netloc and not netloc.startswith("["):
            netloc = f"[{netloc}]"
        if parsed.port is not None:
            netloc = f"{netloc}:{parsed.port}"
        rebuilt = urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, query_str, ""))
        return redact_text(rebuilt, extra_secrets=extra_secrets)
    except Exception:
        return redact_text(str(url), extra_secrets=extra_secrets)


def _safe_display_path(path: Path) -> str:
    """Format a local path safely without leaking local home usernames or secrets."""
    try:
        formatted = format_source_display(path)
    except Exception:
        formatted = path.name or str(path)
    return redact_text(formatted)


def _resolve_staging_dir(staging_dir: Optional[str | Path]) -> Path:
    if staging_dir is not None:
        p = Path(staging_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    return Path(tempfile.mkdtemp(prefix="pfh_universal_ingest_"))


def _dedupe_str_list(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _try_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    s = str(val).strip()
    if not s:
        return None
    try:
        fval = float(s.replace(",", ""))
        return fval if math.isfinite(fval) else None
    except ValueError:
        return None


def _safe_filename(name: str, default: str = "downloaded_file.dat") -> str:
    base = posixpath.basename(name.replace("\\", "/")).strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip(".")
    if not cleaned or cleaned in {".", ".."}:
        return default
    return cleaned[:120]


# ---------------------------------------------------------------------------
# 1. Source Auto-Detection
# ---------------------------------------------------------------------------


def detect_input_source(source: str | Path) -> InputSourceKind:
    """Auto-detect the Stage 1 patient input type from a path or URL string.

    Returns one of ``"folder"``, ``"website"``, ``"join_txt"``, ``"case_yaml"``,
    or ``"single_file"``.
    """
    raw = str(source).strip()
    if not raw:
        raise ValueError("Input source cannot be empty.")

    if _SCHEME_PREFIX_RE.match(raw):
        parsed = urlparse(raw)
        url_path = (parsed.path or "").rstrip("/")
        basename = posixpath.basename(url_path).lower()
        if basename == "join.txt":
            return "join_txt"
        return "website"

    p = Path(raw).expanduser()
    name_lower = p.name.lower()

    if name_lower == "join.txt" and not p.is_dir():
        return "join_txt"

    if p.is_dir():
        return "folder"

    suffix = p.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return "case_yaml"

    if suffix == ".zip":
        return "folder"

    if name_lower == "dicomdir" or name_lower.endswith(".vcf.gz") or suffix in SINGLE_CLINICAL_EXTENSIONS:
        return "single_file"

    if p.is_file():
        return "single_file"

    # Non-existent path heuristic: trailing slash or no file extension -> folder
    if raw.endswith(("/", os.sep)) or not suffix:
        return "folder"
    return "single_file"


# ---------------------------------------------------------------------------
# 2. Safe URL / SSRF Guard & Read-Only HTTP GET Client
# ---------------------------------------------------------------------------


def _assert_public_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    host_label: str,
) -> None:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        _assert_public_ip(ip.ipv4_mapped, host_label)
        return
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        raise UnsafeUrlError(
            f"URL host {host_label!r} maps to non-public IP address ({ip}); blocked by SSRF guard."
        )


def validate_public_http_url(
    url: str,
    *,
    resolve_dns: bool = False,
) -> str:
    """Validate that ``url`` is a safe public ``http://`` or ``https://`` URL.

    Rejects non-HTTP(S) schemes, embedded userinfo, control chars, ``localhost``,
    ``*.local``/``*.internal`` hostnames, and all loopback, private, link-local,
    multicast, reserved, or unspecified IPv4/IPv6 addresses.
    """
    if not isinstance(url, str):
        raise UnsafeUrlError(f"Expected URL string, got {type(url).__name__}")
    cleaned = url.strip()
    if not cleaned:
        raise UnsafeUrlError("URL cannot be empty.")
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise UnsafeUrlError("URL contains whitespace or control characters.")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise UnsafeUrlError(
            f"Disallowed URL scheme {parsed.scheme!r}; only 'http' and 'https' are permitted."
        )

    if parsed.username is not None or parsed.password is not None:
        raise UnsafeUrlError("URLs with embedded credentials (user:pass@host) are forbidden.")

    if "%" in (parsed.netloc or ""):
        raise UnsafeUrlError("Percent-encoded hostnames / IPv6 zone IDs are forbidden.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise UnsafeUrlError(f"Invalid URL port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise UnsafeUrlError(f"Invalid URL port: {port}")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise UnsafeUrlError("URL is missing a hostname.")
    host_no_dot = host.rstrip(".")
    if not host_no_dot:
        raise UnsafeUrlError("URL hostname is invalid.")

    if host_no_dot in _BLOCKED_HOSTNAMES or any(
        host_no_dot.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES
    ):
        raise UnsafeUrlError(
            f"Host {host_no_dot!r} is a blocked local/internal hostname; rejected by SSRF guard."
        )

    # Check standard IPv4 / IPv6 literal
    ip_obj: Optional[ipaddress.IPv4Address | ipaddress.IPv6Address] = None
    try:
        ip_obj = ipaddress.ip_address(host_no_dot)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        _assert_public_ip(ip_obj, host_no_dot)
    else:
        # Catch obfuscated numeric IPv4 literals (decimal 2130706433, hex 0x7f000001, octal 0177.0.0.1, shorthand 127.1)
        # while allowing legitimate domains whose characters fall in [a-f, x] (e.g. cafe.de, fax.de).
        if re.fullmatch(r"[0-9a-fxX.]+", host_no_dot):
            labels = [lbl for lbl in host_no_dot.split(".") if lbl]
            looks_numeric_ip = bool(labels) and all(
                bool(re.fullmatch(r"(?:0[xX][0-9a-fA-F]+|[0-9]+)", lbl)) for lbl in labels
            )
            packed: Optional[bytes] = None
            try:
                packed = socket.inet_aton(host_no_dot)
            except OSError:
                packed = None
            if packed is not None:
                obfuscated_ip = ipaddress.IPv4Address(packed)
                _assert_public_ip(obfuscated_ip, host_no_dot)
                raise UnsafeUrlError(
                    f"Non-canonical numeric IP literal {host_no_dot!r} is disallowed; use standard dotted-quad or hostname."
                )
            if looks_numeric_ip:
                raise UnsafeUrlError(
                    f"Malformed numeric hostname {host_no_dot!r}; rejected by SSRF guard."
                )

        # Reject bare single-label hostnames (e.g. intranet, db, metadata)
        if "." not in host_no_dot:
            raise UnsafeUrlError(
                f"Single-label hostname {host_no_dot!r} is not a public domain; rejected by SSRF guard."
            )

    if resolve_dns:
        resolved_port = port or (443 if scheme == "https" else 80)
        try:
            addr_infos = socket.getaddrinfo(host_no_dot, resolved_port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise UnsafeUrlError(f"DNS lookup failed for {host_no_dot!r}: {exc}") from exc
        if not addr_infos:
            raise UnsafeUrlError(f"DNS lookup returned no addresses for {host_no_dot!r}.")
        for _, _, _, _, sockaddr in addr_infos:
            ip_str = str(sockaddr[0])
            try:
                resolved_ip = ipaddress.ip_address(ip_str)
            except ValueError as exc:
                raise UnsafeUrlError(f"Unparseable resolved IP {ip_str!r} for {host_no_dot!r}.") from exc
            _assert_public_ip(resolved_ip, host_no_dot)

    return cleaned


class _HttpFetchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    final_url: str
    status_code: int
    content_type: str
    content_disposition: str
    body: bytes


def _safe_http_get(
    url: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    triangle_api_key: Optional[str] = None,
    triangle_page_code: Optional[str] = None,
    transport: Optional[httpx.BaseTransport] = None,
    timeout_s: float = 30.0,
    max_bytes: int = MAX_DOWNLOAD_BYTES_DEFAULT,
    max_text_bytes: int = MAX_TEXT_DOWNLOAD_BYTES_DEFAULT,
    max_redirects: int = 5,
) -> _HttpFetchResponse:
    """Execute a strictly GET-only, SSRF-guarded, size-capped HTTP fetch.

    Follows redirects manually so EVERY hop is re-validated against SSRF rules
    and Triangle credentials are stripped immediately on any non-Triangle hop.
    """
    no_network = _is_no_network_active()
    resolve_dns = transport is None and not no_network
    current_url = validate_public_http_url(url, resolve_dns=resolve_dns)

    if transport is None and no_network:
        raise RuntimeError(
            "NO_NETWORK=1 is set; live web fetching is disabled. "
            "Use local files or provide an explicit offline httpx.BaseTransport."
        )

    base_headers: dict[str, str] = {
        "User-Agent": "second-look/0.1 (GET-only; universal-ingest)",
    }
    if headers:
        for k, v in headers.items():
            # Never allow callers to smuggle Authorization across arbitrary domains
            if k.strip().lower() == "authorization":
                continue
            base_headers[k] = v

    with httpx.Client(
        transport=transport,
        timeout=timeout_s,
        follow_redirects=False,
    ) as client:
        for _hop in range(max_redirects + 1):
            hop_headers = dict(base_headers)
            if _is_triangle_domain(current_url) and urlparse(current_url).scheme.lower() == "https":
                if triangle_api_key:
                    hop_headers["Authorization"] = f"Bearer {triangle_api_key}"
                if triangle_page_code:
                    hop_headers["X-Page-Code"] = triangle_page_code

            with client.stream("GET", current_url, headers=hop_headers) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        raise ValueError(f"HTTP {resp.status_code} redirect without Location header.")
                    next_url = urljoin(current_url, location.strip())
                    current_url = validate_public_http_url(next_url, resolve_dns=resolve_dns)
                    continue

                raw_ct = resp.headers.get("content-type", "")
                ct_main = raw_ct.split(";", 1)[0].strip().lower()
                is_html_or_text = ct_main in {
                    "text/html",
                    "application/xhtml+xml",
                    "text/plain",
                    "text/markdown",
                }
                effective_cap = min(max_bytes, max_text_bytes) if is_html_or_text else max_bytes

                content_len_hdr = resp.headers.get("content-length")
                if content_len_hdr is not None:
                    try:
                        declared_len = int(content_len_hdr.strip())
                    except ValueError:
                        declared_len = -1
                    if declared_len > effective_cap:
                        raise ValueError(
                            f"Remote payload at {_safe_display_url(current_url)} exceeds download cap "
                            f"({declared_len} > {effective_cap} bytes)."
                        )

                chunks: list[bytes] = []
                total_read = 0
                for chunk in resp.iter_bytes(chunk_size=65_536):
                    total_read += len(chunk)
                    if total_read > effective_cap:
                        raise ValueError(
                            f"Remote payload at {_safe_display_url(current_url)} exceeded download cap "
                            f"({effective_cap} bytes) while streaming."
                        )
                    chunks.append(chunk)

                return _HttpFetchResponse(
                    final_url=current_url,
                    status_code=resp.status_code,
                    content_type=raw_ct,
                    content_disposition=resp.headers.get("content-disposition", ""),
                    body=b"".join(chunks),
                )

    raise ValueError(f"Exceeded maximum redirects ({max_redirects}) fetching {_safe_display_url(url)}.")


# ---------------------------------------------------------------------------
# 3. Safe ZIP Extraction (Zip-Slip & Zip-Bomb Guarded)
# ---------------------------------------------------------------------------


def safe_extract_zip(
    zip_path: Path | str,
    dest_dir: Path | str,
    *,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES_DEFAULT,
    already_extracted_bytes: int = 0,
) -> tuple[list[Path], int]:
    """Safely extract a ZIP archive with strict zip-slip and uncompressed size caps.

    Returns ``(extracted_file_paths, total_uncompressed_bytes_extracted)``.
    Raises ``ZipSlipError`` on any path traversal or symlink member and ``ValueError``
    if total uncompressed bytes exceed ``max_uncompressed_bytes``.
    """
    src = Path(zip_path)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()

    extracted_files: list[Path] = []
    cumulative = int(already_extracted_bytes)

    with zipfile.ZipFile(src, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename
            if "\x00" in raw_name:
                raise ZipSlipError(f"ZIP member contains null byte: {raw_name!r}")

            normalized = raw_name.replace("\\", "/")
            # Reject drive letters (e.g. C:/foo) or absolute paths (/etc/passwd)
            if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
                raise ZipSlipError(f"ZIP member uses absolute path (zip-slip blocked): {raw_name!r}")

            parts = [p for p in normalized.split("/") if p not in {"", "."}]
            if any(part == ".." for part in parts):
                raise ZipSlipError(f"ZIP member attempts parent traversal (zip-slip blocked): {raw_name!r}")

            if not parts:
                continue

            # Skip benign macOS metadata folders/files inside ZIPs
            if "__MACOSX" in parts or parts[-1].lower() in {".ds_store", "thumbs.db", "desktop.ini"} or parts[-1].startswith("._"):
                continue

            # Reject symlinks inside ZIP (Unix mode 0120000 in upper 16 bits of external_attr)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ZipSlipError(f"ZIP member is a symlink (blocked): {raw_name!r}")

            target = (dest_resolved / Path(*parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ZipSlipError(f"ZIP member escapes destination directory: {raw_name!r}")

            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            if cumulative + max(0, int(info.file_size)) > max_uncompressed_bytes:
                raise ValueError(
                    f"ZIP archive {src.name!r} exceeds max uncompressed size limit "
                    f"({max_uncompressed_bytes} bytes)."
                )
            if (
                info.file_size >= 256 * 1024
                and info.compress_type != zipfile.ZIP_STORED
                and (info.compress_size <= 0 or (info.file_size / float(info.compress_size)) > 100.0)
            ):
                raise ValueError(
                    f"ZIP archive {src.name!r} member {raw_name!r} exceeded compression-ratio zip-bomb guard."
                )

            target.parent.mkdir(parents=True, exist_ok=True)
            member_written = 0
            with zf.open(info, "r") as member_fh, target.open("wb") as out_fh:
                while True:
                    chunk = member_fh.read(65_536)
                    if not chunk:
                        break
                    member_written += len(chunk)
                    cumulative += len(chunk)
                    if cumulative > max_uncompressed_bytes:
                        out_fh.close()
                        target.unlink(missing_ok=True)
                        raise ValueError(
                            f"ZIP archive {src.name!r} exceeded max uncompressed size limit "
                            f"({max_uncompressed_bytes} bytes) during extraction."
                        )
                    if (
                        member_written >= 256 * 1024
                        and info.compress_type != zipfile.ZIP_STORED
                        and (member_written / float(max(info.compress_size, 1))) > 100.0
                    ):
                        out_fh.close()
                        target.unlink(missing_ok=True)
                        raise ValueError(
                            f"ZIP archive {src.name!r} member {raw_name!r} exceeded compression-ratio zip-bomb guard during extraction."
                        )
                    out_fh.write(chunk)
            extracted_files.append(target)

    return extracted_files, cumulative


# ---------------------------------------------------------------------------
# 4. Smart Format Parsers: Triangle JSON, FHIR R4 Bundle, CSV/TSV Labs & Meds
# ---------------------------------------------------------------------------


def _is_triangle_case_json(payload: Any, filename: str = "") -> bool:
    if not isinstance(payload, Mapping):
        return False
    if str(payload.get("resourceType") or "") == "Bundle":
        return False
    low_name = Path(filename).name.lower() if filename else ""
    if low_name in {"manifest.json", "analysis_index.json", "raw_bam_metrics_neutral.json", "raw_drive_manifest.json"}:
        return False
    if low_name == "case_baseline.json":
        return True

    brief = payload.get("brief")
    if isinstance(brief, Mapping) and (set(brief.keys()) & _TRIANGLE_SECTION_KEYS):
        return True
    data_block = payload.get("data")
    if isinstance(data_block, Mapping):
        if isinstance(data_block.get("brief"), Mapping) and (
            set(data_block["brief"].keys()) & _TRIANGLE_SECTION_KEYS
        ):
            return True
        if len(set(data_block.keys()) & _TRIANGLE_SECTION_KEYS) >= 2:
            return True

    matched = set(payload.keys()) & _TRIANGLE_SECTION_KEYS
    if len(matched) >= 2:
        return True
    if set(payload.keys()) & _TRIANGLE_STRONG_KEYS:
        return True
    if isinstance(payload.get("results"), list) and payload["results"]:
        first = payload["results"][0]
        if isinstance(first, Mapping) and (
            "points" in first or ("value" in first and ("test" in first or "name" in first))
        ):
            return True
    return False


def _normalize_triangle_json(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested Agent Door ``brief``/``page``/``data`` blocks for ``parse_triangle_public_json``."""
    out: dict[str, Any] = dict(payload)

    # Unwrap optional {"data": {...}} envelope
    data_block = out.get("data")
    if isinstance(data_block, Mapping) and (
        "brief" in data_block or len(set(data_block.keys()) & _TRIANGLE_SECTION_KEYS) >= 2
    ):
        for k, v in data_block.items():
            if k not in out or out[k] in (None, "", [], {}):
                out[k] = v

    # Promote nested "brief" dict (Triangle Agent Door /pages/{slug} format)
    brief = out.get("brief")
    if isinstance(brief, Mapping):
        for k, v in brief.items():
            if k not in out or out[k] in (None, "", [], {}):
                out[k] = v

    # Promote optional "page" metadata (slug, caseId, question, about)
    page = out.get("page")
    if isinstance(page, Mapping):
        for k in ("slug", "caseId", "case_id", "question", "about", "status", "title"):
            if k in page and (k not in out or out[k] in (None, "", [], {})):
                out[k] = page[k]

    return out


def _count_triangle_labs_and_meds(tri_norm: Mapping[str, Any]) -> tuple[int, int]:
    lab_count = 0
    results = tri_norm.get("results")
    if isinstance(results, list):
        for entry in results:
            if isinstance(entry, Mapping):
                pts = entry.get("points")
                if isinstance(pts, list):
                    lab_count += sum(1 for pt in pts if isinstance(pt, Mapping))
                else:
                    lab_count += 1

    med_names: set[str] = set()
    for key in ("medications", "treatments"):
        items = tri_norm.get(key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, Mapping):
                    label = str(item.get("name") or item.get("text") or item.get("canonical_name") or "").strip().lower()
                    if label:
                        med_names.add(label)
                elif isinstance(item, str) and item.strip():
                    med_names.add(item.strip().lower())
    return lab_count, len(med_names)


def _extract_triangle_question(tri_norm: Mapping[str, Any]) -> str:
    raw_q = tri_norm.get("question")
    if isinstance(raw_q, Mapping):
        return str(raw_q.get("text") or raw_q.get("question") or raw_q.get("title") or "").strip()
    if raw_q is not None:
        return str(raw_q).strip()
    return ""


def _extract_triangle_case_id(tri_norm: Mapping[str, Any]) -> Optional[str]:
    about = tri_norm.get("about") if isinstance(tri_norm.get("about"), Mapping) else {}
    for candidate in (
        tri_norm.get("slug"),
        about.get("slug") if isinstance(about, Mapping) else None,
        about.get("label") if isinstance(about, Mapping) else None,
        tri_norm.get("case_id"),
        tri_norm.get("caseId"),
        about.get("caseId") if isinstance(about, Mapping) else None,
    ):
        if isinstance(candidate, str) and candidate.strip():
            return _slugify_case_id(candidate)
    return None


def _fhir_codeable_text(obj: Any) -> str:
    if not isinstance(obj, Mapping):
        return ""
    if isinstance(obj.get("text"), str) and obj["text"].strip():
        return obj["text"].strip()
    codings = obj.get("coding")
    if isinstance(codings, list):
        for coding in codings:
            if isinstance(coding, Mapping):
                disp = str(coding.get("display") or coding.get("code") or "").strip()
                if disp:
                    return disp
    return ""


def _fhir_coding_codes(obj: Any) -> list[str]:
    if not isinstance(obj, Mapping):
        return []
    out: list[str] = []
    codings = obj.get("coding")
    if isinstance(codings, list):
        for coding in codings:
            if isinstance(coding, Mapping):
                c = str(coding.get("code") or "").strip()
                if c:
                    out.append(c)
    return out


def _fhir_has_category(res: Mapping[str, Any], target_token: str) -> bool:
    t_low = target_token.lower()
    cats = res.get("category")
    if isinstance(cats, Mapping):
        cats = [cats]
    if not isinstance(cats, list):
        return False
    for cat in cats:
        if not isinstance(cat, Mapping):
            continue
        if t_low in _fhir_codeable_text(cat).lower():
            return True
        for c in _fhir_coding_codes(cat):
            if t_low == c.lower() or t_low in c.lower():
                return True
    return False


_FHIR_VITAL_LOINCS: dict[str, str] = {
    "8302-2": "height",
    "8306-3": "height",
    "3137-7": "height",
    "29463-7": "weight",
    "3141-9": "weight",
    "3142-7": "weight",
    "39156-5": "bmi",
    "85354-9": "bp_panel",
    "8480-6": "systolic_bp",
    "8462-4": "diastolic_bp",
    "8867-4": "heart_rate",
    "8310-5": "temperature",
    "2708-6": "spo2",
    "59408-5": "spo2",
    "9279-1": "respiratory_rate",
    "89247-1": "ecog_ps",
    "89243-0": "kps_score",
    "10230-1": "lvef",
    "18043-0": "lvef",
}


def _classify_fhir_vital_or_metric(code_obj: Any, is_vital_cat: bool) -> Optional[str]:
    for c in _fhir_coding_codes(code_obj):
        if c in _FHIR_VITAL_LOINCS:
            return _FHIR_VITAL_LOINCS[c]
    disp = _fhir_codeable_text(code_obj).strip().lower()
    if not disp:
        return "other_vital" if is_vital_cat else None
    if "ecog" in disp and ("performance" in disp or "status" in disp or disp == "ecog"):
        return "ecog_ps"
    if "karnofsky" in disp or disp == "kps":
        return "kps_score"
    if "left ventricular ejection fraction" in disp or disp == "lvef":
        return "lvef"
    if disp in {"body height", "height", "stature"} or (is_vital_cat and "height" in disp):
        return "height"
    if disp in {"body weight", "weight"} or (is_vital_cat and "weight" in disp):
        return "weight"
    if disp in {"bmi", "body mass index"} or (is_vital_cat and "bmi" in disp):
        return "bmi"
    if is_vital_cat:
        if "systolic" in disp:
            return "systolic_bp"
        if "diastolic" in disp:
            return "diastolic_bp"
        if "heart rate" in disp or "pulse" in disp:
            return "heart_rate"
        if "temp" in disp:
            return "temperature"
        if "oxygen saturation" in disp or "spo2" in disp:
            return "spo2"
        if "respirat" in disp:
            return "respiratory_rate"
        return "other_vital"
    return None


def _convert_fhir_vital_value(kind: str, val: float, unit: str) -> tuple[Optional[str], Optional[float]]:
    u = unit.strip().lower().replace("[", "").replace("]", "")
    if kind == "height":
        if u in {"cm", "centimeter", "centimeters"}:
            return "height_cm", round(val, 2)
        if u in {"m", "meter", "meters"}:
            return "height_cm", round(val * 100.0, 2)
        if u in {"in", "in_i", "in_us", "inch", "inches"}:
            return "height_cm", round(val * 2.54, 2)
        if u in {"ft", "ft_i", "feet"}:
            return "height_cm", round(val * 30.48, 2)
        if 100.0 <= val <= 250.0:
            return "height_cm", round(val, 2)
        return None, None
    if kind == "weight":
        if u in {"kg", "kilogram", "kilograms"}:
            return "weight_kg", round(val, 2)
        if u in {"g", "gram", "grams"}:
            return "weight_kg", round(val / 1000.0, 2)
        if u in {"lb", "lbs", "lb_av", "pound", "pounds"}:
            return "weight_kg", round(val * 0.45359237, 2)
        return None, None
    if kind == "bmi":
        return "bmi_kg_m2", round(val, 2)
    if kind == "ecog_ps" and 0.0 <= val <= 5.0:
        return "ecog_ps", float(int(round(val)))
    if kind == "kps_score" and 0.0 <= val <= 100.0:
        return "kps_score", float(int(round(val)))
    if kind == "lvef" and 0.0 <= val <= 100.0:
        return "baseline_lvef_pct", round(val, 1)
    return None, None


def _decode_fhir_attachment(att: Mapping[str, Any]) -> tuple[str, bool]:
    """Return ``(extracted_text, is_pdf)`` from a FHIR Attachment."""
    ctype = str(att.get("contentType") or "").strip().lower()
    raw_b64 = att.get("data")
    if isinstance(raw_b64, str) and raw_b64.strip():
        if len(raw_b64) <= int(MAX_FHIR_ATTACHMENT_DECODE_BYTES * 1.4):
            try:
                decoded = base64.b64decode(raw_b64, validate=False)
            except (ValueError, binascii.Error):
                return "", False
            if len(decoded) > MAX_FHIR_ATTACHMENT_DECODE_BYTES:
                return "", False
            is_pdf = ("pdf" in ctype) or decoded.startswith(b"%PDF-")
            if is_pdf:
                try:
                    import pymupdf as _pdf_mod  # type: ignore[import-untyped]
                except ImportError:
                    try:
                        import fitz as _pdf_mod  # type: ignore[import-untyped]
                    except ImportError:
                        return "", True
                try:
                    with _pdf_mod.open(stream=decoded, filetype="pdf") as pdf_doc:
                        pages = [p.get_text("text") or "" for p in pdf_doc]
                    return "\n".join(pages).strip(), True
                except Exception:
                    return "", True
            if not ctype or ctype.startswith("text/") or "json" in ctype or "xml" in ctype:
                return decoded.decode("utf-8", errors="replace").strip(), False
    return "", False


_RADIOLOGY_DOC_TITLE_RE = re.compile(
    r"\b(?:radiolog\w*|imaging|ct\s+(?:chest|abdomen|pelvis|head|brain|neck| thorax|scan)|"
    r"mri\s+(?:brain|spine|head|abdomen|pelvis|liver)|pet[-/\s]?ct|fdg[-/\s]?pet|"
    r"chest\s+x[- ]?ray|ultrasound|echocardiogram)\b",
    re.IGNORECASE,
)


def parse_fhir_bundle(
    payload: Mapping[str, Any],
    *,
    source_label: str = "fhir_bundle",
    reference_date: Optional[date] = None,
) -> dict[str, Any]:
    """Extract HIPAA-safe Demographics, Conditions, Allergies, Procedures, Vitals, Labs, Meds, and Docs from a FHIR R4 Bundle."""
    conditions: list[dict[str, Any]] = []
    historical_conditions: list[dict[str, Any]] = []
    allergies: list[dict[str, Any]] = []
    procedures: list[dict[str, Any]] = []
    vitals: list[dict[str, Any]] = []
    patient_demographics: dict[str, Any] = {}
    raw_labs: list[dict[str, Any]] = []
    raw_medications: list[dict[str, Any]] = []
    clinical_docs: list[dict[str, Any]] = []
    radiology_texts: list[str] = []
    ngs_pdf_metadata: list[dict[str, Any]] = []

    entries = payload.get("entry")
    if not isinstance(entries, list):
        return {
            "conditions": conditions,
            "historical_conditions": historical_conditions,
            "allergies": allergies,
            "procedures": procedures,
            "vitals": vitals,
            "patient_demographics": patient_demographics,
            "raw_labs": raw_labs,
            "raw_medications": raw_medications,
            "clinical_docs": clinical_docs,
            "radiology_texts": radiology_texts,
            "ngs_pdf_metadata": ngs_pdf_metadata,
        }

    # Pre-index contained/bundle Medication resources & determine latest clinical date for HIPAA-safe age
    med_id_to_name: dict[str, str] = {}
    clinical_dates: list[date] = []
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        res = item.get("resource")
        if not isinstance(res, Mapping):
            continue
        if res.get("resourceType") == "Medication":
            mid = str(res.get("id") or "").strip()
            mname = _fhir_codeable_text(res.get("code"))
            if mid and mname:
                med_id_to_name[mid] = mname
                med_id_to_name[f"Medication/{mid}"] = mname
        for dt_field in ("effectiveDateTime", "recordedDate", "onsetDateTime", "authoredOn", "issued", "performedDateTime"):
            raw_d = res.get(dt_field)
            if isinstance(raw_d, str) and raw_d.strip():
                try:
                    clinical_dates.append(parse_lab_date(raw_d.strip()))
                except ValueError:
                    pass

    ref_dt = reference_date or (max(clinical_dates) if clinical_dates else date.today())
    latest_vital_dates: dict[str, str] = {}

    for idx, item in enumerate(entries, start=1):
        if not isinstance(item, Mapping):
            continue
        res = item.get("resource")
        if not isinstance(res, Mapping):
            continue
        rtype = str(res.get("resourceType") or "").strip()

        if rtype == "Patient":
            # HIPAA Safe Harbor: extract ONLY administrative gender and integer age capped at 90 (NEVER name/MRN/DOB/address/telecom!)
            gender = str(res.get("gender") or "").strip().lower()
            if gender in {"female", "male", "other"}:
                patient_demographics["sex"] = gender
            bdate_raw = str(res.get("birthDate") or "").strip()
            if len(bdate_raw) >= 4 and bdate_raw[:4].isdigit():
                try:
                    byear = int(bdate_raw[:4])
                    parts_b = bdate_raw.split("-")
                    bmonth = int(parts_b[1]) if len(parts_b) >= 2 and parts_b[1].isdigit() else 1
                    bday = int(parts_b[2][:2]) if len(parts_b) >= 3 and parts_b[2][:2].isdigit() else 1
                    raw_age = ref_dt.year - byear
                    if len(parts_b) >= 2 and (ref_dt.month, ref_dt.day) < (bmonth, bday):
                        raw_age -= 1
                    if 0 <= raw_age <= 125:
                        if raw_age >= 90:
                            patient_demographics["age_years"] = 90
                            patient_demographics["age_capped_90_plus"] = True
                            patient_demographics["age_years_or_bracket"] = "90+"
                        else:
                            patient_demographics["age_years"] = raw_age
                            patient_demographics["age_years_or_bracket"] = str(raw_age)
                except ValueError:
                    pass

        elif rtype == "Condition":
            verif_raw = (
                _fhir_codeable_text(res.get("verificationStatus"))
                or (str(res.get("verificationStatus") or "") if isinstance(res.get("verificationStatus"), str) else "")
            ).strip().lower()
            if verif_raw in {"refuted", "entered-in-error"}:
                continue
            cname = _fhir_codeable_text(res.get("code"))
            status = (
                _fhir_codeable_text(res.get("clinicalStatus"))
                or (str(res.get("clinicalStatus") or "") if isinstance(res.get("clinicalStatus"), str) else "")
            ).strip()
            status_low = status.lower()
            recorded = str(res.get("onsetDateTime") or res.get("recordedDate") or "").strip()
            if cname:
                cond_entry = {
                    "id": str(res.get("id") or f"fhir_cond_{idx}"),
                    "text": cname,
                    "status": status or "unknown",
                    "date": recorded or None,
                }
                if status_low in {"inactive", "remission", "resolved"}:
                    historical_conditions.append(cond_entry)
                else:
                    conditions.append(cond_entry)
                parts = [f"Diagnosis: {cname}"]
                if status:
                    parts.append(f"clinical status: {status}")
                if recorded:
                    parts.append(f"date: {recorded}")
                clinical_docs.append(
                    {
                        "doc_id": f"fhir_condition_{res.get('id') or idx}",
                        "title": f"Condition: {cname}",
                        "text": "; ".join(parts) + ".",
                        "provenance": "CLINICAL_RECORD",
                        "source_path": source_label,
                        "file_type": "fhir",
                    }
                )

        elif rtype == "AllergyIntolerance":
            verif_raw = (
                _fhir_codeable_text(res.get("verificationStatus"))
                or (str(res.get("verificationStatus") or "") if isinstance(res.get("verificationStatus"), str) else "")
            ).strip().lower()
            if verif_raw in {"refuted", "entered-in-error"}:
                continue
            substance = _fhir_codeable_text(res.get("code"))
            if not substance and isinstance(res.get("reaction"), list):
                for rxn_obj in res["reaction"]:
                    if isinstance(rxn_obj, Mapping):
                        substance = _fhir_codeable_text(rxn_obj.get("substance"))
                        if substance:
                            break
            if not substance:
                continue
            reactions: list[str] = []
            severities: list[str] = []
            if isinstance(res.get("reaction"), list):
                for rxn_obj in res["reaction"]:
                    if not isinstance(rxn_obj, Mapping):
                        continue
                    for manif in rxn_obj.get("manifestation") or ():
                        mtxt = _fhir_codeable_text(manif)
                        if mtxt and mtxt not in reactions:
                            reactions.append(mtxt)
                    sev = str(rxn_obj.get("severity") or "").strip()
                    if sev and sev not in severities:
                        severities.append(sev)
            crit = str(res.get("criticality") or "").strip()
            if crit and not severities:
                severities.append(crit)
            clin_status = (
                _fhir_codeable_text(res.get("clinicalStatus"))
                or (str(res.get("clinicalStatus") or "") if isinstance(res.get("clinicalStatus"), str) else "")
                or "active"
            ).strip().lower()
            onset = str(res.get("onsetDateTime") or res.get("recordedDate") or "").strip() or None
            rxn_str = ", ".join(reactions) or None
            sev_str = ", ".join(severities) or None
            summary_parts = [substance]
            if rxn_str:
                summary_parts.append(f"reaction: {rxn_str}")
            if sev_str:
                summary_parts.append(f"severity: {sev_str}")
            alg_entry = {
                "substance": substance,
                "reaction": rxn_str,
                "severity": sev_str,
                "status": clin_status,
                "onset_date": onset,
                "negated": False,
                "text": "; ".join(summary_parts),
            }
            allergies.append(alg_entry)
            clinical_docs.append(
                {
                    "doc_id": f"fhir_allergy_{res.get('id') or idx}",
                    "title": f"Allergy: {substance}",
                    "text": f"Allergy/Intolerance: {alg_entry['text']}.",
                    "provenance": "CLINICAL_RECORD",
                    "source_path": source_label,
                    "file_type": "fhir",
                }
            )

        elif rtype == "Procedure":
            p_status = str(res.get("status") or "completed").strip().lower()
            if p_status in {"entered-in-error", "not-done", "stopped"}:
                continue
            pname = _fhir_codeable_text(res.get("code"))
            if not pname:
                continue
            perf_period = res.get("performedPeriod")
            pdate = str(
                res.get("performedDateTime")
                or (perf_period.get("start") if isinstance(perf_period, Mapping) else "")
                or ""
            ).strip() or None
            sites: list[str] = []
            for bsite in res.get("bodySite") or ():
                stxt = _fhir_codeable_text(bsite)
                if stxt and stxt not in sites:
                    sites.append(stxt)
            site_str = ", ".join(sites) or None
            proc_entry = {
                "name": pname,
                "date": pdate,
                "target_site": site_str,
                "status": p_status,
            }
            procedures.append(proc_entry)
            p_parts = [f"Procedure: {pname}"]
            if site_str:
                p_parts.append(f"site: {site_str}")
            if pdate:
                p_parts.append(f"date: {pdate}")
            clinical_docs.append(
                {
                    "doc_id": f"fhir_procedure_{res.get('id') or idx}",
                    "title": f"Procedure: {pname}",
                    "text": "; ".join(p_parts) + ".",
                    "provenance": "CLINICAL_RECORD",
                    "source_path": source_label,
                    "file_type": "fhir",
                }
            )

        elif rtype == "Observation":
            obs_status = str(res.get("status") or "").strip().lower()
            if obs_status in {"entered-in-error", "cancelled"}:
                continue
            obs_eff_period = res.get("effectivePeriod")
            obs_date = str(
                res.get("effectiveDateTime")
                or (obs_eff_period.get("start") if isinstance(obs_eff_period, Mapping) else None)
                or res.get("issued")
                or ""
            ).strip()
            if not obs_date:
                continue
            try:
                parse_lab_date(obs_date)
            except ValueError:
                continue

            performer = ""
            performers = res.get("performer")
            if isinstance(performers, list) and performers and isinstance(performers[0], Mapping):
                performer = str(performers[0].get("display") or "").strip()

            is_vital_cat = _fhir_has_category(res, "vital-signs")

            def _extract_obs_row(node: Mapping[str, Any], fallback_name: str) -> Optional[dict[str, Any]]:
                tname = _fhir_codeable_text(node.get("code")) or fallback_name
                if not tname:
                    return None
                val_raw = ""
                val_num: Optional[float] = None
                comparator: Optional[str] = None
                unit = ""
                vq = node.get("valueQuantity")
                if isinstance(vq, Mapping) and vq.get("value") is not None:
                    val_num = _try_float(vq.get("value"))
                    raw_comp = str(vq.get("comparator") or "").strip()
                    if raw_comp in {"<", "<=", ">", ">="}:
                        comparator = raw_comp
                        val_raw = f"{raw_comp}{vq.get('value')}"
                    else:
                        val_raw = str(vq.get("value"))
                    unit = str(vq.get("unit") or vq.get("code") or "").strip()
                elif node.get("valueInteger") is not None:
                    val_num = _try_float(node.get("valueInteger"))
                    val_raw = str(node.get("valueInteger"))
                elif node.get("valueString") is not None:
                    val_raw = str(node.get("valueString")).strip()
                    val_num = _try_float(val_raw)
                elif isinstance(node.get("valueCodeableConcept"), Mapping):
                    val_raw = _fhir_codeable_text(node.get("valueCodeableConcept"))
                else:
                    return None
                if not val_raw:
                    return None

                vital_kind = _classify_fhir_vital_or_metric(node.get("code"), is_vital_cat)
                if vital_kind is not None:
                    vrec: dict[str, Any] = {
                        "name": tname,
                        "kind": vital_kind,
                        "date": obs_date,
                        "value": val_num if val_num is not None else val_raw,
                        "unit": unit,
                    }
                    if val_num is not None:
                        ckey, cval = _convert_fhir_vital_value(vital_kind, val_num, unit)
                        if ckey and cval is not None:
                            vrec["canonical_key"] = ckey
                            vrec["canonical_value"] = cval
                            if ckey in {"ecog_ps", "kps_score"}:
                                iv = int(round(cval))
                                if ckey not in patient_demographics or obs_date >= latest_vital_dates.get(ckey, ""):
                                    patient_demographics[ckey] = iv
                                    latest_vital_dates[ckey] = obs_date
                            elif ckey in {"height_cm", "weight_kg", "baseline_lvef_pct"}:
                                if ckey not in patient_demographics or obs_date >= latest_vital_dates.get(ckey, ""):
                                    patient_demographics[ckey] = cval
                                    latest_vital_dates[ckey] = obs_date
                    vitals.append(vrec)
                    return None

                flag: Optional[str] = None
                interps = node.get("interpretation")
                if isinstance(interps, list) and interps and isinstance(interps[0], Mapping):
                    flag = _fhir_codeable_text(interps[0]) or None

                ref_low: Optional[float] = None
                ref_high: Optional[float] = None
                rrs = node.get("referenceRange")
                if isinstance(rrs, list) and rrs and isinstance(rrs[0], Mapping):
                    rr0 = rrs[0]
                    if isinstance(rr0.get("low"), Mapping):
                        ref_low = _try_float(rr0["low"].get("value"))
                    if isinstance(rr0.get("high"), Mapping):
                        ref_high = _try_float(rr0["high"].get("value"))

                row: dict[str, Any] = {
                    "test_name": tname,
                    "draw_date": obs_date,
                    "value": val_raw,
                    "unit": unit,
                    "raw_series_id": f"{source_label}:{tname}",
                }
                if val_num is not None:
                    row["value_num"] = val_num
                if comparator:
                    row["comparator"] = comparator
                if flag:
                    row["flag"] = flag
                if ref_low is not None:
                    row["low"] = ref_low
                if ref_high is not None:
                    row["high"] = ref_high
                if performer:
                    row["performing_lab"] = performer
                return row

            parent_name = _fhir_codeable_text(res.get("code"))
            if isinstance(res.get("component"), list) and res.get("valueQuantity") is None and res.get("valueString") is None and res.get("valueCodeableConcept") is None:
                for comp in res["component"]:
                    if isinstance(comp, Mapping):
                        crow = _extract_obs_row(comp, parent_name)
                        if crow is not None:
                            raw_labs.append(crow)
            else:
                row = _extract_obs_row(res, parent_name)
                if row is not None:
                    raw_labs.append(row)

        elif rtype in {"MedicationStatement", "MedicationRequest", "MedicationAdministration"}:
            med_name = _fhir_codeable_text(res.get("medicationCodeableConcept"))
            if not med_name and isinstance(res.get("medicationReference"), Mapping):
                mref = res["medicationReference"]
                med_name = str(mref.get("display") or "").strip()
                if not med_name:
                    ref_id = str(mref.get("reference") or "").lstrip("#").strip()
                    med_name = med_id_to_name.get(ref_id, "")
                    if not med_name and isinstance(res.get("contained"), list):
                        for cont in res["contained"]:
                            if isinstance(cont, Mapping) and str(cont.get("id") or "") == ref_id:
                                med_name = _fhir_codeable_text(cont.get("code"))
                                break
            if not med_name:
                continue

            dose_text = ""
            for dkey in ("dosage", "dosageInstruction"):
                dlist = res.get(dkey)
                if isinstance(dlist, list) and dlist and isinstance(dlist[0], Mapping):
                    dose_text = str(dlist[0].get("text") or "").strip()
                    dar_list = dlist[0].get("doseAndRate")
                    if not dose_text and isinstance(dar_list, list) and dar_list:
                        dar = dar_list[0]
                        if isinstance(dar, Mapping) and isinstance(dar.get("doseQuantity"), Mapping):
                            dq = dar["doseQuantity"]
                            if dq.get("value") is not None:
                                dose_text = f"{dq.get('value')} {dq.get('unit') or ''}".strip()
                    if dose_text:
                        break

            raw_status = str(res.get("status") or "").strip().lower()
            if raw_status in {"entered-in-error", "not-taken", "not-done", "draft", "cancelled", "rejected"}:
                continue
            status_map = {
                "active": "ACTIVE",
                "in-progress": "ACTIVE",
                "intended": "ACTIVE",
                "on-hold": "HELD",
                "suspended": "HELD",
                "stopped": "COMPLETED",
                "completed": "COMPLETED",
            }
            mapped_status = status_map.get(raw_status, "ACTIVE")

            eff_period = res.get("effectivePeriod") if isinstance(res.get("effectivePeriod"), Mapping) else {}
            start_dt = str(
                res.get("effectiveDateTime")
                or (eff_period.get("start") if isinstance(eff_period, Mapping) else "")
                or res.get("authoredOn")
                or ""
            ).strip()
            end_dt = str(eff_period.get("end") if isinstance(eff_period, Mapping) else "").strip()

            note_text = ""
            notes_list = res.get("note")
            if isinstance(notes_list, list):
                note_parts = [str(n.get("text") or "").strip() for n in notes_list if isinstance(n, Mapping)]
                note_text = "; ".join(p for p in note_parts if p)

            med_row: dict[str, Any] = {
                "name": med_name,
                "status": mapped_status,
            }
            if dose_text:
                med_row["dose"] = dose_text
            if start_dt:
                try:
                    parse_lab_date(start_dt)
                    med_row["start_date"] = start_dt
                except ValueError:
                    pass
            if end_dt:
                try:
                    parse_lab_date(end_dt)
                    med_row["end_date"] = end_dt
                except ValueError:
                    pass
            if note_text:
                med_row["notes"] = note_text
            raw_medications.append(med_row)

        elif rtype in {"DiagnosticReport", "DocumentReference"}:
            dr_status = str(res.get("status") or "").strip().lower()
            if dr_status in {"entered-in-error", "cancelled"}:
                continue
            title = (
                _fhir_codeable_text(res.get("code"))
                or _fhir_codeable_text(res.get("type"))
                or str(res.get("description") or res.get("id") or f"{rtype}_{idx}").strip()
            )
            parts: list[str] = []
            had_pdf_attachment = False
            if rtype == "DiagnosticReport":
                concl = str(res.get("conclusion") or "").strip()
                if concl:
                    parts.append(concl)
                for pform in res.get("presentedForm") or ():
                    if isinstance(pform, Mapping):
                        decoded, is_pdf = _decode_fhir_attachment(pform)
                        had_pdf_attachment = had_pdf_attachment or is_pdf
                        if decoded:
                            parts.append(decoded)
            else:
                desc = str(res.get("description") or "").strip()
                if desc:
                    parts.append(desc)
                for content_item in res.get("content") or ():
                    if isinstance(content_item, Mapping) and isinstance(content_item.get("attachment"), Mapping):
                        att = content_item["attachment"]
                        decoded, is_pdf = _decode_fhir_attachment(att)
                        had_pdf_attachment = had_pdf_attachment or is_pdf
                        if decoded:
                            parts.append(decoded)
                        elif att.get("title") and not parts:
                            parts.append(str(att["title"]).strip())

            body = "\n\n".join(p for p in parts if p).strip()
            if body:
                is_rad = (
                    _fhir_has_category(res, "imaging")
                    or _fhir_has_category(res, "radiology")
                    or _fhir_has_category(res, "lp29684-5")
                    or bool(_RADIOLOGY_DOC_TITLE_RE.search(title))
                )
                if is_rad:
                    radiology_texts.append(body)
                ngs_meta_dict: Optional[dict[str, Any]] = None
                if (
                    had_pdf_attachment
                    or _fhir_has_category(res, "ge")
                    or _fhir_has_category(res, "genetics")
                    or _fhir_has_category(res, "pathology")
                    or "ngs" in title.lower()
                    or "genomic" in title.lower()
                    or "molecular" in title.lower()
                ):
                    ngs_meta = extract_ngs_pdf_metadata(
                        body, source_label=f"{source_label}:{res.get('id') or idx}"
                    )
                    if ngs_meta.is_ngs_report:
                        ngs_meta_dict = ngs_meta.to_dict()
                        ngs_pdf_metadata.append(ngs_meta_dict)

                doc_entry: dict[str, Any] = {
                    "doc_id": f"fhir_{rtype.lower()}_{res.get('id') or idx}",
                    "title": title,
                    "text": body,
                    "provenance": "CLINICAL_RECORD",
                    "source_path": source_label,
                    "file_type": "fhir",
                }
                if is_rad:
                    doc_entry["category"] = "IMAGING"
                if ngs_meta_dict is not None:
                    doc_entry["ngs_pdf_metadata"] = ngs_meta_dict
                clinical_docs.append(doc_entry)

    return {
        "conditions": conditions,
        "historical_conditions": historical_conditions,
        "allergies": allergies,
        "procedures": procedures,
        "vitals": vitals,
        "patient_demographics": patient_demographics,
        "raw_labs": raw_labs,
        "raw_medications": raw_medications,
        "clinical_docs": clinical_docs,
        "radiology_texts": radiology_texts,
        "ngs_pdf_metadata": ngs_pdf_metadata,
    }


def _find_column(norm_map: Mapping[str, str], aliases: Sequence[str], *, exclude: set[str] = frozenset()) -> Optional[str]:
    for alias in aliases:
        if alias in norm_map and norm_map[alias] not in exclude:
            return norm_map[alias]
    return None


def _route_tabular_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    doc_id: str,
    rel_path: str,
    file_type: str,
    fallback_text: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Optional[str], list[str]]:
    """Route tabular rows (CSV/TSV/XLSX sheet) into `(raw_labs, raw_medications, clinical_docs, question, warnings)`."""
    labs: list[dict[str, Any]] = []
    meds: list[dict[str, Any]] = []
    docs: list[dict[str, Any]] = []
    found_question: Optional[str] = None
    warnings: list[str] = []

    if not rows:
        return labs, meds, docs, found_question, warnings

    headers = [str(k) for k in rows[0].keys()]
    norm_map: dict[str, str] = {}
    for h in headers:
        norm = re.sub(r"[\s\-]+", "_", h.lstrip("\ufeff").strip().lower())
        if norm and norm not in norm_map:
            norm_map[norm] = h

    # Case A: Triangle 11-column CSV export (`section,item,date,name,value,unit,flag,low,high,text,link`)
    if "section" in norm_map and (
        {"name", "value"}.issubset(norm_map) or {"item", "text"}.issubset(norm_map)
    ):
        sec_col = norm_map["section"]
        item_col = norm_map.get("item")
        date_col = norm_map.get("date")
        name_col = norm_map.get("name")
        val_col = norm_map.get("value")
        unit_col = norm_map.get("unit")
        flag_col = norm_map.get("flag")
        low_col = norm_map.get("low")
        high_col = norm_map.get("high")
        text_col = norm_map.get("text")

        grouped_narrative: dict[str, list[str]] = {}
        for idx, row in enumerate(rows, start=1):
            sec = row.get(sec_col, "").strip().lower()
            item = row.get(item_col, "").strip() if item_col else ""
            dt = row.get(date_col, "").strip() if date_col else ""
            name = row.get(name_col, "").strip() if name_col else ""
            val = row.get(val_col, "").strip() if val_col else ""
            unit = row.get(unit_col, "").strip() if unit_col else ""
            flag = row.get(flag_col, "").strip() if flag_col else ""
            low = row.get(low_col, "").strip() if low_col else ""
            high = row.get(high_col, "").strip() if high_col else ""
            txt = row.get(text_col, "").strip() if text_col else ""

            if sec in {"result", "results", "lab", "labs", "laboratory"}:
                tname = name or item
                raw_v = val or txt
                if tname and dt and raw_v:
                    try:
                        parse_lab_date(dt)
                    except ValueError:
                        continue
                    rec: dict[str, Any] = {
                        "test_name": tname,
                        "draw_date": dt,
                        "value": raw_v,
                        "unit": unit,
                        "raw_series_id": f"{rel_path}:{tname}",
                    }
                    num_v = _try_float(val)
                    if num_v is not None:
                        rec["value_num"] = num_v
                    if flag:
                        rec["flag"] = flag
                    lo_v = _try_float(low)
                    hi_v = _try_float(high)
                    if lo_v is not None:
                        rec["low"] = lo_v
                    if hi_v is not None:
                        rec["high"] = hi_v
                    labs.append(rec)
            elif sec in {"medication", "medications", "med", "meds", "treatment", "treatments"}:
                mname = name or item or txt
                if mname:
                    mrec: dict[str, Any] = {"name": mname}
                    if val:
                        mrec["dose"] = val
                    if dt:
                        try:
                            parse_lab_date(dt)
                            mrec["start_date"] = dt
                        except ValueError:
                            pass
                    if txt and txt != mname:
                        mrec["notes"] = txt
                    status_hint = f"{flag} {txt}".lower()
                    if re.search(r"\b(?:held|on[- ]hold)\b", status_hint) and not re.search(
                        r"\b(?:held\s+stable|previously\s+held|restarted)\b", status_hint
                    ):
                        mrec["status"] = "HELD"
                    elif re.search(r"\bhold\b", status_hint) and not re.search(
                        r"\bhold\s+(?:if|for|when|per|above|below|unless)\b", status_hint
                    ):
                        mrec["status"] = "HELD"
                    elif "stopped" in status_hint or "completed" in status_hint:
                        mrec["status"] = "COMPLETED"
                    else:
                        mrec["status"] = "ACTIVE"
                    meds.append(mrec)
            elif sec in {"question", "patient_question"}:
                q_cand = txt or val or name
                if q_cand and not found_question:
                    found_question = q_cand
            else:
                body_parts = [p for p in (dt, name or item, val, txt) if p]
                if body_parts:
                    bucket_key = f"{sec or 'clinical'}:{item or name or idx}"
                    grouped_narrative.setdefault(bucket_key, []).append(" — ".join(body_parts))

        for g_idx, (bucket_key, lines) in enumerate(grouped_narrative.items(), start=1):
            docs.append(
                {
                    "doc_id": f"{doc_id}_sec_{g_idx:03d}",
                    "title": bucket_key,
                    "text": "\n".join(lines),
                    "provenance": "CLINICAL_RECORD",
                    "source_path": rel_path,
                    "file_type": file_type,
                }
            )
        return labs, meds, docs, found_question, warnings

    # Case B: Medication table (`medication`/`drug`/`med_name`, or `name` + `dose` without lab `value`)
    strong_med_col = _find_column(norm_map, _MED_STRONG_NAME_ALIASES)
    dose_col = _find_column(norm_map, _MED_DOSE_ALIASES)
    status_col = _find_column(norm_map, _MED_STATUS_ALIASES)
    start_col = _find_column(norm_map, _MED_START_ALIASES)
    end_col = _find_column(norm_map, _MED_END_ALIASES)
    hold_col = _find_column(norm_map, _MED_HOLD_ALIASES)
    restart_col = _find_column(norm_map, _MED_RESTART_ALIASES)
    note_col = _find_column(norm_map, _MED_NOTE_ALIASES)

    lab_val_col = _find_column(norm_map, _LAB_VALUE_ALIASES)
    lab_date_col = _find_column(norm_map, _LAB_DATE_ALIASES)

    lab_name_col = _find_column(norm_map, _LAB_NAME_ALIASES)
    has_full_lab_schema = (
        lab_name_col is not None and lab_val_col is not None and lab_date_col is not None
    )

    med_name_col: Optional[str] = strong_med_col
    if med_name_col is None and "name" in norm_map and (dose_col is not None or start_col is not None) and lab_val_col is None:
        med_name_col = norm_map["name"]

    if (
        med_name_col is not None
        and (lab_val_col is None or (strong_med_col is not None and not has_full_lab_schema) or dose_col is not None)
    ):
        for row in rows:
            mname = row.get(med_name_col, "").strip()
            if not mname:
                continue
            mrec = {"name": mname}
            if dose_col and row.get(dose_col, "").strip():
                mrec["dose"] = row[dose_col].strip()
            if status_col and row.get(status_col, "").strip():
                raw_st = row[status_col].strip().upper()
                if raw_st in {"ACTIVE", "HELD", "COMPLETED", "REDACTED_PRIOR", "OFF_EHR_ACTIVE"}:
                    mrec["status"] = raw_st
                elif "HOLD" in raw_st or "HELD" in raw_st:
                    mrec["status"] = "HELD"
                elif "STOP" in raw_st or "COMPLET" in raw_st or "DISCONT" in raw_st:
                    mrec["status"] = "COMPLETED"
                else:
                    mrec["status"] = "ACTIVE"
            if start_col and row.get(start_col, "").strip():
                try:
                    parse_lab_date(row[start_col].strip())
                    mrec["start_date"] = row[start_col].strip()
                except ValueError:
                    pass
            if end_col and row.get(end_col, "").strip():
                try:
                    parse_lab_date(row[end_col].strip())
                    mrec["end_date"] = row[end_col].strip()
                except ValueError:
                    pass
            if hold_col and row.get(hold_col, "").strip():
                hold_vals = [
                    tok.strip()
                    for tok in re.split(r"[;,]", row[hold_col])
                    if tok.strip()
                ]
                valid_holds: list[str] = []
                for hv in hold_vals:
                    try:
                        parse_lab_date(hv)
                        valid_holds.append(hv)
                    except ValueError:
                        pass
                if valid_holds:
                    mrec["hold_dates"] = valid_holds
            if restart_col and row.get(restart_col, "").strip():
                restart_vals = [
                    tok.strip()
                    for tok in re.split(r"[;,]", row[restart_col])
                    if tok.strip()
                ]
                valid_restarts: list[str] = []
                for rv in restart_vals:
                    try:
                        parse_lab_date(rv)
                        valid_restarts.append(rv)
                    except ValueError:
                        pass
                if valid_restarts:
                    mrec["restart_dates"] = valid_restarts
            if note_col and row.get(note_col, "").strip():
                mrec["notes"] = row[note_col].strip()
            meds.append(mrec)
        return labs, meds, docs, found_question, warnings

    # Case C: Lab CSV/TSV/XLSX export
    if has_full_lab_schema:
        used = {lab_name_col, lab_val_col, lab_date_col}
        unit_col = _find_column(norm_map, _LAB_UNIT_ALIASES, exclude=used)
        flag_col = _find_column(norm_map, _LAB_FLAG_ALIASES, exclude=used)
        low_col = _find_column(norm_map, _LAB_LOW_ALIASES, exclude=used)
        high_col = _find_column(norm_map, _LAB_HIGH_ALIASES, exclude=used)
        fac_col = _find_column(norm_map, _LAB_FACILITY_ALIASES, exclude=used)

        skipped_bad_dates = 0
        for row in rows:
            tname = row.get(lab_name_col, "").strip()
            raw_v = row.get(lab_val_col, "").strip()
            dt = row.get(lab_date_col, "").strip()
            if not tname or not raw_v or not dt:
                continue
            try:
                parse_lab_date(dt)
            except ValueError:
                skipped_bad_dates += 1
                continue
            rec = {
                "test_name": tname,
                "draw_date": dt,
                "value": raw_v,
                "unit": row.get(unit_col, "").strip() if unit_col else "",
                "raw_series_id": f"{rel_path}:{tname}",
            }
            num_v = _try_float(raw_v)
            if num_v is not None:
                rec["value_num"] = num_v
            if flag_col and row.get(flag_col, "").strip():
                rec["flag"] = row[flag_col].strip()
            if low_col:
                lo_v = _try_float(row.get(low_col))
                if lo_v is not None:
                    rec["low"] = lo_v
            if high_col:
                hi_v = _try_float(row.get(high_col))
                if hi_v is not None:
                    rec["high"] = hi_v
            if fac_col and row.get(fac_col, "").strip():
                rec["performing_lab"] = row[fac_col].strip()
            labs.append(rec)
        if skipped_bad_dates > 0 and not labs:
            warnings.append(f"Skipped {skipped_bad_dates} rows with unparseable dates in {rel_path}")
        return labs, meds, docs, found_question, warnings

    # Case D: Generic tabular clinical file -> retain as readable clinical doc
    if fallback_text.strip():
        docs.append(
            {
                "doc_id": doc_id,
                "title": Path(rel_path.split("::", 1)[0]).name if "::" in rel_path else Path(rel_path).name,
                "text": fallback_text.strip(),
                "provenance": "CLINICAL_RECORD",
                "source_path": rel_path,
                "file_type": file_type,
            }
        )
    return labs, meds, docs, found_question, warnings


def _route_tabular_document(
    doc: ExtractedClinicalDocument,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Optional[str], list[str]]:
    """Route a CSV/TSV document into `(raw_labs, raw_medications, clinical_docs, question, warnings)`."""
    return _route_tabular_rows(
        doc.tabular_rows,
        doc_id=doc.doc_id,
        rel_path=doc.rel_path,
        file_type=doc.file_type,
        fallback_text=doc.text,
    )


# ---------------------------------------------------------------------------
# 5. Folder Loader (Primary Patient Input Method)
# ---------------------------------------------------------------------------


def _infer_case_id_from_path(path: Path, *, is_single_file: bool) -> str:
    if is_single_file:
        name = path.name
        if name.lower().endswith(".vcf.gz"):
            stem = name[:-7]
        else:
            stem = path.stem
        return _slugify_case_id(stem)
    name = path.name
    if name.lower() in GENERIC_FOLDER_NAMES and path.parent != path and path.parent.name:
        return _slugify_case_id(path.parent.name)
    return _slugify_case_id(name)


def _walk_special_artifacts(
    roots: Sequence[Path],
) -> dict[str, Any]:
    """Scan root folders for special subdirectories, genomics VCFs, ZIPs, and forensic JSONs."""
    analysis_tables_dir: Optional[Path] = None
    bio_cache_dir: Optional[Path] = None
    bio_cache_dirs: list[Path] = []
    raw_bam_path: Optional[Path] = None
    raw_drive_path: Optional[Path] = None
    vcf_files: list[Path] = []
    raw_seq_files: list[Path] = []
    zip_files: list[Path] = []
    total_non_junk_files = 0
    raw_seq_suffixes = (".bam", ".cram", ".fastq", ".fastq.gz", ".fq", ".fq.gz")

    for root in roots:
        if not root.is_dir():
            continue
        root_resolved = root.resolve()
        for dirpath, dirnames, filenames in os.walk(root):
            cur = Path(dirpath)
            # Prune hidden and macOS junk dirs deterministically
            dirnames[:] = sorted(d for d in dirnames if d != "__MACOSX" and not d.startswith("."))

            if cur.name == "analysis_tables" and analysis_tables_dir is None:
                analysis_tables_dir = cur
            if cur.name == "bio_cache":
                if bio_cache_dir is None:
                    bio_cache_dir = cur
                bio_cache_dirs.append(cur)

            for fname in sorted(filenames):
                fpath = cur / fname
                if is_junk_file(fpath):
                    continue
                if fpath.is_symlink():
                    try:
                        resolved_fp = fpath.resolve(strict=False)
                    except OSError:
                        continue
                    if not resolved_fp.is_relative_to(root_resolved) or not fpath.exists():
                        continue
                low = fname.lower()
                if low in MANIFEST_FILENAMES or fpath.suffix.lower() in SIDECAR_EXTENSIONS:
                    continue
                total_non_junk_files += 1
                if low == "raw_bam_metrics_neutral.json" and raw_bam_path is None:
                    raw_bam_path = fpath
                elif low == "raw_drive_manifest.json" and raw_drive_path is None:
                    raw_drive_path = fpath
                elif low.endswith(".vcf") or low.endswith(".vcf.gz"):
                    vcf_files.append(fpath)
                elif any(low.endswith(sfx) for sfx in raw_seq_suffixes):
                    raw_seq_files.append(fpath)
                elif low.endswith(".zip"):
                    zip_files.append(fpath)

    return {
        "analysis_tables_dir": analysis_tables_dir,
        "bio_cache_dir": bio_cache_dir,
        "bio_cache_dirs": bio_cache_dirs,
        "raw_bam_path": raw_bam_path,
        "raw_drive_path": raw_drive_path,
        "vcf_files": vcf_files,
        "raw_seq_files": raw_seq_files,
        "zip_files": zip_files,
        "total_non_junk_files": total_non_junk_files,
    }


def _dedupe_clinical_doc_ids(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guarantee unique `doc_id` values across merged folders, ZIPs, and join.txt sources."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx, doc in enumerate(docs, start=1):
        item = dict(doc)
        raw_id = str(item.get("doc_id") or f"doc_{idx:03d}").strip() or f"doc_{idx:03d}"
        unique_id = raw_id
        if unique_id in seen:
            suffix = 2
            while f"{raw_id}_{suffix}" in seen:
                suffix += 1
            unique_id = f"{raw_id}_{suffix}"
        seen.add(unique_id)
        item["doc_id"] = unique_id
        out.append(item)
    return out


def _unique_dest_path(dest_dir: Path, filename: str) -> Path:
    """Return a non-colliding file path inside `dest_dir`, preserving extensions such as `.vcf.gz`."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    low = filename.lower()
    if low.endswith(".vcf.gz"):
        stem, suffix = filename[:-7], filename[-7:]
    else:
        p = Path(filename)
        stem, suffix = p.stem, p.suffix
    counter = 2
    while True:
        alt = dest_dir / f"{stem}_{counter}{suffix}"
        if not alt.exists():
            return alt
        counter += 1


def load_folder_as_bundle(
    folder_path: str | Path,
    *,
    staging_dir: Optional[str | Path] = None,
    case_id: Optional[str] = None,
    patient_question: Optional[str] = None,
    policy_mode: Optional[CasePolicyMode | str] = None,
    min_chars_per_page: Optional[float] = None,
    enable_ocr: bool = False,
    ocr_backend: Optional[Any] = None,
    max_zip_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES_DEFAULT,
) -> UniversalIngestResult:
    """Ingest a local patient folder, ZIP archive, or single clinical file into a Stage 1 bundle."""
    src_path = Path(folder_path).expanduser()
    if not src_path.exists():
        raise FileNotFoundError(f"Patient input path not found: {_safe_display_path(src_path)}")

    source_display = _safe_display_path(src_path)
    source_kind: IngestedSourceKind = "folder"
    resolved_staging: Optional[Path] = Path(staging_dir) if staging_dir is not None else None

    def _get_stage_root() -> Path:
        nonlocal resolved_staging
        resolved_staging = _resolve_staging_dir(resolved_staging)
        return resolved_staging

    summary = _empty_summary()

    scan_roots: list[Path] = []
    primary_clinical_folder: Optional[Path] = None
    zip_archives_extracted = 0
    cumulative_zip_bytes = 0

    if src_path.is_file() and src_path.suffix.lower() == ".zip":
        stage_root = _get_stage_root()
        ext_dir = stage_root / "extracted_zips" / _slugify_case_id(src_path.stem, fallback="archive")
        _, cumulative_zip_bytes = safe_extract_zip(
            src_path,
            ext_dir,
            max_uncompressed_bytes=max_zip_uncompressed_bytes,
            already_extracted_bytes=0,
        )
        zip_archives_extracted = 1
        scan_roots.append(ext_dir)
        primary_clinical_folder = ext_dir
        inferred_fallback_id = _slugify_case_id(src_path.stem)
    elif src_path.is_file():
        source_kind = "single_file"
        stage_root = _get_stage_root()
        single_dir = stage_root / "single_file"
        single_dir.mkdir(parents=True, exist_ok=True)
        staged_target = single_dir / src_path.name
        shutil.copy2(src_path, staged_target)
        scan_roots.append(single_dir)
        primary_clinical_folder = single_dir
        inferred_fallback_id = _infer_case_id_from_path(src_path, is_single_file=True)
    else:
        scan_roots.append(src_path)
        primary_clinical_folder = src_path
        inferred_fallback_id = _infer_case_id_from_path(src_path, is_single_file=False)

        # Find and safely extract any .zip archives inside the folder
        initial_scan = _walk_special_artifacts([src_path])
        if initial_scan["zip_files"]:
            stage_root = _get_stage_root()
            for z_idx, zpath in enumerate(initial_scan["zip_files"], start=1):
                ext_sub = (
                    stage_root
                    / "extracted_zips"
                    / f"{z_idx:02d}_{_slugify_case_id(zpath.stem, fallback='zip')}"
                )
                _, cumulative_zip_bytes = safe_extract_zip(
                    zpath,
                    ext_sub,
                    max_uncompressed_bytes=max_zip_uncompressed_bytes,
                    already_extracted_bytes=cumulative_zip_bytes,
                )
                zip_archives_extracted += 1
                scan_roots.append(ext_sub)

    # Full artifact discovery across primary root + any extracted ZIPs
    artifacts = _walk_special_artifacts(scan_roots)
    summary["zip_archives_extracted"] = zip_archives_extracted
    summary["vcf_files_found"] = len(artifacts["vcf_files"])
    summary["files_found"] = artifacts["total_non_junk_files"]

    provisional_case_id = _slugify_case_id(case_id) if case_id else inferred_fallback_id

    bundle: dict[str, Any] = {}
    if primary_clinical_folder is not None:
        bundle["clinical_folder"] = str(primary_clinical_folder)
    if artifacts["analysis_tables_dir"] is not None:
        bundle["analysis_tables_dir"] = str(artifacts["analysis_tables_dir"])
    if artifacts["bio_cache_dir"] is not None:
        bundle["bio_cache_dir"] = str(artifacts["bio_cache_dir"])

    # Resolve genomics_dir cleanly so Stage 1 scan_genomics_archive & Stage 2C find all VCFs and BAM/CRAM/FASTQ files
    vcf_paths: list[Path] = artifacts["vcf_files"]
    raw_seq_paths: list[Path] = artifacts["raw_seq_files"]
    all_genomics_paths: list[Path] = [*vcf_paths, *raw_seq_paths]
    if all_genomics_paths:
        if all(p.is_relative_to(scan_roots[0]) for p in all_genomics_paths):
            bundle["genomics_dir"] = str(scan_roots[0])
        elif len(scan_roots) > 1 and all(not p.is_relative_to(scan_roots[0]) for p in all_genomics_paths):
            # All genomics files came from extracted zips
            stage_root = _get_stage_root()
            bundle["genomics_dir"] = str(stage_root / "extracted_zips")
        else:
            stage_root = _get_stage_root()
            gen_combined = stage_root / "genomics_combined"
            gen_combined.mkdir(parents=True, exist_ok=True)
            for gp in all_genomics_paths:
                dest_g = _unique_dest_path(gen_combined, gp.name)
                shutil.copy2(gp, dest_g)
                gp_low = gp.name.lower()
                if gp_low.endswith(".bam"):
                    alt_bai = gp.with_suffix(".bai")
                    if alt_bai.is_file() and (not alt_bai.is_symlink() or any(alt_bai.resolve(strict=False).is_relative_to(r.resolve()) for r in scan_roots)):
                        shutil.copy2(alt_bai, dest_g.with_suffix(".bai"))
                elif gp_low.endswith(".cram"):
                    alt_crai = gp.with_suffix(".crai")
                    if alt_crai.is_file() and (not alt_crai.is_symlink() or any(alt_crai.resolve(strict=False).is_relative_to(r.resolve()) for r in scan_roots)):
                        shutil.copy2(alt_crai, dest_g.with_suffix(".crai"))
                for idx_ext in (".bai", ".crai", ".tbi", ".csi", *SIDECAR_EXTENSIONS):
                    idx_src = Path(f"{gp}{idx_ext}")
                    if idx_src.is_file():
                        if idx_src.is_symlink() and not any(idx_src.resolve(strict=False).is_relative_to(r.resolve()) for r in scan_roots):
                            continue
                        shutil.copy2(idx_src, Path(f"{dest_g}{idx_ext}"))
            bundle["genomics_dir"] = str(gen_combined)

    # Load raw_bam_metrics_neutral.json & raw_drive_manifest.json if present
    raw_bam_path: Optional[Path] = artifacts["raw_bam_path"]
    if raw_bam_path is not None:
        try:
            bam_obj = json.loads(raw_bam_path.read_text(encoding="utf-8"))
            if isinstance(bam_obj, Mapping):
                bundle["raw_bam_metrics_neutral"] = dict(bam_obj)
        except Exception as exc:
            summary["warnings"].append(f"Failed to parse {raw_bam_path.name}: {exc}")

    raw_drive_path: Optional[Path] = artifacts["raw_drive_path"]
    if raw_drive_path is not None:
        try:
            drive_obj = json.loads(raw_drive_path.read_text(encoding="utf-8"))
            if isinstance(drive_obj, Mapping):
                bundle["raw_drive_manifest"] = dict(drive_obj)
        except Exception as exc:
            summary["warnings"].append(f"Failed to parse {raw_drive_path.name}: {exc}")

    # Run clinical_folder_adapter across each root and smart-route extracted docs
    triangle_payload: Optional[dict[str, Any]] = None
    triangle_from_baseline = False
    triangle_lab_count = 0
    triangle_med_count = 0

    raw_labs: list[dict[str, Any]] = []
    raw_medications: list[dict[str, Any]] = []
    clinical_docs: list[dict[str, Any]] = []
    fhir_conditions: list[dict[str, Any]] = []
    ccda_records: list[dict[str, Any]] = []
    allergies: list[dict[str, Any]] = []
    procedures: list[dict[str, Any]] = []
    vitals: list[dict[str, Any]] = []
    latest_vitals: dict[str, Any] = {}
    latest_vital_dates: dict[str, str] = {}
    dicom_entries: list[dict[str, Any]] = []
    ngs_pdf_metadata_list: list[dict[str, Any]] = []
    radiology_texts: list[str] = []
    inferred_demographics: dict[str, Any] = {}
    discovered_question: Optional[str] = None
    inferred_from_json_id: Optional[str] = None

    analysis_dir_resolved = (
        artifacts["analysis_tables_dir"].resolve() if artifacts["analysis_tables_dir"] is not None else None
    )
    bio_cache_resolved_list = [p.resolve() for p in (artifacts.get("bio_cache_dirs") or ())]
    if not bio_cache_resolved_list and artifacts["bio_cache_dir"] is not None:
        bio_cache_resolved_list = [artifacts["bio_cache_dir"].resolve()]

    for root in scan_roots:
        folder_res = ingest_clinical_folder(
            root,
            case_id=provisional_case_id,
            min_chars_per_page=min_chars_per_page,
            recursive=True,
            enable_ocr=enable_ocr,
            ocr_backend=ocr_backend,
        )
        for ocr_rel in folder_res.ocr_applied_files:
            summary["ocr_applied_files"].append(ocr_rel)
        for ocr_warn in folder_res.ocr_warnings:
            summary["warnings"].append(ocr_warn)
        for chk_fail in folder_res.checksum_failures:
            summary["warnings"].append(f"Checksum mismatch on file: {chk_fail}")
        for unread in folder_res.coverage_manifest.unread_items:
            if unread.startswith("extract_error:"):
                summary["warnings"].append(unread)

        for doc in folder_res.documents:
            abs_doc = (root / doc.rel_path).resolve()
            rel_name_low = Path(doc.rel_path).name.lower()

            # Skip files living inside any bio_cache/ (cached API responses, not clinical records)
            if any(abs_doc.is_relative_to(bcr) for bcr in bio_cache_resolved_list):
                continue

            if doc.file_type == "pdf":
                summary["pdfs_extracted"] += 1
                if doc.ocr_fallback_required:
                    summary["pdfs_needing_ocr"] += 1
                    summary["warnings"].append(
                        f"Sparse/scanned PDF may require OCR: {doc.rel_path} ({doc.chars_per_page:.1f} chars/page)"
                    )
                if isinstance(doc.ngs_pdf_metadata, Mapping):
                    summary["ngs_pdf_metadata_extracted"] += 1
                    ngs_pdf_metadata_list.append(dict(doc.ngs_pdf_metadata))
                if doc.text.strip():
                    pdf_doc_entry: dict[str, Any] = {
                        "doc_id": doc.doc_id,
                        "title": Path(doc.rel_path).name,
                        "text": doc.text.strip(),
                        "provenance": "CLINICAL_RECORD",
                        "source_path": doc.rel_path,
                        "file_type": "pdf",
                        "ocr_fallback_required": doc.ocr_fallback_required,
                    }
                    if isinstance(doc.ngs_pdf_metadata, Mapping):
                        pdf_doc_entry["ngs_pdf_metadata"] = dict(doc.ngs_pdf_metadata)
                    clinical_docs.append(pdf_doc_entry)

            elif doc.file_type == "ccda":
                summary["ccda_files_parsed"] += 1
                ccda_obj = doc.structured_json if isinstance(doc.structured_json, Mapping) else {}
                if ccda_obj:
                    ccda_records.append(dict(ccda_obj))
                    for w in ccda_obj.get("warnings") or ():
                        summary["warnings"].append(str(w))
                    for lab in ccda_obj.get("labs") or ():
                        if isinstance(lab, Mapping) and lab.get("test_name") and lab.get("draw_date"):
                            try:
                                parse_lab_date(str(lab["draw_date"]))
                                raw_labs.append(dict(lab))
                            except ValueError:
                                continue
                    for med in ccda_obj.get("medications") or ():
                        if isinstance(med, Mapping) and med.get("name"):
                            raw_medications.append(dict(med))
                    for prob in ccda_obj.get("problems") or ():
                        if isinstance(prob, Mapping) and prob.get("text"):
                            fhir_conditions.append(dict(prob))
                            summary["ccda_problems_loaded"] += 1
                    for alg in ccda_obj.get("allergies") or ():
                        if isinstance(alg, Mapping):
                            allergies.append(dict(alg))
                            summary["ccda_allergies_loaded"] += 1
                    for proc in ccda_obj.get("procedures") or ():
                        if isinstance(proc, Mapping):
                            procedures.append(dict(proc))
                            summary["ccda_procedures_loaded"] += 1
                    for vit in ccda_obj.get("vitals") or ():
                        if isinstance(vit, Mapping):
                            vitals.append(dict(vit))
                            summary["ccda_vitals_loaded"] += 1
                            ckey = vit.get("canonical_key")
                            cval = vit.get("canonical_value")
                            if ckey and cval is not None:
                                vdt = str(vit.get("date") or "")
                                if ckey not in latest_vitals or vdt >= latest_vital_dates.get(ckey, ""):
                                    latest_vitals[str(ckey)] = cval
                                    latest_vital_dates[str(ckey)] = vdt
                    for lk, lv in (ccda_obj.get("latest_vitals") or {}).items():
                        if lk not in latest_vitals and lv is not None:
                            latest_vitals[str(lk)] = lv
                    for dk, dv in (ccda_obj.get("patient_demographics") or {}).items():
                        if dv is not None and str(dk) not in inferred_demographics:
                            inferred_demographics[str(dk)] = dv
                    for n_idx, note in enumerate(ccda_obj.get("narrative_notes") or (), start=1):
                        if isinstance(note, Mapping) and str(note.get("text") or "").strip():
                            note_txt = str(note["text"]).strip()
                            note_title = str(note.get("section_title") or Path(doc.rel_path).name)
                            if str(note.get("category") or "") == "narrative_radiology" or _RADIOLOGY_DOC_TITLE_RE.search(note_title):
                                radiology_texts.append(note_txt)
                            clinical_docs.append(
                                {
                                    "doc_id": f"{doc.doc_id}_note_{n_idx:02d}",
                                    "title": note_title,
                                    "text": note_txt,
                                    "provenance": "CLINICAL_RECORD",
                                    "source_path": doc.rel_path,
                                    "file_type": "ccda",
                                }
                            )
                if doc.text.strip():
                    clinical_docs.append(
                        {
                            "doc_id": doc.doc_id,
                            "title": str(ccda_obj.get("document_title") or Path(doc.rel_path).name),
                            "text": doc.text.strip(),
                            "provenance": "CLINICAL_RECORD",
                            "source_path": doc.rel_path,
                            "file_type": "ccda",
                        }
                    )

            elif doc.file_type == "docx":
                summary["docx_files_parsed"] += 1
                docx_obj = doc.structured_json if isinstance(doc.structured_json, Mapping) else {}
                for w in docx_obj.get("warnings") or ():
                    summary["warnings"].append(str(w))
                if doc.text.strip():
                    clinical_docs.append(
                        {
                            "doc_id": doc.doc_id,
                            "title": Path(doc.rel_path).name,
                            "text": doc.text.strip(),
                            "provenance": "CLINICAL_RECORD",
                            "source_path": doc.rel_path,
                            "file_type": "docx",
                        }
                    )

            elif doc.file_type == "xlsx":
                if analysis_dir_resolved is not None and abs_doc.is_relative_to(analysis_dir_resolved):
                    continue
                summary["xlsx_files_parsed"] += 1
                xlsx_obj = doc.structured_json if isinstance(doc.structured_json, Mapping) else {}
                for w in xlsx_obj.get("warnings") or ():
                    summary["warnings"].append(str(w))
                sheets_meta = xlsx_obj.get("sheets") if isinstance(xlsx_obj.get("sheets"), list) else []
                routed_any_sheet = False
                for s_idx, sheet_info in enumerate(sheets_meta, start=1):
                    if not isinstance(sheet_info, Mapping):
                        continue
                    sname = str(sheet_info.get("name") or f"Sheet{s_idx}")
                    s_rows = sheet_info.get("tabular_rows")
                    s_rendered = str(sheet_info.get("rendered_text") or "")
                    if isinstance(s_rows, list) and s_rows:
                        routed_any_sheet = True
                        t_labs, t_meds, t_docs, t_q, t_warns = _route_tabular_rows(
                            s_rows,
                            doc_id=f"{doc.doc_id}_s{s_idx:02d}",
                            rel_path=f"{doc.rel_path}::{sname}",
                            file_type="xlsx",
                            fallback_text=s_rendered,
                        )
                        raw_labs.extend(t_labs)
                        raw_medications.extend(t_meds)
                        clinical_docs.extend(t_docs)
                        if t_q and not discovered_question:
                            discovered_question = t_q
                        summary["warnings"].extend(t_warns)
                    elif s_rendered.strip():
                        routed_any_sheet = True
                        clinical_docs.append(
                            {
                                "doc_id": f"{doc.doc_id}_s{s_idx:02d}",
                                "title": f"{Path(doc.rel_path).name} ({sname})",
                                "text": s_rendered.strip(),
                                "provenance": "CLINICAL_RECORD",
                                "source_path": f"{doc.rel_path}::{sname}",
                                "file_type": "xlsx",
                            }
                        )
                if not routed_any_sheet and doc.tabular_rows:
                    t_labs, t_meds, t_docs, t_q, t_warns = _route_tabular_document(doc)
                    raw_labs.extend(t_labs)
                    raw_medications.extend(t_meds)
                    clinical_docs.extend(t_docs)
                    if t_q and not discovered_question:
                        discovered_question = t_q
                    summary["warnings"].extend(t_warns)

            elif doc.file_type == "dicom":
                summary["dicom_headers_parsed"] += 1
                dcm_obj = doc.structured_json if isinstance(doc.structured_json, Mapping) else {}
                for w in dcm_obj.get("warnings") or ():
                    summary["warnings"].append(str(w))
                for rec in dcm_obj.get("records") or ():
                    if isinstance(rec, Mapping):
                        dicom_entries.append(dict(rec))

            elif doc.file_type == "json":
                summary["json_files_loaded"] += 1
                obj = doc.structured_json

                # Already routed special JSONs
                if analysis_dir_resolved is not None and abs_doc.is_relative_to(analysis_dir_resolved):
                    continue
                if rel_name_low in {
                    "raw_bam_metrics_neutral.json",
                    "raw_drive_manifest.json",
                    "manifest.json",
                    "analysis_index.json",
                }:
                    continue

                if isinstance(obj, Mapping) and str(obj.get("resourceType") or "") == "Bundle" and isinstance(obj.get("entry"), list):
                    fhir_out = parse_fhir_bundle(obj, source_label=doc.rel_path)
                    fhir_conditions.extend(fhir_out["conditions"])
                    raw_labs.extend(fhir_out["raw_labs"])
                    raw_medications.extend(fhir_out["raw_medications"])
                    clinical_docs.extend(fhir_out["clinical_docs"])
                    allergies.extend(fhir_out.get("allergies") or ())
                    procedures.extend(fhir_out.get("procedures") or ())
                    vitals.extend(fhir_out.get("vitals") or ())
                    radiology_texts.extend(fhir_out.get("radiology_texts") or ())
                    for ngs_item in fhir_out.get("ngs_pdf_metadata") or ():
                        summary["ngs_pdf_metadata_extracted"] += 1
                        ngs_pdf_metadata_list.append(ngs_item)
                    for vit in fhir_out.get("vitals") or ():
                        if isinstance(vit, Mapping):
                            ckey = vit.get("canonical_key")
                            cval = vit.get("canonical_value")
                            if ckey in {"height_cm", "weight_kg", "bmi_kg_m2"} and cval is not None:
                                vdt = str(vit.get("date") or "")
                                if str(ckey) not in latest_vitals or vdt >= latest_vital_dates.get(str(ckey), ""):
                                    latest_vitals[str(ckey)] = cval
                                    latest_vital_dates[str(ckey)] = vdt
                    for dk, dv in (fhir_out.get("patient_demographics") or {}).items():
                        if dv is not None and str(dk) not in inferred_demographics:
                            inferred_demographics[str(dk)] = dv
                elif _is_triangle_case_json(obj, filename=doc.rel_path):
                    tri_norm = _normalize_triangle_json(obj)
                    is_baseline = rel_name_low == "case_baseline.json"
                    if triangle_payload is None or (is_baseline and not triangle_from_baseline):
                        prior_tri = triangle_payload
                        triangle_payload = dict(tri_norm)
                        if prior_tri is not None:
                            for k, v in prior_tri.items():
                                if v in (None, "", [], {}):
                                    continue
                                if k not in triangle_payload or triangle_payload[k] in (None, "", [], {}):
                                    triangle_payload[k] = v
                                elif isinstance(triangle_payload[k], list) and isinstance(v, list):
                                    triangle_payload[k] = [*triangle_payload[k], *v]
                        triangle_from_baseline = is_baseline
                        t_labs, t_meds = _count_triangle_labs_and_meds(triangle_payload)
                        triangle_lab_count = t_labs
                        triangle_med_count = t_meds
                        tri_q = _extract_triangle_question(triangle_payload)
                        if tri_q and not discovered_question:
                            discovered_question = tri_q
                        tri_cid = _extract_triangle_case_id(triangle_payload)
                        if tri_cid:
                            inferred_from_json_id = tri_cid
                    else:
                        # Merge non-empty sections / append list items so additional Triangle JSONs are never lost
                        for k, v in tri_norm.items():
                            if v in (None, "", [], {}):
                                continue
                            if k not in triangle_payload or triangle_payload[k] in (None, "", [], {}):
                                triangle_payload[k] = v
                            elif isinstance(triangle_payload[k], list) and isinstance(v, list):
                                triangle_payload[k] = [*triangle_payload[k], *v]
                        t_labs, t_meds = _count_triangle_labs_and_meds(triangle_payload)
                        triangle_lab_count = t_labs
                        triangle_med_count = t_meds
                else:
                    # Generic JSON clinical artifact
                    if doc.text.strip():
                        clinical_docs.append(
                            {
                                "doc_id": doc.doc_id,
                                "title": Path(doc.rel_path).name,
                                "text": doc.text.strip(),
                                "provenance": "CLINICAL_RECORD",
                                "source_path": doc.rel_path,
                                "file_type": "json",
                            }
                        )

            elif doc.file_type in {"csv", "tsv"}:
                if analysis_dir_resolved is not None and abs_doc.is_relative_to(analysis_dir_resolved):
                    continue
                t_labs, t_meds, t_docs, t_q, t_warns = _route_tabular_document(doc)
                raw_labs.extend(t_labs)
                raw_medications.extend(t_meds)
                clinical_docs.extend(t_docs)
                if t_q and not discovered_question:
                    discovered_question = t_q
                summary["warnings"].extend(t_warns)

            else:
                # TXT / MD notes & question files
                if analysis_dir_resolved is not None and abs_doc.is_relative_to(analysis_dir_resolved):
                    continue
                if rel_name_low == "join.txt":
                    if doc.text.strip():
                        parsed_local_join = parse_join_txt(doc.text)
                        extra_join_secrets = (
                            (parsed_local_join.page_code,) if parsed_local_join.page_code else ()
                        )
                        bundle["join_txt_notes"] = redact_text(
                            doc.text.strip(), extra_secrets=extra_join_secrets
                        )
                    continue
                if rel_name_low in QUESTION_FILENAMES:
                    q_text = doc.text.strip()
                    if q_text:
                        discovered_question = q_text
                    continue
                if doc.text.strip():
                    clinical_docs.append(
                        {
                            "doc_id": doc.doc_id,
                            "title": Path(doc.rel_path).name,
                            "text": doc.text.strip(),
                            "provenance": "CLINICAL_RECORD",
                            "source_path": doc.rel_path,
                            "file_type": doc.file_type,
                        }
                    )

    imaging_timeline, imaging_comparability_hints = build_imaging_timeline_and_comparability(
        dicom_entries
    )
    if imaging_timeline:
        bundle["imaging_timeline"] = imaging_timeline
        summary["imaging_timeline"] = imaging_timeline
        timeline_lines = ["# DICOM Technical Imaging Timeline (Non-PHI Metadata Only)"]
        for entry in imaging_timeline:
            parts = [
                str(entry.get("study_date") or "Unknown Date"),
                str(entry.get("modality") or "UNKNOWN"),
            ]
            if entry.get("body_part_examined"):
                parts.append(str(entry["body_part_examined"]))
            if entry.get("slice_thickness_mm") is not None:
                parts.append(f"slice={entry['slice_thickness_mm']:g} mm")
            if entry.get("contrast_used") is True:
                parts.append(
                    f"contrast={entry['contrast_bolus_agent']}"
                    if entry.get("contrast_bolus_agent")
                    else "contrast=YES"
                )
            elif entry.get("contrast_used") is False:
                parts.append("contrast=NONE")
            if entry.get("study_description"):
                parts.append(str(entry["study_description"]))
            if entry.get("series_description"):
                parts.append(str(entry["series_description"]))
            timeline_lines.append("- " + " | ".join(parts))
        if imaging_comparability_hints:
            timeline_lines.append("\n## Serial Imaging Technical Comparability Notes")
            for hint in imaging_comparability_hints:
                timeline_lines.append(f"- {hint['message']}")
        clinical_docs.append(
            {
                "doc_id": "dicom_imaging_timeline",
                "title": "DICOM Technical Imaging Timeline",
                "text": "\n".join(timeline_lines),
                "provenance": "CLINICAL_RECORD",
                "source_path": "dicom_headers",
                "file_type": "dicom",
            }
        )
    if imaging_comparability_hints:
        bundle["imaging_comparability_hints"] = imaging_comparability_hints
        summary["imaging_comparability_hints"] = imaging_comparability_hints

    if ngs_pdf_metadata_list:
        bundle["ngs_pdf_metadata"] = ngs_pdf_metadata_list
        summary["ngs_pdf_metadata"] = ngs_pdf_metadata_list
    if ccda_records:
        bundle["ccda_records"] = ccda_records
    if allergies:
        bundle["allergies"] = allergies
    if procedures:
        bundle["procedures"] = procedures
    if vitals:
        bundle["vitals"] = vitals
    if radiology_texts:
        bundle["radiology_texts"] = _dedupe_str_list(radiology_texts)
    demo = dict(bundle.get("patient_demographics") or {}) if isinstance(bundle.get("patient_demographics"), Mapping) else {}
    for dk, dv in inferred_demographics.items():
        if dv is not None and dk not in demo:
            demo[dk] = dv
    if latest_vitals:
        summary["vitals_summary"] = dict(latest_vitals)
        if "height_cm" not in demo and isinstance(latest_vitals.get("height_cm"), (int, float)):
            demo["height_cm"] = latest_vitals["height_cm"]
        if "weight_kg" not in demo and isinstance(latest_vitals.get("weight_kg"), (int, float)):
            demo["weight_kg"] = latest_vitals["weight_kg"]
    if demo:
        bundle["patient_demographics"] = demo

    if triangle_payload is not None:
        bundle["triangle_public_json"] = triangle_payload
    if raw_labs:
        bundle["raw_labs"] = raw_labs
    if raw_medications:
        bundle["raw_medications"] = raw_medications
    if clinical_docs:
        bundle["clinical_docs"] = _dedupe_clinical_doc_ids(clinical_docs)
    if fhir_conditions:
        bundle["conditions"] = fhir_conditions
        if not bundle.get("diagnosis_summary"):
            bundle["diagnosis_summary"] = "; ".join(c["text"] for c in fhir_conditions if c.get("text"))

    resolved_case_id = (
        _slugify_case_id(case_id)
        if case_id
        else (inferred_from_json_id or inferred_fallback_id)
    )
    bundle["case_id"] = resolved_case_id

    final_question = (patient_question or "").strip() or (discovered_question or "").strip()
    if final_question:
        bundle["patient_question"] = final_question

    summary["lab_rows_loaded"] = len(raw_labs) + triangle_lab_count
    summary["medications_loaded"] = len(raw_medications) + triangle_med_count
    summary["ocr_applied_files"] = _dedupe_str_list(summary["ocr_applied_files"])
    summary["warnings"] = _dedupe_str_list(summary["warnings"])
    bundle["ingestion_summary"] = dict(summary)

    recommended_policy = (
        parse_policy_mode(policy_mode) if policy_mode is not None else CasePolicyMode.PRIVATE_CASE
    )

    return UniversalIngestResult(
        source_kind=source_kind,
        source_display=source_display,
        inferred_case_id=resolved_case_id,
        recommended_policy_mode=recommended_policy,
        bundle=bundle,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# 6. HTML Parser & Website URL Loader
# ---------------------------------------------------------------------------


class _SafeHtmlExtractor(HTMLParser):
    """Stdlib HTMLParser extracting clean readable text, title, and links without scripts/styles."""

    _IGNORED_TAGS: frozenset[str] = frozenset({"script", "style", "noscript", "svg", "template"})
    _BLOCK_TAGS: frozenset[str] = frozenset(
        {
            "p",
            "div",
            "br",
            "li",
            "tr",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "section",
            "article",
            "header",
            "footer",
            "blockquote",
            "pre",
            "td",
            "th",
            "dt",
            "dd",
        }
    )

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self._ignore_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._IGNORED_TAGS:
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return
        if t == "title":
            self._in_title = True
        if t in self._BLOCK_TAGS:
            self._text_parts.append("\n")
        if t in {"a", "link"}:
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            href = attr_map.get("href", "").strip()
            if href and not href.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
                self.links.append(urljoin(self.base_url, href))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._IGNORED_TAGS and self._ignore_depth > 0:
            self._ignore_depth -= 1
            return
        if self._ignore_depth > 0:
            return
        if t == "title":
            self._in_title = False
        if t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
        else:
            self._text_parts.append(data)

    @property
    def title(self) -> str:
        return " ".join("".join(self._title_parts).split()).strip()

    @property
    def text(self) -> str:
        raw = "".join(self._text_parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        non_empty = [ln for ln in lines if ln]
        return "\n".join(non_empty)


def _same_origin(url_a: str, url_b: str) -> bool:
    pa = urlparse(url_a)
    pb = urlparse(url_b)
    port_a = pa.port or (443 if pa.scheme.lower() == "https" else 80)
    port_b = pb.port or (443 if pb.scheme.lower() == "https" else 80)
    return (
        pa.scheme.lower() == pb.scheme.lower()
        and (pa.hostname or "").lower() == (pb.hostname or "").lower()
        and port_a == port_b
    )


def _is_data_download_link(url: str, *, allow_zip: bool = False) -> bool:
    parsed = urlparse(url)
    path_low = (parsed.path or "").lower().rstrip("/")
    exts = DIRECT_DOWNLOAD_EXTENSIONS if allow_zip else WEB_LINK_DATA_EXTENSIONS
    if any(path_low.endswith(ext) for ext in exts):
        return True
    if path_low.endswith("/json") or path_low.endswith("/csv"):
        return True
    q_params = dict(parse_qsl(parsed.query.lower()))
    if q_params.get("format") in {"json", "csv", "tsv", "txt"}:
        return True
    return False


def _filename_from_response(url: str, content_type: str, content_disposition: str, idx: int = 1) -> str:
    # Check Content-Disposition filename="..."
    if content_disposition:
        m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', content_disposition, re.IGNORECASE)
        if m:
            return _safe_filename(m.group(1), default=f"download_{idx}.dat")

    parsed = urlparse(url)
    path_name = posixpath.basename((parsed.path or "").rstrip("/"))
    ct_main = content_type.split(";", 1)[0].strip().lower()
    inferred_ext = _CONTENT_TYPE_TO_EXT.get(ct_main, "")

    if path_name:
        safe = _safe_filename(path_name, default=f"download_{idx}")
        if Path(safe).suffix.lower() in DIRECT_DOWNLOAD_EXTENSIONS or safe.lower().endswith(".vcf.gz"):
            return safe
        if inferred_ext:
            return f"{safe}{inferred_ext}"
        return safe

    return f"download_{idx}{inferred_ext or '.txt'}"


def _is_html_response(content_type: str, body: bytes, url: str) -> bool:
    ct_main = content_type.split(";", 1)[0].strip().lower()
    if ct_main in {"text/html", "application/xhtml+xml"}:
        return True
    if ct_main in _CONTENT_TYPE_TO_EXT:
        return False
    path_low = (urlparse(url).path or "").lower()
    if any(path_low.endswith(ext) for ext in DIRECT_DOWNLOAD_EXTENSIONS) or path_low.endswith(".vcf.gz"):
        return False
    head = body[:512].lstrip().lower()
    return head.startswith((b"<!doctype html", b"<html", b"<head", b"<body"))


def _infer_case_id_from_url(url: str, *, html_title: str = "") -> str:
    tri_slug = _extract_triangle_slug(url)
    if tri_slug:
        return _slugify_case_id(tri_slug)
    parsed = urlparse(url)
    segments = [seg for seg in (parsed.path or "").split("/") if seg]
    generic_url_stems = GENERIC_FOLDER_NAMES | {
        "index",
        "page",
        "view",
        "download",
        "api",
        "v1",
        "cases",
        "labs",
        "meds",
        "medications",
        "results",
        "notes",
        "report",
        "bundle",
    }
    for seg in reversed(segments):
        stem = seg[:-7] if seg.lower().endswith(".vcf.gz") else Path(seg).stem
        if stem.lower() not in generic_url_stems:
            return _slugify_case_id(stem)
    if segments:
        last = segments[-1]
        stem = last[:-7] if last.lower().endswith(".vcf.gz") else Path(last).stem
        if stem:
            return _slugify_case_id(stem)
    if html_title:
        return _slugify_case_id(html_title)
    return _slugify_case_id((parsed.hostname or "web-case").replace(".", "-"))


def _merge_ingest_results(
    results: Sequence[UniversalIngestResult],
    *,
    source_kind: IngestedSourceKind,
    source_display: str,
    inferred_case_id: str,
    recommended_policy_mode: CasePolicyMode,
    patient_question_override: Optional[str] = None,
    join_txt_notes: Optional[str] = None,
    extra_warnings: Sequence[str] = (),
    staging_dir: Optional[str | Path] = None,
) -> UniversalIngestResult:
    """Merge multiple ``UniversalIngestResult`` objects cleanly into one Stage 1 result."""
    merged_bundle: dict[str, Any] = {"case_id": inferred_case_id}
    merged_summary = _empty_summary()

    raw_labs: list[dict[str, Any]] = []
    raw_medications: list[dict[str, Any]] = []
    clinical_docs: list[dict[str, Any]] = []
    untrusted_web_sources: list[dict[str, Any]] = []
    conditions: list[dict[str, Any]] = []
    ccda_records: list[dict[str, Any]] = []
    allergies: list[dict[str, Any]] = []
    procedures: list[dict[str, Any]] = []
    vitals: list[dict[str, Any]] = []
    dicom_entries: list[dict[str, Any]] = []
    ngs_pdf_metadata_list: list[dict[str, Any]] = []
    radiology_texts: list[str] = []
    merged_vitals_summary: dict[str, Any] = {}
    fallback_vitals_summary: dict[str, Any] = {}
    merged_demographics: dict[str, Any] = {}
    warnings: list[str] = list(extra_warnings)
    discovered_question: Optional[str] = None
    genomics_dirs: list[Path] = []
    seen_genomics_dirs: set[Path] = set()

    for res in results:
        b = res.bundle
        s = res.summary

        for num_key in (
            "files_found",
            "pdfs_extracted",
            "pdfs_needing_ocr",
            "lab_rows_loaded",
            "medications_loaded",
            "vcf_files_found",
            "json_files_loaded",
            "zip_archives_extracted",
            "web_pages_fetched",
            "ccda_files_parsed",
            "docx_files_parsed",
            "xlsx_files_parsed",
            "dicom_headers_parsed",
            "ngs_pdf_metadata_extracted",
            "ccda_problems_loaded",
            "ccda_allergies_loaded",
            "ccda_procedures_loaded",
            "ccda_vitals_loaded",
        ):
            merged_summary[num_key] += int(s.get(num_key, 0) or 0)
        merged_summary["ocr_applied_files"].extend(str(f) for f in (s.get("ocr_applied_files") or ()))
        warnings.extend(str(w) for w in (s.get("warnings") or ()))

        if b.get("patient_question") and not discovered_question:
            discovered_question = str(b["patient_question"]).strip()

        raw_gdir = b.get("genomics_dir")
        if raw_gdir is not None:
            gp = Path(str(raw_gdir))
            if gp.is_dir():
                gp_res = gp.resolve()
                if gp_res not in seen_genomics_dirs:
                    seen_genomics_dirs.add(gp_res)
                    genomics_dirs.append(gp)

        for scalar_key in (
            "clinical_folder",
            "analysis_tables_dir",
            "raw_bam_metrics_neutral",
            "raw_drive_manifest",
            "bio_cache_dir",
            "diagnosis_summary",
        ):
            if b.get(scalar_key) is not None and merged_bundle.get(scalar_key) is None:
                merged_bundle[scalar_key] = b[scalar_key]

        # Merge Triangle public JSON (prefer richer payload, fill missing sections)
        if isinstance(b.get("triangle_public_json"), Mapping):
            incoming_tri = dict(b["triangle_public_json"])
            if "triangle_public_json" not in merged_bundle:
                merged_bundle["triangle_public_json"] = incoming_tri
            else:
                existing_tri = dict(merged_bundle["triangle_public_json"])
                for k, v in incoming_tri.items():
                    if k not in existing_tri or existing_tri[k] in (None, "", [], {}):
                        existing_tri[k] = v
                merged_bundle["triangle_public_json"] = existing_tri

        if isinstance(b.get("raw_labs"), list):
            raw_labs.extend(b["raw_labs"])
        if isinstance(b.get("raw_medications"), list):
            raw_medications.extend(b["raw_medications"])
        if isinstance(b.get("clinical_docs"), list):
            clinical_docs.extend(b["clinical_docs"])
        if isinstance(b.get("untrusted_web_sources"), list):
            untrusted_web_sources.extend(b["untrusted_web_sources"])
        if isinstance(b.get("conditions"), list):
            conditions.extend(b["conditions"])
        if isinstance(b.get("ccda_records"), list):
            ccda_records.extend(b["ccda_records"])
        if isinstance(b.get("allergies"), list):
            allergies.extend(b["allergies"])
        if isinstance(b.get("procedures"), list):
            procedures.extend(b["procedures"])
        if isinstance(b.get("vitals"), list):
            vitals.extend(b["vitals"])
        if isinstance(b.get("imaging_timeline"), list):
            dicom_entries.extend(b["imaging_timeline"])
        if isinstance(b.get("ngs_pdf_metadata"), list):
            ngs_pdf_metadata_list.extend(b["ngs_pdf_metadata"])
        if isinstance(b.get("radiology_texts"), list):
            radiology_texts.extend(str(rt) for rt in b["radiology_texts"] if str(rt).strip())
        if isinstance(s.get("vitals_summary"), Mapping):
            for vk, vv in s["vitals_summary"].items():
                if vv is not None and str(vk) not in fallback_vitals_summary:
                    fallback_vitals_summary[str(vk)] = vv
        if isinstance(b.get("patient_demographics"), Mapping):
            for dk, dv in b["patient_demographics"].items():
                if dv is not None and dk not in merged_demographics:
                    merged_demographics[str(dk)] = dv
        if b.get("join_txt_notes") and not join_txt_notes:
            join_txt_notes = str(b["join_txt_notes"])

    if len(genomics_dirs) == 1:
        merged_bundle["genomics_dir"] = str(genomics_dirs[0])
    elif len(genomics_dirs) > 1:
        from patient_harness.ingest.genomics_archive_adapter import GENOMICS_ARCHIVE_SUFFIXES

        gen_combined = _resolve_staging_dir(staging_dir) / "genomics_combined"
        gen_combined.mkdir(parents=True, exist_ok=True)
        for gdir in genomics_dirs:
            gdir_resolved = gdir.resolve()
            for dirpath, dirnames, filenames in os.walk(gdir):
                dirnames[:] = sorted(d for d in dirnames if d != "__MACOSX" and not d.startswith("."))
                for fname in sorted(filenames):
                    src_f = Path(dirpath) / fname
                    if is_junk_file(src_f):
                        continue
                    if src_f.is_symlink():
                        try:
                            if not src_f.resolve(strict=False).is_relative_to(gdir_resolved) or not src_f.exists():
                                continue
                        except OSError:
                            continue
                    low_f = fname.lower()
                    if any(
                        low_f.endswith(ext) and Path(str(src_f)[: -len(ext)]).is_file()
                        for ext in (".bai", ".crai", ".tbi", ".csi")
                    ):
                        continue
                    if any(low_f.endswith(sfx) for sfx in GENOMICS_ARCHIVE_SUFFIXES):
                        dst_f = _unique_dest_path(gen_combined, fname)
                        shutil.copy2(src_f, dst_f)
                        if low_f.endswith(".bam"):
                            alt_bai = src_f.with_suffix(".bai")
                            if alt_bai.is_file() and (not alt_bai.is_symlink() or alt_bai.resolve(strict=False).is_relative_to(gdir_resolved)):
                                shutil.copy2(alt_bai, dst_f.with_suffix(".bai"))
                        elif low_f.endswith(".cram"):
                            alt_crai = src_f.with_suffix(".crai")
                            if alt_crai.is_file() and (not alt_crai.is_symlink() or alt_crai.resolve(strict=False).is_relative_to(gdir_resolved)):
                                shutil.copy2(alt_crai, dst_f.with_suffix(".crai"))
                        for side_ext in (".bai", ".crai", ".tbi", ".csi", *SIDECAR_EXTENSIONS):
                            sc_src = Path(f"{src_f}{side_ext}")
                            if sc_src.is_file():
                                if sc_src.is_symlink() and not sc_src.resolve(strict=False).is_relative_to(gdir_resolved):
                                    continue
                                shutil.copy2(sc_src, Path(f"{dst_f}{side_ext}"))
        merged_bundle["genomics_dir"] = str(gen_combined)

    if raw_labs:
        merged_bundle["raw_labs"] = raw_labs
    if raw_medications:
        merged_bundle["raw_medications"] = raw_medications
    if clinical_docs:
        merged_bundle["clinical_docs"] = _dedupe_clinical_doc_ids(clinical_docs)
    if untrusted_web_sources:
        merged_bundle["untrusted_web_sources"] = untrusted_web_sources
    if conditions:
        merged_bundle["conditions"] = conditions
    if ccda_records:
        merged_bundle["ccda_records"] = ccda_records
    if allergies:
        merged_bundle["allergies"] = allergies
    if procedures:
        merged_bundle["procedures"] = procedures
    if vitals:
        merged_bundle["vitals"] = vitals
    if dicom_entries:
        merged_tl, merged_hints = build_imaging_timeline_and_comparability(dicom_entries)
        if merged_tl:
            merged_bundle["imaging_timeline"] = merged_tl
            merged_summary["imaging_timeline"] = merged_tl
        if merged_hints:
            merged_bundle["imaging_comparability_hints"] = merged_hints
            merged_summary["imaging_comparability_hints"] = merged_hints
    if ngs_pdf_metadata_list:
        merged_bundle["ngs_pdf_metadata"] = ngs_pdf_metadata_list
        merged_summary["ngs_pdf_metadata"] = ngs_pdf_metadata_list
    if radiology_texts:
        merged_bundle["radiology_texts"] = _dedupe_str_list(radiology_texts)
    merged_vital_dates: dict[str, str] = {}
    for vit in vitals:
        if isinstance(vit, Mapping):
            ckey = vit.get("canonical_key")
            cval = vit.get("canonical_value")
            if ckey and cval is not None:
                vdt = str(vit.get("date") or "")
                sk = str(ckey)
                if sk not in merged_vitals_summary or vdt >= merged_vital_dates.get(sk, ""):
                    merged_vitals_summary[sk] = cval
                    merged_vital_dates[sk] = vdt
    for vk, vv in fallback_vitals_summary.items():
        if vk not in merged_vitals_summary:
            merged_vitals_summary[vk] = vv
    if merged_vitals_summary:
        merged_summary["vitals_summary"] = merged_vitals_summary
    if merged_demographics:
        merged_bundle["patient_demographics"] = merged_demographics

    final_q = (patient_question_override or "").strip() or (discovered_question or "").strip()
    if final_q:
        merged_bundle["patient_question"] = final_q
    if join_txt_notes:
        merged_bundle["join_txt_notes"] = join_txt_notes

    merged_summary["ocr_applied_files"] = _dedupe_str_list(merged_summary["ocr_applied_files"])
    merged_summary["warnings"] = _dedupe_str_list(warnings)
    merged_bundle["ingestion_summary"] = dict(merged_summary)

    return UniversalIngestResult(
        source_kind=source_kind,
        source_display=source_display,
        inferred_case_id=inferred_case_id,
        recommended_policy_mode=recommended_policy_mode,
        bundle=merged_bundle,
        summary=merged_summary,
    )


def load_website_as_bundle(
    url: str,
    *,
    staging_dir: Optional[str | Path] = None,
    page_code: Optional[str] = None,
    api_key: Optional[str] = None,
    case_id: Optional[str] = None,
    patient_question: Optional[str] = None,
    policy_mode: Optional[CasePolicyMode | str] = None,
    transport: Optional[httpx.BaseTransport] = None,
    enable_ocr: bool = False,
    ocr_backend: Optional[Any] = None,
    timeout_s: float = 30.0,
    max_download_bytes: int = MAX_DOWNLOAD_BYTES_DEFAULT,
    max_text_bytes: int = MAX_TEXT_DOWNLOAD_BYTES_DEFAULT,
    max_linked_files: int = MAX_WEB_DATA_LINKS_DEFAULT,
) -> UniversalIngestResult:
    """Fetch a public case website URL, Triangle Open Data page, or direct file URL via GET-only HTTP."""
    no_network = _is_no_network_active()
    validated_url = validate_public_http_url(url, resolve_dns=(transport is None and not no_network))
    if transport is None and no_network:
        raise RuntimeError(
            "NO_NETWORK=1 is set; live website fetching is disabled. "
            "Provide local files or pass an explicit offline httpx.BaseTransport."
        )

    extra_secrets = (api_key,) if api_key else ()
    safe_url = _safe_display_url(validated_url, extra_secrets=extra_secrets)
    resolved_policy = (
        parse_policy_mode(policy_mode) if policy_mode is not None else CasePolicyMode.OPEN_BOARD_CASE
    )
    stage_root = _resolve_staging_dir(staging_dir)
    web_dl_dir = stage_root / "web_downloads"
    web_dl_dir.mkdir(parents=True, exist_ok=True)

    summary = _empty_summary()
    untrusted_web_sources: list[dict[str, Any]] = []
    warnings: list[str] = []
    downloaded_any_file = False
    triangle_api_payload: Optional[dict[str, Any]] = None
    html_title = ""

    # Branch 1: Triangle Health Open Data URL (/opendata/<slug>) or direct Agent Door page URL
    tri_slug = _extract_triangle_slug(validated_url)
    is_direct_agent_door = bool(
        _is_triangle_domain(validated_url)
        and _TRIANGLE_AGENT_DOOR_PAGE_RE.match(urlparse(validated_url).path or "")
    )

    if tri_slug is not None:
        # (a) Optional Agent Door API GET when api_key is provided (strictly *.trianglehealth.com ONLY!)
        if api_key or is_direct_agent_door:
            api_url = (
                validated_url
                if is_direct_agent_door
                else f"https://app.trianglehealth.com/api/research/v1/agent-door/pages/{tri_slug}"
            )
            try:
                api_resp = _safe_http_get(
                    api_url,
                    headers={"Accept": "application/json"},
                    triangle_api_key=api_key,
                    triangle_page_code=page_code,
                    transport=transport,
                    timeout_s=timeout_s,
                    max_bytes=max_download_bytes,
                    max_text_bytes=max_text_bytes,
                )
                summary["web_pages_fetched"] += 1
                if 200 <= api_resp.status_code < 300:
                    parsed_api = json.loads(api_resp.body.decode("utf-8", errors="replace"))
                    if isinstance(parsed_api, Mapping):
                        triangle_api_payload = _normalize_triangle_json(parsed_api)
                        atomic_write_bytes(
                            web_dl_dir / f"{_slugify_case_id(tri_slug)}_agent_door.json",
                            api_resp.body,
                        )
                        downloaded_any_file = True
                    elif is_direct_agent_door:
                        raise RuntimeError(
                            f"Triangle Agent Door API returned non-object JSON for {safe_url}"
                        )
                else:
                    if is_direct_agent_door:
                        raise RuntimeError(
                            f"Failed to fetch Triangle Agent Door page {safe_url}: HTTP {api_resp.status_code}"
                        )
                    warnings.append(
                        f"Triangle Agent Door API returned HTTP {api_resp.status_code} for slug '{tri_slug}'; "
                        "falling back to public page."
                    )
            except UnsafeUrlError:
                raise
            except Exception as exc:
                if is_direct_agent_door:
                    raise RuntimeError(
                        f"Triangle Agent Door API fetch failed for {safe_url}: "
                        f"{redact_text(str(exc), extra_secrets=extra_secrets)[:180]}"
                    ) from exc
                warnings.append(
                    f"Triangle Agent Door API fetch skipped/failed ({redact_text(str(exc), extra_secrets=extra_secrets)[:180]})."
                )

        # (b) Fetch public HTML page (unless URL was strictly an Agent Door API endpoint and succeeded)
        if not is_direct_agent_door:
            page_resp = _safe_http_get(
                validated_url,
                headers={"Accept": "text/html,application/json,*/*"},
                triangle_api_key=None,  # Keep Bearer key scoped strictly to Agent Door API
                triangle_page_code=page_code,
                transport=transport,
                timeout_s=timeout_s,
                max_bytes=max_download_bytes,
                max_text_bytes=max_text_bytes,
            )
            summary["web_pages_fetched"] += 1
            if not (200 <= page_resp.status_code < 300):
                if triangle_api_payload is None:
                    raise RuntimeError(
                        f"Failed to fetch Triangle page {safe_url}: HTTP {page_resp.status_code}"
                    )
                warnings.append(f"Public Triangle HTML page returned HTTP {page_resp.status_code}.")
            else:
                if not _is_html_response(page_resp.content_type, page_resp.body, page_resp.final_url):
                    fname = _filename_from_response(
                        page_resp.final_url,
                        page_resp.content_type,
                        page_resp.content_disposition,
                        idx=1,
                    )
                    atomic_write_bytes(_unique_dest_path(web_dl_dir, fname), page_resp.body)
                    downloaded_any_file = True
                else:
                    html_str = page_resp.body.decode("utf-8", errors="replace")
                    parser = _SafeHtmlExtractor(page_resp.final_url)
                    parser.feed(html_str)
                    html_title = parser.title
                    clean_text = parser.text
                    if clean_text:
                        untrusted_web_sources.append(
                            {
                                "source_id": f"web_{_slugify_case_id(tri_slug)}",
                                "url": _safe_display_url(page_resp.final_url, extra_secrets=extra_secrets),
                                "title": html_title or tri_slug,
                                "raw_text": clean_text,
                                "safe_text": wrap_untrusted_source(
                                    clean_text,
                                    source_label=f"WEB_PAGE:{_safe_display_url(page_resp.final_url, extra_secrets=extra_secrets)}",
                                ),
                                "content_type": page_resp.content_type or "text/html",
                                "is_untrusted": True,
                            }
                        )

        # Discover JSON/CSV download links on the Triangle page (same-origin or *.trianglehealth.com)
                    seen_links: set[str] = set()
                    link_attempts = 0
                    fetched_links = 0
                    for link in parser.links:
                        if link_attempts >= max_linked_files:
                            break
                        if link in seen_links or link == page_resp.final_url:
                            continue
                        seen_links.add(link)
                        if not _is_data_download_link(link, allow_zip=False):
                            continue
                        if not (_same_origin(page_resp.final_url, link) or _is_triangle_domain(link)):
                            continue
                        try:
                            validate_public_http_url(link, resolve_dns=(transport is None and not no_network))
                        except UnsafeUrlError as exc:
                            warnings.append(f"Blocked unsafe link on page: {exc}")
                            continue
                        link_attempts += 1
                        try:
                            dl = _safe_http_get(
                                link,
                                headers={"Accept": "application/json,text/csv,text/plain,*/*"},
                                triangle_api_key=None,
                                triangle_page_code=page_code if _is_triangle_domain(link) else None,
                                transport=transport,
                                timeout_s=timeout_s,
                                max_bytes=max_download_bytes,
                                max_text_bytes=max_text_bytes,
                            )
                            summary["web_pages_fetched"] += 1
                            if 200 <= dl.status_code < 300 and dl.body:
                                fetched_links += 1
                                fname = _filename_from_response(
                                    dl.final_url, dl.content_type, dl.content_disposition, idx=fetched_links + 1
                                )
                                atomic_write_bytes(_unique_dest_path(web_dl_dir, fname), dl.body)
                                downloaded_any_file = True
                        except Exception as exc:
                            warnings.append(
                                f"Skipped linked data file ({redact_text(str(exc), extra_secrets=extra_secrets)[:160]})."
                            )

        resolved_case_id = _slugify_case_id(case_id) if case_id else _slugify_case_id(tri_slug)
        sub_results: list[UniversalIngestResult] = []
        if downloaded_any_file:
            folder_res = load_folder_as_bundle(
                web_dl_dir,
                staging_dir=stage_root / "web_folder_stage",
                case_id=resolved_case_id,
                patient_question=patient_question,
                policy_mode=resolved_policy,
                enable_ocr=enable_ocr,
                ocr_backend=ocr_backend,
            )
            sub_results.append(folder_res)

        merged = _merge_ingest_results(
            sub_results,
            source_kind="website",
            source_display=safe_url,
            inferred_case_id=resolved_case_id,
            recommended_policy_mode=resolved_policy,
            patient_question_override=patient_question,
            extra_warnings=warnings,
            staging_dir=stage_root / "merged_stage",
        )
        if triangle_api_payload is not None:
            if "triangle_public_json" not in merged.bundle:
                merged.bundle["triangle_public_json"] = triangle_api_payload
            else:
                # Prefer Agent Door structured fields when richer, filling any missing sections
                combined_tri = dict(merged.bundle["triangle_public_json"])
                for k, v in triangle_api_payload.items():
                    if v not in (None, "", [], {}) and (
                        k not in combined_tri or combined_tri[k] in (None, "", [], {})
                    ):
                        combined_tri[k] = v
                merged.bundle["triangle_public_json"] = combined_tri
            t_labs, t_meds = _count_triangle_labs_and_meds(merged.bundle["triangle_public_json"])
            if merged.summary["lab_rows_loaded"] == 0 and t_labs > 0:
                merged.summary["lab_rows_loaded"] = t_labs
            if merged.summary["medications_loaded"] == 0 and t_meds > 0:
                merged.summary["medications_loaded"] = t_meds
            if not merged.bundle.get("patient_question"):
                tri_q = _extract_triangle_question(merged.bundle["triangle_public_json"])
                if tri_q:
                    merged.bundle["patient_question"] = tri_q
        if untrusted_web_sources:
            existing_untrusted = list(merged.bundle.get("untrusted_web_sources") or [])
            existing_untrusted.extend(untrusted_web_sources)
            merged.bundle["untrusted_web_sources"] = existing_untrusted
        merged.summary["web_pages_fetched"] += summary["web_pages_fetched"]
        merged.bundle["ingestion_summary"] = dict(merged.summary)
        return merged

    # Branch 2 & 3: Direct File URL OR General Public HTML Page
    resp = _safe_http_get(
        validated_url,
        headers={"Accept": "text/html,application/json,text/csv,text/plain,application/pdf,*/*"},
        triangle_api_key=None,  # Non-Triangle domain: NEVER send Triangle API key
        triangle_page_code=None,
        transport=transport,
        timeout_s=timeout_s,
        max_bytes=max_download_bytes,
        max_text_bytes=max_text_bytes,
    )
    summary["web_pages_fetched"] += 1
    if not (200 <= resp.status_code < 300):
        raise RuntimeError(f"HTTP {resp.status_code} fetching {safe_url}")

    # Branch 2: Direct file URL -> save into staging_dir / "web_downloads" and delegate to load_folder_as_bundle
    if not _is_html_response(resp.content_type, resp.body, resp.final_url):
        fname = _filename_from_response(
            resp.final_url,
            resp.content_type,
            resp.content_disposition,
            idx=1,
        )
        saved_path = web_dl_dir / fname
        atomic_write_bytes(saved_path, resp.body)

        url_inferred_id = _infer_case_id_from_url(resp.final_url)
        folder_res = load_folder_as_bundle(
            web_dl_dir,
            staging_dir=stage_root / "web_folder_stage",
            case_id=case_id,
            patient_question=patient_question,
            policy_mode=resolved_policy,
            enable_ocr=enable_ocr,
            ocr_backend=ocr_backend,
        )
        tri_json_id = (
            _extract_triangle_case_id(folder_res.bundle["triangle_public_json"])
            if isinstance(folder_res.bundle.get("triangle_public_json"), Mapping)
            else None
        )
        inferred_id = _slugify_case_id(case_id) if case_id else (tri_json_id or url_inferred_id)
        folder_res.summary["web_pages_fetched"] = summary["web_pages_fetched"]
        folder_res.bundle["case_id"] = inferred_id
        folder_res.bundle["ingestion_summary"] = dict(folder_res.summary)
        return UniversalIngestResult(
            source_kind="website",
            source_display=safe_url,
            inferred_case_id=inferred_id,
            recommended_policy_mode=resolved_policy,
            bundle=folder_res.bundle,
            summary=folder_res.summary,
        )

    # Branch 3: General public HTML page
    html_str = resp.body.decode("utf-8", errors="replace")
    parser = _SafeHtmlExtractor(resp.final_url)
    parser.feed(html_str)
    html_title = parser.title
    clean_text = parser.text
    safe_final = _safe_display_url(resp.final_url, extra_secrets=extra_secrets)

    if clean_text:
        untrusted_web_sources.append(
            {
                "source_id": f"web_{_infer_case_id_from_url(resp.final_url, html_title=html_title)}",
                "url": safe_final,
                "title": html_title or safe_final,
                "raw_text": clean_text,
                "safe_text": wrap_untrusted_source(clean_text, source_label=f"WEB_PAGE:{safe_final}"),
                "content_type": resp.content_type or "text/html",
                "is_untrusted": True,
            }
        )

    # Discover up to max_linked_files (default 8) same-origin data links
    seen_links: set[str] = set()
    link_attempts = 0
    fetched_links = 0
    for link in parser.links:
        if link_attempts >= max_linked_files:
            break
        if link in seen_links or link == resp.final_url:
            continue
        seen_links.add(link)
        if not _same_origin(resp.final_url, link):
            continue
        if not _is_data_download_link(link, allow_zip=False):
            continue
        try:
            validate_public_http_url(link, resolve_dns=(transport is None and not no_network))
        except UnsafeUrlError as exc:
            warnings.append(f"Blocked unsafe same-origin link: {exc}")
            continue
        link_attempts += 1
        try:
            dl = _safe_http_get(
                link,
                headers={"Accept": "application/json,text/csv,text/plain,application/pdf,*/*"},
                triangle_api_key=None,
                triangle_page_code=None,
                transport=transport,
                timeout_s=timeout_s,
                max_bytes=max_download_bytes,
                max_text_bytes=max_text_bytes,
            )
            summary["web_pages_fetched"] += 1
            if 200 <= dl.status_code < 300 and dl.body:
                fetched_links += 1
                fname = _filename_from_response(
                    dl.final_url, dl.content_type, dl.content_disposition, idx=fetched_links
                )
                atomic_write_bytes(_unique_dest_path(web_dl_dir, fname), dl.body)
                downloaded_any_file = True
        except Exception as exc:
            warnings.append(f"Failed to fetch linked data file: {redact_text(str(exc))[:160]}")

    inferred_id = (
        _slugify_case_id(case_id)
        if case_id
        else _infer_case_id_from_url(resp.final_url, html_title=html_title)
    )
    sub_results = []
    if downloaded_any_file:
        sub_results.append(
            load_folder_as_bundle(
                web_dl_dir,
                staging_dir=stage_root / "web_folder_stage",
                case_id=inferred_id,
                patient_question=patient_question,
                policy_mode=resolved_policy,
                enable_ocr=enable_ocr,
                ocr_backend=ocr_backend,
            )
        )

    merged = _merge_ingest_results(
        sub_results,
        source_kind="website",
        source_display=safe_url,
        inferred_case_id=inferred_id,
        recommended_policy_mode=resolved_policy,
        patient_question_override=patient_question,
        extra_warnings=warnings,
        staging_dir=stage_root / "merged_stage",
    )
    if untrusted_web_sources:
        existing_untrusted = list(merged.bundle.get("untrusted_web_sources") or [])
        existing_untrusted.extend(untrusted_web_sources)
        merged.bundle["untrusted_web_sources"] = existing_untrusted
    merged.summary["web_pages_fetched"] += summary["web_pages_fetched"]
    merged.bundle["ingestion_summary"] = dict(merged.summary)
    return merged


# ---------------------------------------------------------------------------
# 7. join.txt Parser & Loader
# ---------------------------------------------------------------------------


def _clean_extracted_url(raw_url: str) -> str:
    return raw_url.strip().rstrip(".,;:!?)]}'\"`>")


def _is_template_url(url: str) -> bool:
    parsed = urlparse(url)
    target = f"{parsed.path}?{parsed.query}"
    return "{" in target or "}" in target or "<" in target or ">" in target


def _split_multi_value(val: str, *, is_url_field: bool = False) -> list[str]:
    stripped = val.strip()
    if not stripped:
        return []
    if is_url_field:
        parts = [p.strip().strip("'\"") for p in re.split(r"[,;]\s*(?=(?:https?|ftp|file)://)", stripped)]
        return [p for p in parts if p]
    parts = [p.strip().strip("'\"") for p in re.split(r"[,;]\s*", stripped)]
    return [p for p in parts if p]


def parse_join_txt(
    text: str,
    *,
    base_dir: Optional[str | Path] = None,
    base_url: Optional[str] = None,
) -> ParsedJoinTxt:
    """Parse a structured key-value OR prose agent-onboarding ``join.txt`` file safely.

    NEVER executes shell commands. Validates all discovered URLs against SSRF rules
    and only resolves local paths when ``base_dir`` is provided (local ``join.txt``).
    """
    resolved_base_dir = Path(base_dir).expanduser().resolve() if base_dir is not None else None
    case_id: Optional[str] = None
    question: Optional[str] = None
    policy: Optional[str] = None
    page_code: Optional[str] = None
    folders: list[str] = []
    files: list[str] = []
    key_values: dict[str, str] = {}
    ignored_commands: list[str] = []
    rejected_urls: list[str] = []
    warnings: list[str] = []

    raw_url_candidates: list[tuple[str, bool]] = []  # (url, is_explicit_manifest_url)
    in_code_fence = False
    active_list_key: Optional[str] = None

    def _resolve_contained_local_path(raw_item: str, kind_label: str) -> Optional[str]:
        if resolved_base_dir is None:
            warnings.append(f"Ignored local {kind_label} path {raw_item!r} from remote join.txt.")
            return None
        if "\x00" in raw_item:
            warnings.append(f"Rejected unsafe {kind_label} path containing null byte in join.txt.")
            return None
        p = Path(raw_item).expanduser()
        resolved_p = p.resolve() if p.is_absolute() else (resolved_base_dir / p).resolve()
        if not resolved_p.is_relative_to(resolved_base_dir):
            warnings.append(
                f"Rejected escaping local {kind_label} path in join.txt outside base directory: "
                f"{redact_text(raw_item)}"
            )
            return None
        return str(resolved_p)

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            active_list_key = None
            continue

        if not stripped or stripped.startswith("#"):
            if not stripped:
                active_list_key = None
            continue

        # Detect and quarantine shell commands as strictly inert text
        if _SHELL_CMD_LINE_RE.match(stripped):
            if page_code is None:
                pcm_cmd = _PAGE_CODE_PROSE_RE.search(stripped)
                if pcm_cmd:
                    page_code = pcm_cmd.group(1).strip()
            cmd_extra = (page_code,) if page_code else ()
            ignored_commands.append(redact_text(stripped, extra_secrets=cmd_extra)[:200])
            # Still extract any safe public URLs mentioned inside curl/wget docs without executing!
            for m in _URL_EXTRACT_RE.finditer(stripped):
                raw_url_candidates.append((_clean_extracted_url(m.group(0)), False))
            active_list_key = None
            continue

        # Support YAML-style bullet items under a known manifest list key (files:, folders:, urls:)
        if active_list_key and not in_code_fence and re.match(r"^[-*]\s+(.+)$", stripped):
            item_val = re.sub(r"^[-*]\s+", "", stripped).strip().strip("'\"")
            if active_list_key == "folders":
                contained = _resolve_contained_local_path(item_val, "folder")
                if contained is not None:
                    folders.append(contained)
            elif active_list_key == "files":
                contained = _resolve_contained_local_path(item_val, "file")
                if contained is not None:
                    files.append(contained)
            elif active_list_key in {"urls", "data_urls", "agent_door_urls"}:
                resolved_u = urljoin(base_url, item_val) if (base_url and not _SCHEME_PREFIX_RE.match(item_val)) else item_val
                raw_url_candidates.append((_clean_extracted_url(resolved_u), True))
            continue

        active_list_key = None

        # Structured key-value headers (outside code fences)
        kv_match = _KV_LINE_RE.match(stripped) if not in_code_fence else None
        if kv_match:
            raw_key = kv_match.group(1).strip().lower().replace("-", "_")
            raw_val = kv_match.group(2).strip()
            canonical_key = _JOIN_KV_KEY_MAP.get(raw_key)
            if canonical_key is not None:
                if not raw_val:
                    if canonical_key in {"folders", "files", "urls", "data_urls", "agent_door_urls"}:
                        active_list_key = canonical_key
                    continue

                clean_val = raw_val.strip().strip("'\"")
                if canonical_key == "page_code":
                    key_values[raw_key] = "[SET]"
                elif canonical_key in {"urls", "data_urls", "agent_door_urls"}:
                    scrubbed_parts = [
                        _safe_display_url(part) if _SCHEME_PREFIX_RE.match(part) else redact_text(part)
                        for part in _split_multi_value(clean_val, is_url_field=True)
                    ]
                    key_values[raw_key] = ", ".join(scrubbed_parts)
                else:
                    key_values[raw_key] = redact_text(clean_val)

                if canonical_key == "case_id":
                    case_id = _slugify_case_id(clean_val)
                elif canonical_key == "question":
                    question = clean_val
                elif canonical_key == "policy":
                    policy = clean_val.upper()
                elif canonical_key == "page_code":
                    page_code = clean_val
                elif canonical_key == "folders":
                    for part in _split_multi_value(clean_val):
                        contained = _resolve_contained_local_path(part, "folder")
                        if contained is not None:
                            folders.append(contained)
                elif canonical_key == "files":
                    for part in _split_multi_value(clean_val):
                        contained = _resolve_contained_local_path(part, "file")
                        if contained is not None:
                            files.append(contained)
                elif canonical_key in {"urls", "data_urls", "agent_door_urls"}:
                    for part in _split_multi_value(clean_val, is_url_field=True):
                        resolved_u = (
                            urljoin(base_url, part)
                            if (base_url and not _SCHEME_PREFIX_RE.match(part))
                            else part
                        )
                        raw_url_candidates.append((_clean_extracted_url(resolved_u), True))
                continue

        # Prose extraction: URLs, markdown links, page code hints, and local relative paths
        for m in _URL_EXTRACT_RE.finditer(stripped):
            raw_url_candidates.append((_clean_extracted_url(m.group(0)), False))

        for m in _MD_LINK_RE.finditer(stripped):
            target = m.group(1).strip()
            if _SCHEME_PREFIX_RE.match(target):
                raw_url_candidates.append((_clean_extracted_url(target), False))
            elif base_url and not target.startswith("#"):
                raw_url_candidates.append((_clean_extracted_url(urljoin(base_url, target)), False))
            elif resolved_base_dir is not None and not target.startswith("#"):
                cand = (resolved_base_dir / target).resolve()
                if cand.is_relative_to(resolved_base_dir) and cand.exists():
                    if cand.is_dir():
                        folders.append(str(cand))
                    elif cand.is_file() and cand.name.lower() != "join.txt":
                        files.append(str(cand))

        if page_code is None:
            pcm = _PAGE_CODE_PROSE_RE.search(stripped)
            if pcm:
                page_code = pcm.group(1).strip()

        if resolved_base_dir is not None:
            for pm in _LOCAL_PATH_TOKEN_RE.finditer(stripped):
                tok = pm.group(1).strip()
                if "://" in tok or tok.startswith("http"):
                    continue
                cand = (resolved_base_dir / tok).resolve()
                if cand.is_relative_to(resolved_base_dir) and cand.exists():
                    if cand.is_dir():
                        folders.append(str(cand))
                    elif cand.is_file() and cand.name.lower() != "join.txt":
                        files.append(str(cand))

    # Validate & prioritize discovered URLs
    triangle_urls: list[str] = []
    agent_door_urls: list[str] = []
    data_urls: list[str] = []
    other_urls: list[str] = []
    explicit_urls: list[str] = []
    seen_urls: set[str] = set()
    normalized_base_url = base_url.rstrip("/") if base_url else None

    for raw_u, is_explicit in raw_url_candidates:
        if not raw_u:
            continue
        if _is_template_url(raw_u):
            warnings.append(f"Skipped template URL placeholder in join.txt: {_safe_display_url(raw_u)}")
            continue
        try:
            validated = validate_public_http_url(raw_u, resolve_dns=False)
        except UnsafeUrlError as exc:
            rejected_urls.append(_safe_display_url(raw_u))
            warnings.append(f"Rejected unsafe URL in join.txt: {exc}")
            continue

        # Avoid self-loop if join.txt mentions its own URL
        if normalized_base_url and validated.rstrip("/") == normalized_base_url:
            continue
        if posixpath.basename(urlparse(validated).path.rstrip("/")).lower() == "join.txt":
            continue

        if validated in seen_urls:
            if is_explicit and validated not in explicit_urls:
                explicit_urls.append(validated)
            continue
        seen_urls.add(validated)
        if is_explicit:
            explicit_urls.append(validated)

        path_str = urlparse(validated).path or ""
        path_low = path_str.lower()
        if _is_triangle_domain(validated) and _TRIANGLE_OPENDATA_PATH_RE.match(path_str):
            triangle_urls.append(validated)
        elif "/api/research/v1/agent-door/" in path_low or path_low.rstrip("/").endswith(
            "/api/research/v1/agent-door"
        ):
            agent_door_urls.append(validated)
        elif _is_data_download_link(validated, allow_zip=True):
            data_urls.append(validated)
        else:
            other_urls.append(validated)

    prioritized_urls = _dedupe_str_list([*triangle_urls, *agent_door_urls, *data_urls, *other_urls])

    # Infer case_id from first Triangle URL if not explicitly provided
    if case_id is None:
        for tu in [*triangle_urls, *agent_door_urls]:
            slug = _extract_triangle_slug(tu)
            if slug:
                case_id = _slugify_case_id(slug)
                break

    return ParsedJoinTxt(
        raw_text=text,
        case_id=case_id,
        question=question,
        policy=policy,
        page_code=page_code,
        folders=_dedupe_str_list(folders),
        files=_dedupe_str_list(files),
        urls=prioritized_urls,
        explicit_urls=_dedupe_str_list(explicit_urls),
        triangle_urls=_dedupe_str_list(triangle_urls),
        agent_door_urls=_dedupe_str_list(agent_door_urls),
        data_urls=_dedupe_str_list(data_urls),
        key_values=key_values,
        ignored_commands=_dedupe_str_list(ignored_commands),
        rejected_urls=_dedupe_str_list(rejected_urls),
        warnings=_dedupe_str_list(warnings),
    )


def load_join_txt_as_bundle(
    source: str | Path,
    *,
    staging_dir: Optional[str | Path] = None,
    case_id: Optional[str] = None,
    patient_question: Optional[str] = None,
    policy_mode: Optional[CasePolicyMode | str] = None,
    page_code: Optional[str] = None,
    api_key: Optional[str] = None,
    transport: Optional[httpx.BaseTransport] = None,
    min_chars_per_page: Optional[float] = None,
    enable_ocr: bool = False,
    ocr_backend: Optional[Any] = None,
    timeout_s: float = 30.0,
    max_download_bytes: int = MAX_DOWNLOAD_BYTES_DEFAULT,
    max_text_bytes: int = MAX_TEXT_DOWNLOAD_BYTES_DEFAULT,
    max_zip_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES_DEFAULT,
) -> UniversalIngestResult:
    """Load a local OR remote ``join.txt`` onboarding/manifest file into a Stage 1 bundle."""
    raw_src = str(source).strip()
    is_remote = bool(_SCHEME_PREFIX_RE.match(raw_src))
    base_secrets: tuple[str, ...] = tuple(s for s in (api_key, page_code) if s)
    no_network = _is_no_network_active()

    stage_root = _resolve_staging_dir(staging_dir)
    web_pages_fetched = 0

    if is_remote:
        validated_url = validate_public_http_url(raw_src, resolve_dns=(transport is None and not no_network))
        if transport is None and no_network:
            raise RuntimeError(
                "NO_NETWORK=1 is set; live fetching of remote join.txt is disabled. "
                "Provide a local join.txt path or an explicit offline httpx.BaseTransport."
            )
        resp = _safe_http_get(
            validated_url,
            headers={"Accept": "text/plain,text/markdown,*/*"},
            triangle_api_key=api_key if _is_triangle_domain(validated_url) else None,
            triangle_page_code=page_code if _is_triangle_domain(validated_url) else None,
            transport=transport,
            timeout_s=timeout_s,
            max_bytes=max_text_bytes,
            max_text_bytes=max_text_bytes,
        )
        web_pages_fetched += 1
        if not (200 <= resp.status_code < 300):
            raise RuntimeError(
                f"Failed to fetch remote join.txt ({_safe_display_url(validated_url)}): HTTP {resp.status_code}"
            )
        raw_text = resp.body.decode("utf-8", errors="replace")
        parsed = parse_join_txt(raw_text, base_dir=None, base_url=resp.final_url)
        effective_page_code = page_code or parsed.page_code
        extra_secrets: tuple[str, ...] = tuple(
            dict.fromkeys(s for s in (*base_secrets, effective_page_code) if s)
        )
        source_display = _safe_display_url(resp.final_url, extra_secrets=extra_secrets)
        notes_payload = wrap_untrusted_source(
            redact_text(raw_text, extra_secrets=extra_secrets),
            source_label=f"JOIN_TXT:{source_display}",
        )
        fallback_id = _infer_case_id_from_url(resp.final_url)
    else:
        local_path = Path(raw_src).expanduser()
        if not local_path.is_file():
            raise FileNotFoundError(f"join.txt file not found: {_safe_display_path(local_path)}")
        raw_text = local_path.read_text(encoding="utf-8", errors="replace")
        source_display = _safe_display_path(local_path)
        parsed = parse_join_txt(raw_text, base_dir=local_path.parent, base_url=None)
        effective_page_code = page_code or parsed.page_code
        extra_secrets = tuple(
            dict.fromkeys(s for s in (*base_secrets, effective_page_code) if s)
        )
        notes_payload = redact_text(raw_text, extra_secrets=extra_secrets)
        fallback_id = _infer_case_id_from_path(local_path.parent, is_single_file=False)

    effective_question = (patient_question or "").strip() or (parsed.question or "").strip() or None

    # Determine policy mode
    resolved_policy: CasePolicyMode
    if policy_mode is not None:
        resolved_policy = parse_policy_mode(policy_mode)
    elif parsed.policy:
        try:
            resolved_policy = parse_policy_mode(parsed.policy)
        except Exception:
            resolved_policy = CasePolicyMode.OPEN_BOARD_CASE if (is_remote or parsed.urls) else CasePolicyMode.PRIVATE_CASE
    else:
        resolved_policy = CasePolicyMode.OPEN_BOARD_CASE if (is_remote or parsed.urls) else CasePolicyMode.PRIVATE_CASE

    sub_results: list[UniversalIngestResult] = []
    warnings: list[str] = list(parsed.warnings)
    if parsed.ignored_commands:
        warnings.append(
            f"Ignored {len(parsed.ignored_commands)} shell command(s) in join.txt (treated strictly as inert text)."
        )

    # Resolve local folders and files (strictly ONLY for local join.txt!)
    has_local_inputs = False
    if not is_remote:
        for f_idx, fdir in enumerate(parsed.folders, start=1):
            fpath = Path(fdir)
            if fpath.exists():
                has_local_inputs = True
                sub_results.append(
                    load_folder_as_bundle(
                        fpath,
                        staging_dir=stage_root / f"join_folder_{f_idx:02d}",
                        case_id=case_id or parsed.case_id,
                        patient_question=effective_question,
                        policy_mode=resolved_policy,
                        min_chars_per_page=min_chars_per_page,
                        enable_ocr=enable_ocr,
                        ocr_backend=ocr_backend,
                        max_zip_uncompressed_bytes=max_zip_uncompressed_bytes,
                    )
                )
            else:
                warnings.append(f"Referenced folder in join.txt not found: {_safe_display_path(fpath)}")

        existing_files: list[Path] = []
        for fpath_str in parsed.files:
            fp = Path(fpath_str)
            if fp.is_file():
                # Skip files already covered by one of parsed.folders
                if any(fp.resolve().is_relative_to(Path(fd).resolve()) for fd in parsed.folders if Path(fd).is_dir()):
                    continue
                existing_files.append(fp)
            else:
                warnings.append(f"Referenced file in join.txt not found: {_safe_display_path(fp)}")

        if existing_files:
            has_local_inputs = True
            files_stage = stage_root / "join_local_files"
            files_stage.mkdir(parents=True, exist_ok=True)
            for idx, fp in enumerate(existing_files, start=1):
                dst = files_stage / fp.name
                if dst.exists():
                    dst = files_stage / f"{idx:02d}_{fp.name}"
                shutil.copy2(fp, dst)
            sub_results.append(
                load_folder_as_bundle(
                    files_stage,
                    staging_dir=stage_root / "join_files_stage",
                    case_id=case_id or parsed.case_id,
                    patient_question=effective_question,
                    policy_mode=resolved_policy,
                    min_chars_per_page=min_chars_per_page,
                    enable_ocr=enable_ocr,
                    ocr_backend=ocr_backend,
                    max_zip_uncompressed_bytes=max_zip_uncompressed_bytes,
                )
            )

    # Resolve discovered public URLs (skipping duplicate Agent Door URL when matching Triangle /opendata/<slug> is already queued)
    covered_triangle_slugs = {
        slug for u in parsed.triangle_urls if (slug := _extract_triangle_slug(u)) is not None
    }
    effective_slug_for_base = _slugify_case_id(case_id) if case_id else parsed.case_id
    urls_to_fetch: list[str] = []
    for u in parsed.urls:
        if u in parsed.agent_door_urls:
            ad_slug = _extract_triangle_slug(u)
            # If /opendata/<slug> is already being fetched, avoid duplicate Agent Door call
            if ad_slug and ad_slug in covered_triangle_slugs:
                continue
            # Synthesize /pages/{slug} if a bare Triangle agent-door api_base + case_id were given
            if ad_slug is None:
                if (
                    _is_triangle_domain(u)
                    and u.rstrip("/").lower().endswith("/agent-door")
                    and effective_slug_for_base
                    and effective_slug_for_base not in covered_triangle_slugs
                ):
                    synthesized = f"{u.rstrip('/')}/pages/{effective_slug_for_base}"
                    urls_to_fetch.append(synthesized)
                    covered_triangle_slugs.add(effective_slug_for_base)
                continue
        urls_to_fetch.append(u)

    if urls_to_fetch:
        if transport is None and no_network:
            if not has_local_inputs or any(u in parsed.explicit_urls for u in urls_to_fetch):
                raise RuntimeError(
                    "NO_NETWORK=1 is set; cannot fetch remote URL(s) referenced by join.txt. "
                    "Provide local files or pass an explicit offline httpx.BaseTransport."
                )
            warnings.append(
                f"Skipped {len(urls_to_fetch)} prose URL(s) in join.txt due to NO_NETWORK=1 (local records loaded)."
            )
        else:
            if len(urls_to_fetch) > MAX_WEB_DATA_LINKS_DEFAULT:
                warnings.append(
                    f"Capped join.txt URL fetches at {MAX_WEB_DATA_LINKS_DEFAULT} of {len(urls_to_fetch)} URLs."
                )
            for u_idx, target_url in enumerate(urls_to_fetch[:MAX_WEB_DATA_LINKS_DEFAULT], start=1):
                try:
                    auth_kwargs: dict[str, Any] = {}
                    if api_key and _is_triangle_domain(target_url):
                        auth_kwargs["api_key"] = api_key
                    web_res = load_website_as_bundle(
                        target_url,
                        staging_dir=stage_root / f"join_web_{u_idx:02d}",
                        page_code=effective_page_code if _is_triangle_domain(target_url) else None,
                        case_id=case_id or parsed.case_id,
                        patient_question=effective_question,
                        policy_mode=resolved_policy,
                        transport=transport,
                        enable_ocr=enable_ocr,
                        ocr_backend=ocr_backend,
                        timeout_s=timeout_s,
                        max_download_bytes=max_download_bytes,
                        max_text_bytes=max_text_bytes,
                        **auth_kwargs,
                    )
                    sub_results.append(web_res)
                except Exception as exc:
                    warnings.append(
                        f"Failed to fetch URL from join.txt ({_safe_display_url(target_url, extra_secrets=extra_secrets)}): "
                        f"{redact_text(str(exc), extra_secrets=extra_secrets)[:180]}"
                    )

    # Determine final case_id
    sub_inferred_id = next(
        (
            r.inferred_case_id
            for r in sub_results
            if r.inferred_case_id and r.inferred_case_id not in {"patient-case", "join-local-files", "web-downloads"}
        ),
        None,
    )
    resolved_case_id = (
        _slugify_case_id(case_id)
        if case_id
        else (parsed.case_id or sub_inferred_id or fallback_id)
    )

    merged = _merge_ingest_results(
        sub_results,
        source_kind="join_txt",
        source_display=source_display,
        inferred_case_id=resolved_case_id,
        recommended_policy_mode=resolved_policy,
        patient_question_override=effective_question,
        join_txt_notes=notes_payload,
        extra_warnings=warnings,
        staging_dir=stage_root / "merged_stage",
    )
    merged.summary["web_pages_fetched"] += web_pages_fetched
    merged.bundle["ingestion_summary"] = dict(merged.summary)
    return merged


# ---------------------------------------------------------------------------
# 8. Unified Entrypoint for pipeline.py and cli.py
# ---------------------------------------------------------------------------


def load_patient_input(
    source: Optional[str | Path] = None,
    *,
    folder_path: Optional[str | Path] = None,
    source_url: Optional[str] = None,
    join_txt: Optional[str | Path] = None,
    staging_dir: Optional[str | Path] = None,
    case_id: Optional[str] = None,
    patient_question: Optional[str] = None,
    policy_mode: Optional[CasePolicyMode | str] = None,
    page_code: Optional[str] = None,
    api_key: Optional[str] = None,
    transport: Optional[httpx.BaseTransport] = None,
    min_chars_per_page: Optional[float] = None,
    enable_ocr: bool = False,
    ocr_backend: Optional[Any] = None,
    timeout_s: float = 30.0,
    max_download_bytes: int = MAX_DOWNLOAD_BYTES_DEFAULT,
    max_text_bytes: int = MAX_TEXT_DOWNLOAD_BYTES_DEFAULT,
    max_zip_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES_DEFAULT,
) -> UniversalIngestResult:
    """Unified Stage 1 patient input loader for local folders/files, website URLs, and ``join.txt``.

    Accepts either a single auto-detected ``source`` OR explicit ``folder_path``,
    ``source_url``, and/or ``join_txt`` arguments (merging cleanly when multiple are supplied).
    """
    stage_root = _resolve_staging_dir(staging_dir)
    results: list[UniversalIngestResult] = []
    display_parts: list[str] = []
    primary_kind: Optional[IngestedSourceKind] = None
    auth_kwargs: dict[str, Any] = {"api_key": api_key} if api_key is not None else {}

    if source is not None:
        detected = detect_input_source(source)
        if detected == "case_yaml":
            raise ValueError(
                f"Detected case YAML config ({_safe_display_path(Path(source))}); "
                "pass YAML configs directly to run_pipeline() rather than load_patient_input()."
            )
        if detected in {"folder", "single_file"}:
            res = load_folder_as_bundle(
                source,
                staging_dir=stage_root / "source_folder",
                case_id=case_id,
                patient_question=patient_question,
                policy_mode=policy_mode,
                min_chars_per_page=min_chars_per_page,
                enable_ocr=enable_ocr,
                ocr_backend=ocr_backend,
                max_zip_uncompressed_bytes=max_zip_uncompressed_bytes,
            )
            results.append(res)
            display_parts.append(res.source_display)
            primary_kind = primary_kind or res.source_kind
        elif detected == "website":
            res = load_website_as_bundle(
                str(source),
                staging_dir=stage_root / "source_website",
                page_code=page_code,
                case_id=case_id,
                patient_question=patient_question,
                policy_mode=policy_mode,
                transport=transport,
                enable_ocr=enable_ocr,
                ocr_backend=ocr_backend,
                timeout_s=timeout_s,
                max_download_bytes=max_download_bytes,
                max_text_bytes=max_text_bytes,
                **auth_kwargs,
            )
            results.append(res)
            display_parts.append(res.source_display)
            primary_kind = primary_kind or "website"
        elif detected == "join_txt":
            res = load_join_txt_as_bundle(
                source,
                staging_dir=stage_root / "source_join_txt",
                case_id=case_id,
                patient_question=patient_question,
                policy_mode=policy_mode,
                page_code=page_code,
                transport=transport,
                min_chars_per_page=min_chars_per_page,
                enable_ocr=enable_ocr,
                ocr_backend=ocr_backend,
                timeout_s=timeout_s,
                max_download_bytes=max_download_bytes,
                max_text_bytes=max_text_bytes,
                max_zip_uncompressed_bytes=max_zip_uncompressed_bytes,
                **auth_kwargs,
            )
            results.append(res)
            display_parts.append(res.source_display)
            primary_kind = primary_kind or "join_txt"

    if folder_path is not None:
        res = load_folder_as_bundle(
            folder_path,
            staging_dir=stage_root / "explicit_folder",
            case_id=case_id,
            patient_question=patient_question,
            policy_mode=policy_mode,
            min_chars_per_page=min_chars_per_page,
            enable_ocr=enable_ocr,
            ocr_backend=ocr_backend,
            max_zip_uncompressed_bytes=max_zip_uncompressed_bytes,
        )
        results.append(res)
        display_parts.append(res.source_display)
        primary_kind = primary_kind or res.source_kind

    if source_url is not None:
        res = load_website_as_bundle(
            source_url,
            staging_dir=stage_root / "explicit_website",
            page_code=page_code,
            case_id=case_id,
            patient_question=patient_question,
            policy_mode=policy_mode,
            transport=transport,
            enable_ocr=enable_ocr,
            ocr_backend=ocr_backend,
            timeout_s=timeout_s,
            max_download_bytes=max_download_bytes,
            max_text_bytes=max_text_bytes,
            **auth_kwargs,
        )
        results.append(res)
        display_parts.append(res.source_display)
        primary_kind = primary_kind or "website"

    if join_txt is not None:
        res = load_join_txt_as_bundle(
            join_txt,
            staging_dir=stage_root / "explicit_join_txt",
            case_id=case_id,
            patient_question=patient_question,
            policy_mode=policy_mode,
            page_code=page_code,
            transport=transport,
            min_chars_per_page=min_chars_per_page,
            enable_ocr=enable_ocr,
            ocr_backend=ocr_backend,
            timeout_s=timeout_s,
            max_download_bytes=max_download_bytes,
            max_text_bytes=max_text_bytes,
            max_zip_uncompressed_bytes=max_zip_uncompressed_bytes,
            **auth_kwargs,
        )
        results.append(res)
        display_parts.append(res.source_display)
        primary_kind = primary_kind or "join_txt"

    if not results:
        raise ValueError(
            "No patient input provided; supply at least one of source, folder_path, source_url, or join_txt."
        )

    if len(results) > 1:
        deduped_results: list[UniversalIngestResult] = []
        seen_local_sources: set[str] = set()
        for res in results:
            if res.source_kind in {"folder", "single_file"}:
                raw_cf = res.bundle.get("clinical_folder")
                dedupe_key = (
                    f"{res.source_kind}:{Path(str(raw_cf)).resolve()}"
                    if raw_cf
                    else f"{res.source_kind}:{res.source_display}"
                )
                if dedupe_key in seen_local_sources:
                    continue
                seen_local_sources.add(dedupe_key)
            deduped_results.append(res)
        results = deduped_results

    if len(results) == 1:
        return results[0]

    # Combine multiple inputs cleanly
    resolved_case_id = (
        _slugify_case_id(case_id)
        if case_id
        else next((r.inferred_case_id for r in results if r.inferred_case_id), "patient-case")
    )
    if policy_mode is not None:
        resolved_policy = parse_policy_mode(policy_mode)
    elif any(r.recommended_policy_mode == CasePolicyMode.OPEN_BOARD_CASE for r in results):
        resolved_policy = CasePolicyMode.OPEN_BOARD_CASE
    else:
        resolved_policy = CasePolicyMode.PRIVATE_CASE

    return _merge_ingest_results(
        results,
        source_kind=primary_kind or "folder",
        source_display=" + ".join(_dedupe_str_list(display_parts)),
        inferred_case_id=resolved_case_id,
        recommended_policy_mode=resolved_policy,
        patient_question_override=patient_question,
        staging_dir=stage_root / "merged_stage",
    )
