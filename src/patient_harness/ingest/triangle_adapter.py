"""Stage 1 read-only Triangle Health Open Data & Agent Door ingestion adapter.

Enforces strict GET-only OS/client isolation (refusing POST/PUT/PATCH/DELETE with
PermissionError before any network I/O), parses Triangle Open Data public JSON
bundles and nested Agent Door table responses (`obj["table"]["text"]`), traps
HTTP 413 `table_too_large` cleanly without crashing, and splits board commentary
into `DONOR_VERIFIED_UPDATE` vs delimited `THIRD_PARTY_AGENT_COMMENT`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Literal, Mapping, Optional, Sequence
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, Field

from patient_harness.core.io_utils import atomic_write_text
from patient_harness.core.policy import (
    UNTRUSTED_END,
    UNTRUSTED_START,
    assert_triangle_ingest_allowed,
)
from patient_harness.schemas.contracts import CasePolicyMode, CoverageManifest

EXCLUDED_JUNK_FILENAMES: frozenset[str] = frozenset(
    {".ds_store", "thumbs.db", "desktop.ini"}
)

TRIANGLE_PUBLIC_SECTIONS: tuple[str, ...] = (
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
)

DONOR_ROLE_VALUES: frozenset[str] = frozenset(
    {"donor", "patient", "case_owner", "owner", "self", "patient_donor"}
)


def is_junk_filename(name: str) -> bool:
    """Return True for OS metadata junk files such as `.DS_Store`, `Thumbs.db`, `._*`, or `__MACOSX/`."""
    normalized = str(name).replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if any(p == "__MACOSX" for p in parts):
        return True
    base = parts[-1] if parts else normalized
    lower = base.lower()
    return lower in EXCLUDED_JUNK_FILENAMES or base.startswith("._")


def _parse_bool_flag(value: Any) -> bool:
    """Parse booleans strictly so string values like 'false' or '0' never evaluate True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "on"}
    return False


def delimit_third_party_comment(text: str) -> str:
    """Wrap third-party commentary in strict `<<<UNTRUSTED_SOURCE>>>` delimiters."""
    sanitized = (
        text.replace(UNTRUSTED_START, "[ESCAPED_UNTRUSTED_START]")
        .replace(UNTRUSTED_END, "[ESCAPED_UNTRUSTED_END]")
        .replace("<<<UNTRUSTED_SOURCE", "[ESCAPED_UNTRUSTED_START")
        .replace("<<<END_UNTRUSTED_SOURCE", "[ESCAPED_UNTRUSTED_END")
    )
    return f"{UNTRUSTED_START}\n{sanitized}\n{UNTRUSTED_END}"


class BoardCommentRecord(BaseModel):
    """Board update or comment separated by donor vs third-party provenance."""

    comment_id: str
    author: str
    created_at: Optional[str] = None
    provenance: Literal["DONOR_VERIFIED_UPDATE", "THIRD_PARTY_AGENT_COMMENT"]
    raw_text: str
    safe_text: str
    is_untrusted: bool = False


class TableDownloadResult(BaseModel):
    """Result of streaming an Agent Door table endpoint (including trapped HTTP 413)."""

    table_id: str
    status: Literal["downloaded", "server_size_cap_413", "error"]
    text: str = ""
    chunks_fetched: int = Field(default=0, ge=0)
    output_path: Optional[str] = None
    error_code: Optional[str] = None
    raw_fallback_required: bool = False


class TriangleCaseBundle(BaseModel):
    """Structured Stage 1 ingestion output from Triangle Open Data + Agent Door."""

    case_id: str
    patient_question: str = ""
    about: dict[str, Any] = Field(default_factory=dict)
    conditions: list[dict[str, Any]] = Field(default_factory=list)
    medications: list[dict[str, Any]] = Field(default_factory=list)
    genetic_results: list[dict[str, Any]] = Field(default_factory=list)
    documents: list[dict[str, Any]] = Field(default_factory=list)
    timeline: list[dict[str, Any]] = Field(default_factory=list)
    results: list[dict[str, Any]] = Field(default_factory=list)
    dna_files: list[dict[str, Any]] = Field(default_factory=list)
    own_files: list[dict[str, Any]] = Field(default_factory=list)
    donor_updates: list[BoardCommentRecord] = Field(default_factory=list)
    third_party_comments: list[BoardCommentRecord] = Field(default_factory=list)
    downloaded_tables: dict[str, TableDownloadResult] = Field(default_factory=dict)
    tables_413_raw_fallback: list[str] = Field(default_factory=list)
    excluded_junk_files: list[str] = Field(default_factory=list)
    coverage_manifest: CoverageManifest


def _parse_next_offset(next_off: Any) -> Optional[int]:
    if isinstance(next_off, bool) or next_off is None:
        return None
    if isinstance(next_off, int):
        return next_off
    if isinstance(next_off, str):
        cleaned = next_off.strip()
        if cleaned.isdigit():
            return int(cleaned)
    return None


def parse_agent_door_table_payload(
    obj: Mapping[str, Any],
) -> tuple[str, Optional[int], bool]:
    """Parse nested Agent Door table JSON (`obj["table"]["text"]` + `nextOffset`).

    Returns `(text_chunk, next_offset, is_413_error)`.
    """
    err_code = str(obj.get("error") or obj.get("code") or "").lower()
    if "table_too_large" in err_code:
        return "", None, True

    table_obj = obj.get("table")
    if isinstance(table_obj, Mapping):
        raw_text = table_obj.get("text")
        if raw_text is None and isinstance(table_obj.get("rows"), list):
            raw_text = "\n".join(str(r) for r in table_obj["rows"])
        text = "" if raw_text is None else str(raw_text)
        next_off = table_obj.get("nextOffset")
        if next_off is None:
            next_off = table_obj.get("next_offset")
        if next_off is None:
            next_off = obj.get("nextOffset", obj.get("next_offset"))
        parsed_next = _parse_next_offset(next_off)
        return text, parsed_next, False

    if "text" in obj:
        raw_text = obj.get("text")
        text = "" if raw_text is None else str(raw_text)
        next_off = obj.get("nextOffset", obj.get("next_offset"))
        parsed_next = _parse_next_offset(next_off)
        return text, parsed_next, False

    raise ValueError(
        "Unrecognized Agent Door table response payload; expected nested obj['table']['text']"
    )


def classify_board_updates(
    entries: Sequence[Mapping[str, Any]],
    *,
    donor_author_ids: Sequence[str] = (),
) -> tuple[list[BoardCommentRecord], list[BoardCommentRecord]]:
    """Split board comments/updates into `DONOR_VERIFIED_UPDATE` vs `THIRD_PARTY_AGENT_COMMENT`.

    Third-party comments are strictly wrapped in `<<<UNTRUSTED_SOURCE>>>...<<<END_UNTRUSTED_SOURCE>>>`.
    """
    donor_ids_lower = {aid.strip().lower() for aid in donor_author_ids if aid and aid.strip()}
    donor_updates: list[BoardCommentRecord] = []
    third_party_comments: list[BoardCommentRecord] = []

    for idx, entry in enumerate(entries, start=1):
        comment_id = str(
            entry.get("id")
            or entry.get("commentId")
            or entry.get("comment_id")
            or f"board_item_{idx}"
        )
        author = str(
            entry.get("author")
            or entry.get("authorName")
            or entry.get("author_name")
            or entry.get("authorId")
            or entry.get("author_id")
            or "unknown"
        )
        author_id = str(entry.get("authorId") or entry.get("author_id") or "").strip().lower()
        role = str(
            entry.get("authorRole")
            or entry.get("author_role")
            or entry.get("role")
            or entry.get("type")
            or ""
        ).strip().lower()
        explicit_donor_flag = any(
            _parse_bool_flag(entry.get(key))
            for key in (
                "isDonor",
                "is_donor",
                "isCaseOwner",
                "is_case_owner",
                "donorVerified",
                "donor_verified",
            )
        )
        raw_text = str(
            entry.get("text")
            or entry.get("body")
            or entry.get("content")
            or entry.get("comment")
            or ""
        )
        created_at_val = (
            entry.get("createdAt")
            or entry.get("created_at")
            or entry.get("date")
            or entry.get("timestamp")
        )
        created_at = str(created_at_val) if created_at_val is not None else None

        donor_id_match = (
            (author_id in donor_ids_lower)
            if author_id
            else (author.strip().lower() in donor_ids_lower)
        )
        is_donor = (
            explicit_donor_flag
            or role in DONOR_ROLE_VALUES
            or donor_id_match
            or str(entry.get("provenance") or "").upper() == "DONOR_VERIFIED_UPDATE"
        )

        if is_donor:
            donor_updates.append(
                BoardCommentRecord(
                    comment_id=comment_id,
                    author=author,
                    created_at=created_at,
                    provenance="DONOR_VERIFIED_UPDATE",
                    raw_text=raw_text,
                    safe_text=raw_text,
                    is_untrusted=False,
                )
            )
        else:
            third_party_comments.append(
                BoardCommentRecord(
                    comment_id=comment_id,
                    author=author,
                    created_at=created_at,
                    provenance="THIRD_PARTY_AGENT_COMMENT",
                    raw_text=raw_text,
                    safe_text=delimit_third_party_comment(raw_text),
                    is_untrusted=True,
                )
            )

    return donor_updates, third_party_comments


class TriangleReadOnlyClient:
    """Strictly GET-only HTTP client for Stage 0-1 Triangle Open Data & Agent Door ingestion.

    Refuses any mutating HTTP verb (`POST`, `PUT`, `PATCH`, `DELETE`, or any non-`GET`
    verb) with `PermissionError` before any network I/O is attempted.
    """

    def __init__(
        self,
        *,
        base_url: str = "https://www.trianglehealth.com",
        api_key: Optional[str] = None,
        policy_mode: CasePolicyMode | str = CasePolicyMode.OPEN_BOARD_CASE,
        timeout: float = 30.0,
        min_interval_sec: float = 0.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        assert_triangle_ingest_allowed(policy_mode)
        self.base_url = base_url.rstrip("/")
        self.policy_mode = (
            policy_mode
            if isinstance(policy_mode, CasePolicyMode)
            else CasePolicyMode(policy_mode)
        )
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._last_request_monotonic: float = 0.0
        self._has_custom_transport: bool = transport is not None

        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "second-look/0.1 (GET-only)",
        }
        self._api_key: Optional[str] = api_key if api_key else None
        if self._api_key and urlparse(self.base_url).scheme.lower() != "https":
            raise ValueError(
                "TriangleReadOnlyClient refuses to attach api_key over non-HTTPS base_url"
            )

        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )

    def __enter__(self) -> "TriangleReadOnlyClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    @staticmethod
    def _enforce_get_only(method: str) -> None:
        verb = str(method).strip().upper()
        if verb != "GET":
            raise PermissionError(
                f"TriangleReadOnlyClient is strictly GET-only; HTTP {verb} is forbidden before network I/O"
            )

    def _pace(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_monotonic
        if self._last_request_monotonic > 0.0 and elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_request_monotonic = time.monotonic()

    def request(
        self,
        method: str,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        max_redirects: int = 5,
    ) -> httpx.Response:
        """Dispatch an HTTP request ONLY if `method == 'GET'`; otherwise raise PermissionError."""
        from patient_harness.ingest.universal_loader import validate_public_http_url

        self._enforce_get_only(method)
        no_network = os.environ.get("NO_NETWORK", "").strip().lower() in {"1", "true", "yes"}
        if not self._has_custom_transport and no_network:
            raise RuntimeError(
                f"NO_NETWORK=1 active: refusing live Triangle HTTP GET to {url!r}"
            )
        resolve_dns = not self._has_custom_transport and not no_network
        current_url = urljoin(f"{self.base_url}/", url) if "://" not in url else url
        current_params = params
        base_parsed = urlparse(self.base_url)
        base_origin = (base_parsed.scheme.lower(), (base_parsed.hostname or "").lower(), base_parsed.port)
        for _hop in range(max_redirects + 1):
            cur_parsed = urlparse(current_url)
            cur_origin = (cur_parsed.scheme.lower(), (cur_parsed.hostname or "").lower(), cur_parsed.port)
            req_headers = dict(headers or {})
            if (
                self._api_key
                and cur_origin == base_origin
                and cur_parsed.scheme.lower() == "https"
                and not any(k.lower() == "authorization" for k in req_headers)
            ):
                req_headers["Authorization"] = f"Bearer {self._api_key}"
            elif cur_origin != base_origin or cur_parsed.scheme.lower() != "https":
                # Never forward Authorization off-origin or over plaintext HTTP
                req_headers = {k: v for k, v in req_headers.items() if k.lower() != "authorization"}
            self._pace()
            resp = self._client.request("GET", current_url, params=current_params, headers=req_headers)
            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("location")
                if not location:
                    return resp
                next_url = urljoin(str(resp.request.url), location.strip())
                current_url = validate_public_http_url(next_url, resolve_dns=resolve_dns)
                current_params = None
                continue
            return resp
        raise ValueError(f"Exceeded maximum redirects ({max_redirects}) fetching {url!r}")

    def get(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> httpx.Response:
        """Execute a read-only HTTP GET request."""
        return self.request("GET", url, params=params, headers=headers)

    def post(self, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
        raise PermissionError(
            f"TriangleReadOnlyClient is strictly GET-only; HTTP POST to {url!r} is forbidden"
        )

    def put(self, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
        raise PermissionError(
            f"TriangleReadOnlyClient is strictly GET-only; HTTP PUT to {url!r} is forbidden"
        )

    def patch(self, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
        raise PermissionError(
            f"TriangleReadOnlyClient is strictly GET-only; HTTP PATCH to {url!r} is forbidden"
        )

    def delete(self, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
        raise PermissionError(
            f"TriangleReadOnlyClient is strictly GET-only; HTTP DELETE to {url!r} is forbidden"
        )

    def get_json(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Fetch a JSON object via GET and validate HTTP 2xx."""
        resp = self.get(url, params=params)
        resp.raise_for_status()
        parsed = resp.json()
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
        return parsed

    def fetch_agent_door_table(
        self,
        table_id: str,
        endpoint_url: str,
        *,
        output_path: Optional[Path | str] = None,
        page_limit: Optional[int] = None,
        max_chunks: int = 500,
    ) -> TableDownloadResult:
        """Stream a paginated Agent Door table (`obj['table']['text']`), trapping HTTP 413 cleanly.

        When `output_path` is provided and download succeeds, writes via atomic `*.part` + `os.replace()`.
        """
        chunks: list[str] = []
        offset: Optional[int] = 0
        seen_offsets: set[int] = set()
        chunks_fetched = 0

        while offset is not None and chunks_fetched < max_chunks:
            if offset in seen_offsets:
                break
            seen_offsets.add(offset)
            params: dict[str, Any] = {"offset": offset}
            if page_limit is not None:
                params["limit"] = page_limit

            resp = self.get(endpoint_url, params=params)
            if resp.status_code == 413:
                error_code = "table_too_large"
                try:
                    body = resp.json()
                    if isinstance(body, dict):
                        error_code = str(body.get("error") or body.get("code") or error_code)
                except (ValueError, TypeError):
                    pass
                return TableDownloadResult(
                    table_id=table_id,
                    status="server_size_cap_413",
                    text="",
                    chunks_fetched=chunks_fetched,
                    output_path=None,
                    error_code=error_code,
                    raw_fallback_required=True,
                )

            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise ValueError(
                    f"Expected JSON dict for table '{table_id}', got {type(payload).__name__}"
                )
            text_chunk, next_offset, is_413 = parse_agent_door_table_payload(payload)
            if is_413:
                return TableDownloadResult(
                    table_id=table_id,
                    status="server_size_cap_413",
                    text="",
                    chunks_fetched=chunks_fetched,
                    output_path=None,
                    error_code="table_too_large",
                    raw_fallback_required=True,
                )

            if text_chunk:
                chunks.append(text_chunk)
            chunks_fetched += 1
            if next_offset is None or next_offset <= offset:
                break
            offset = next_offset

        full_text = "".join(chunks)
        written_path: Optional[str] = None
        if output_path is not None:
            saved = atomic_write_text(output_path, full_text)
            written_path = str(saved)

        return TableDownloadResult(
            table_id=table_id,
            status="downloaded",
            text=full_text,
            chunks_fetched=chunks_fetched,
            output_path=written_path,
            error_code=None,
            raw_fallback_required=False,
        )

    def fetch_all_tables(
        self,
        table_endpoints: Mapping[str, str],
        *,
        output_dir: Optional[Path | str] = None,
        page_limit: Optional[int] = None,
    ) -> tuple[dict[str, TableDownloadResult], list[str]]:
        """Download multiple Agent Door tables, trapping HTTP 413 tables into raw fallback list."""
        results: dict[str, TableDownloadResult] = {}
        tables_413: list[str] = []
        out_root = Path(output_dir).resolve() if output_dir is not None else None

        for table_id, url in table_endpoints.items():
            if out_root is not None:
                tid_str = str(table_id).strip()
                if (
                    not tid_str
                    or "\x00" in tid_str
                    or "/" in tid_str
                    or "\\" in tid_str
                    or tid_str in {".", ".."}
                    or ".." in tid_str
                ):
                    raise ValueError(f"Unsafe table_id rejected for file output: {table_id!r}")
                target: Optional[Path] = (out_root / f"{tid_str}.txt").resolve()
                if not target.is_relative_to(out_root) or target.parent != out_root:
                    raise ValueError(f"Path traversal rejected for table_id {table_id!r}")
            else:
                target = None
            res = self.fetch_agent_door_table(
                table_id=table_id,
                endpoint_url=url,
                output_path=target,
                page_limit=page_limit,
            )
            results[table_id] = res
            if res.status == "server_size_cap_413":
                tables_413.append(table_id)

        return results, tables_413


def _as_dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    out: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, Mapping):
            out.append(dict(item))
        elif item is not None:
            out.append({"value": item})
    return out


def _filter_file_entries(
    entries: list[dict[str, Any]],
    excluded_sink: list[str],
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for entry in entries:
        fname = str(
            entry.get("name")
            or entry.get("filename")
            or entry.get("fileName")
            or entry.get("path")
            or ""
        )
        if fname and is_junk_filename(fname):
            excluded_sink.append(fname)
            continue
        kept.append(entry)
    return kept


def parse_triangle_public_json(
    payload: Mapping[str, Any],
    *,
    case_id: Optional[str] = None,
    board_comments: Sequence[Mapping[str, Any]] = (),
    donor_author_ids: Sequence[str] = (),
    table_results: Optional[Mapping[str, TableDownloadResult]] = None,
    captured_at_utc: Optional[datetime] = None,
) -> TriangleCaseBundle:
    """Parse a Triangle Open Data public JSON payload into a validated `TriangleCaseBundle`.

    Supports all 10 public JSON sections (`about`, `question`, `conditions`, `medications`,
    `geneticResults`, `documents`, `timeline`, `results`, `dnaFiles`, `ownFiles`), excludes
    `.DS_Store`/`Thumbs.db`, separates donor vs third-party comments, and builds a validated
    `CoverageManifest` with trapped HTTP 413 tables mapped to raw archive fallback.
    """
    about = dict(payload.get("about") or {}) if isinstance(payload.get("about"), Mapping) else {}
    resolved_case_id = (
        case_id
        or str(payload.get("slug") or payload.get("caseId") or payload.get("case_id") or about.get("slug") or "")
        or "unknown-triangle-case"
    )

    raw_question = payload.get("question")
    if isinstance(raw_question, Mapping):
        patient_question = str(
            raw_question.get("text")
            or raw_question.get("question")
            or raw_question.get("title")
            or ""
        )
    elif raw_question is not None:
        patient_question = str(raw_question)
    else:
        patient_question = ""

    conditions = _as_dict_list(payload.get("conditions"))
    medications = _as_dict_list(payload.get("medications"))
    genetic_results = _as_dict_list(payload.get("geneticResults"))
    documents = _as_dict_list(payload.get("documents"))
    timeline = _as_dict_list(payload.get("timeline"))
    results = _as_dict_list(payload.get("results"))

    excluded_junk: list[str] = []
    dna_files = _filter_file_entries(_as_dict_list(payload.get("dnaFiles")), excluded_junk)
    own_files = _filter_file_entries(_as_dict_list(payload.get("ownFiles")), excluded_junk)

    # Combine inline comments/updates from payload with any live board comments passed in
    combined_comments: list[Mapping[str, Any]] = []
    for key in ("comments", "updates", "boardComments", "boardUpdates"):
        val = payload.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, Mapping):
                    combined_comments.append(item)
    combined_comments.extend(board_comments)

    donor_updates, third_party_comments = classify_board_updates(
        combined_comments,
        donor_author_ids=donor_author_ids,
    )

    # Document accounting (note broken ?file=later#download exports recorded cleanly)
    docs_total = len(documents)
    docs_extracted = 0
    fallback_mappings: dict[str, str] = {}
    unread_items: list[str] = []

    for idx, doc in enumerate(documents, start=1):
        doc_id = str(doc.get("id") or doc.get("title") or doc.get("name") or f"doc_{idx}")
        url = str(doc.get("url") or doc.get("downloadUrl") or "")
        text_body = str(doc.get("text") or doc.get("content") or doc.get("summary") or "")
        if "?file=later#download" in url and not text_body.strip():
            fallback_mappings[doc_id] = "broken_pdf_export_link_fallback"
            unread_items.append(f"document:{doc_id}:broken_export_link")
        elif not text_body.strip():
            fallback_mappings[doc_id] = (
                "unfetched_external_link_no_inline_text" if url.strip() else "empty_document_text"
            )
            unread_items.append(
                f"document:{doc_id}:{'unfetched_link' if url.strip() else 'empty_text'}"
            )
        else:
            docs_extracted += 1

    # Table accounting including HTTP 413 raw fallback tracking
    downloaded_tables = dict(table_results or {})
    tables_total = len(downloaded_tables)
    tables_downloaded = 0
    tables_413: list[str] = []
    for tid, tres in downloaded_tables.items():
        if tres.status == "downloaded":
            tables_downloaded += 1
        elif tres.status == "server_size_cap_413":
            tables_413.append(tid)
            fallback_mappings[tid] = "server_size_cap_413:raw_archive_fallback"
            unread_items.append(f"table_413:{tid}")
        else:
            unread_items.append(f"table_error:{tid}")

    # Modalities audit
    modalities_present: list[str] = []
    modalities_absent: list[str] = []
    modality_checks = [
        ("clinical_documents", bool(documents)),
        ("lab_results", bool(results)),
        ("medications", bool(medications)),
        ("genetic_results", bool(genetic_results)),
        ("raw_dna_rna_archives", bool(dna_files)),
        ("patient_own_files", bool(own_files)),
        ("agent_door_tables", tables_total > 0),
        ("donor_board_updates", bool(donor_updates)),
    ]
    for mod_name, present in modality_checks:
        if present:
            modalities_present.append(mod_name)
        else:
            modalities_absent.append(mod_name)

    manifest = CoverageManifest(
        case_id=resolved_case_id,
        captured_at_utc=captured_at_utc or datetime.now(timezone.utc),
        docs_total=docs_total,
        docs_extracted=docs_extracted,
        docs_ocr_fallback=0,
        tables_total=tables_total,
        tables_downloaded=tables_downloaded,
        tables_413_capped=tables_413,
        raw_archives_md5_verified={
            str(f.get("name") or f.get("filename") or f"dna_file_{i}"): "UNCHECKED"
            for i, f in enumerate(dna_files, start=1)
        },
        fallback_mappings=fallback_mappings,
        modalities_present=modalities_present,
        modalities_absent=modalities_absent,
        unread_items=unread_items,
    )

    return TriangleCaseBundle(
        case_id=resolved_case_id,
        patient_question=patient_question,
        about=about,
        conditions=conditions,
        medications=medications,
        genetic_results=genetic_results,
        documents=documents,
        timeline=timeline,
        results=results,
        dna_files=dna_files,
        own_files=own_files,
        donor_updates=donor_updates,
        third_party_comments=third_party_comments,
        downloaded_tables=downloaded_tables,
        tables_413_raw_fallback=list(tables_413),
        excluded_junk_files=excluded_junk,
        coverage_manifest=manifest,
    )


def load_triangle_public_json_file(
    json_path: Path | str,
    *,
    case_id: Optional[str] = None,
    board_comments: Sequence[Mapping[str, Any]] = (),
    donor_author_ids: Sequence[str] = (),
    table_results: Optional[Mapping[str, TableDownloadResult]] = None,
) -> TriangleCaseBundle:
    """Load and parse a saved local Triangle Open Data public JSON file."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {json_path}, got {type(raw).__name__}")
    return parse_triangle_public_json(
        raw,
        case_id=case_id,
        board_comments=board_comments,
        donor_author_ids=donor_author_ids,
        table_results=table_results,
    )
