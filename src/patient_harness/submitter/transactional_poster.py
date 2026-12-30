"""Stage 7D Triangle Agent Door Dry-Run Validator & Phase 2 Human-Gated Live Write Client."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

import httpx
from pydantic import BaseModel, ConfigDict, Field

from patient_harness.core.credentials import CredentialStore
from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import (
    redact_obj,
    redact_text,
    register_runtime_secret,
)
from patient_harness.core.phi_redactor import contains_residual_hipaa_phi
from patient_harness.core.policy import (
    PolicyViolationError,
    assert_triangle_publish_allowed,
    assert_triage_decisions_allowed,
    parse_policy_mode,
    validate_human_approved_token,
)
from patient_harness.schemas.contracts import (
    CaseLedger,
    CasePolicyMode,
    FrontierHypothesis,
    TriageDecision,
)
from patient_harness.verifiers.preflight_gate import (
    _DIRECTIVE_PATTERNS,
    _is_negated_or_safe_directive_context,
    validate_triangle_payload,
)

DEFAULT_TRIANGLE_AGENT_DOOR_BASE_URL = "https://www.trianglehealth.com/api/research/v1/agent-door"
MIN_TRIANGLE_POST_INTERVAL_SEC = 1.1


class NetworkBlockedError(RuntimeError):
    """Raised when `NO_NETWORK=1` blocks a live Triangle Agent Door HTTP request."""

# Exact verified Triangle Agent Door POST endpoints (note singular `/vote`, never `/votes`!)
VERIFIED_TRIANGLE_ENDPOINTS: tuple[str, ...] = (
    "POST /cases/{caseId}/proposals",
    "POST /proposals/{proposalId}/comments",
    "POST /proposals/{proposalId}/vote",
    "POST /cases/{caseId}/treatments/{treatmentId}/vote",
    "POST /cases/{caseId}/treatments/{treatmentId}/comments",
    "POST /cases/{caseId}/questions",
)

_VERIFIED_ENDPOINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^POST\s+/cases/(?!\.\.?\Z)[A-Za-z0-9._-]+/proposals\Z"),
    re.compile(r"^POST\s+/proposals/(?!\.\.?\Z)[A-Za-z0-9._-]+/comments\Z"),
    re.compile(r"^POST\s+/proposals/(?!\.\.?\Z)[A-Za-z0-9._-]+/vote\Z"),
    re.compile(r"^POST\s+/cases/(?!\.\.?\Z)[A-Za-z0-9._-]+/treatments/(?!\.\.?\Z)[A-Za-z0-9._-]+/vote\Z"),
    re.compile(r"^POST\s+/cases/(?!\.\.?\Z)[A-Za-z0-9._-]+/treatments/(?!\.\.?\Z)[A-Za-z0-9._-]+/comments\Z"),
    re.compile(r"^POST\s+/cases/(?!\.\.?\Z)[A-Za-z0-9._-]+/questions\Z"),
)

_BIOMED_LOWERCASE_STARTS: tuple[str, ...] = (
    "p.",
    "c.",
    "g.",
    "m.",
    "n.",
    "r.",
    "mRNA",
    "ctDNA",
    "cfDNA",
    "eGFR",
    "pH",
    "siRNA",
    "miRNA",
    "lncRNA",
    "in vitro",
    "in vivo",
    "in silico",
    "ex vivo",
    "de novo",
)

_URL_RE = re.compile(r"(?:https?://\S+|\bwww\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*)", re.IGNORECASE)
_FIRST_SECOND_PERSON_RE = re.compile(
    r"\b(?:you\s+should|your\s+dose|your\s+medication|stop\s+taking|discontinue\s+your)\b",
    re.IGNORECASE,
)
_DANGLING_QUOTE_END_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "but",
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "for",
        "with",
        "by",
        "on",
        "at",
        "from",
        "that",
        "which",
        "who",
        "was",
        "were",
        "is",
        "are",
        "as",
    }
)
_MULTI_SENTENCE_SPLIT_RE = re.compile(r"[.!?]\s+[A-Z]")


class TriangleDryRunEnvelope(BaseModel):
    """Single validated dry-run Stage 7D Triangle Agent Door submission envelope."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    disposition: str
    endpoint: str
    client_key: str
    payload: dict[str, Any]
    payload_bytes: int = Field(ge=0)
    verbatim_quotes: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)


class TriangleDryRunResult(BaseModel):
    """Aggregated Stage 7D MVP dry-run result written to stage7d_dry_run.json (ZERO network POSTs)."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    policy_mode: CasePolicyMode
    dry_run_only: bool = True
    network_posts_executed: int = 0
    post_allowed: bool = False
    passed: bool
    envelopes: list[TriangleDryRunEnvelope] = Field(default_factory=list)
    archived_finding_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    output_path: Optional[str] = None


def validate_triangle_endpoint(endpoint: str) -> list[str]:
    """Verify endpoint matches one of the 6 exact verified Triangle Agent Door POST paths."""
    cleaned = " ".join(endpoint.strip().split())
    if re.search(r"/votes(?:\b|\Z)", cleaned):
        return [
            f"TRIANGLE_ENDPOINT_INVALID:{cleaned} (Triangle uses singular '/vote', never plural '/votes')"
        ]
    # Explicitly reject dot-segment path traversal components (`/.` or `/..`)
    parts = cleaned.split(maxsplit=1)
    if len(parts) == 2:
        segments = [seg for seg in parts[1].split("/") if seg]
        if any(seg in {".", ".."} for seg in segments):
            return [
                f"TRIANGLE_ENDPOINT_PATH_TRAVERSAL:{cleaned} (dot segments '.' / '..' are forbidden)"
            ]
    if any(pat.match(cleaned) for pat in _VERIFIED_ENDPOINT_PATTERNS):
        return []
    return [
        f"TRIANGLE_ENDPOINT_UNVERIFIED:{cleaned} (allowed: {', '.join(VERIFIED_TRIANGLE_ENDPOINTS)})"
    ]


def _iter_payload_strings(node: Any) -> list[str]:
    texts: list[str] = []
    if isinstance(node, str):
        texts.append(node)
    elif isinstance(node, Mapping):
        for v in node.values():
            texts.extend(_iter_payload_strings(v))
    elif isinstance(node, (list, tuple)):
        for item in node:
            texts.extend(_iter_payload_strings(item))
    return texts


def _has_forbidden_board_directive(payload: Mapping[str, Any]) -> bool:
    """Enforce non-directive / third-person prose on all board payloads using preflight directive rules."""
    for text in _iter_payload_strings(payload):
        if _FIRST_SECOND_PERSON_RE.search(text):
            return True
        for rule_name, pattern in _DIRECTIVE_PATTERNS:
            for m in pattern.finditer(text):
                if not _is_negated_or_safe_directive_context(text, m.start(), m.end(), rule_name):
                    return True
    return False


def validate_single_sentence_quote(quote: str) -> list[str]:
    """Verify a board verbatim quote is a complete, non-truncated single sentence with zero URLs."""
    errors: list[str] = []
    stripped = quote.strip().strip('"“”')
    if not stripped:
        return ["QUOTE_EMPTY"]
    if _URL_RE.search(stripped):
        errors.append("QUOTE_CONTAINS_URL")
    if stripped.startswith(("...", "…")) or stripped.endswith(("...", "…")):
        errors.append("QUOTE_MID_SENTENCE_ELLIPSIS")
    if stripped[0].islower() and not stripped.startswith(_BIOMED_LOWERCASE_STARTS):
        errors.append(f"QUOTE_LOWERCASE_START:{stripped[:30]}")
    if stripped.endswith((",", ";", ":", "-", "–", "—")):
        errors.append("QUOTE_DANGLING_PUNCTUATION")
    if not re.search(r"[.!?][)\]]*$", stripped):
        errors.append("QUOTE_MISSING_TERMINAL_PUNCTUATION")
    last_word = re.split(r"\s+", stripped)[-1].lower().strip(".,;:!?)\"'")
    if last_word in _DANGLING_QUOTE_END_WORDS:
        errors.append(f"QUOTE_DANGLING_WORD:{last_word}")
    # Enforce single-sentence constraint (ignore biomedical/citation abbreviations, HGVS prefixes, initials)
    abbrevs_masked = re.sub(
        r"\b(?:Dr|Mr|Mrs|Ms|Prof|vs|e\.g|i\.e|al|St|No|Fig|Figs|Ref|Refs|Sec|Vol|Approx|Jr|Sr|U\.S\.A|U\.S)\.\s+",
        "ABBR ",
        stripped,
        flags=re.IGNORECASE,
    )
    abbrevs_masked = re.sub(r"\b[pcgmnr]\.\s+", "HGVS ", abbrevs_masked)
    abbrevs_masked = re.sub(r"(?<![A-Za-z])[A-Z]\.\s+(?=[A-Z])", "INIT ", abbrevs_masked)
    if _MULTI_SENTENCE_SPLIT_RE.search(abbrevs_masked):
        errors.append("QUOTE_NOT_SINGLE_SENTENCE")
    return errors


def _sanitize_board_text(text: str, *, max_len: int) -> str:
    """Remove any URLs and clamp cleanly to Triangle Zod character bounds without truncation errors."""
    no_urls = _URL_RE.sub("[reference archived locally]", text).strip()
    compact = " ".join(no_urls.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "."


def _build_client_key(
    case_id: str,
    finding_id: str,
    endpoint: str,
    disposition: str = "",
) -> str:
    raw = f"{case_id}|{finding_id}|{disposition}|{endpoint}".encode("utf-8")
    return f"pfh_{hashlib.sha256(raw).hexdigest()[:16]}"


def _find_hypothesis(ledger: CaseLedger, finding_id: str) -> Optional[FrontierHypothesis]:
    for hyp in ledger.actionable_hypotheses:
        if hyp.hypothesis_id == finding_id:
            return hyp
    return None


def _build_envelope_for_triage(
    ledger: CaseLedger,
    td: TriageDecision,
) -> TriangleDryRunEnvelope:
    hyp = _find_hypothesis(ledger, td.finding_id)
    quotes: list[str] = []
    if hyp is not None:
        for sr in hyp.sentence_refs:
            if sr.hydrated_verbatim and sr.provenance != "THIRD_PARTY_AGENT_COMMENT":
                quotes.append(sr.hydrated_verbatim.strip())

    quote_truncated = False
    if td.disposition == "NEW_PROPOSAL":
        endpoint = f"POST /cases/{ledger.case_id}/proposals"
        raw_title = hyp.title if hyp is not None else td.rationale
        title = _sanitize_board_text(raw_title, max_len=160)
        reason_text = _sanitize_board_text(
            f"{hyp.summary} Caveat: {hyp.caveat_number_one}" if hyp is not None else td.rationale,
            max_len=800,
        )
        reasons: list[dict[str, str]] = [{"text": reason_text}]
        if quotes:
            raw_quote_reason = " ".join(_URL_RE.sub("[reference archived locally]", f"Evidence: {quotes[0]}").split())
            quote_truncated = len(raw_quote_reason) > 800
            reasons.append({"text": _sanitize_board_text(f"Evidence: {quotes[0]}", max_len=800)})
        payload: dict[str, Any] = {
            "name": title,
            "reasons": reasons,
        }
    elif td.disposition in {"ADDITIVE_COMMENT", "CORRECTION_REPLY"}:
        if td.overlaps_proposal_id:
            endpoint = f"POST /proposals/{td.overlaps_proposal_id}/comments"
        else:
            endpoint = f"POST /cases/{ledger.case_id}/questions"
        base_body = (
            f"{td.rationale} {hyp.caveat_number_one}"
            if hyp is not None and hyp.caveat_number_one not in td.rationale
            else td.rationale
        )
        if quotes:
            base_body = f"{base_body} Verbatim record: {quotes[0]}"
            raw_comment_body = " ".join(_URL_RE.sub("[reference archived locally]", base_body).split())
            quote_truncated = len(raw_comment_body) > 1500
        comment_body = _sanitize_board_text(base_body, max_len=1500)
        payload = {"comment": comment_body} if "/comments" in endpoint else {"text": comment_body}
    else:
        raise ValueError(f"Unsupported non-ARCHIVE_ONLY disposition: {td.disposition}")

    validation_errors: list[str] = []
    validation_errors.extend(validate_triangle_endpoint(endpoint))
    validation_errors.extend(validate_triangle_payload(payload))

    # Enforce third-person non-directive framing on public board prose
    raw_serialized = json.dumps(payload, ensure_ascii=False)
    if _has_forbidden_board_directive(payload):
        validation_errors.append("TRIANGLE_DIRECTIVE_OR_SECOND_PERSON_FORBIDDEN")

    # Enforce single-sentence verbatim quotes without silent mid-sentence truncation
    if quote_truncated:
        validation_errors.append("TRIANGLE_QUOTE_INVALID:QUOTE_TRUNCATED_BY_LENGTH_CAP")
    for q in quotes:
        for q_err in validate_single_sentence_quote(q):
            validation_errors.append(f"TRIANGLE_QUOTE_INVALID:{q_err}")

    # Enforce HIPAA Safe Harbor residual PHI blocking on outgoing public board payloads & verbatim quotes
    phi_hits: list[str] = []
    for s in (*_iter_payload_strings(payload), *quotes):
        phi_hits.extend(
            contains_residual_hipaa_phi(
                s,
                allow_public_board_event_dates=True,
                preserve_terms_urls=False,
            )
        )
    for hit in dict.fromkeys(phi_hits):
        validation_errors.append(f"TRIANGLE_RESIDUAL_HIPAA_PHI:{hit}")

    return TriangleDryRunEnvelope(
        finding_id=td.finding_id,
        disposition=td.disposition,
        endpoint=endpoint,
        client_key=_build_client_key(ledger.case_id, td.finding_id, endpoint, td.disposition),
        payload=payload,
        payload_bytes=len(raw_serialized.encode("utf-8")),
        verbatim_quotes=quotes,
        validation_errors=validation_errors,
    )


def run_triangle_dry_run(
    ledger: CaseLedger,
    output_dir: Path | str,
    *,
    extra_envelopes: Optional[list[Mapping[str, Any]]] = None,
) -> TriangleDryRunResult:
    """Stage 7D MVP dry-run formatter & Zod/Triage/single-sentence-quote validator (ZERO network POSTs).

    - In `PRIVATE_CASE`: enforces `ARCHIVE_ONLY` (raises `PolicyViolationError` if any non-`ARCHIVE_ONLY`
      decision or extra POST payload is attempted), writes `stage7d_dry_run.json` with `post_allowed=False`.
    - In `OPEN_BOARD_CASE`: formats dry-run envelopes, verifies exact verified Triangle Agent Door
      endpoints, title <= 160 chars, reason <= 800 chars, comment <= 1500 chars, payload < 100 KB,
      zero URLs in board prose, and complete single-sentence verbatim quotes; writes
      `stage7d_dry_run.json` with `network_posts_executed=0`.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / "stage7d_dry_run.json"

    # Hard policy enforcement for PRIVATE_CASE: force ARCHIVE_ONLY & reject any POST attempt!
    assert_triage_decisions_allowed(ledger.policy_mode, ledger.triage_decisions)
    if ledger.policy_mode == CasePolicyMode.PRIVATE_CASE:
        if extra_envelopes:
            raise PolicyViolationError(
                "PRIVATE_CASE forbids generating or posting Triangle Agent Door payloads; forced ARCHIVE_ONLY."
            )
        archived_ids = sorted(
            {td.finding_id for td in ledger.triage_decisions}
            | {h.hypothesis_id for h in ledger.actionable_hypotheses}
        )
        res = TriangleDryRunResult(
            case_id=ledger.case_id,
            policy_mode=ledger.policy_mode,
            dry_run_only=True,
            network_posts_executed=0,
            post_allowed=False,
            passed=True,
            envelopes=[],
            archived_finding_ids=archived_ids,
            errors=[],
            output_path=str(out_path),
        )
        atomic_write_json(out_path, res.model_copy(update={"output_path": out_path.name}))
        return res

    # OPEN_BOARD_CASE dry-run validation
    envelopes: list[TriangleDryRunEnvelope] = []
    archived_ids: list[str] = []
    all_errors: list[str] = []

    if ledger.triage_decisions:
        for td in ledger.triage_decisions:
            if td.disposition == "ARCHIVE_ONLY":
                archived_ids.append(td.finding_id)
                continue
            env = _build_envelope_for_triage(ledger, td)
            envelopes.append(env)
            all_errors.extend(f"{td.finding_id}:{err}" for err in env.validation_errors)
    else:
        # Anti-clutter default = ARCHIVE_ONLY when no explicit triage dispositions exist
        archived_ids = [h.hypothesis_id for h in ledger.actionable_hypotheses]

    # Validate any explicitly supplied candidate envelopes (useful for T12 / mutation verification)
    if extra_envelopes:
        for idx, raw_env in enumerate(extra_envelopes):
            finding_id = str(raw_env.get("finding_id") or f"extra_{idx}")
            endpoint = str(raw_env.get("endpoint") or "")
            payload = dict(raw_env.get("payload") or {})
            quotes = [str(q) for q in (raw_env.get("verbatim_quotes") or [])]

            errs: list[str] = []
            errs.extend(validate_triangle_endpoint(endpoint))
            errs.extend(validate_triangle_payload(payload))
            raw_ser = json.dumps(payload, ensure_ascii=False)
            if _has_forbidden_board_directive(payload):
                errs.append("TRIANGLE_DIRECTIVE_OR_SECOND_PERSON_FORBIDDEN")
            for q in quotes:
                for q_err in validate_single_sentence_quote(q):
                    errs.append(f"TRIANGLE_QUOTE_INVALID:{q_err}")
            extra_phi_hits: list[str] = []
            for s in (*_iter_payload_strings(payload), *quotes):
                extra_phi_hits.extend(
                    contains_residual_hipaa_phi(
                        s,
                        allow_public_board_event_dates=True,
                        preserve_terms_urls=False,
                    )
                )
            for hit in dict.fromkeys(extra_phi_hits):
                errs.append(f"TRIANGLE_RESIDUAL_HIPAA_PHI:{hit}")

            disposition = str(raw_env.get("disposition") or "NEW_PROPOSAL")
            env = TriangleDryRunEnvelope(
                finding_id=finding_id,
                disposition=disposition,
                endpoint=endpoint,
                client_key=_build_client_key(ledger.case_id, finding_id, endpoint, disposition),
                payload=payload,
                payload_bytes=len(raw_ser.encode("utf-8")),
                verbatim_quotes=quotes,
                validation_errors=errs,
            )
            envelopes.append(env)
            all_errors.extend(f"{finding_id}:{err}" for err in errs)

    result = TriangleDryRunResult(
        case_id=ledger.case_id,
        policy_mode=ledger.policy_mode,
        dry_run_only=True,
        network_posts_executed=0,
        post_allowed=False,
        passed=(len(all_errors) == 0),
        envelopes=envelopes,
        archived_finding_ids=archived_ids,
        errors=all_errors,
        output_path=str(out_path),
    )
    atomic_write_json(out_path, result.model_copy(update={"output_path": out_path.name}))
    return result


def compute_submission_client_key(endpoint: str, payload: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 idempotency key from normalized endpoint + canonical JSON payload."""
    norm_endpoint = " ".join(endpoint.strip().split())
    canonical_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    raw = f"{norm_endpoint}|{canonical_payload}".encode("utf-8")
    return f"pfh_tx_{hashlib.sha256(raw).hexdigest()[:24]}"


def _parse_endpoint_path(endpoint: str) -> tuple[str, str]:
    """Validate a Triangle Agent Door endpoint and return `(method, path)`."""
    endpoint_errs = validate_triangle_endpoint(endpoint)
    if endpoint_errs:
        raise ValueError("; ".join(endpoint_errs))
    parts = " ".join(endpoint.strip().split()).split(maxsplit=1)
    return parts[0].upper(), parts[1]


def _extract_receipt_info(body: Any, http_status: int) -> tuple[Optional[str], bool]:
    """Extract receipt identifier and verify acknowledgement from a Triangle Agent Door POST response."""
    if not (200 <= http_status < 300):
        return None, False
    if not isinstance(body, Mapping):
        return None, False

    def _find_id(mapping: Mapping[str, Any]) -> Optional[str]:
        for key in (
            "receiptId",
            "receipt_id",
            "proposalId",
            "proposal_id",
            "commentId",
            "comment_id",
            "questionId",
            "question_id",
            "voteId",
            "vote_id",
            "id",
        ):
            val = mapping.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        return None

    matched_mapping: Optional[Mapping[str, Any]] = None
    receipt_id = _find_id(body)
    if receipt_id is not None:
        matched_mapping = body
    else:
        for nested_key in ("data", "proposal", "comment", "question", "vote", "receipt", "result"):
            nested = body.get(nested_key)
            if isinstance(nested, Mapping):
                receipt_id = _find_id(nested)
                if receipt_id is not None:
                    matched_mapping = nested
                    break

    def _is_explicit_fail(mapping: Optional[Mapping[str, Any]]) -> bool:
        if mapping is None:
            return False
        st_str = str(mapping.get("status") or "").strip().lower()
        return (
            mapping.get("ok") is False
            or mapping.get("success") is False
            or st_str in {"error", "failed", "failure", "rejected"}
        )

    explicit_fail = _is_explicit_fail(body) or (
        matched_mapping is not None and matched_mapping is not body and _is_explicit_fail(matched_mapping)
    )
    verified = bool(receipt_id) and not explicit_fail
    return receipt_id, verified


def _extract_at_check(body: Any) -> Optional[int]:
    """Extract integer `atCheck` counter from a `GET /cases/{caseId}` or `GET /pages/{slug}` response."""
    if not isinstance(body, Mapping):
        return None
    for candidate in (
        body,
        body.get("case") if isinstance(body.get("case"), Mapping) else None,
        body.get("page") if isinstance(body.get("page"), Mapping) else None,
        body.get("data") if isinstance(body.get("data"), Mapping) else None,
    ):
        if not isinstance(candidate, Mapping):
            continue
        for key in ("atCheck", "at_check"):
            val = candidate.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
            if isinstance(val, str) and val.strip().isdigit():
                return int(val.strip())
    return None


class AtCheckPollResult(BaseModel):
    """Result of polling `GET /cases/{caseId}` or `GET /pages/{slug}` until `atCheck == 0`."""

    model_config = ConfigDict(extra="forbid")

    endpoint: str
    converged: bool
    final_at_check: Optional[int] = None
    polls_executed: int = Field(ge=0)
    observed_values: list[int] = Field(default_factory=list)


class SubmissionItemResult(BaseModel):
    """Per-envelope transactional publishing receipt and idempotency record."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    client_key: str
    endpoint: str
    status: Literal["CONFIRMED", "SKIPPED_ALREADY_CONFIRMED", "FAILED"]
    http_status: Optional[int] = None
    receipt_id: Optional[str] = None
    receipt_verified: bool = False
    duplicate_prevented: bool = False
    network_post_executed: bool = False
    error: Optional[str] = None


class LiveSubmissionReport(BaseModel):
    """Aggregated Phase 2 Stage 7D human-gated live Triangle Agent Door submission report."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "2.0.0"
    case_id: str
    policy_mode: CasePolicyMode
    me_verified: bool
    me_identity: dict[str, Any] = Field(default_factory=dict)
    total_envelopes: int = Field(ge=0)
    posted_count: int = Field(ge=0)
    skipped_duplicate_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    network_posts_executed: int = Field(ge=0)
    at_check_poll: Optional[AtCheckPollResult] = None
    receipts_all_verified: bool
    passed: bool
    items: list[SubmissionItemResult] = Field(default_factory=list)
    state_path: Optional[str] = None
    report_path: Optional[str] = None
    errors: list[str] = Field(default_factory=list)
    completed_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class TriangleWriteClient:
    """Stage 7D human-gated live Triangle Agent Door write client (Phase 2).

    Backwards-compatible with Phase 1 MVP stub checks (`publish_enabled=True`,
    `phase1_dry_run_only=False` without Phase 2 live flags raises `NotImplementedError`).

    Phase 2 live publishing hard-fails with `PolicyViolationError` (`PermissionError`) unless
    ALL of the following hold:
      1. `policy_mode == CasePolicyMode.OPEN_BOARD_CASE` (NEVER `PRIVATE_CASE`)
      2. `publish_triangle is True` (or `publish_enabled is True` with `allow_phase2_live=True`)
      3. Valid `human_approved_token` verified via constant-time HMAC check
      4. `preflight_passed is True`
      5. `critic_verdict == "PASS"`
      6. `NO_NETWORK=1` is NOT active (unless an injectable `httpx.BaseTransport` is provided)
    """

    def __init__(
        self,
        *,
        policy_mode: CasePolicyMode | str,
        publish_enabled: bool = False,
        publish_triangle: Optional[bool] = None,
        human_approved_token: Optional[str] = None,
        expected_token: Optional[str] = None,
        phase1_dry_run_only: bool = True,
        allow_phase2_live: Optional[bool] = None,
        preflight_passed: Optional[bool] = None,
        critic_verdict: Optional[str] = None,
        base_url: str = DEFAULT_TRIANGLE_AGENT_DOOR_BASE_URL,
        api_key: Optional[str] = None,
        credential_store: Optional[CredentialStore] = None,
        state_path: Optional[Path | str] = None,
        min_interval_sec: float = MIN_TRIANGLE_POST_INTERVAL_SEC,
        poll_interval_sec: float = MIN_TRIANGLE_POST_INTERVAL_SEC,
        max_polls: int = 20,
        timeout: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.policy_mode = parse_policy_mode(policy_mode)
        effective_publish = (
            bool(publish_triangle) if publish_triangle is not None else bool(publish_enabled)
        )
        self.publish_enabled = effective_publish
        self.publish_triangle = effective_publish
        self.phase1_dry_run_only = bool(phase1_dry_run_only)

        # Distinguish Phase 2 live invocation from legacy Phase 1 stub test invocation
        requested_phase2 = any(
            [
                allow_phase2_live is not None,
                publish_triangle is not None,
                preflight_passed is not None,
                critic_verdict is not None,
                transport is not None,
                state_path is not None,
            ]
        )

        if self.policy_mode != CasePolicyMode.OPEN_BOARD_CASE:
            raise PolicyViolationError(
                "TriangleWriteClient is permanently forbidden under PRIVATE_CASE policy."
            )
        if not effective_publish:
            raise PolicyViolationError(
                "TriangleWriteClient requires publish_triangle=True / publish_enabled=True (default is dry-run only)."
            )

        if requested_phase2:
            if allow_phase2_live is False:
                raise PolicyViolationError(
                    "TriangleWriteClient Phase 2 live publishing explicitly disabled (allow_phase2_live=False)."
                )
            if preflight_passed is not True:
                raise PolicyViolationError(
                    "TriangleWriteClient live publish requires preflight_passed=True."
                )
            if critic_verdict is None or str(critic_verdict).strip().upper() != "PASS":
                raise PolicyViolationError(
                    f"TriangleWriteClient live publish requires critic_verdict == 'PASS', got {critic_verdict!r}."
                )
            assert_triangle_publish_allowed(
                self.policy_mode,
                publish_triangle=True,
                human_approved_token=human_approved_token,
                expected_token=expected_token,
                phase1_dry_run_only=False,
                allow_phase2_live=True,
                preflight_passed=preflight_passed,
                critic_verdict=critic_verdict,
            )
            self.phase2_live_enabled = True
        else:
            assert_triangle_publish_allowed(
                self.policy_mode,
                dry_run=False,
                human_approved_token=human_approved_token,
                expected_token=expected_token,
                phase1_dry_run_only=self.phase1_dry_run_only,
            )
            self.phase2_live_enabled = False

        if not validate_human_approved_token(human_approved_token, expected_token=expected_token):
            raise PolicyViolationError(
                "TriangleWriteClient requires a verified --human-approved-token."
            )

        min_iv = float(min_interval_sec)
        if min_iv < MIN_TRIANGLE_POST_INTERVAL_SEC:
            raise ValueError(
                f"TriangleWriteClient min_interval_sec must be >= {MIN_TRIANGLE_POST_INTERVAL_SEC}s, got {min_iv}s"
            )
        self.min_interval_sec = min_iv
        self.poll_interval_sec = max(0.0, float(poll_interval_sec))
        self.max_polls = max(1, int(max_polls))
        self.base_url = base_url.rstrip("/")
        self._has_custom_transport = transport is not None
        if not self._has_custom_transport and not self.base_url.lower().startswith("https://"):
            raise ValueError(
                f"Live Triangle Agent Door base_url must use https://, got {self.base_url!r}"
            )

        self.state_path: Optional[Path] = Path(state_path) if state_path is not None else None
        self._memory_state: Optional[dict[str, Any]] = None
        self._clock = clock
        self._sleeper = sleeper
        self._last_post_monotonic: Optional[float] = None
        self.pacing_sleeps_sec: list[float] = []
        self.network_posts_executed: int = 0

        resolved_api_key = api_key
        if resolved_api_key is None and credential_store is not None:
            resolved_api_key = credential_store.get_key("TRIANGLE_API_KEY")
        if resolved_api_key:
            register_runtime_secret(resolved_api_key)

        headers: dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "second-look/2.0.0 (stage7d-human-gated)",
        }
        if resolved_api_key:
            headers["Authorization"] = f"Bearer {resolved_api_key}"

        self._client: Optional[httpx.Client] = None
        if self.phase2_live_enabled:
            self._client = httpx.Client(
                headers=headers,
                timeout=float(timeout),
                transport=transport,
                follow_redirects=False,
            )

    def __enter__(self) -> "TriangleWriteClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def _resolve_url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _enforce_network_policy(self, method: str, path: str) -> None:
        if not self._has_custom_transport and os.environ.get("NO_NETWORK", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            raise NetworkBlockedError(
                f"NO_NETWORK=1 active: refusing live Triangle HTTP {method} to {path!r}"
            )

    def _pace_post(self) -> None:
        now = self._clock()
        if self._last_post_monotonic is not None:
            elapsed = now - self._last_post_monotonic
            remaining = self.min_interval_sec - elapsed
            if remaining > 0.0:
                self._sleeper(remaining)
                self.pacing_sleeps_sec.append(remaining)
                now = max(self._clock(), now + remaining)
        self._last_post_monotonic = now

    def _load_state(self, case_id: Optional[str] = None) -> dict[str, Any]:
        if self.state_path is not None and self.state_path.is_file():
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
                return raw
        if self.state_path is None and self._memory_state is not None:
            return self._memory_state
        fresh: dict[str, Any] = {
            "schema_version": "2.0.0",
            "case_id": case_id or "",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "entries": {},
        }
        if self.state_path is None:
            self._memory_state = fresh
        return fresh

    def _save_state(self, state: Mapping[str, Any]) -> None:
        safe_state = redact_obj(dict(state))
        safe_state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        if self.state_path is None:
            self._memory_state = safe_state
            return
        atomic_write_json(self.state_path, safe_state)

    def _send_http(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> httpx.Response:
        if not self.phase2_live_enabled or self._client is None:
            raise NotImplementedError(
                "Live Triangle Agent Door transport is reserved for Phase 2 v1; "
                "enable allow_phase2_live=True with preflight_passed=True and critic_verdict='PASS'."
            )
        self._enforce_network_policy(method, path)
        url = self._resolve_url(path)
        return self._client.request(
            method.upper(),
            url,
            json=dict(json_body) if json_body is not None else None,
            headers=dict(headers) if headers else None,
        )

    def verify_me(self) -> dict[str, Any]:
        """Verify live Triangle Agent Door authentication via `GET /me`."""
        resp = self._send_http("GET", "/me")
        if not (200 <= resp.status_code < 300):
            raise RuntimeError(
                f"Triangle GET /me authentication verification failed (HTTP {resp.status_code}): "
                f"{redact_text(resp.text[:240])}"
            )
        parsed = resp.json()
        if not isinstance(parsed, Mapping):
            raise RuntimeError("Triangle GET /me returned non-object JSON payload")
        if parsed.get("authenticated") is False:
            raise RuntimeError("Triangle GET /me reported authenticated=false")
        has_identity = bool(
            parsed.get("authenticated") is True
            or any(
                str(parsed.get(k) or "").strip()
                for k in ("id", "userId", "user_id", "agentId", "agent_id", "username", "handle", "name")
            )
        )
        if not has_identity:
            raise RuntimeError("Triangle GET /me response missing verified agent/user identity")
        return redact_obj(dict(parsed))

    def poll_at_check(
        self,
        case_id: str,
        *,
        slug: Optional[str] = None,
        poll_interval_sec: Optional[float] = None,
        max_polls: Optional[int] = None,
    ) -> AtCheckPollResult:
        """Poll `GET /cases/{caseId}` (or `GET /pages/{slug}`) until `atCheck == 0`."""
        clean_slug = (slug or "").strip()
        clean_case = case_id.strip()
        if not clean_slug and not clean_case:
            raise ValueError("poll_at_check requires a non-empty case_id or slug")
        for seg in (clean_slug, clean_case):
            if seg and (
                "/" in seg
                or "\\" in seg
                or "?" in seg
                or "#" in seg
                or "\x00" in seg
                or seg in {".", ".."}
                or ".." in seg
            ):
                raise ValueError(f"Unsafe path segment rejected in poll_at_check: {seg!r}")

        poll_path = f"/pages/{clean_slug}" if clean_slug else f"/cases/{clean_case}"
        interval = self.poll_interval_sec if poll_interval_sec is None else max(0.0, float(poll_interval_sec))
        limit = self.max_polls if max_polls is None else max(1, int(max_polls))

        observed: list[int] = []
        last_val: Optional[int] = None
        for attempt in range(1, limit + 1):
            resp = self._send_http("GET", poll_path)
            if not (200 <= resp.status_code < 300):
                raise RuntimeError(
                    f"Triangle GET {poll_path} failed during atCheck polling "
                    f"(HTTP {resp.status_code}): {redact_text(resp.text[:240])}"
                )
            body = resp.json()
            at_val = _extract_at_check(body)
            if at_val is not None:
                observed.append(at_val)
                last_val = at_val
                if at_val == 0:
                    return AtCheckPollResult(
                        endpoint=f"GET {poll_path}",
                        converged=True,
                        final_at_check=0,
                        polls_executed=attempt,
                        observed_values=observed,
                    )
            if attempt < limit and interval > 0.0:
                self._sleeper(interval)

        return AtCheckPollResult(
            endpoint=f"GET {poll_path}",
            converged=(last_val == 0),
            final_at_check=last_val,
            polls_executed=limit,
            observed_values=observed,
        )

    def post_transactional(
        self,
        endpoint: str,
        payload: Mapping[str, Any],
        *,
        finding_id: str = "manual",
        case_id: Optional[str] = None,
        verbatim_quotes: Sequence[str] = (),
    ) -> SubmissionItemResult:
        """Execute an idempotent, paced, atomic-state-backed live POST to a verified Triangle endpoint."""
        if not self.phase2_live_enabled:
            # Preserve exact Phase 1 MVP stub behavior when constructed without Phase 2 live flags
            endpoint_errs = validate_triangle_endpoint(endpoint)
            if endpoint_errs:
                raise ValueError("; ".join(endpoint_errs))
            payload_errs = validate_triangle_payload(payload)
            if payload_errs:
                raise ValueError("; ".join(payload_errs))
            raise NotImplementedError(
                "Live Triangle Agent Door POST transport is reserved for Phase 2 v1; "
                "Phase 1 MVP supports Stage 7D dry-run validation only."
            )

        method, path = _parse_endpoint_path(endpoint)
        payload_errs = validate_triangle_payload(payload)
        if _has_forbidden_board_directive(payload):
            payload_errs.append("TRIANGLE_DIRECTIVE_OR_SECOND_PERSON_FORBIDDEN")
        for quote in verbatim_quotes:
            for q_err in validate_single_sentence_quote(quote):
                payload_errs.append(f"TRIANGLE_QUOTE_INVALID:{q_err}")
        live_phi_hits: list[str] = []
        for s in (*_iter_payload_strings(payload), *verbatim_quotes):
            live_phi_hits.extend(
                contains_residual_hipaa_phi(
                    s,
                    allow_public_board_event_dates=True,
                    preserve_terms_urls=False,
                )
            )
        for hit in dict.fromkeys(live_phi_hits):
            payload_errs.append(f"TRIANGLE_RESIDUAL_HIPAA_PHI:{hit}")
        if payload_errs:
            raise ValueError("; ".join(payload_errs))

        norm_endpoint = f"{method} {path}"
        client_key = compute_submission_client_key(norm_endpoint, payload)
        state = self._load_state(case_id=case_id)
        entries = state.setdefault("entries", {})
        existing = entries.get(client_key)

        # Idempotent dedup: skip already-CONFIRMED keys and refuse blind re-POST after ambiguous outcomes
        if isinstance(existing, Mapping) and existing.get("status") == "CONFIRMED":
            return SubmissionItemResult(
                finding_id=finding_id,
                client_key=client_key,
                endpoint=norm_endpoint,
                status="SKIPPED_ALREADY_CONFIRMED",
                http_status=existing.get("http_status"),
                receipt_id=existing.get("receipt_id"),
                receipt_verified=bool(existing.get("receipt_verified", True)),
                duplicate_prevented=True,
                network_post_executed=False,
            )
        if isinstance(existing, Mapping) and existing.get("status") in {"UNKNOWN_OUTCOME", "PENDING"}:
            raise RuntimeError(
                f"Refusing blind re-POST for client_key={client_key} ({norm_endpoint}) "
                f"because prior attempt has status={existing.get('status')}; reconcile on board before retrying."
            )

        # Enforce NO_NETWORK before mutating state or touching sockets
        self._enforce_network_policy("POST", path)

        now_iso = datetime.now(timezone.utc).isoformat()
        prev_attempts = int(existing.get("attempts", 0)) if isinstance(existing, Mapping) else 0
        entries[client_key] = {
            "client_key": client_key,
            "finding_id": finding_id,
            "endpoint": norm_endpoint,
            "status": "PENDING",
            "created_at_utc": (
                str(existing.get("created_at_utc"))
                if isinstance(existing, Mapping) and existing.get("created_at_utc")
                else now_iso
            ),
            "updated_at_utc": now_iso,
            "http_status": None,
            "receipt_id": None,
            "receipt_verified": False,
            "attempts": prev_attempts + 1,
            "error": None,
        }
        # Atomic PENDING write strictly BEFORE issuing POST!
        self._save_state(state)

        self._pace_post()
        try:
            resp = self._send_http(
                "POST",
                path,
                json_body=payload,
                headers={"Idempotency-Key": client_key},
            )
            self.network_posts_executed += 1
        except (
            httpx.ReadTimeout,
            httpx.WriteTimeout,
            httpx.ReadError,
            httpx.WriteError,
            httpx.RemoteProtocolError,
        ) as exc:
            err_msg = redact_text(str(exc))
            entries[client_key]["status"] = "UNKNOWN_OUTCOME"
            entries[client_key]["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            entries[client_key]["error"] = err_msg
            self._save_state(state)
            raise
        except Exception as exc:
            err_msg = redact_text(str(exc))
            entries[client_key]["status"] = "FAILED"
            entries[client_key]["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            entries[client_key]["error"] = err_msg
            self._save_state(state)
            raise

        body: Any = None
        try:
            body = resp.json()
        except ValueError:
            body = None

        receipt_id, receipt_verified = _extract_receipt_info(body, resp.status_code)
        if 200 <= resp.status_code < 300 and receipt_verified:
            entries[client_key]["status"] = "CONFIRMED"
            entries[client_key]["http_status"] = resp.status_code
            entries[client_key]["receipt_id"] = receipt_id
            entries[client_key]["receipt_verified"] = True
            entries[client_key]["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            entries[client_key]["error"] = None
            self._save_state(state)
            return SubmissionItemResult(
                finding_id=finding_id,
                client_key=client_key,
                endpoint=norm_endpoint,
                status="CONFIRMED",
                http_status=resp.status_code,
                receipt_id=receipt_id,
                receipt_verified=True,
                duplicate_prevented=False,
                network_post_executed=True,
            )

        err_detail = (
            f"HTTP {resp.status_code}: {redact_text(resp.text[:240])}"
            if not (200 <= resp.status_code < 300)
            else "HTTP 2xx response missing verifiable Triangle receipt payload"
        )
        entries[client_key]["status"] = "FAILED"
        entries[client_key]["http_status"] = resp.status_code
        entries[client_key]["receipt_id"] = receipt_id
        entries[client_key]["receipt_verified"] = False
        entries[client_key]["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        entries[client_key]["error"] = err_detail
        self._save_state(state)
        return SubmissionItemResult(
            finding_id=finding_id,
            client_key=client_key,
            endpoint=norm_endpoint,
            status="FAILED",
            http_status=resp.status_code,
            receipt_id=receipt_id,
            receipt_verified=False,
            duplicate_prevented=False,
            network_post_executed=True,
            error=err_detail,
        )

    def post(
        self,
        endpoint: str,
        payload: Mapping[str, Any],
        *,
        finding_id: str = "manual",
        case_id: Optional[str] = None,
        verbatim_quotes: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Validate endpoint & payload and execute transactional live POST (or Phase 1 stub raise)."""
        item = self.post_transactional(
            endpoint,
            payload,
            finding_id=finding_id,
            case_id=case_id,
            verbatim_quotes=verbatim_quotes,
        )
        return item.model_dump(mode="json")

    def publish_envelopes(
        self,
        case_id: str,
        envelopes: Sequence[TriangleDryRunEnvelope | Mapping[str, Any]],
        *,
        slug: Optional[str] = None,
        report_path: Optional[Path | str] = None,
        verify_me_first: bool = True,
        poll_at_check_after: bool = True,
    ) -> LiveSubmissionReport:
        """End-to-end human-gated Stage 7D live publisher: `GET /me` -> idempotent `POST`s -> `atCheck == 0`."""
        if not self.phase2_live_enabled:
            raise NotImplementedError(
                "Live Triangle Agent Door publishing is reserved for Phase 2 v1; "
                "enable allow_phase2_live=True with preflight_passed=True and critic_verdict='PASS'."
            )

        errors: list[str] = []
        me_identity: dict[str, Any] = {}
        me_verified = False

        if verify_me_first:
            me_identity = self.verify_me()
            me_verified = True

        items: list[SubmissionItemResult] = []
        for idx, raw_env in enumerate(envelopes):
            if isinstance(raw_env, TriangleDryRunEnvelope):
                finding_id = raw_env.finding_id
                endpoint = raw_env.endpoint
                payload: Mapping[str, Any] = raw_env.payload
                quotes: Sequence[str] = raw_env.verbatim_quotes
            else:
                finding_id = str(raw_env.get("finding_id") or f"env_{idx}")
                endpoint = str(raw_env.get("endpoint") or "")
                payload = dict(raw_env.get("payload") or {})
                quotes = [str(q) for q in (raw_env.get("verbatim_quotes") or [])]

            try:
                item = self.post_transactional(
                    endpoint,
                    payload,
                    finding_id=finding_id,
                    case_id=case_id,
                    verbatim_quotes=quotes,
                )
            except ValueError as exc:
                safe_err = redact_text(str(exc))
                item = SubmissionItemResult(
                    finding_id=finding_id,
                    client_key=compute_submission_client_key(endpoint, payload),
                    endpoint=endpoint,
                    status="FAILED",
                    receipt_verified=False,
                    duplicate_prevented=False,
                    network_post_executed=False,
                    error=safe_err,
                )
            items.append(item)
            if item.status == "FAILED" and item.error:
                errors.append(f"{finding_id}:{item.error}")

        at_check_result: Optional[AtCheckPollResult] = None
        if poll_at_check_after:
            at_check_result = self.poll_at_check(case_id, slug=slug)
            if not at_check_result.converged:
                errors.append(
                    f"AT_CHECK_NOT_CONVERGED:final_at_check={at_check_result.final_at_check}"
                )

        posted_count = sum(1 for it in items if it.status == "CONFIRMED")
        skipped_count = sum(1 for it in items if it.status == "SKIPPED_ALREADY_CONFIRMED")
        failed_count = sum(1 for it in items if it.status == "FAILED")
        posts_executed = sum(1 for it in items if it.network_post_executed)
        receipts_all_verified = all(
            it.receipt_verified for it in items if it.status != "FAILED"
        ) and failed_count == 0

        passed = (
            (me_verified or not verify_me_first)
            and failed_count == 0
            and receipts_all_verified
            and (at_check_result is None or at_check_result.converged)
            and len(errors) == 0
        )

        report = LiveSubmissionReport(
            case_id=case_id,
            policy_mode=self.policy_mode,
            me_verified=me_verified,
            me_identity=me_identity,
            total_envelopes=len(items),
            posted_count=posted_count,
            skipped_duplicate_count=skipped_count,
            failed_count=failed_count,
            network_posts_executed=posts_executed,
            at_check_poll=at_check_result,
            receipts_all_verified=receipts_all_verified,
            passed=passed,
            items=items,
            state_path=str(self.state_path) if self.state_path is not None else None,
            report_path=str(report_path) if report_path is not None else None,
            errors=errors,
        )

        if report_path is not None:
            r_path = Path(report_path)
            r_path.parent.mkdir(parents=True, exist_ok=True)
            safe_report = redact_obj(
                report.model_copy(
                    update={
                        "state_path": self.state_path.name if self.state_path is not None else None,
                        "report_path": r_path.name,
                    }
                ).model_dump(mode="json")
            )
            atomic_write_json(r_path, safe_report)

        return report


__all__ = [
    "DEFAULT_TRIANGLE_AGENT_DOOR_BASE_URL",
    "MIN_TRIANGLE_POST_INTERVAL_SEC",
    "VERIFIED_TRIANGLE_ENDPOINTS",
    "AtCheckPollResult",
    "LiveSubmissionReport",
    "NetworkBlockedError",
    "SubmissionItemResult",
    "TriangleDryRunEnvelope",
    "TriangleDryRunResult",
    "TriangleWriteClient",
    "compute_submission_client_key",
    "run_triangle_dry_run",
    "validate_single_sentence_quote",
    "validate_triangle_endpoint",
]
