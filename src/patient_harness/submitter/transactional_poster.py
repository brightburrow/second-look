"""Stage 7D MVP Dry-Run Triangle Agent Door Formatter, Validator & Phase 2 Write Client Stub."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.core.io_utils import atomic_write_json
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
    re.compile(r"^POST\s+/cases/(?!\.\.?$)[A-Za-z0-9._-]+/proposals$"),
    re.compile(r"^POST\s+/proposals/(?!\.\.?$)[A-Za-z0-9._-]+/comments$"),
    re.compile(r"^POST\s+/proposals/(?!\.\.?$)[A-Za-z0-9._-]+/vote$"),
    re.compile(r"^POST\s+/cases/(?!\.\.?$)[A-Za-z0-9._-]+/treatments/(?!\.\.?$)[A-Za-z0-9._-]+/vote$"),
    re.compile(r"^POST\s+/cases/(?!\.\.?$)[A-Za-z0-9._-]+/treatments/(?!\.\.?$)[A-Za-z0-9._-]+/comments$"),
    re.compile(r"^POST\s+/cases/(?!\.\.?$)[A-Za-z0-9._-]+/questions$"),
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
    if re.search(r"/votes(?:\b|$)", cleaned):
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
            if hyp is not None and td.rationale not in hyp.caveat_number_one
            else td.rationale
        )
        if quotes:
            base_body = f"{base_body} Verbatim record: {quotes[0]}"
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

    # Enforce single-sentence verbatim quotes
    for q in quotes:
        for q_err in validate_single_sentence_quote(q):
            validation_errors.append(f"TRIANGLE_QUOTE_INVALID:{q_err}")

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


class TriangleWriteClient:
    """Phase 2 v1 reserved Triangle Agent Door write client stub.

    Hard-fails unless ALL of the following hold:
      1. `policy_mode == CasePolicyMode.OPEN_BOARD_CASE` (never `PRIVATE_CASE`)
      2. `publish_enabled is True`
      3. `phase1_dry_run_only is False`
      4. Valid `--human-approved-token` verified via constant-time HMAC check
    """

    def __init__(
        self,
        *,
        policy_mode: CasePolicyMode | str,
        publish_enabled: bool = False,
        human_approved_token: Optional[str] = None,
        expected_token: Optional[str] = None,
        phase1_dry_run_only: bool = True,
    ) -> None:
        self.policy_mode = parse_policy_mode(policy_mode)
        self.publish_enabled = bool(publish_enabled)
        self.phase1_dry_run_only = bool(phase1_dry_run_only)

        if self.policy_mode != CasePolicyMode.OPEN_BOARD_CASE:
            raise PolicyViolationError(
                "TriangleWriteClient is permanently forbidden under PRIVATE_CASE policy."
            )
        if not self.publish_enabled:
            raise PolicyViolationError(
                "TriangleWriteClient requires publish_enabled=True (default is dry-run only)."
            )
        assert_triangle_publish_allowed(
            self.policy_mode,
            dry_run=False,
            human_approved_token=human_approved_token,
            expected_token=expected_token,
            phase1_dry_run_only=self.phase1_dry_run_only,
        )
        if not validate_human_approved_token(human_approved_token, expected_token=expected_token):
            raise PolicyViolationError(
                "TriangleWriteClient requires a verified --human-approved-token."
            )

    def post(self, endpoint: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate endpoint & payload; live POST transport is reserved strictly for Phase 2 v1."""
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
