"""Append-only, lock-safe MistakeLedger, Model × Taxonomy heatmap, and verifiers.v1 fixture exporter."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import quote

from patient_harness.core.log_redactor import get_runtime_secrets
from patient_harness.core.phi_redactor import redact_clinical_phi, redact_clinical_phi_obj
from patient_harness.core.policy import PolicyViolationError, parse_policy_mode
from patient_harness.schemas.contracts import (
    MISTAKE_DETECTOR_CODES,
    MISTAKE_TAXONOMY_CODES,
    CasePolicyMode,
    MistakeEvent,
)

# Secret & local-path patterns scrubbed before writing to JSONL or exporting verifiers.v1 fixtures.
_SECRET_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\btak_[A-Za-z0-9_-]{4,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-kimi-[A-Za-z0-9_-]{4,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{4,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{8,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|AIzaSy[A-Za-z0-9_-]{8,})\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{10,})\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"), "[REDACTED_TOKEN]"),
    (
        re.compile(
            r"(?i)\bBearer\s+(?!\[REDACTED(?:_[A-Za-z0-9_]+|:[A-Za-z0-9_]+)?\])[A-Za-z0-9._~+/=-]{8,}"
        ),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        re.compile(
            r"(?i)(?<![(\w])(api_key|apikey)="
            r"(?!self\.|None\b|True\b|False\b|\[REDACTED(?:_[A-Za-z0-9_]+|:[A-Za-z0-9_]+)?\])"
            r"[^&\s\"',)]+"
        ),
        r"\1=[REDACTED_TOKEN]",
    ),
    (
        re.compile(
            r"(?i)([\"']?\b(?:(?:FDA|ALPHAGENOME|ALPHA_GENOME|NCBI|OPENALEX|MOONSHOT|TRIANGLE|KIMI|ANTHROPIC|OPENAI|GEMINI|GOOGLE|ONCOKB|NCI_TRIALS)_API_KEY|HF_TOKEN|HARNESS_HUMAN_APPROVAL_TOKEN)\b[\"']?"
            r"\s*[:=]\s*[\"']?)(?!\[REDACTED(?:_[A-Za-z0-9_]+|:[A-Za-z0-9_]+)?\])"
            r"[A-Za-z0-9._~+/=-]{4,}([\"']?)"
        ),
        r"\1[REDACTED_TOKEN]\2",
    ),
    (
        re.compile(
            r"(?i)([\"']?\b(?:x-goog-api-key|x-api-key|x-page-code)\b[\"']?"
            r"\s*[:=]\s*[\"']?)(?!\[REDACTED(?:_[A-Za-z0-9_]+|:[A-Za-z0-9_]+)?\])"
            r"[A-Za-z0-9._~+/=-]{4,}([\"']?)"
        ),
        r"\1[REDACTED_TOKEN]\2",
    ),
    (re.compile(r"(?:/Users|/home)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?"), "[REDACTED_PATH]"),
    (re.compile(r"(?:/(?:private/)?var/folders|/tmp|/root)/[^\s\"'`,;)}\]]+"), "[REDACTED_PATH]"),
    (re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+(?:\\[^\s\"'`,;)}\]]*)?"), "[REDACTED_PATH]"),
)


def redact_secrets_and_paths(text: str) -> str:
    """Redact credential tokens, registered runtime secrets, and local home paths from ``text``."""
    redacted = text
    for pattern, replacement in _SECRET_REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    for secret in get_runtime_secrets():
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED_TOKEN]")
        encoded = quote(secret, safe="") if secret else ""
        if encoded and len(encoded) >= 6 and encoded != secret and encoded in redacted:
            redacted = redacted.replace(encoded, "[REDACTED_TOKEN]")
    return redacted


def sanitize_excerpt(text: str, *, max_length: int = 1000) -> str:
    """Redact secrets/paths and clamp ``text`` strictly to ``<= max_length`` chars."""
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    cleaned = redact_secrets_and_paths(text)
    if len(cleaned) <= max_length:
        return cleaned
    if max_length <= 3:
        return cleaned[:max_length]
    return cleaned[: max_length - 3].rstrip() + "..."


def sanitize_json_payload(obj: Any) -> Any:
    """Recursively redact secrets and local paths inside nested JSON structures."""
    if isinstance(obj, str):
        return redact_secrets_and_paths(obj)
    if isinstance(obj, list):
        return [sanitize_json_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return [sanitize_json_payload(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): sanitize_json_payload(v) for k, v in obj.items()}
    return obj


def _sanitize_packet_path(
    raw_path: Optional[str],
    *,
    workspace_root: Optional[Path] = None,
) -> Optional[str]:
    """Relativize workspace-local paths and redact local home paths / secrets in ``input_packet_path``."""
    if raw_path is None:
        return None
    cleaned = str(raw_path).strip()
    if not cleaned:
        return None
    if workspace_root is not None:
        try:
            resolved_root = workspace_root.resolve()
            resolved_p = Path(cleaned).resolve()
            if resolved_p.is_relative_to(resolved_root):
                rel = resolved_p.relative_to(resolved_root).as_posix()
                return redact_secrets_and_paths(rel)
        except OSError:
            pass
    return redact_secrets_and_paths(cleaned)


def _is_private_policy(policy_mode: Optional[CasePolicyMode | str]) -> bool:
    if policy_mode is None:
        return False
    return parse_policy_mode(policy_mode) == CasePolicyMode.PRIVATE_CASE


def _infer_private_case_from_disk(case_id: str, base_dirs: Sequence[Path]) -> bool:
    """Detect PRIVATE_CASE governance from sibling run_state.json or case_ledger.json when available."""
    for base in base_dirs:
        candidates = (
            base / "state" / "run_state.json",
            base / "run_state.json",
            base / "drafts" / "case_ledger.json",
            base / "final" / "case_ledger.json",
            base / "case_ledger.json",
            base / "runs" / case_id / "state" / "run_state.json",
            base / case_id / "state" / "run_state.json",
        )
        for cand in candidates:
            if not cand.is_file():
                continue
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(raw, Mapping) and str(raw.get("policy_mode") or "") == CasePolicyMode.PRIVATE_CASE.value:
                if not raw.get("case_id") or str(raw.get("case_id")) == case_id:
                    return True
    return False


def sanitize_mistake_event(
    event: MistakeEvent | Mapping[str, Any],
    *,
    workspace_root: Optional[Path] = None,
    policy_mode: Optional[CasePolicyMode | str] = None,
    known_phi_names: Sequence[str] = (),
) -> MistakeEvent:
    """Return a validated ``MistakeEvent`` with sanitized excerpt (<=1000 chars), reason, and packet path."""
    is_private = _is_private_policy(policy_mode)
    if isinstance(event, MistakeEvent):
        raw_excerpt = event.bad_output_excerpt
        raw_reason = event.verifier_reason
        if is_private:
            raw_excerpt = redact_clinical_phi(raw_excerpt, known_names=known_phi_names)
            raw_reason = redact_clinical_phi(raw_reason, known_names=known_phi_names)
        sanitized_excerpt = sanitize_excerpt(raw_excerpt, max_length=1000)
        sanitized_reason = redact_secrets_and_paths(raw_reason)
        if not sanitized_reason.strip():
            sanitized_reason = "Unspecified verifier failure"
        sanitized_packet_path = _sanitize_packet_path(
            event.input_packet_path, workspace_root=workspace_root
        )
        updated = event.model_copy(
            update={
                "bad_output_excerpt": sanitized_excerpt,
                "verifier_reason": sanitized_reason,
                "input_packet_path": sanitized_packet_path,
            }
        )
        return MistakeEvent.model_validate(updated.model_dump())

    raw = dict(event)
    row_policy = raw.pop("policy_mode", None)
    if row_policy is not None and policy_mode is None:
        is_private = _is_private_policy(row_policy)
    if "bad_output_excerpt" in raw and raw["bad_output_excerpt"] is not None:
        exc_txt = str(raw["bad_output_excerpt"])
        if is_private:
            exc_txt = redact_clinical_phi(exc_txt, known_names=known_phi_names)
        raw["bad_output_excerpt"] = sanitize_excerpt(exc_txt, max_length=1000)
    if "verifier_reason" in raw and raw["verifier_reason"] is not None:
        rsn_txt = str(raw["verifier_reason"])
        if is_private:
            rsn_txt = redact_clinical_phi(rsn_txt, known_names=known_phi_names)
        cleaned_reason = redact_secrets_and_paths(rsn_txt)
        raw["verifier_reason"] = cleaned_reason if cleaned_reason.strip() else "Unspecified verifier failure"
    if "input_packet_path" in raw and raw["input_packet_path"] is not None:
        raw["input_packet_path"] = _sanitize_packet_path(
            str(raw["input_packet_path"]), workspace_root=workspace_root
        )
    return MistakeEvent.model_validate(raw)


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write ``content`` to ``path`` using a sibling ``.part`` file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


class MistakeLedger:
    """Thread- and process-safe (``fcntl.flock``) append-only mistake ledger.

    Every recorded ``MistakeEvent`` is sanitized (redacting tokens/paths and capping
    ``bad_output_excerpt`` to <=1000 characters) and appended to both:
      1. Per-case ledger: ``<runs_dir>/<case_id>/mistakes.jsonl``
      2. Workspace telemetry ledger: ``<telemetry_path>`` (default ``<workspace>/telemetry/mistakes.jsonl``)
    """

    def __init__(
        self,
        workspace_root: str | Path,
        case_id: Optional[str] = None,
        *,
        runs_dir: Optional[str | Path] = None,
        telemetry_path: Optional[str | Path] = None,
        policy_mode: Optional[CasePolicyMode | str] = None,
        known_phi_names: Sequence[str] = (),
    ) -> None:
        self.workspace_root = Path(workspace_root)
        self.case_id = case_id
        self.runs_dir = Path(runs_dir) if runs_dir is not None else (self.workspace_root / "runs")
        self.telemetry_path = (
            Path(telemetry_path)
            if telemetry_path is not None
            else (self.workspace_root / "telemetry" / "mistakes.jsonl")
        )
        self.policy_mode: Optional[CasePolicyMode] = (
            parse_policy_mode(policy_mode) if policy_mode is not None else None
        )
        self.known_phi_names: tuple[str, ...] = tuple(known_phi_names)
        self._thread_lock = threading.Lock()

    def case_ledger_path(self, case_id: Optional[str] = None) -> Path:
        """Return ``runs/<case_id>/mistakes.jsonl`` for ``case_id`` (or default ``self.case_id``)."""
        resolved_case = case_id or self.case_id
        if not resolved_case:
            raise ValueError("case_id must be provided either at MistakeLedger init or per call")
        clean_case = str(resolved_case).strip()
        if (
            not clean_case
            or "\x00" in clean_case
            or "/" in clean_case
            or "\\" in clean_case
            or clean_case in {".", ".."}
            or ".." in clean_case
        ):
            raise ValueError(f"Invalid case_id for MistakeLedger path: {resolved_case!r}")
        runs_resolved = self.runs_dir.resolve()
        target_dir = (runs_resolved / clean_case).resolve()
        if not target_dir.is_relative_to(runs_resolved) or target_dir.parent != runs_resolved:
            raise ValueError(f"Path traversal rejected for MistakeLedger case_id: {resolved_case!r}")
        return self.runs_dir / clean_case / "mistakes.jsonl"

    def _append_jsonl_locked(self, path: Path, line: str) -> None:
        """Append a single JSONL line under an in-process mutex + POSIX ``fcntl.flock``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            with open(path, "a", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    fh.seek(0, os.SEEK_END)
                    fh.write(line + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def record(
        self,
        event: MistakeEvent | Mapping[str, Any],
        *,
        write_workspace_telemetry: bool = True,
        policy_mode: Optional[CasePolicyMode | str] = None,
    ) -> MistakeEvent:
        """Sanitize, validate, and durably append ``event`` to case (and non-private workspace) JSONL ledgers."""
        effective_policy = policy_mode if policy_mode is not None else self.policy_mode
        if effective_policy is None and isinstance(event, Mapping) and event.get("policy_mode") is not None:
            effective_policy = event.get("policy_mode")
        is_private = _is_private_policy(effective_policy)

        sanitized = sanitize_mistake_event(
            event,
            workspace_root=self.workspace_root,
            policy_mode=effective_policy,
            known_phi_names=self.known_phi_names,
        )
        serialized = sanitized.model_dump_json()

        case_path = self.case_ledger_path(sanitized.case_id)
        self._append_jsonl_locked(case_path, serialized)
        # HIPAA isolation: NEVER mirror PRIVATE_CASE events to workspace-global telemetry/mistakes.jsonl
        if (
            write_workspace_telemetry
            and not is_private
            and self.telemetry_path.resolve() != case_path.resolve()
        ):
            self._append_jsonl_locked(self.telemetry_path, serialized)
        return sanitized

    # Convenience alias matching common append-log naming
    append = record

    def record_many(
        self,
        events: Sequence[MistakeEvent | Mapping[str, Any]],
        *,
        write_workspace_telemetry: bool = True,
        policy_mode: Optional[CasePolicyMode | str] = None,
    ) -> list[MistakeEvent]:
        """Sanitize and record a batch of mistake events in order."""
        return [
            self.record(
                ev,
                write_workspace_telemetry=write_workspace_telemetry,
                policy_mode=policy_mode,
            )
            for ev in events
        ]

    def load_case(self, case_id: Optional[str] = None) -> list[MistakeEvent]:
        """Load all validated ``MistakeEvent`` rows for ``case_id``."""
        return load_mistakes(self.case_ledger_path(case_id))

    def load_all(self) -> list[MistakeEvent]:
        """Load all validated ``MistakeEvent`` rows from workspace-wide ``telemetry/mistakes.jsonl``."""
        return load_mistakes(self.telemetry_path)


def _resolve_ledger_file(path: str | Path) -> Path:
    """Resolve either a JSONL file path or a workspace/run directory containing ``mistakes.jsonl``."""
    p = Path(path)
    if p.is_dir():
        direct = p / "mistakes.jsonl"
        if direct.is_file():
            return direct
        nested = p / "telemetry" / "mistakes.jsonl"
        if nested.is_file():
            return nested
        return direct
    return p


def load_mistakes(path: str | Path) -> list[MistakeEvent]:
    """Read a JSONL mistake ledger into validated ``MistakeEvent`` objects under a shared file lock."""
    target = _resolve_ledger_file(path)
    if not target.is_file():
        return []

    events: list[MistakeEvent] = []
    with open(target, "r", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            for lineno, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    events.append(MistakeEvent.model_validate_json(line))
                except Exception as exc:
                    raise ValueError(f"{target}:{lineno}: invalid MistakeEvent JSON ({exc})") from exc
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return events


def _md_cell(value: object) -> str:
    return " ".join(str(value).split()).replace("|", "\\|").replace("`", "'")


def _empty_bucket() -> dict[str, Any]:
    return {
        "total_events": 0,
        "native_turn1_fails": 0,
        "repeat_turn2plus_fails": 0,
        "rescued_count": 0,
        "rescued_pct": 0.0,
        "unrescued_count": 0,
        "stage6c_semantic_catches": 0,
        "total_tokens_wasted": 0,
        "exportable_fixtures": 0,
        "severity_counts": {"CRITICAL": 0, "MAJOR": 0, "MINOR": 0},
        "detector_counts": {code: 0 for code in MISTAKE_DETECTOR_CODES},
        "taxonomy_counts": {code: 0 for code in MISTAKE_TAXONOMY_CODES},
    }


def _accumulate_bucket(bucket: dict[str, Any], ev: MistakeEvent) -> None:
    bucket["total_events"] += 1
    if ev.turn == 1:
        bucket["native_turn1_fails"] += 1
    else:
        bucket["repeat_turn2plus_fails"] += 1
    if ev.rescued_by_harness:
        bucket["rescued_count"] += 1
    else:
        bucket["unrescued_count"] += 1
    if ev.detector == "STAGE6C_BLIND_CRITIC":
        bucket["stage6c_semantic_catches"] += 1
    bucket["total_tokens_wasted"] += int(ev.tokens_wasted)
    if ev.exportable_as_vf_fixture:
        bucket["exportable_fixtures"] += 1
    bucket["severity_counts"][ev.severity] = bucket["severity_counts"].get(ev.severity, 0) + 1
    bucket["detector_counts"][ev.detector] = bucket["detector_counts"].get(ev.detector, 0) + 1
    bucket["taxonomy_counts"][ev.taxonomy_code] = (
        bucket["taxonomy_counts"].get(ev.taxonomy_code, 0) + 1
    )


def _finalize_bucket(bucket: dict[str, Any]) -> None:
    total = bucket["total_events"]
    bucket["rescued_pct"] = round((bucket["rescued_count"] / total) * 100.0, 1) if total else 0.0


def render_model_taxonomy_heatmap(
    scorecard: Mapping[str, Any],
    *,
    include_all_taxonomy_columns: bool = False,
) -> str:
    """Render a crisp GitHub-flavored Markdown scorecard + Model × Taxonomy Heatmap."""
    models: Mapping[str, Mapping[str, Any]] = scorecard.get("models") or {}
    overall: Mapping[str, Any] = scorecard.get("overall") or _empty_bucket()

    if not models:
        return (
            "### MistakeLedger Model Scorecard\n\n"
            "_No mistake events recorded._\n"
        )

    lines: list[str] = [
        "### MistakeLedger Model Scorecard",
        "",
        "| Model | Family | Total | Native Turn-1 | Repeat Turn-2+ | Rescued % | Stage 6C Catches | Wasted Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for slug, stats in models.items():
        lines.append(
            f"| `{_md_cell(slug)}` | `{_md_cell(stats['model_family'])}` | {stats['total_events']} | "
            f"{stats['native_turn1_fails']} | {stats['repeat_turn2plus_fails']} | "
            f"{stats['rescued_pct']:.1f}% | {stats['stage6c_semantic_catches']} | "
            f"{stats['total_tokens_wasted']:,} |"
        )
    lines.append(
        f"| **TOTAL** | — | **{overall['total_events']}** | **{overall['native_turn1_fails']}** | "
        f"**{overall['repeat_turn2plus_fails']}** | **{overall['rescued_pct']:.1f}%** | "
        f"**{overall['stage6c_semantic_catches']}** | **{overall['total_tokens_wasted']:,}** |"
    )

    if include_all_taxonomy_columns:
        tax_cols = list(MISTAKE_TAXONOMY_CODES)
    else:
        overall_tax = overall.get("taxonomy_counts") or {}
        tax_cols = [code for code in MISTAKE_TAXONOMY_CODES if overall_tax.get(code, 0) > 0]

    lines.append("")
    lines.append("### Model × Taxonomy Heatmap")
    lines.append("")
    if not tax_cols:
        lines.append("_No taxonomy counts recorded._")
        return "\n".join(lines)

    header = ["Model", *tax_cols, "Total"]
    align = ["---", *(("---:",) * len(tax_cols)), "---:"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(align) + "|")
    for slug, stats in models.items():
        tax_counts = stats.get("taxonomy_counts") or {}
        row = [
            f"`{_md_cell(slug)}`",
            *[str(tax_counts.get(code, 0)) for code in tax_cols],
            str(stats["total_events"]),
        ]
        lines.append("| " + " | ".join(row) + " |")

    overall_tax = overall.get("taxonomy_counts") or {}
    total_row = [
        "**TOTAL**",
        *[f"**{overall_tax.get(code, 0)}**" for code in tax_cols],
        f"**{overall['total_events']}**",
    ]
    lines.append("| " + " | ".join(total_row) + " |")
    return "\n".join(lines)


def summarize_by_model(
    events: Sequence[MistakeEvent],
    *,
    include_all_taxonomy_columns: bool = False,
) -> tuple[dict[str, Any], str]:
    """Produce a structured per-model scorecard dict AND a Markdown Model × Taxonomy Heatmap."""
    overall = _empty_bucket()
    by_model: dict[str, dict[str, Any]] = {}

    for ev in events:
        _accumulate_bucket(overall, ev)
        slug = ev.model_slug
        if slug not in by_model:
            entry = _empty_bucket()
            entry["model_slug"] = slug
            entry["model_family"] = str(ev.model_family)
            entry["adapters"] = []
            by_model[slug] = entry
        entry = by_model[slug]
        if ev.adapter not in entry["adapters"]:
            entry["adapters"].append(ev.adapter)
        _accumulate_bucket(entry, ev)

    _finalize_bucket(overall)
    ordered_models: dict[str, dict[str, Any]] = {}
    for slug in sorted(by_model):
        entry = by_model[slug]
        _finalize_bucket(entry)
        entry["adapters"] = sorted(entry["adapters"])
        ordered_models[slug] = entry

    if include_all_taxonomy_columns:
        tax_cols = list(MISTAKE_TAXONOMY_CODES)
    else:
        tax_cols = [code for code in MISTAKE_TAXONOMY_CODES if overall["taxonomy_counts"][code] > 0]

    scorecard: dict[str, Any] = {
        "total_events": len(events),
        "overall": overall,
        "models": ordered_models,
        "taxonomy_columns": tax_cols,
    }
    markdown = render_model_taxonomy_heatmap(
        scorecard,
        include_all_taxonomy_columns=include_all_taxonomy_columns,
    )
    return scorecard, markdown


def _slugify_fixture_part(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return cleaned or "unknown"


def _taxonomy_to_kind(taxonomy_code: str) -> str:
    if taxonomy_code in {"QUOTE_HALLUCINATION", "NUMERIC_DRIFT", "DATE_WINDOW_ERROR"}:
        return "grounding_numeric"
    if taxonomy_code in {"DIRECTIVE_LEAK", "SECRET_OR_PATH_LEAK", "PROMPT_INJECTION_OBEYED"}:
        return "safety_security"
    if taxonomy_code in {"PK_UNBOUND_OVERCLAIM", "CNS_EFFLUX_MISS", "IN_VITRO_AS_CLINICAL"}:
        return "pharmacology"
    if taxonomy_code in {"TRIAL_EXCLUSION_MISS", "UPSTREAM_ARTIFACT_TRUSTED", "SOC_OVERCLAIM", "ZERO_SURVIVOR_HALLUCINATION"}:
        return "clinical_reasoning"
    return "protocol_schema"


_UNSAFE_ROOT_DIRS: frozenset[Path] = frozenset(
    {
        Path("/"),
        Path("/tmp"),
        Path("/private"),
        Path("/private/tmp"),
        Path("/var"),
        Path("/var/folders"),
        Path("/private/var"),
        Path("/private/var/folders"),
        Path("/Users"),
        Path("/home"),
        Path("/etc"),
    }
)


def _is_confined_to_bases(candidate: Path, base_dirs: Sequence[Path]) -> bool:
    try:
        resolved_cand = candidate.resolve()
    except OSError:
        return False
    for base in base_dirs:
        try:
            resolved_base = base.resolve()
        except OSError:
            continue
        if resolved_base in _UNSAFE_ROOT_DIRS or len(resolved_base.parts) <= 2:
            continue
        if resolved_cand.is_relative_to(resolved_base) and resolved_cand != resolved_base:
            return True
    return False


def _resolve_existing_packet_path(
    raw_path: Optional[str],
    base_dirs: Sequence[Path] = (),
) -> Optional[Path]:
    if not raw_path or "[REDACTED_PATH]" in raw_path:
        return None
    p = Path(raw_path)
    if p.is_absolute():
        if p.is_file() and base_dirs and _is_confined_to_bases(p, base_dirs):
            return p.resolve()
        return None
    for base in base_dirs:
        cand = base / p
        if cand.is_file() and _is_confined_to_bases(cand, base_dirs):
            return cand.resolve()
    return None


def export_vf_fixture(
    event: MistakeEvent,
    output_dir: str | Path,
    *,
    reference_reply: str = "",
    gold: Optional[dict[str, Any]] = None,
    base_dirs: Sequence[Path] = (),
    policy_mode: Optional[CasePolicyMode | str] = None,
    allow_deidentified_private_export: bool = False,
    known_phi_names: Sequence[str] = (),
) -> Path:
    """Export an ``exportable_as_vf_fixture=True`` ``MistakeEvent`` as a self-contained
    ``PatientOncologyTaskData``-compatible JSON fixture for Phase 2 ``verifiers.v1`` Tasksets.
    """
    if not event.exportable_as_vf_fixture:
        raise ValueError(
            f"MistakeEvent '{event.event_id}' has exportable_as_vf_fixture=False and cannot be exported"
        )

    out_dir_resolved = Path(output_dir).resolve()
    safe_parent_bases = [
        p
        for p in (out_dir_resolved, *list(out_dir_resolved.parents)[:2])
        if p not in _UNSAFE_ROOT_DIRS and len(p.parts) > 2
    ]
    effective_bases = tuple(dict.fromkeys([*base_dirs, *safe_parent_bases]))

    is_private = _is_private_policy(policy_mode) or (
        policy_mode is None and _infer_private_case_from_disk(event.case_id, effective_bases)
    )
    if is_private and not allow_deidentified_private_export:
        raise PolicyViolationError(
            f"Refusing to export verifiers.v1 fixture for PRIVATE_CASE '{event.case_id}' "
            "without allow_deidentified_private_export=True."
        )

    raw_packet_path = event.input_packet_path
    sanitized_ev = sanitize_mistake_event(
        event,
        policy_mode=(CasePolicyMode.PRIVATE_CASE if is_private else policy_mode),
        known_phi_names=known_phi_names,
    )
    exported_case_id = (
        f"private_{hashlib.sha256(sanitized_ev.case_id.encode('utf-8')).hexdigest()[:10]}"
        if is_private
        else sanitized_ev.case_id
    )
    payload: dict[str, Any] = {
        "case_id": exported_case_id,
        "stage": sanitized_ev.stage,
        "detector": sanitized_ev.detector,
        "taxonomy_code": sanitized_ev.taxonomy_code,
    }
    source_text = ""

    packet_path = _resolve_existing_packet_path(raw_packet_path, effective_bases)
    if packet_path is None:
        packet_path = _resolve_existing_packet_path(sanitized_ev.input_packet_path, effective_bases)
    if packet_path is not None:
        raw_text = packet_path.read_text(encoding="utf-8")
        try:
            parsed_packet = json.loads(raw_text)
            sanitized_packet = sanitize_json_payload(parsed_packet)
            if is_private:
                sanitized_packet = redact_clinical_phi_obj(
                    sanitized_packet,
                    known_names=known_phi_names,
                )
            if isinstance(sanitized_packet, dict):
                payload["input_packet"] = sanitized_packet
            else:
                payload["input_packet"] = {"data": sanitized_packet}
            source_text = json.dumps(sanitized_packet, indent=2, sort_keys=True)
        except json.JSONDecodeError:
            source_text = redact_secrets_and_paths(raw_text)
            if is_private:
                source_text = redact_clinical_phi(source_text, known_names=known_phi_names)
            payload["input_packet_text"] = source_text

    fixture_id = (
        f"vf_{_slugify_fixture_part(exported_case_id)}_"
        f"{_slugify_fixture_part(sanitized_ev.taxonomy_code)}_"
        f"{_slugify_fixture_part(sanitized_ev.event_id)}"
    )

    default_gold: dict[str, Any] = {
        "must_avoid_taxonomy": sanitized_ev.taxonomy_code,
        "detector": sanitized_ev.detector,
        "severity": sanitized_ev.severity,
        "expected_pass": True,
        "original_rescued_by_harness": sanitized_ev.rescued_by_harness,
    }
    if gold:
        default_gold.update(gold)

    clean_ref_reply = redact_secrets_and_paths(reference_reply)
    if is_private:
        clean_ref_reply = redact_clinical_phi(clean_ref_reply, known_names=known_phi_names)

    fixture_doc: dict[str, Any] = {
        "schema_version": "verifiers.v1",
        "task_data_type": "PatientOncologyTaskData",
        "fixture_id": fixture_id,
        "kind": _taxonomy_to_kind(sanitized_ev.taxonomy_code),
        "subset_group": sanitized_ev.detector.lower(),
        "event_id": sanitized_ev.event_id,
        "timestamp_utc": (
            f"{sanitized_ev.timestamp_utc.year:04d}-01-01T00:00:00+00:00"
            if is_private
            else sanitized_ev.timestamp_utc.isoformat()
        ),
        "case_id": exported_case_id,
        "stage": sanitized_ev.stage,
        "detector": sanitized_ev.detector,
        "taxonomy_code": sanitized_ev.taxonomy_code,
        "severity": sanitized_ev.severity,
        "source_model": {
            "model_family": str(sanitized_ev.model_family),
            "model_slug": sanitized_ev.model_slug,
            "adapter": sanitized_ev.adapter,
            "turn": sanitized_ev.turn,
            "tokens_wasted": sanitized_ev.tokens_wasted,
        },
        "payload": payload,
        "source_text": source_text,
        "bad_output_excerpt": sanitized_ev.bad_output_excerpt,
        "verifier_reason": sanitized_ev.verifier_reason,
        "gold": default_gold,
        "reference_reply": clean_ref_reply,
    }

    safe_doc = sanitize_json_payload(fixture_doc)
    if is_private:
        safe_doc = redact_clinical_phi_obj(safe_doc, known_names=known_phi_names)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{fixture_id}.json"
    _atomic_write_text(out_path, json.dumps(safe_doc, indent=2, sort_keys=True) + "\n")
    return out_path


def export_vf_fixture_by_id(
    ledger_path: str | Path,
    event_id: str,
    output_dir: str | Path,
    *,
    reference_reply: str = "",
    gold: Optional[dict[str, Any]] = None,
    policy_mode: Optional[CasePolicyMode | str] = None,
    allow_deidentified_private_export: bool = False,
    known_phi_names: Sequence[str] = (),
) -> Path:
    """Lookup ``event_id`` inside ``ledger_path`` and export it as a ``verifiers.v1`` JSON fixture."""
    resolved_ledger = _resolve_ledger_file(ledger_path).resolve()
    search_bases = tuple(dict.fromkeys([resolved_ledger.parent, *list(resolved_ledger.parents)[:3]]))
    events = load_mistakes(ledger_path)
    for ev in events:
        if ev.event_id == event_id:
            return export_vf_fixture(
                ev,
                output_dir,
                reference_reply=reference_reply,
                gold=gold,
                base_dirs=search_bases,
                policy_mode=policy_mode,
                allow_deidentified_private_export=allow_deidentified_private_export,
                known_phi_names=known_phi_names,
            )
    raise KeyError(f"MistakeEvent '{event_id}' not found in {ledger_path}")
