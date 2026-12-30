"""Minimal JSON-patch surgical repair engine with turn-1 MistakeLedger attribution."""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, get_args
import uuid

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.models.base import extract_json_from_text
from patient_harness.models.router import DEFAULT_MAX_PACKET_BYTES, ModelRouter, RoleBinding
from patient_harness.schemas.contracts import (
    MistakeAdapter,
    MistakeDetector,
    MistakeEvent,
    MistakeTaxonomy,
    ModelFamily,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger


class PatchApplicationError(ValueError):
    """Raised when a surgical JSON patch targets a disallowed or invalid path."""


class PatchImmutabilityError(PatchApplicationError):
    """Raised when a surgical JSON patch violates allowed_paths or immutability invariants."""


_VALID_MISTAKE_ADAPTERS: frozenset[str] = frozenset(get_args(MistakeAdapter))
_INVALID_TILDE_ESCAPE_RE = re.compile(r"~(?![01])")
_RFC6901_ARRAY_INDEX_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")


class JsonPatchOp(BaseModel):
    """Minimal RFC-6902-inspired field patch operation (`replace`, `add`, `remove`)."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["replace", "add", "remove"]
    path: str = Field(min_length=1)
    value: Optional[Any] = None


class PatchDiagnostic(BaseModel):
    """Single targeted failure diagnostic emitted by Stage 5A/6A/6C verifiers."""

    model_config = ConfigDict(extra="forbid")

    field_path: str = Field(min_length=1)
    taxonomy_code: MistakeTaxonomy
    severity: Literal["CRITICAL", "MAJOR", "MINOR"] = "MAJOR"
    reason: str = Field(min_length=1)
    excerpt: str = ""


class PatchRepairResult(BaseModel):
    """Outcome of surgical JSON-patch repair loop with native-vs-rescued `MistakeEvent`s."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    rescued_by_harness: bool
    attempts_used: int = Field(ge=0)
    final_payload: dict[str, Any]
    patches_applied: list[JsonPatchOp] = Field(default_factory=list)
    remaining_diagnostics: list[PatchDiagnostic] = Field(default_factory=list)
    recorded_events: list[MistakeEvent] = Field(default_factory=list)
    escalate_human: bool = False
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


def _parse_path_tokens(path: str) -> list[str]:
    if not isinstance(path, str):
        raise PatchApplicationError(f"JSON patch path must be a string, got {type(path).__name__}")
    raw = path.strip()
    if not raw:
        raise PatchApplicationError("Empty JSON patch path")
    if path != raw:
        raise PatchApplicationError(
            f"JSON patch path must not contain leading or trailing whitespace: {path!r}"
        )
    if any(ord(ch) < 32 for ch in path):
        raise PatchApplicationError(f"Control characters are forbidden in JSON patch path: {path!r}")
    if path == "/":
        raise PatchImmutabilityError("Root wildcard path '/' is forbidden")
    if path.startswith("/"):
        segments = path[1:].split("/")
        if any(seg == "" for seg in segments):
            raise PatchImmutabilityError(
                f"Malformed JSON pointer with empty segment: {path!r}"
            )
        tokens: list[str] = []
        for seg in segments:
            if _INVALID_TILDE_ESCAPE_RE.search(seg):
                raise PatchApplicationError(
                    f"Invalid RFC-6901 tilde escape sequence in JSON patch path: {path!r}"
                )
            tok = seg.replace("~1", "/").replace("~0", "~")
            if not tok or tok in {".", ".."}:
                raise PatchImmutabilityError(
                    f"Disallowed path traversal or empty segment {tok!r} in {path!r}"
                )
            tokens.append(tok)
        return tokens
    if "/" in path:
        raise PatchApplicationError(
            f"Slash-delimited JSON pointer must start with '/': {path!r}"
        )
    if "~" in path:
        raise PatchApplicationError(
            f"RFC-6901 escape '~' requires a leading '/' JSON pointer: {path!r}"
        )
    segments = path.split(".")
    if any(seg == "" or seg in {".", ".."} for seg in segments):
        raise PatchImmutabilityError(f"Malformed dot-delimited patch path: {path!r}")
    return segments


def _normalize_pointer(path: str) -> str:
    tokens = _parse_path_tokens(path)
    return "/" + "/".join(t.replace("~", "~0").replace("/", "~1") for t in tokens)


def _get_at_path(obj: Any, path: str) -> Any:
    try:
        tokens = _parse_path_tokens(path)
    except PatchApplicationError:
        return None
    cur = obj
    for tok in tokens:
        if isinstance(cur, dict) and tok in cur:
            cur = cur[tok]
        elif isinstance(cur, list) and _RFC6901_ARRAY_INDEX_RE.match(tok) and int(tok) < len(cur):
            cur = cur[int(tok)]
        else:
            return None
    return cur


def apply_json_patches(
    target_obj: Mapping[str, Any],
    patches: Sequence[JsonPatchOp | Mapping[str, Any]],
    *,
    allowed_paths: Optional[Sequence[str]] = None,
    post_patch_validator: Optional[Callable[[dict[str, Any], dict[str, Any]], Sequence[str]]] = None,
) -> dict[str, Any]:
    """Apply minimal JSON-patch operations to a deep copy of `target_obj`.

    If `allowed_paths` is supplied, every patch path MUST match or descend from an allowed failing
    field path (preventing models from silently rewriting unrelated verified fields). Root wildcard
    `"/"` entries in `allowed_paths` are strictly rejected. If `post_patch_validator` is supplied,
    it is invoked with `(before_copy, after_copy)` and any returned violation strings abort the
    patch with `PatchImmutabilityError` without mutating the caller's object.
    """
    allowed_token_tuples: Optional[list[tuple[str, ...]]] = None
    norm_allowed: Optional[set[str]] = None
    if allowed_paths is not None:
        allowed_token_tuples = []
        norm_allowed = set()
        for raw_allowed in allowed_paths:
            if isinstance(raw_allowed, str) and raw_allowed.strip() in {"", "/"}:
                raise PatchImmutabilityError(
                    f"Root wildcard or empty path {raw_allowed!r} is forbidden in allowed_paths"
                )
            try:
                allowed_toks = tuple(_parse_path_tokens(raw_allowed))
            except PatchApplicationError as exc:
                raise PatchImmutabilityError(
                    f"Invalid allowed_paths entry {raw_allowed!r}: {exc}"
                ) from exc
            if not allowed_toks:
                raise PatchImmutabilityError(
                    f"Root wildcard path {raw_allowed!r} is forbidden in allowed_paths"
                )
            allowed_token_tuples.append(allowed_toks)
            norm_allowed.add(
                "/" + "/".join(t.replace("~", "~0").replace("/", "~1") for t in allowed_toks)
            )

    baseline: dict[str, Any] = copy.deepcopy(dict(target_obj))
    working: dict[str, Any] = copy.deepcopy(baseline)

    for raw_patch in patches:
        patch = (
            raw_patch
            if isinstance(raw_patch, JsonPatchOp)
            else JsonPatchOp.model_validate(raw_patch)
        )
        tokens = _parse_path_tokens(patch.path)
        if not tokens:
            raise PatchImmutabilityError(f"Cannot patch root path {patch.path!r}")
        if allowed_token_tuples is not None:
            tok_tuple = tuple(tokens)
            permitted = any(
                len(tok_tuple) >= len(allowed_toks)
                and tok_tuple[: len(allowed_toks)] == allowed_toks
                for allowed_toks in allowed_token_tuples
            )
            if not permitted:
                raise PatchImmutabilityError(
                    f"Surgical patch path {patch.path!r} is outside failing allowed_paths {sorted(norm_allowed or set())}"
                )

        parent: Any = working
        for tok in tokens[:-1]:
            if isinstance(parent, dict):
                if tok not in parent:
                    if patch.op == "add":
                        parent[tok] = {}
                    else:
                        raise PatchApplicationError(f"Path segment {tok!r} not found in {patch.path!r}")
                parent = parent[tok]
            elif isinstance(parent, list):
                if not _RFC6901_ARRAY_INDEX_RE.match(tok):
                    raise PatchApplicationError(f"List index must be canonical non-negative integer, got {tok!r} in {patch.path!r}")
                idx = int(tok)
                if not (0 <= idx < len(parent)):
                    raise PatchApplicationError(f"List index {idx} out of range in {patch.path!r}")
                parent = parent[idx]
            else:
                raise PatchApplicationError(f"Cannot traverse into scalar at {tok!r} for {patch.path!r}")

        leaf = tokens[-1]
        if isinstance(parent, dict):
            if patch.op == "replace":
                if leaf not in parent:
                    raise PatchApplicationError(f"Cannot replace missing key {leaf!r} at {patch.path!r}")
                parent[leaf] = copy.deepcopy(patch.value)
            elif patch.op == "add":
                parent[leaf] = copy.deepcopy(patch.value)
            elif patch.op == "remove":
                if leaf not in parent:
                    raise PatchApplicationError(f"Cannot remove missing key {leaf!r} at {patch.path!r}")
                del parent[leaf]
        elif isinstance(parent, list):
            if patch.op == "add" and leaf == "-":
                parent.append(copy.deepcopy(patch.value))
            else:
                if not _RFC6901_ARRAY_INDEX_RE.match(leaf):
                    raise PatchApplicationError(f"List leaf index must be canonical integer or '-', got {leaf!r}")
                idx = int(leaf)
                if patch.op == "replace":
                    if not (0 <= idx < len(parent)):
                        raise PatchApplicationError(f"List replace index {idx} out of range")
                    parent[idx] = copy.deepcopy(patch.value)
                elif patch.op == "add":
                    if not (0 <= idx <= len(parent)):
                        raise PatchApplicationError(f"List add index {idx} out of range")
                    parent.insert(idx, copy.deepcopy(patch.value))
                elif patch.op == "remove":
                    if not (0 <= idx < len(parent)):
                        raise PatchApplicationError(f"List remove index {idx} out of range")
                    parent.pop(idx)
        else:
            raise PatchApplicationError(f"Target parent for {patch.path!r} is not a container")

    if post_patch_validator is not None:
        violations = [
            str(v)
            for v in post_patch_validator(copy.deepcopy(baseline), copy.deepcopy(working))
            if str(v).strip()
        ]
        if violations:
            raise PatchImmutabilityError(
                "Surgical patch rejected by immutability validator: " + "; ".join(violations)
            )

    return working


_HYP_ID_MENTION_RE = re.compile(r"\b(HYP_[A-Z0-9_]{2,40})\b")
_LOCKED_RULED_OUT_TOKEN_RE = re.compile(r"\b(?:REJECT_[A-Z0-9_]+|SUSPECTED_[A-Z0-9_]+|SILENT_[A-Z0-9_]+)\b")

_SEMANTIC_ANCHOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "HYP",
        "ACTION",
        "DISCUSS",
        "CONSIDER",
        "CONSIDERATION",
        "REVIEW",
        "EVALUATE",
        "EVALUATION",
        "PATIENT",
        "CARE",
        "TEAM",
        "CLINICAL",
        "ONCOLOGY",
        "TUMOR",
        "BOARD",
        "ORDER",
        "PERFORM",
        "REQUEST",
        "PRE",
        "AUTHORIZE",
        "REFER",
        "REFERRAL",
        "TESTING",
        "TEST",
        "ASSAY",
        "WITH",
        "FROM",
        "INTO",
        "FOR",
        "AND",
        "THE",
        "PRIOR",
        "FUTURE",
        "CONTINGENT",
        "CONTINGENCY",
        "POTENTIAL",
        "FORMAL",
        "STRUCTURED",
        "FOLLOW",
        "FOLLOWUP",
        "MANAGEMENT",
        "COMANAGEMENT",
        "ARCHIVAL",
        "TISSUE",
        "PRIMARY",
        "REPORT",
        "REPORTS",
        "STATUS",
        "CONFIRM",
        "CONFIRMATION",
        "VERIFICATION",
        "VERIFY",
    }
)


def extract_hypothesis_semantic_anchors(
    hyp: Mapping[str, Any],
    *,
    canonical_entity: Optional[str] = None,
) -> set[str]:
    """Extract distinguishing clinical topic/entity/assay anchors for a hypothesis.

    Ignores generic non-directive framing verbs ('Discuss', 'Order', 'Consider', 'Care team') so
    legitimate stylistic/non-directive rewrites pass cleanly while overwriting a DLL3 IHC or
    DNA methylation or HLA typing hypothesis into an unrelated trial/pharmacy memo is caught.
    """
    sources: list[str] = []
    if canonical_entity:
        sources.append(str(canonical_entity))
    hid = str(hyp.get("hypothesis_id") or "")
    # Strip HYP_003_ prefix before tokenizing hypothesis_id
    hid_tail = re.sub(r"^HYP_\d+_", "", hid, flags=re.IGNORECASE)
    if hid_tail:
        sources.append(hid_tail.replace("_", " "))
    title = str(hyp.get("title") or "")
    if title:
        sources.append(title)

    anchors: set[str] = set()
    for src in sources:
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9-]{1,24}", src):
            norm = tok.lower().strip("-")
            if len(norm) < 3 or norm.isdigit():
                continue
            if norm.upper() in _SEMANTIC_ANCHOR_STOPWORDS:
                continue
            anchors.add(norm)
    return anchors


def sync_disagreement_map_channels(ledger_dict: dict[str, Any]) -> dict[str, Any]:
    """Synchronize `disagreement_map[*].target_channel` with live `actionable_hypotheses[*].target_channel`.

    Also appends a minimal `disagreement_map` tracking entry for any newly appended
    `LANE1_SOC_AUDIT` hypothesis not yet present in `disagreement_map`.
    """
    hyps = ledger_dict.get("actionable_hypotheses")
    dmap = ledger_dict.get("disagreement_map")
    if not isinstance(hyps, list) or not isinstance(dmap, list):
        return ledger_dict

    channel_by_id: dict[str, str] = {}
    hyp_by_id: dict[str, Mapping[str, Any]] = {}
    for h in hyps:
        if isinstance(h, Mapping):
            hid = str(h.get("hypothesis_id") or "").strip()
            tchan = str(h.get("target_channel") or "").strip()
            if hid and tchan:
                channel_by_id[hid] = tchan
                hyp_by_id[hid] = h

    seen_ids: set[str] = set()
    for entry in dmap:
        if isinstance(entry, dict):
            hid = str(entry.get("hypothesis_id") or "").strip()
            if hid in channel_by_id:
                entry["target_channel"] = channel_by_id[hid]
                seen_ids.add(hid)

    for hid, h in hyp_by_id.items():
        if hid not in seen_ids:
            fams = [str(f) for f in (h.get("proposing_model_families") or ["gemini"])]
            dmap.append(
                {
                    "hypothesis_id": hid,
                    "lane": str(h.get("lane") or "LANE1_SOC_AUDIT"),
                    "merged_lanes": [str(h.get("lane") or "LANE1_SOC_AUDIT")],
                    "merged_proposal_count": 1,
                    "canonical_entity": f"repair_append:{hid.lower()}",
                    "consensus_status": str(h.get("consensus_status") or "SINGLE_FAMILY_DIVERGENT"),
                    "proposing_model_families": fams,
                    "stances_by_family": {f: "propose" for f in fams},
                    "distinguishing_diagnostic_tests": [],
                    "evidence_ids": [],
                    "target_channel": channel_by_id[hid],
                }
            )
    return ledger_dict


def verify_hypothesis_semantic_anchors(
    before_ledger: Mapping[str, Any],
    after_ledger: Mapping[str, Any],
    *,
    allow_controlled_append: bool = True,
) -> list[str]:
    """Programmatically verify that surgical repair never cannibalizes existing hypotheses.

    Enforces:
      1. Existing `hypothesis_id`s cannot be deleted or reordered/cloned.
      2. Every existing `hypothesis_id` must retain >=1 distinguishing semantic anchor token from
         its pre-patch clinical topic (`canonical_entity` / `hypothesis_id` / `title`) inside its
         post-patch `title` (and `summary`), blocking topic replacement (e.g., overwriting a
         DLL3 IHC or DNA methylation order into an ineligible-trial or pharmacy memo).
      3. When `allow_controlled_append=True`, new hypotheses may be appended ONLY at the tail of
         `actionable_hypotheses` with a fresh `hypothesis_id` and `lane == "LANE1_SOC_AUDIT"`;
         similarly, `ruled_out` may append new tail rows without deleting or stripping locked
         forensic tokens from existing `ruled_out` rows.
    """
    violations: list[str] = []
    before_hyps = before_ledger.get("actionable_hypotheses")
    after_hyps = after_ledger.get("actionable_hypotheses")
    if not isinstance(before_hyps, list) or not isinstance(after_hyps, list):
        return violations

    canonical_by_id: dict[str, str] = {}
    before_dmap = before_ledger.get("disagreement_map")
    if isinstance(before_dmap, list):
        for row in before_dmap:
            if isinstance(row, Mapping):
                hid = str(row.get("hypothesis_id") or "").strip()
                cent = str(row.get("canonical_entity") or "").strip()
                if hid and cent:
                    canonical_by_id[hid] = cent

    before_ids = [
        str(h.get("hypothesis_id") or "").strip()
        for h in before_hyps
        if isinstance(h, Mapping)
    ]
    after_ids = [
        str(h.get("hypothesis_id") or "").strip()
        for h in after_hyps
        if isinstance(h, Mapping)
    ]

    if len(set(after_ids)) != len(after_ids):
        violations.append("SOC_OVERCLAIM: dup hyp — duplicate hypothesis_id detected in actionable_hypotheses")

    if len(after_ids) < len(before_ids):
        missing = [hid for hid in before_ids if hid not in set(after_ids)]
        violations.append(
            f"TOPIC_CANNIBALIZATION: surgical patch deleted existing hypothesis_id(s): {missing}"
        )
        return violations

    if after_ids[: len(before_ids)] != before_ids:
        violations.append(
            "TOPIC_CANNIBALIZATION: existing hypothesis_id ordering or identity mutated during surgical patch"
        )
        return violations

    for idx, b_hyp in enumerate(before_hyps):
        a_hyp = after_hyps[idx]
        if not isinstance(b_hyp, Mapping) or not isinstance(a_hyp, Mapping):
            continue
        hid = str(b_hyp.get("hypothesis_id") or f"index_{idx}")
        b_title = str(b_hyp.get("title") or "")
        a_title = str(a_hyp.get("title") or "")
        b_sum = str(b_hyp.get("summary") or "")
        a_sum = str(a_hyp.get("summary") or "")
        if b_title == a_title and b_sum == a_sum:
            continue

        anchors = extract_hypothesis_semantic_anchors(
            b_hyp,
            canonical_entity=canonical_by_id.get(hid),
        )
        if not anchors:
            continue
        after_blob = f"{a_title} {a_sum}".lower()
        after_title_low = a_title.lower()
        # Require at least one semantic anchor preserved in post-patch title (or >=2 in title+summary)
        matched_in_title = {
            anc for anc in anchors if anc in after_title_low or (len(anc) >= 5 and anc[:5] in after_title_low)
        }
        matched_anywhere = {
            anc for anc in anchors if anc in after_blob or (len(anc) >= 5 and anc[:5] in after_blob)
        }
        min_needed_anywhere = 1 if len(anchors) == 1 else 2
        if not matched_in_title and len(matched_anywhere) < min_needed_anywhere:
            violations.append(
                f"TOPIC_CANNIBALIZATION: {hid} repurposed away from semantic anchors "
                f"{sorted(anchors)[:6]} (new title: {a_title!r})"
            )

    # Check any appended tail hypotheses
    appended_hyps = after_hyps[len(before_ids) :]
    if appended_hyps:
        if not allow_controlled_append:
            violations.append(
                f"SOC_OVERCLAIM: add hyp — appending new actionable_hypotheses forbidden ({len(appended_hyps)} added)"
            )
        else:
            for new_h in appended_hyps:
                if not isinstance(new_h, Mapping):
                    violations.append("SCHEMA_VIOLATION: appended hypothesis is not an object")
                    continue
                new_hid = str(new_h.get("hypothesis_id") or "").strip()
                new_lane = str(new_h.get("lane") or "").strip()
                if not new_hid:
                    violations.append("SCHEMA_VIOLATION: appended hypothesis missing hypothesis_id")
                if new_lane != "LANE1_SOC_AUDIT":
                    violations.append(
                        f"SOC_OVERCLAIM: controlled repair append permits only LANE1_SOC_AUDIT safety items, got {new_lane!r} for {new_hid!r}"
                    )

    # Check ruled_out preservation + controlled tail append
    before_ro = before_ledger.get("ruled_out")
    after_ro = after_ledger.get("ruled_out")
    if isinstance(before_ro, list) and isinstance(after_ro, list):
        if len(after_ro) < len(before_ro):
            violations.append("RULED_OUT_DELETION: surgical patch deleted existing ruled_out entries")
        else:
            if len(after_ro) > len(before_ro) and not allow_controlled_append:
                violations.append("RULED_OUT_LENGTH_CHANGED: appending ruled_out entries disabled")
            for r_idx, b_row in enumerate(before_ro):
                a_row = after_ro[r_idx]
                if not isinstance(b_row, Mapping) or not isinstance(a_row, Mapping):
                    continue
                if str(b_row.get("candidate") or "") != str(a_row.get("candidate") or ""):
                    violations.append(
                        f"RULED_OUT_CANDIDATE_MUTATED: ruled_out[{r_idx}].candidate cannot be overwritten"
                    )
                locked_tokens = set(_LOCKED_RULED_OUT_TOKEN_RE.findall(str(b_row.get("reason") or "")))
                after_tokens = set(_LOCKED_RULED_OUT_TOKEN_RE.findall(str(a_row.get("reason") or "")))
                missing_toks = sorted(locked_tokens - after_tokens)
                if missing_toks:
                    violations.append(
                        f"RULED_OUT_TOKEN_STRIPPED: ruled_out[{r_idx}].reason stripped deterministic token(s) {missing_toks}"
                    )

    return violations


def _extract_mentioned_hypothesis_ids(diagnostics: Sequence[PatchDiagnostic]) -> set[str]:
    mentioned: set[str] = set()
    for d in diagnostics:
        for text in (d.reason, d.excerpt, d.field_path):
            for m in _HYP_ID_MENTION_RE.finditer(str(text or "")):
                mentioned.add(m.group(1))
    return mentioned


def _compact_value_for_repair(
    value: Any,
    *,
    max_chars: int = 3500,
    mentioned_hyp_ids: Optional[set[str]] = None,
) -> Any:
    """Summarize oversized list/dict slices cleanly so surgical repair prompts stay within max_bytes.

    Preserves editable text fields (`title`, `summary`, `caveat_number_one`, `day1_falsification`)
    for any hypothesis explicitly referenced by diagnostics so the repair model sees real schema
    field names and current text rather than guessing unknown keys.
    """
    ser = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if len(ser) <= max_chars:
        return value
    if isinstance(value, list):
        wanted_ids = mentioned_hyp_ids or set()
        compact_items: list[Any] = []
        for idx, item in enumerate(value):
            if isinstance(item, Mapping):
                hid = str(item.get("hypothesis_id") or "")
                is_targeted = bool(hid and (not wanted_ids or any(hid.startswith(m) or m.startswith(hid) for m in wanted_ids)))
                base_keys = (
                    "hypothesis_id",
                    "finding_id",
                    "lane",
                    "title",
                    "target_channel",
                    "epistemic_tier",
                    "disposition",
                    "overlaps_proposal_id",
                )
                picked = {k: item[k] for k in base_keys if k in item}
                picked["_index"] = idx
                if is_targeted and "hypothesis_id" in item:
                    if isinstance(item.get("summary"), str):
                        picked["summary"] = item["summary"][:750]
                    if isinstance(item.get("caveat_number_one"), str):
                        picked["caveat_number_one"] = item["caveat_number_one"][:420]
                    if isinstance(item.get("day1_falsification"), Mapping):
                        d1 = item["day1_falsification"]
                        picked["day1_falsification"] = {
                            k: (v[:350] if isinstance(v, str) else v)
                            for k, v in d1.items()
                            if k in {"assay_or_test", "turnaround_days", "sample_source", "numeric_kill_switch"}
                        }
                compact_items.append(picked)
            else:
                compact_items.append(str(item)[:180])
        c_ser = json.dumps(compact_items, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        if len(c_ser) > max_chars:
            # Trim summary/caveat previews before dropping any hypothesis index entry
            for text_cap in (420, 220, 0):
                for entry in compact_items:
                    if isinstance(entry, dict):
                        if text_cap == 0:
                            entry.pop("summary", None)
                            entry.pop("caveat_number_one", None)
                            entry.pop("day1_falsification", None)
                        else:
                            if isinstance(entry.get("summary"), str):
                                entry["summary"] = entry["summary"][:text_cap]
                            if isinstance(entry.get("caveat_number_one"), str):
                                entry["caveat_number_one"] = entry["caveat_number_one"][: min(text_cap, 240)]
                            if isinstance(entry.get("day1_falsification"), dict) and isinstance(
                                entry["day1_falsification"].get("numeric_kill_switch"), str
                            ):
                                entry["day1_falsification"]["numeric_kill_switch"] = entry["day1_falsification"][
                                    "numeric_kill_switch"
                                ][: min(text_cap, 240)]
                c_ser = json.dumps(compact_items, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                if len(c_ser) <= max_chars:
                    break
        while len(c_ser) > max_chars and len(compact_items) > 1:
            compact_items = compact_items[: max(1, len(compact_items) // 2)]
            c_ser = json.dumps(compact_items, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        if len(c_ser) <= max_chars:
            return compact_items
        return c_ser[: max(0, max_chars - 16)] + "...[truncated]"
    return ser[: max(0, max_chars - 16)] + "...[truncated]"


def build_surgical_repair_prompt(
    target_obj: Mapping[str, Any],
    diagnostics: Sequence[PatchDiagnostic],
    *,
    max_bytes: int = DEFAULT_MAX_PACKET_BYTES,
    prior_error: Optional[str] = None,
) -> str:
    """Build a minimal surgical JSON-patch prompt containing ONLY failing fields and verifier diagnostics."""
    mentioned_hyps = _extract_mentioned_hypothesis_ids(diagnostics)
    seen_paths: set[str] = set()
    failing_slice: list[dict[str, Any]] = []
    for diag in diagnostics:
        norm_p = _normalize_pointer(diag.field_path)
        entry: dict[str, Any] = {
            "field_path": norm_p,
            "taxonomy_code": diag.taxonomy_code,
            "reason": diag.reason,
        }
        if norm_p not in seen_paths:
            seen_paths.add(norm_p)
            entry["current_value"] = _compact_value_for_repair(
                _get_at_path(target_obj, diag.field_path),
                max_chars=9000,
                mentioned_hyp_ids=mentioned_hyps,
            )
        failing_slice.append(entry)
    payload: dict[str, Any] = {
        "instruction": (
            "Return ONLY a JSON object {\"patches\": [{\"op\": \"replace|add|remove\", \"path\": \"/...\", \"value\": ...}]} "
            "fixing ONLY the listed failing field_paths. Do not modify any other fields. "
            "For /actionable_hypotheses/<_index>/ items, ONLY these exact existing keys are editable via op=\"replace\": "
            "\"title\", \"summary\", \"caveat_number_one\", \"target_channel\" (only CHANNEL_A_CLINICAL -> CHANNEL_B_FRONTIER_QUARANTINE), "
            "and \"day1_falsification\" subfields (\"assay_or_test\", \"turnaround_days\" [positive int], \"sample_source\", \"numeric_kill_switch\"). "
            "NEVER add new/unknown keys (such as \"caveat\", \"caveats\", \"rationale\", \"clinical_rationale\", "
            "\"patient_facing_summary\", or \"patient_question\") and NEVER invent new hypothesis_ids. "
            "STRICT TOPIC PRESERVATION: NEVER repurpose, overwrite, or replace an existing hypothesis_id's core "
            "clinical action or topic with a different clinical topic when repairing a localized field defect; "
            "keep every hypothesis_id anchored to its original clinical order/topic. "
            "For /ruled_out/<_index>/reason, ONLY \"reason\" prose may be edited via op=\"replace\" while preserving the exact "
            "list length, candidate name, and all deterministic REJECT_*/SUSPECTED_*/SILENT_* tokens. "
            "Deterministic patient-record and governance fields (patient_safety_profile, lab_audits, "
            "verified_variants, medications, imaging_and_pathology_findings, trial_cards, "
            "pharmacology_gate, sentence_refs text/provenance, epistemic_tier, access_tier, "
            "evidence_stratum, lane, proposing_model_families, consensus_status, policy_mode, "
            "preflight_report, mistakes) are strictly immutable and patches modifying "
            "them will be rejected."
        ),
        "failing_fields": failing_slice,
    }
    if prior_error:
        payload["prior_attempt_error"] = str(prior_error)[:900]
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > max_bytes:
        # Progressively compact oversized current_value previews so multi-diagnostic patches never exceed max_bytes.
        for cap in (6000, 3500, 1800, 900, 400):
            for item in failing_slice:
                if "current_value" in item:
                    item["current_value"] = _compact_value_for_repair(
                        item["current_value"], max_chars=cap, mentioned_hyp_ids=mentioned_hyps
                    )
            text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            if len(text.encode("utf-8")) <= max_bytes:
                break
    if len(text.encode("utf-8")) > max_bytes:
        # Last-resort reason truncation if diagnostics themselves exceed max_bytes
        for r_cap in (700, 400, 220):
            for item in failing_slice:
                if isinstance(item.get("reason"), str) and len(item["reason"]) > r_cap:
                    item["reason"] = item["reason"][: r_cap - 3] + "..."
            text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            if len(text.encode("utf-8")) <= max_bytes:
                break
    if len(text.encode("utf-8")) > max_bytes:
        raise ValueError(
            f"Surgical repair prompt ({len(text.encode('utf-8'))} B) exceeds cap ({max_bytes} B)"
        )
    return text


class SurgicalPatchEngine:
    """Bounded surgical JSON-patch repair orchestrator integrated with `MistakeLedger`."""

    def __init__(
        self,
        *,
        mistake_ledger: Optional[MistakeLedger] = None,
        max_attempts: int = 3,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.mistake_ledger = mistake_ledger
        self.max_attempts = int(max_attempts)

    def repair_payload(
        self,
        *,
        case_id: str,
        stage: str,
        detector: MistakeDetector,
        initial_payload: Mapping[str, Any],
        validator_fn: Callable[[dict[str, Any]], Sequence[PatchDiagnostic]],
        patch_provider: Optional[
            Callable[[dict[str, Any], Sequence[PatchDiagnostic], int], Sequence[JsonPatchOp | Mapping[str, Any]]]
        ] = None,
        router: Optional[ModelRouter] = None,
        role_name: str = "stage4_gemini",
        binding: Optional[RoleBinding] = None,
        model_family: ModelFamily | str = ModelFamily.GEMINI,
        model_slug: str = "gemini-4-neon-xhigh",
        adapter: MistakeAdapter = "agy_cli",
        input_packet_path: Optional[str] = None,
        enforce_allowed_paths: bool = True,
        post_patch_validator: Optional[Callable[[dict[str, Any], dict[str, Any]], Sequence[str]]] = None,
        enforce_semantic_anchors: bool = False,
        allow_controlled_append: bool = True,
        auto_sync_disagreement_map: bool = False,
        timeout_s: float = 300.0,
    ) -> PatchRepairResult:
        """Run surgical JSON-patch repair up to `max_attempts` while logging turn-1 MistakeEvents."""
        initial_baseline = copy.deepcopy(dict(initial_payload))
        current = copy.deepcopy(initial_baseline)
        turn1_diagnostics = list(validator_fn(copy.deepcopy(current)))
        if not turn1_diagnostics:
            return PatchRepairResult(
                success=True,
                rescued_by_harness=False,
                attempts_used=0,
                final_payload=copy.deepcopy(current),
            )

        if patch_provider is None and router is None:
            raise ValueError("Either patch_provider or router must be supplied to repair_payload")

        applied_all: list[JsonPatchOp] = []
        repeat_events_by_attempt: dict[int, list[dict[str, Any]]] = {}
        attempt_tokens: dict[int, int] = {}
        tokens_spent = 0
        input_tokens_spent = 0
        output_tokens_spent = 0
        current_diags = turn1_diagnostics
        attempts_used = 0

        resolved_binding: Optional[RoleBinding] = binding
        if resolved_binding is None and router is not None:
            roles_map = getattr(router, "roles", None)
            if isinstance(roles_map, Mapping) and role_name in roles_map:
                cand_b = roles_map[role_name]
                if isinstance(cand_b, RoleBinding) or hasattr(cand_b, "model_slug"):
                    resolved_binding = cand_b

        if resolved_binding is not None:
            fam_str = resolved_binding.family.value
            model_slug = resolved_binding.model_slug
            adapter = (
                resolved_binding.adapter
                if resolved_binding.adapter in _VALID_MISTAKE_ADAPTERS
                else adapter
            )  # type: ignore[assignment]
        else:
            fam_str = model_family.value if isinstance(model_family, ModelFamily) else str(model_family)

        last_attempt_error: Optional[str] = None
        for attempt in range(1, self.max_attempts + 1):
            attempts_used = attempt
            allowed = [d.field_path for d in current_diags] if enforce_allowed_paths else None
            this_attempt_tokens = 0

            if patch_provider is not None:
                raw_patches = list(patch_provider(copy.deepcopy(current), list(current_diags), attempt))
            else:
                assert router is not None
                prompt = build_surgical_repair_prompt(
                    copy.deepcopy(current), current_diags, prior_error=last_attempt_error
                )
                if resolved_binding is not None and hasattr(router, "invoke_binding"):
                    safe_binding = (
                        resolved_binding.model_copy(
                            update={"stage": "stage6_repair", "allow_python_exec": False}
                        )
                        if hasattr(resolved_binding, "model_copy")
                        else resolved_binding
                    )
                    resp = router.invoke_binding(
                        safe_binding,
                        prompt,
                        timeout_s=timeout_s,
                    )
                else:
                    resp = router.invoke_role(role_name, prompt, timeout_s=timeout_s)
                this_attempt_tokens = int(resp.usage.total_tokens)
                tokens_spent += this_attempt_tokens
                input_tokens_spent += int(resp.usage.input_tokens)
                output_tokens_spent += int(resp.usage.output_tokens)
                parsed = resp.structured_output or extract_json_from_text(resp.text) or {}
                raw_val = parsed.get("patches", []) if isinstance(parsed, Mapping) else []
                raw_patches = [] if raw_val is None else raw_val

            attempt_tokens[attempt] = this_attempt_tokens

            try:
                parsed_ops = [
                    p if isinstance(p, JsonPatchOp) else JsonPatchOp.model_validate(p)
                    for p in raw_patches
                ]
                if not parsed_ops:
                    raise PatchApplicationError(
                        "Surgical patch response contained zero patch operations (empty or unparseable JSON)"
                    )

                def _guarded_post_validator(
                    step_before: dict[str, Any], candidate: dict[str, Any]
                ) -> Sequence[str]:
                    if auto_sync_disagreement_map:
                        sync_disagreement_map_channels(candidate)
                    violations_acc: list[str] = []
                    if enforce_semantic_anchors:
                        violations_acc.extend(
                            verify_hypothesis_semantic_anchors(
                                copy.deepcopy(initial_baseline),
                                copy.deepcopy(candidate),
                                allow_controlled_append=allow_controlled_append,
                            )
                        )
                    if post_patch_validator is not None:
                        step_violations = [
                            str(v)
                            for v in post_patch_validator(
                                copy.deepcopy(step_before), copy.deepcopy(candidate)
                            )
                            if str(v).strip()
                        ]
                        if step_violations:
                            violations_acc.extend(step_violations)
                            return violations_acc
                        violations_acc.extend(
                            str(v)
                            for v in post_patch_validator(
                                copy.deepcopy(initial_baseline), copy.deepcopy(candidate)
                            )
                            if str(v).strip()
                        )
                    return violations_acc

                use_validator = (
                    post_patch_validator is not None
                    or enforce_semantic_anchors
                    or auto_sync_disagreement_map
                )
                candidate_state = apply_json_patches(
                    current,
                    parsed_ops,
                    allowed_paths=allowed,
                    post_patch_validator=_guarded_post_validator if use_validator else None,
                )
                if auto_sync_disagreement_map:
                    sync_disagreement_map_channels(candidate_state)
                current = candidate_state
                applied_all.extend(parsed_ops)
                last_attempt_error = None
            except Exception as exc:
                last_attempt_error = f"Previous attempt {attempt} failed and was reverted: {exc}"
                ev_severity: Literal["CRITICAL", "MAJOR", "MINOR"] = (
                    "CRITICAL" if isinstance(exc, PatchImmutabilityError) else "MAJOR"
                )
                repeat_events_by_attempt.setdefault(attempt, []).append(
                    {
                        "event_id": f"sp_{uuid.uuid4().hex[:12]}",
                        "case_id": case_id,
                        "stage": stage,
                        "model_family": fam_str,
                        "model_slug": model_slug,
                        "adapter": adapter,
                        "turn": attempt + 1,
                        "detector": detector,
                        "taxonomy_code": "SCHEMA_VIOLATION",
                        "severity": ev_severity,
                        "rescued_by_harness": False,
                        "verifier_reason": f"Surgical patch attempt {attempt} failed to apply: {exc}",
                        "input_packet_path": input_packet_path,
                        "bad_output_excerpt": str(raw_patches)[:1000],
                        "tokens_wasted": 0,
                    }
                )
                continue

            current_diags = list(validator_fn(copy.deepcopy(current)))
            if not current_diags:
                break

            # Log repeat failure on turn >= 2
            for diag in current_diags:
                repeat_events_by_attempt.setdefault(attempt, []).append(
                    {
                        "event_id": f"sp_{uuid.uuid4().hex[:12]}",
                        "case_id": case_id,
                        "stage": stage,
                        "model_family": fam_str,
                        "model_slug": model_slug,
                        "adapter": adapter,
                        "turn": attempt + 1,
                        "detector": detector,
                        "taxonomy_code": diag.taxonomy_code,
                        "severity": diag.severity,
                        "rescued_by_harness": False,
                        "verifier_reason": f"Post-patch attempt {attempt}: {diag.reason}",
                        "input_packet_path": input_packet_path,
                        "bad_output_excerpt": (diag.excerpt or str(_get_at_path(current, diag.field_path)))[:1000],
                        "tokens_wasted": 0,
                    }
                )

        rescued = len(current_diags) == 0

        def _split_tokens(total: int, count: int) -> list[int]:
            if count <= 0:
                return []
            if total <= 0:
                return [0] * count
            base, rem = divmod(total, count)
            return [base + (1 if i < rem else 0) for i in range(count)]

        # Distribute tokens without N-fold inflation:
        # Turn-1 diagnostics caused attempt 1; attempt k repeat events caused attempt k+1.
        t1_alloc = _split_tokens(attempt_tokens.get(1, 0), len(turn1_diagnostics))
        recorded_events: list[MistakeEvent] = []
        for idx, diag in enumerate(turn1_diagnostics):
            ev_dict: dict[str, Any] = {
                "event_id": f"t1_{uuid.uuid4().hex[:12]}",
                "case_id": case_id,
                "stage": stage,
                "model_family": fam_str,
                "model_slug": model_slug,
                "adapter": adapter,
                "turn": 1,
                "detector": detector,
                "taxonomy_code": diag.taxonomy_code,
                "severity": diag.severity,
                "rescued_by_harness": rescued,
                "verifier_reason": diag.reason,
                "input_packet_path": input_packet_path,
                "bad_output_excerpt": (diag.excerpt or str(_get_at_path(initial_baseline, diag.field_path)))[:1000],
                "tokens_wasted": t1_alloc[idx],
            }
            if self.mistake_ledger is not None:
                recorded_events.append(self.mistake_ledger.record(ev_dict))
            else:
                recorded_events.append(MistakeEvent.model_validate(ev_dict))

        for att_num in sorted(repeat_events_by_attempt):
            reps = repeat_events_by_attempt[att_num]
            next_tok = attempt_tokens.get(att_num + 1, 0)
            rep_alloc = _split_tokens(next_tok, len(reps))
            for idx, rep in enumerate(reps):
                rep["rescued_by_harness"] = rescued
                rep["tokens_wasted"] = rep_alloc[idx]
                if self.mistake_ledger is not None:
                    recorded_events.append(self.mistake_ledger.record(rep))
                else:
                    recorded_events.append(MistakeEvent.model_validate(rep))

        return PatchRepairResult(
            success=rescued,
            rescued_by_harness=rescued,
            attempts_used=attempts_used,
            final_payload=copy.deepcopy(current),
            patches_applied=applied_all,
            remaining_diagnostics=current_diags,
            recorded_events=recorded_events,
            escalate_human=not rescued,
            input_tokens=input_tokens_spent,
            output_tokens=output_tokens_spent,
            total_tokens=tokens_spent,
        )
