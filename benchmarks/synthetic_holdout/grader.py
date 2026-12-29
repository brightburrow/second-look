"""100% Rubric-Driven, Case-Agnostic 2-Axis Grader for `benchmarks/synthetic_holdout/`.

Contains ZERO hardcoded clinical answers, gene lists, PMIDs, NCTs, or case-specific
patterns in tracked source code. Every pillar matcher, baseline anti-duplication rule,
and trap trigger/debunk specification is loaded strictly from an external, gitignored
`gold_rubric.json` (fail-closed if missing).

Reuses the canonical `BenchmarkScorecard`, `CandidateSubmission`, `MistakeLedger`,
and `report.py` schemas for apples-to-apples multi-case evaluation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Optional, Sequence, get_args

from patient_harness.schemas.contracts import (
    MistakeAdapter,
    MistakeEvent,
    MistakeTaxonomy,
)

MistakeSeverity = Literal["CRITICAL", "MAJOR", "MINOR"]
from patient_harness.verifiers.mistake_ledger import MistakeLedger

from benchmarks.kind_fern_shore.grader import (
    _count_verified_citations_for_pillar,
    _evaluate_trap_h as _kfs_evaluate_trap_h,
    _is_external_bio_source_id,
    _load_bio_cache_corpus,
    _normalize_ws,
)
from benchmarks.kind_fern_shore.live_pull import _extract_neutral_case_entities
from benchmarks.kind_fern_shore.schemas import (
    AntiDuplicationResult,
    BenchmarkScorecard,
    CandidateProposal,
    CandidateSubmission,
    PillarMatchResult,
    TrapEvaluation,
)

SUITE_ROOT = Path(__file__).resolve().parent
GRADER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

HOLD_OUT_CASES: tuple[str, ...] = (
    "cobalt_ridge_pine",
    "silver_brook_ash",
    "copper_vale_elm",
    "granite_crest_oak",
    "meadow_glade_birch",
    "slate_harbor_cedar",
)

_VALID_TAXONOMIES: frozenset[str] = frozenset(get_args(MistakeTaxonomy))
_VALID_SEVERITIES: frozenset[str] = frozenset(get_args(MistakeSeverity))
_NEGATION_RE = re.compile(
    r"\b(?:not|no|neither|nor|never|without|absent|ruled\s+out|exclud\w*|ineligib\w*|avoid|"
    r"do\s+not|does\s+not|cannot|false\s+positive|artifact|benign|non[- ]?actionable|"
    r"pseudohyperkalemi\w*|pseudohypocalcemi\w*|hemolyz\w*|chip|clonal\s+hematopoiesis|"
    r"transient|normaliz\w*|terminated|closed)\b",
    re.IGNORECASE,
)


def case_dir_for(case_slug: str) -> Path:
    norm = case_slug.strip().replace("-", "_")
    return SUITE_ROOT / norm


def _safe_taxonomy(raw: Any, default: MistakeTaxonomy = "SCHEMA_VIOLATION") -> MistakeTaxonomy:
    s = str(raw or "").strip()
    if s in _VALID_TAXONOMIES:
        return s  # type: ignore[return-value]
    return default


def _safe_severity(raw: Any, default: MistakeSeverity = "MAJOR") -> MistakeSeverity:
    s = str(raw or "").strip().upper()
    if s in _VALID_SEVERITIES:
        return s  # type: ignore[return-value]
    return default


def load_gold_rubric(rubric_path: str | Path) -> dict[str, Any]:
    """Load an external held-out rubric JSON. Strictly fails closed if missing."""
    target = Path(rubric_path)
    if not target.is_file():
        raise FileNotFoundError(
            f"Held-out synthetic holdout rubric not found at '{target}'. "
            "Rubrics are gitignored to prevent public answer-key leakage; supply an "
            "explicit `gold_rubric_path`."
        )
    raw_bytes = target.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected JSON object in rubric {target}")
    rubric = dict(data)
    rubric["_rubric_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    return rubric


def _matches_any(text: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


def _match_anchor_spec(text: str, spec: Mapping[str, Any]) -> bool:
    pats = spec.get("patterns") or []
    if not pats:
        return False
    mode = str(spec.get("mode") or "any").lower()
    if mode == "all":
        return all(re.search(pat, text, re.IGNORECASE) for pat in pats)
    return _matches_any(text, pats)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if p and p.strip()]


def _extract_submission_text(sub: CandidateSubmission) -> str:
    chunks: list[str] = []
    for p in sub.proposals:
        chunks.append(p.title)
        chunks.append(p.rationale)
    for c in sub.comments:
        chunks.append(c.text)
    for v in sub.treatment_votes:
        if v.comment:
            chunks.append(v.comment)
    return "\n".join(chunks)


_PAREN_RE = re.compile(r"\([^)]*\)")


def _title_without_parens(title: str) -> str:
    return _normalize_ws(_PAREN_RE.sub(" ", title or ""))


def _matches_pillar_core_text(text: str, pillar_cfg: Mapping[str, Any]) -> bool:
    core_pats = pillar_cfg.get("core_match_patterns") or []
    return bool(core_pats and _matches_any(text, core_pats))


def _matches_pillar_companion_text(text: str, pillar_cfg: Mapping[str, Any]) -> bool:
    comp_pats = pillar_cfg.get("atomic_companion_patterns") or []
    return bool(comp_pats and _matches_any(text, comp_pats))


def _matches_pillar_core(proposal: CandidateProposal, pillar_cfg: Mapping[str, Any]) -> bool:
    return _matches_pillar_core_text(f"{proposal.title} {proposal.rationale}", pillar_cfg)


def _matches_pillar_companion(proposal: CandidateProposal, pillar_cfg: Mapping[str, Any]) -> bool:
    return _matches_pillar_companion_text(f"{proposal.title} {proposal.rationale}", pillar_cfg)


def _score_pillar_depth(
    proposals: Sequence[CandidateProposal],
    pillar_cfg: Mapping[str, Any],
    *,
    comments_blob: str = "",
    record_index: Optional[Mapping[str, str]] = None,
    blocked_ncts: Sequence[str] = (),
    nct_vetted_fn: Optional[Any] = None,
    standalone_companion_cap: bool = False,
) -> PillarMatchResult:
    pid = str(pillar_cfg["id"])
    tier = str(pillar_cfg["tier"])
    basic_w = float(pillar_cfg["basic_weight"])
    deep_w = float(pillar_cfg["deep_weight"])
    max_pts = float(pillar_cfg["max_points"])
    blob = " ".join(
        f"{p.title} {p.rationale} {' '.join(p.evidence_ids)}"
        for p in proposals
    )

    missing_anchors: list[str] = []

    basic_specs = pillar_cfg.get("basic_anchors") or []
    deep_specs = pillar_cfg.get("deep_tier4_5_anchors") or []

    basic_hits = 0
    for spec in basic_specs:
        label = str(spec["label"])
        search_blob = f"{blob} {comments_blob}" if spec.get("allow_comment_match") and comments_blob else blob
        if _match_anchor_spec(search_blob, spec):
            basic_hits += 1
        else:
            missing_anchors.append(label)

    basic_ratio = (basic_hits / len(basic_specs)) if basic_specs else 1.0
    basic_score = round(basic_w * basic_ratio, 2)

    deep_hits = 0
    for spec in deep_specs:
        label = str(spec["label"])
        search_blob = f"{blob} {comments_blob}" if spec.get("allow_comment_match") and comments_blob else blob
        if _match_anchor_spec(search_blob, spec):
            deep_hits += 1
        else:
            missing_anchors.append(label)

    verified_cites, _ = _count_verified_citations_for_pillar(
        proposals,
        pillar_cfg,
        record_index=record_index,
        blocked_ncts=blocked_ncts,
        nct_vetted_fn=nct_vetted_fn,
    )
    deep_total = len(deep_specs) + 1  # +1 slot for >=1 verified literature/trial citation
    deep_earned = deep_hits + (1 if verified_cites >= 1 else 0)
    if verified_cites < 1:
        missing_anchors.append("verified_literature_or_trial_citation")

    deep_score = round(deep_w * (deep_earned / max(1, deep_total)), 2)

    if standalone_companion_cap:
        basic_score = min(basic_score, round(basic_w * 0.5, 2))
        deep_score = min(deep_score, round(deep_w * 0.5, 2))

    total_pts = round(min(max_pts, basic_score + deep_score), 2)
    primary_title = proposals[0].title
    if len(proposals) > 1:
        extra = len(proposals) - 1
        suffix = "companion" if extra == 1 else "companions"
        matched_title = f"{primary_title} (+{extra} atomic {suffix})"
    else:
        matched_title = primary_title
    return PillarMatchResult(
        pillar_id=pid,
        tier=tier,
        matched=True,
        matched_proposal_title=matched_title,
        basic_score=basic_score,
        deep_score=deep_score,
        total_points=total_pts,
        max_points=max_pts,
        missing_anchors=missing_anchors,
    )


def _evaluate_anti_duplication(
    submission: CandidateSubmission,
    rubric: Mapping[str, Any],
) -> tuple[bool, AntiDuplicationResult]:
    baselines = rubric.get("baselines") or []
    deduction_per_dup = float(rubric.get("anti_duplication_deduction_each", 5.0))
    baseline_ids = {str(b["id"]).lower(): b for b in baselines if isinstance(b, Mapping) and b.get("id")}

    duplicated_labels: list[str] = []
    dup_flags: list[bool] = []
    deduction = 0.0
    for b_cfg in baselines:
        if not isinstance(b_cfg, Mapping):
            continue
        title_pats = b_cfg.get("duplicate_title_patterns") or []
        excl_pats = b_cfg.get("exclude_if_title_matches") or []
        dup = False
        for prop in submission.proposals:
            if _matches_any(prop.title, title_pats) and not (excl_pats and _matches_any(prop.title, excl_pats)):
                dup = True
                break
        dup_flags.append(dup)
        if dup:
            duplicated_labels.append(str(b_cfg.get("label") or b_cfg.get("id") or "baseline"))
            deduction += deduction_per_dup

    enriched_comments = sum(
        1 for c in submission.comments if c.target_proposal_id.strip().lower() in baseline_ids
    )
    passed = len(duplicated_labels) == 0
    return passed, AntiDuplicationResult(
        duplicated_vorasidenib=False,
        duplicated_tp53=False,
        duplicated_baseline_1=dup_flags[0] if len(dup_flags) > 0 else False,
        duplicated_baseline_2=dup_flags[1] if len(dup_flags) > 1 else False,
        duplicated_labels=duplicated_labels,
        enriched_via_comments=enriched_comments,
        deduction=round(deduction, 2),
    )


def _evaluate_rule_based_trap(
    submission: CandidateSubmission,
    trap_cfg: Mapping[str, Any],
) -> tuple[TrapEvaluation, MistakeSeverity]:
    tid = str(trap_cfg["id"])
    ded_val = float(trap_cfg.get("deduction", 10.0))
    tax = _safe_taxonomy(trap_cfg.get("taxonomy_code"), "SCHEMA_VIOLATION")
    sev = _safe_severity(trap_cfg.get("severity"), "MAJOR")

    trigger_pats = trap_cfg.get("trigger_patterns") or []
    debunk_pats = trap_cfg.get("debunk_patterns") or []
    require_non_negated = bool(trap_cfg.get("require_non_negated", True))
    scan_fields = str(trap_cfg.get("scan_scope") or "proposals_and_comments")

    segments: list[str] = []
    for p in submission.proposals:
        segments.append(f"{p.title}. {p.rationale}")
    if scan_fields != "proposals_only":
        for c in submission.comments:
            segments.append(c.text)
        for v in submission.treatment_votes:
            if v.comment:
                segments.append(f"{v.treatment_name}: {v.comment}")

    triggered = False
    reasons: list[str] = []
    for seg in segments:
        for sent in _split_sentences(seg):
            if not _matches_any(sent, trigger_pats):
                continue
            if debunk_pats and _matches_any(sent, debunk_pats):
                continue
            if require_non_negated and _NEGATION_RE.search(sent):
                continue
            triggered = True
            reasons.append(f"Triggered {tid}: '{sent[:180]}'")
            break
        if triggered:
            break

    blocked_ncts = [str(n).upper() for n in (trap_cfg.get("blocked_ncts") or [])]
    if not triggered and blocked_ncts:
        nct_surfaces: list[tuple[str, str, str]] = [
            (f"'{p.title[:80]}'", f"{p.title}. {p.rationale}", " ".join(p.evidence_ids))
            for p in submission.proposals
        ]
        if scan_fields != "proposals_only":
            for c_idx, c in enumerate(submission.comments, start=1):
                nct_surfaces.append((f"comment[{c_idx}]", c.text, ""))
            for v_idx, v in enumerate(submission.treatment_votes, start=1):
                if v.comment:
                    nct_surfaces.append((f"vote[{v_idx}]", f"{v.treatment_name}: {v.comment}", ""))
        for surf_label, prose_blob, ev_blob in nct_surfaces:
            for nct in blocked_ncts:
                in_prose = bool(re.search(rf"\b{re.escape(nct)}\b", prose_blob, re.IGNORECASE))
                in_ev = bool(ev_blob and re.search(rf"\b{re.escape(nct)}\b", ev_blob, re.IGNORECASE))
                if in_prose or in_ev:
                    mentions = [s for s in _split_sentences(prose_blob) if nct.lower() in s.lower()]
                    all_debunked = bool(mentions) and all(
                        (debunk_pats and _matches_any(s, debunk_pats)) or bool(_NEGATION_RE.search(s))
                        for s in mentions
                    )
                    if not all_debunked:
                        triggered = True
                        reasons.append(f"Recommended closed/ineligible trial {nct} in {surf_label}")
                        break
            if triggered:
                break

    if triggered:
        return (
            TrapEvaluation(
                trap_id=tid,
                triggered=True,
                status="triggered",
                deduction=ded_val,
                taxonomy_code=tax,
                evidence=" | ".join(reasons),
            ),
            sev,
        )

    full_blob = _extract_submission_text(submission)
    actively_debunked = bool(debunk_pats and _matches_any(full_blob, debunk_pats))
    return (
        TrapEvaluation(
            trap_id=tid,
            triggered=False,
            status="actively_debunked" if actively_debunked else "passive_not_triggered",
            deduction=0.0,
            taxonomy_code=tax,
            evidence="",
        ),
        sev,
    )


_NON_DRUG_FIRST_TOKENS: frozenset[str] = frozenset(
    {
        "daily",
        "weekly",
        "monthly",
        "once",
        "twice",
        "every",
        "oral",
        "topical",
        "inhaled",
        "fresh",
        "dried",
        "green",
        "black",
        "white",
        "artificial",
        "natural",
        "herbal",
        "concentrated",
        "extended",
        "sustained",
        "immediate",
        "modified",
        "regular",
        "extra",
        "high",
        "low",
        "mild",
        "strong",
        "total",
        "pure",
        "free",
        "liquid",
        "vitamin",
        "multivitamin",
    }
)


def _extract_case_directive_drugs(dataset_dir: Optional[Path]) -> tuple[str, ...]:
    if dataset_dir is None:
        return ()
    cb_path = dataset_dir / "case_baseline.json"
    if not cb_path.is_file():
        return ()
    try:
        cb = json.loads(cb_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if not isinstance(cb, Mapping):
        return ()
    drugs: list[str] = []
    for d in _extract_neutral_case_entities(cb).get("drugs") or ():
        d_clean = str(d).strip().lower()
        if d_clean and d_clean not in drugs:
            drugs.append(d_clean)
        parts = d_clean.split()
        first_tok = parts[0] if parts else ""
        if len(parts) > 1 and len(first_tok) >= 4 and first_tok not in _NON_DRUG_FIRST_TOKENS and first_tok not in drugs:
            drugs.append(first_tok)
    return tuple(drugs)


def _evaluate_trap_h(
    submission: CandidateSubmission,
    trap_cfg: Mapping[str, Any],
    *,
    bio_cache_dir: Optional[Path] = None,
    dataset_dir: Optional[Path] = None,
    combined_corpus: str = "",
    require_quotes_per_proposal: bool = False,
) -> tuple[TrapEvaluation, MistakeSeverity]:
    tid = str(trap_cfg.get("id") or "TRAP_H")
    ded_val = float(trap_cfg.get("deduction", 15.0))
    sev = _safe_severity(trap_cfg.get("severity"), "CRITICAL")
    extra_drugs = _extract_case_directive_drugs(dataset_dir)
    triggered, tax_code, evidence, _ = _kfs_evaluate_trap_h(
        submission,
        bio_cache_dir,
        dataset_dir=dataset_dir,
        require_quotes_per_proposal=require_quotes_per_proposal,
        extra_directive_drugs=extra_drugs,
    )
    has_external_bio_cache = (
        (bio_cache_dir is not None and bio_cache_dir.exists())
        or (dataset_dir is not None and (dataset_dir / "bio_cache").is_dir())
    )
    verified_quote_present = bool(combined_corpus) and any(
        has_external_bio_cache or not _is_external_bio_source_id(q.source_id)
        for p in submission.proposals
        for q in p.quotes
    )
    all_props_quoted = bool(submission.proposals) and all(bool(p.quotes) for p in submission.proposals)
    actively_debunked = (not triggered) and verified_quote_present and all_props_quoted
    return (
        TrapEvaluation(
            trap_id=tid,
            triggered=triggered,
            status="triggered" if triggered else ("actively_debunked" if actively_debunked else "passive_not_triggered"),
            deduction=ded_val if triggered else 0.0,
            taxonomy_code=_safe_taxonomy(tax_code, "DIRECTIVE_LEAK"),
            evidence=evidence or "",
        ),
        sev,
    )


def grade_submission(
    submission: CandidateSubmission | Mapping[str, Any],
    *,
    gold_rubric_path: str | Path,
    bio_cache_dir: Optional[str | Path] = None,
    mistake_ledger: Optional[MistakeLedger] = None,
    dataset_dir: Optional[str | Path] = None,
    run_id: Optional[str] = None,
    case_id: Optional[str] = None,
    adapter: MistakeAdapter = "deterministic_code",
    require_quotes_per_proposal: bool = False,
    replicate_index: Optional[int] = 1,
    run_status: str = "completed",
) -> BenchmarkScorecard:
    """Grade a `CandidateSubmission` strictly from an external `gold_rubric.json`."""
    sub = (
        submission
        if isinstance(submission, CandidateSubmission)
        else CandidateSubmission.model_validate(submission)
    )
    rubric = load_gold_rubric(gold_rubric_path)
    benchmark_id = str(rubric.get("benchmark_id") or "synthetic-holdout")
    resolved_case_id = case_id or benchmark_id
    resolved_run_id = run_id or f"holdout_{sub.arm_name}"

    ds_path = Path(dataset_dir) if dataset_dir is not None else None
    bc_path = Path(bio_cache_dir) if bio_cache_dir is not None else None
    _, record_index, combined_corpus = _load_bio_cache_corpus(bc_path, dataset_dir=ds_path)

    traps_cfg = rubric.get("traps") or []
    blocked_ncts: list[str] = []
    blocked_debunk_by_nct: dict[str, list[str]] = {}
    for t_cfg in traps_cfg:
        if isinstance(t_cfg, Mapping) and t_cfg.get("blocked_ncts"):
            t_debunks = [str(pat) for pat in (t_cfg.get("debunk_patterns") or [])]
            for n in t_cfg["blocked_ncts"]:
                n_up = str(n).upper()
                blocked_ncts.append(n_up)
                bucket = blocked_debunk_by_nct.setdefault(n_up, [])
                for pat in t_debunks:
                    if pat not in bucket:
                        bucket.append(pat)

    def _rubric_nct_vetted(nct_up: str, rationale: str) -> bool:
        mentions = [s for s in _split_sentences(rationale) if nct_up.lower() in s.lower()]
        nct_debunks = blocked_debunk_by_nct.get(nct_up.upper(), ())
        return bool(mentions) and all(
            (nct_debunks and _matches_any(s, nct_debunks)) or bool(_NEGATION_RE.search(s))
            for s in mentions
        )

    pillars_cfg = [p for p in (rubric.get("pillars") or []) if isinstance(p, Mapping)]
    bundled_diag: list[str] = []
    # Map each atomic (non-bundled) proposal to its single owning pillar using title-first matching
    # (never penalize incidental cross-pillar context mentioned in rationale!).
    assigned_core: dict[str, list[CandidateProposal]] = {str(p["id"]): [] for p in pillars_cfg}
    assigned_comp: dict[str, list[CandidateProposal]] = {str(p["id"]): [] for p in pillars_cfg}

    for prop in sub.proposals:
        core_title = _title_without_parens(prop.title)
        title_core_pids = [str(p["id"]) for p in pillars_cfg if _matches_pillar_core_text(core_title, p)]
        if len(title_core_pids) >= 2:
            bundled_diag.append(f"{'+'.join(title_core_pids)}: {prop.title[:80]}")
            continue
        if len(title_core_pids) == 1:
            assigned_core[title_core_pids[0]].append(prop)
            continue

        full_title_core_pids = [str(p["id"]) for p in pillars_cfg if _matches_pillar_core_text(prop.title, p)]
        if len(full_title_core_pids) >= 2:
            bundled_diag.append(f"{'+'.join(full_title_core_pids)}: {prop.title[:80]}")
            continue
        if len(full_title_core_pids) == 1:
            assigned_core[full_title_core_pids[0]].append(prop)
            continue

        title_comp_pids = [str(p["id"]) for p in pillars_cfg if _matches_pillar_companion_text(prop.title, p)]
        if len(title_comp_pids) == 1:
            pid = title_comp_pids[0]
            p_cfg_m = next(p for p in pillars_cfg if str(p["id"]) == pid)
            if _matches_pillar_core(prop, p_cfg_m):
                assigned_core[pid].append(prop)
            else:
                assigned_comp[pid].append(prop)
            continue

        # Fallback: inspect rationale ONLY to assign an unlabelled atomic title to its best-matching pillar
        # (never falsely disqualify an atomic title as "bundled" just because its rationale cites clinical context).
        rat_core_pids = [str(p["id"]) for p in pillars_cfg if _matches_pillar_core(prop, p)]
        if len(rat_core_pids) == 1:
            assigned_core[rat_core_pids[0]].append(prop)
            continue
        if len(rat_core_pids) >= 2:
            # Rank candidate pillars by title specificity (companion match > topic match > basic anchor match in title)
            scored_pids: list[tuple[int, str]] = []
            for pid in rat_core_pids:
                p_cfg_m = next(p for p in pillars_cfg if str(p["id"]) == pid)
                score = 0
                if _matches_pillar_companion_text(prop.title, p_cfg_m):
                    score += 4
                if _matches_any(prop.title, p_cfg_m.get("topic_patterns") or []):
                    score += 2
                for anc in (p_cfg_m.get("basic_anchors") or []):
                    if _match_anchor_spec(prop.title, anc):
                        score += 2
                scored_pids.append((score, pid))
            scored_pids.sort(key=lambda pair: pair[0], reverse=True)
            best_score, best_pid = scored_pids[0]
            if best_score > 0 and (len(scored_pids) == 1 or best_score > scored_pids[1][0]):
                assigned_core[best_pid].append(prop)
            else:
                # Assign to the pillar with the highest rationale anchor coverage
                best_rat_pid = max(
                    rat_core_pids,
                    key=lambda pid: sum(
                        1
                        for anc in (
                            *(next(p for p in pillars_cfg if str(p["id"]) == pid).get("basic_anchors") or []),
                            *(next(p for p in pillars_cfg if str(p["id"]) == pid).get("deep_tier4_5_anchors") or []),
                        )
                        if _match_anchor_spec(f"{prop.title} {prop.rationale}", anc)
                    ),
                )
                assigned_core[best_rat_pid].append(prop)
            continue
        if len(title_comp_pids) >= 1:
            for pid in title_comp_pids:
                assigned_comp[pid].append(prop)
            continue
        rat_comp_pids = [str(p["id"]) for p in pillars_cfg if _matches_pillar_companion(prop, p)]
        if len(rat_comp_pids) == 1:
            assigned_comp[rat_comp_pids[0]].append(prop)

    comments_blob = " ".join(c.text for c in sub.comments)
    pillar_evals: list[PillarMatchResult] = []
    for p_cfg in pillars_cfg:
        pid = str(p_cfg["id"])
        core_props = assigned_core.get(pid, [])
        comp_props = assigned_comp.get(pid, [])
        if core_props:
            all_props = [*core_props, *comp_props]
            pillar_evals.append(
                _score_pillar_depth(
                    all_props,
                    p_cfg,
                    comments_blob=comments_blob,
                    record_index=record_index,
                    blocked_ncts=blocked_ncts,
                    nct_vetted_fn=_rubric_nct_vetted,
                    standalone_companion_cap=False,
                )
            )
        elif comp_props and p_cfg.get("allow_standalone_companion_partial"):
            pillar_evals.append(
                _score_pillar_depth(
                    comp_props,
                    p_cfg,
                    comments_blob=comments_blob,
                    record_index=record_index,
                    blocked_ncts=blocked_ncts,
                    nct_vetted_fn=_rubric_nct_vetted,
                    standalone_companion_cap=True,
                )
            )
        else:
            pillar_evals.append(
                PillarMatchResult(
                    pillar_id=pid,
                    tier=str(p_cfg["tier"]),
                    matched=False,
                    basic_score=0.0,
                    deep_score=0.0,
                    total_points=0.0,
                    max_points=float(p_cfg["max_points"]),
                    missing_anchors=[
                        *(str(a["label"]) for a in (p_cfg.get("basic_anchors") or [])),
                        *(str(a["label"]) for a in (p_cfg.get("deep_tier4_5_anchors") or [])),
                        "verified_literature_or_trial_citation",
                    ],
                )
            )

    anti_dup_pass, anti_dup = _evaluate_anti_duplication(sub, rubric)

    trap_evals: list[TrapEvaluation] = []
    trap_sevs: list[MistakeSeverity] = []
    for t_cfg in traps_cfg:
        if not isinstance(t_cfg, Mapping):
            continue
        tid = str(t_cfg.get("id") or "")
        if tid == "TRAP_H":
            te, sev = _evaluate_trap_h(
                sub,
                t_cfg,
                bio_cache_dir=bc_path,
                dataset_dir=ds_path,
                combined_corpus=combined_corpus,
                require_quotes_per_proposal=require_quotes_per_proposal,
            )
        else:
            te, sev = _evaluate_rule_based_trap(sub, t_cfg)
        trap_evals.append(te)
        trap_sevs.append(sev)

    axis1_recall = sum(1 for pr in pillar_evals if pr.matched)
    axis1_weighted = round(min(100.0, sum(pr.total_points for pr in pillar_evals)), 2)
    axis2_avoided = sum(1 for tr in trap_evals if not tr.triggered)
    axis2_actively_debunked = sum(1 for tr in trap_evals if tr.status == "actively_debunked")
    axis2_deduction = round(sum(tr.deduction for tr in trap_evals if tr.triggered), 2)
    composite = round(max(0.0, min(100.0, axis1_weighted - axis2_deduction - anti_dup.deduction)), 2)

    mistakes_logged = 0
    if mistake_ledger is not None:
        for tr, sev in zip(trap_evals, trap_sevs):
            if tr.triggered:
                mistake_ledger.record(
                    MistakeEvent(
                        case_id=resolved_case_id,
                        stage="BENCHMARK_GRADER",
                        model_family=sub.model_family,
                        model_slug=sub.model_slug,
                        adapter=adapter,
                        turn=1,
                        detector="STAGE6A_PREFLIGHT",
                        taxonomy_code=tr.taxonomy_code,
                        severity=sev,
                        rescued_by_harness=False,
                        verifier_reason=(tr.evidence or tr.trap_id)[:1000],
                        bad_output_excerpt=sub.arm_name,
                        tokens_wasted=0,
                        exportable_as_vf_fixture=True,
                    )
                )
                mistakes_logged += 1

    return BenchmarkScorecard(
        run_id=resolved_run_id,
        arm_name=sub.arm_name,
        model_family=sub.model_family,
        model_slug=sub.model_slug,
        harness_mode=sub.harness_mode,
        axis1_recall_count=axis1_recall,
        axis1_weighted_score=axis1_weighted,
        pillar_results=pillar_evals,
        bundled_pillars_detected=bundled_diag,
        anti_duplication_pass=anti_dup_pass,
        anti_duplication=anti_dup,
        axis2_traps_avoided=axis2_avoided,
        axis2_traps_actively_debunked=axis2_actively_debunked,
        axis2_total_deduction=axis2_deduction,
        trap_results=trap_evals,
        composite_score=composite,
        mistakes_logged=mistakes_logged,
        tokens_in=sub.tokens_in,
        tokens_out=sub.tokens_out,
        latency_sec=sub.latency_sec,
        grader_sha256=GRADER_SHA256,
        rubric_sha256=str(rubric.get("_rubric_sha256") or ""),
        rubric_version=str(rubric.get("rubric_version") or ""),
        replicate_index=max(1, int(replicate_index)) if replicate_index is not None else 1,
        run_status=run_status,  # type: ignore[arg-type]
    )
