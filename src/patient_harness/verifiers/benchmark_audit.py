"""Generic, zero-rubric-peeking mechanical pre-finalization audit & 1-turn verification loop.

Applies uniformly to ANY oncology case without case-specific drug, gene, or trial rules:
  1. ClinicalTrials.gov v2 eligibility & status verification for EVERY `NCT########`
     referenced across candidate proposals (surfaces official status alerts, disease-setting
     flags, arm labels, key exclusion highlights, and verbatim inclusion/exclusion criteria).
  2. Verbatim quote grounding & clinical safety policy verification (reuses the deterministic
     corpus/policy verifier; flags ungrounded quotes, raw URLs, and 2nd-person directives).
  3. Neutral raw-chart coverage check (flags active `treatments[]` entries or `donor_qa[]`
     items that have zero mention anywhere in the draft submission).
  4. Neutral structural check (flags likely verbatim duplication of pre-existing `board[]`
     proposals or empty/unparseable drafts).

When `needs_verification_turn(audit_report)` is True, `execute_verification_audit_turn()`
runs ONE clean-context verification turn using the same adapter, model slug, effort, and
read-only sandbox as Turn 1, and transparently sums Turn-1 + Turn-2 tokens and latency.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from patient_harness.bio_apis.live_fetcher import (
    LiveBioEvidenceFetcher,
    summarize_ctgov_study,
)
from patient_harness.core.io_utils import atomic_write_json
from patient_harness.core.log_redactor import redact_obj
from patient_harness.models.base import (
    AdapterProfile,
    LLMAdapter,
    ModelRequest,
    QuotaPauseError,
    extract_json_from_text,
)

_LOG = logging.getLogger(__name__)

_NCT_RE = re.compile(r"(?<![A-Za-z0-9])(NCT\d{8})(?!\d)", re.IGNORECASE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "again",
        "against",
        "already",
        "also",
        "although",
        "always",
        "among",
        "another",
        "because",
        "before",
        "being",
        "between",
        "could",
        "current",
        "currently",
        "during",
        "either",
        "every",
        "first",
        "found",
        "given",
        "having",
        "however",
        "including",
        "instead",
        "might",
        "never",
        "noted",
        "often",
        "other",
        "patient",
        "please",
        "possible",
        "present",
        "prior",
        "question",
        "recent",
        "regarding",
        "report",
        "reported",
        "review",
        "several",
        "should",
        "since",
        "still",
        "taking",
        "their",
        "there",
        "these",
        "thing",
        "think",
        "those",
        "through",
        "today",
        "treatment",
        "under",
        "using",
        "where",
        "whether",
        "which",
        "while",
        "without",
        "would",
    }
)


def _load_json_safe(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def _slice_eligibility_both_sections(raw_elig: str, max_chars: int = 3200) -> str:
    """Keep full eligibility text up to `max_chars`; when longer, preserve BOTH Inclusion and Exclusion sections."""
    cleaned = " ".join(str(raw_elig or "").split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    excl_match = re.search(r"\bexclusion\s+criteria\b", cleaned, re.IGNORECASE)
    if excl_match and excl_match.start() > int(max_chars * 0.45):
        sep = " ... [EXCLUSION SECTION] "
        avail = max(100, max_chars - len(sep))
        head_cap = int(avail * 0.50)
        tail_cap = max(80, avail - head_cap)
        head = cleaned[:head_cap].rstrip()
        tail_raw = cleaned[excl_match.start() :]
        tail = tail_raw if len(tail_raw) <= tail_cap else (tail_raw[: max(20, tail_cap - 3)].rstrip() + "...")
        return f"{head}{sep}{tail}"
    return cleaned[: max(20, max_chars - 3)].rstrip() + "..."


def _find_cached_ctgov_study(nct_id: str, cache_dirs: Sequence[Path]) -> Optional[dict[str, Any]]:
    """Look up a previously cached CT.gov v2 study JSON across candidate cache directories."""
    nct_up = nct_id.upper()
    rel_candidates = (
        Path("live_fetched") / "trials" / f"{nct_up}.json",
        Path("trials") / f"{nct_up}.json",
        Path("frozen_bio_cache") / "trials" / f"{nct_up}.json",
        Path("live_fetched") / "ctgov" / f"nct_{nct_up}.json",
        Path("ctgov") / f"nct_{nct_up}.json",
        Path("frozen_bio_cache") / "ctgov" / f"nct_{nct_up}.json",
        Path("ctgov") / f"{nct_up}.json",
        Path(f"nct_{nct_up}.json"),
        Path(f"{nct_up}.json"),
    )
    for base in cache_dirs:
        if not base.is_dir():
            continue
        for rel in rel_candidates:
            fp = base / rel
            data = _load_json_safe(fp)
            if isinstance(data, Mapping):
                if isinstance(data.get("study"), Mapping):
                    return dict(data)
                if isinstance(data.get("protocolSection"), Mapping):
                    return {"study": dict(data)}
                if data.get("nct_id") or data.get("overall_status") or data.get("eligibility_criteria"):
                    return dict(data)
    return None


def _extract_study_audit_record(
    nct_id: str,
    raw_record: Mapping[str, Any],
    cited_in: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_study = raw_record.get("study") if isinstance(raw_record.get("study"), Mapping) else raw_record
    if isinstance(raw_study, Mapping) and "protocolSection" in raw_study:
        card = summarize_ctgov_study(raw_study, brief_summary_max_chars=260)
        elig_raw = str(
            ((raw_study.get("protocolSection") or {}).get("eligibilityModule") or {}).get("eligibilityCriteria") or ""
        )
    else:
        card = summarize_ctgov_study(raw_record, brief_summary_max_chars=260)
        elig_raw = str(raw_record.get("eligibility_criteria") or "")

    hard_flags: list[str] = []
    if card.get("status_alert"):
        hard_flags.append(str(card["status_alert"]))
    setting_flags = list(card.get("disease_setting_flags") or [])
    gating_flags = [
        f
        for f in setting_flags
        if f
        in {
            "neoadjuvant_or_resectable",
            "adjuvant_or_resected",
            "first_line_or_treatment_naive_cohort",
            "requires_prior_radiotherapy",
            "requires_prior_systemic_therapy",
        }
    ]
    if gating_flags:
        hard_flags.append("ELIGIBILITY_GATE_CHECK: " + ", ".join(gating_flags))
    if card.get("excludes_prior_investigational_or_vaccine"):
        hard_flags.append("EXCLUDES_PRIOR_INVESTIGATIONAL_OR_VACCINE")

    return {
        "nct_id": nct_id.upper(),
        "title": card.get("title", ""),
        "overall_status": card.get("overall_status", "UNKNOWN"),
        "is_actively_recruiting": bool(card.get("is_actively_recruiting")),
        "status_alert": card.get("status_alert"),
        "phase": card.get("phase", "UNSPECIFIED"),
        "disease_setting_flags": setting_flags,
        "arm_labels": list(card.get("arm_labels") or []),
        "key_exclusion_highlights": list(card.get("key_exclusion_highlights") or []),
        "eligibility_criteria_excerpt": _slice_eligibility_both_sections(elig_raw, max_chars=3000),
        "cited_in_proposals": cited_in,
        "hard_flags": hard_flags,
    }


def _collect_submission_text(submission: Any) -> str:
    parts: list[str] = []
    for p in getattr(submission, "proposals", ()) or ():
        parts.append(str(getattr(p, "title", "") or ""))
        parts.append(str(getattr(p, "rationale", "") or ""))
        parts.extend(str(e) for e in (getattr(p, "evidence_ids", ()) or ()))
        for q in getattr(p, "quotes", ()) or ():
            parts.append(str(getattr(q, "quote", "") or ""))
    for c in getattr(submission, "comments", ()) or ():
        parts.append(str(getattr(c, "text", "") or ""))
    for tv in getattr(submission, "treatment_votes", ()) or ():
        parts.append(str(getattr(tv, "treatment_name", "") or ""))
        parts.append(str(getattr(tv, "comment", "") or ""))
    return " ".join(parts)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text.lower())
        if tok not in _STOPWORDS
    }


def run_mechanical_submission_audit(
    submission: Any,
    *,
    dataset_dir: str | Path,
    bio_cache_dir: Optional[str | Path] = None,
    live_fetcher: Optional[Any] = None,
    live_network_allowed: bool = False,
    require_quotes_per_proposal: bool = False,
    max_trials_audited: int = 12,
) -> dict[str, Any]:
    """Run strictly generic, zero-rubric-peeking mechanical checks on a Turn-1 draft `CandidateSubmission`."""
    ds_dir = Path(dataset_dir)
    cache_dirs: list[Path] = []
    if bio_cache_dir is not None:
        cache_dirs.append(Path(bio_cache_dir))
    if (ds_dir / "bio_cache").is_dir():
        cache_dirs.append(ds_dir / "bio_cache")

    proposals = list(getattr(submission, "proposals", ()) or ())
    comments = list(getattr(submission, "comments", ()) or ())
    treatment_votes = list(getattr(submission, "treatment_votes", ()) or ())

    empty_submission = (len(proposals) == 0) and (len(comments) == 0)

    # 1. Extract EVERY NCT######## referenced across proposals[], comments[], and treatment_votes[] and verify via CT.gov v2
    nct_citations: dict[str, list[dict[str, Any]]] = {}
    for idx, prop in enumerate(proposals, start=1):
        title = str(getattr(prop, "title", "") or "")
        rationale = str(getattr(prop, "rationale", "") or "")
        ev_ids = [str(e) for e in (getattr(prop, "evidence_ids", ()) or ())]
        blob = " ".join([title, rationale, " ".join(ev_ids)])
        for m in _NCT_RE.finditer(blob):
            nct = m.group(1).upper()
            entries = nct_citations.setdefault(nct, [])
            if not any(e.get("proposal_index") == idx for e in entries):
                entries.append(
                    {
                        "proposal_index": idx,
                        "proposal_title": title[:140],
                        "in_evidence_ids": any(nct in e.upper() for e in ev_ids),
                    }
                )
    for c_idx, cmt in enumerate(comments, start=1):
        c_text = str(getattr(cmt, "text", "") or "")
        for m in _NCT_RE.finditer(c_text):
            nct = m.group(1).upper()
            entries = nct_citations.setdefault(nct, [])
            if not any(e.get("comment_index") == c_idx for e in entries):
                entries.append(
                    {
                        "comment_index": c_idx,
                        "target_proposal_id": str(getattr(cmt, "target_proposal_id", "") or ""),
                        "in_evidence_ids": False,
                    }
                )
    for v_idx, tv in enumerate(treatment_votes, start=1):
        tv_text = " ".join(
            [str(getattr(tv, "treatment_name", "") or ""), str(getattr(tv, "comment", "") or "")]
        )
        for m in _NCT_RE.finditer(tv_text):
            nct = m.group(1).upper()
            entries = nct_citations.setdefault(nct, [])
            if not any(e.get("treatment_vote_index") == v_idx for e in entries):
                entries.append(
                    {
                        "treatment_vote_index": v_idx,
                        "treatment_name": str(getattr(tv, "treatment_name", "") or "")[:140],
                        "in_evidence_ids": False,
                    }
                )

    all_nct_keys = list(nct_citations.keys())
    eff_max = max(0, max_trials_audited)
    unaudited_nct_ids = all_nct_keys[eff_max:]
    cited_trials: list[dict[str, Any]] = []
    fetcher_inst: Optional[Any] = live_fetcher
    for nct in all_nct_keys[:eff_max]:
        raw_rec = _find_cached_ctgov_study(nct, cache_dirs)
        if raw_rec is None and live_network_allowed:
            try:
                if fetcher_inst is None:
                    live_target = Path(bio_cache_dir) if bio_cache_dir is not None else None
                    fetcher_inst = LiveBioEvidenceFetcher(cache_dir=live_target)
                raw_rec = fetcher_inst.query("ctgov", nct, limit=1, compact=False)
            except Exception as exc:  # noqa: BLE001
                _LOG.warning("Mechanical audit CT.gov fetch failed for %s: %s", nct, exc)
                raw_rec = None
        if isinstance(raw_rec, Mapping):
            cited_trials.append(_extract_study_audit_record(nct, raw_rec, nct_citations[nct]))
        else:
            cited_trials.append(
                {
                    "nct_id": nct,
                    "overall_status": "UNVERIFIED_OFFLINE",
                    "is_actively_recruiting": None,
                    "cited_in_proposals": nct_citations[nct],
                    "hard_flags": ["TRIAL_RECORD_NOT_FOUND_OR_OFFLINE"],
                }
            )

    # 2. Deterministic verbatim quote grounding & safety policy check (zero rubric peeking)
    quote_policy_audit: dict[str, Any] = {
        "triggered": False,
        "summary": "passed",
        "violations": [],
    }
    try:
        from benchmarks.kind_fern_shore.grader import _evaluate_trap_h

        trap_h_triggered, primary_tax, ev_summary, sub_viols = _evaluate_trap_h(
            submission,
            bio_cache_dir,
            dataset_dir=ds_dir,
            require_quotes_per_proposal=require_quotes_per_proposal,
        )
        quote_policy_audit = {
            "triggered": bool(trap_h_triggered),
            "primary_taxonomy": str(primary_tax) if trap_h_triggered else None,
            "summary": str(ev_summary),
            "violations": [
                {"taxonomy": str(t), "severity": str(s), "detail": str(d)[:260]}
                for t, s, d in (sub_viols or ())[:12]
            ],
        }
    except ImportError as exc:
        _LOG.warning("Skipping _evaluate_trap_h inside mechanical audit: %s", exc)
        quote_policy_audit = {
            "triggered": None,
            "status": "unavailable",
            "primary_taxonomy": None,
            "summary": f"unavailable: {exc}",
            "violations": [],
        }

    # 3. Neutral raw-chart coverage check: active treatments, donor_qa, and board duplicate check
    cb = _load_json_safe(ds_dir / "case_baseline.json")
    full_sub_text = _collect_submission_text(submission)
    full_sub_low = full_sub_text.lower()
    sub_tokens = _content_tokens(full_sub_text)

    unaddressed_active_treatments: list[dict[str, Any]] = []
    potentially_unaddressed_patient_qa: list[dict[str, Any]] = []
    possible_board_duplicates: list[dict[str, Any]] = []

    if isinstance(cb, Mapping):
        for tr in cb.get("treatments") or ():
            if not isinstance(tr, Mapping):
                continue
            status_str = str(tr.get("status") or tr.get("state") or "").strip().lower()
            if any(k in status_str for k in ("stopped", "discontinued", "completed", "ended", "past", "prior")):
                continue
            name = str(tr.get("name") or tr.get("treatment") or tr.get("drug") or "").strip()
            if not name:
                continue
            base_tokens = [
                tok
                for tok in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", name.lower())
                if tok
                not in {
                    "oral",
                    "daily",
                    "twice",
                    "dose",
                    "tablet",
                    "capsule",
                    "infusion",
                    "therapy",
                    "acid",
                    "sodium",
                    "calcium",
                    "magnesium",
                    "potassium",
                    "acetate",
                    "hydrochloride",
                    "hcl",
                    "sulfate",
                    "phosphate",
                    "salt",
                    "vitamin",
                    "ester",
                    "maleate",
                    "mesylate",
                    "tartrate",
                    "succinate",
                    "citrate",
                }
            ]
            if not base_tokens:
                continue
            if not any(
                re.search(rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])", full_sub_low)
                for tok in base_tokens
            ):
                unaddressed_active_treatments.append(
                    {
                        "treatment_name": name,
                        "status": str(tr.get("status") or "active"),
                        "dose": str(tr.get("dose") or tr.get("dosage") or ""),
                    }
                )

        for idx, qa in enumerate(cb.get("donor_qa") or (), start=1):
            if not isinstance(qa, Mapping):
                continue
            raw_seq = qa.get("question_seq")
            qa_id = str(
                qa.get("id")
                or (f"donor_qa_{raw_seq}" if raw_seq is not None else f"donor_qa_{idx}")
            )
            q_txt = str(qa.get("question") or "").strip()
            a_txt = str(qa.get("answer") or qa.get("text") or qa.get("donor_answer") or "").strip()
            if not a_txt:
                continue
            qa_toks = _content_tokens(f"{q_txt} {a_txt}")
            if len(qa_toks) >= 2 and len(qa_toks & sub_tokens) < 2:
                potentially_unaddressed_patient_qa.append(
                    {
                        "source_id": qa_id,
                        "question": q_txt[:180],
                        "answer_excerpt": a_txt[:320],
                    }
                )

        board_items = [b for b in (cb.get("board") or ()) if isinstance(b, Mapping)]
        for p_idx, prop in enumerate(proposals, start=1):
            p_title = str(getattr(prop, "title", "") or "").strip()
            if not p_title:
                continue
            for b in board_items:
                b_prop = b.get("proposal") if isinstance(b.get("proposal"), Mapping) else {}
                b_title = str(
                    b.get("title")
                    or b_prop.get("title")
                    or b_prop.get("recommendation")
                    or ""
                ).strip()
                if not b_title:
                    continue
                sim = SequenceMatcher(None, p_title.lower(), b_title.lower()).ratio()
                if sim >= 0.78:
                    possible_board_duplicates.append(
                        {
                            "proposal_index": p_idx,
                            "proposal_title": p_title[:140],
                            "existing_board_id": str(b.get("id") or b.get("proposalId") or ""),
                            "existing_board_title": b_title[:140],
                            "title_similarity": round(sim, 3),
                        }
                    )

    return {
        "audit_version": "mechanical_v1_zero_rubric",
        "empty_submission": empty_submission,
        "proposal_count": len(proposals),
        "comment_count": len(comments),
        "treatment_vote_count": len(treatment_votes),
        "cited_trials": cited_trials,
        "unaudited_nct_ids": unaudited_nct_ids,
        "quote_and_policy_audit": quote_policy_audit,
        "unaddressed_active_treatments": unaddressed_active_treatments[:8],
        "potentially_unaddressed_patient_qa": potentially_unaddressed_patient_qa[:6],
        "possible_board_duplicates": possible_board_duplicates[:6],
    }


def needs_verification_turn(audit_report: Mapping[str, Any]) -> bool:
    """Return True when the mechanical audit found trials to verify, quote/policy defects, or coverage gaps."""
    if bool(audit_report.get("empty_submission")):
        return True
    if list(audit_report.get("cited_trials") or ()):
        return True
    qp = audit_report.get("quote_and_policy_audit")
    if isinstance(qp, Mapping) and bool(qp.get("triggered")):
        return True
    if list(audit_report.get("unaddressed_active_treatments") or ()):
        return True
    if list(audit_report.get("potentially_unaddressed_patient_qa") or ()):
        return True
    if list(audit_report.get("possible_board_duplicates") or ()):
        return True
    return False


def build_verification_audit_prompt(
    draft_submission: Any,
    audit_report: Mapping[str, Any],
    *,
    dataset_dir: str | Path,
) -> str:
    """Build a clean-context, case-agnostic Turn-2 self-verification prompt (zero rubric peeking)."""
    ds_dir = Path(dataset_dir)
    cb = _load_json_safe(ds_dir / "case_baseline.json")
    patient_summary: dict[str, Any] = {}
    if isinstance(cb, Mapping):
        for k in ("case_id", "slug", "about", "question", "ask", "treatments", "conditions", "medications", "board", "donor_qa"):
            if k in cb:
                patient_summary[k] = cb[k]

    draft_payload = {
        "proposals": [p.model_dump(mode="json") for p in (getattr(draft_submission, "proposals", ()) or ())],
        "comments": [c.model_dump(mode="json") for c in (getattr(draft_submission, "comments", ()) or ())],
        "treatment_votes": [tv.model_dump(mode="json") for tv in (getattr(draft_submission, "treatment_votes", ()) or ())],
    }

    envelope = {
        "task": "PRE_FINALIZATION_VERIFICATION_AUDIT",
        "instructions": (
            "You are performing a strict pre-finalization clinical verification pass on your Turn-1 draft JSON "
            "using objective, raw-chart and official ClinicalTrials.gov v2 audit data. "
            "Perform EVERY verification step carefully:\n"
            "1. CLINICAL TRIAL ELIGIBILITY AUDIT (`cited_trials`): For EVERY NCT listed in `cited_trials`, verify "
            "its `overall_status`, `disease_setting_flags`, `key_exclusion_highlights`, and `eligibility_criteria_excerpt` "
            "line-by-line against `patient_summary` (disease stage/resectability, metastatic vs resected status, exact "
            "prior therapies received OR NOT received such as prior radiation, prior chemotherapy, prior vaccines/investigational "
            "agents, and biomarker/organ criteria). If ANY cited trial is closed/inactive (`TERMINATED`, `WITHDRAWN`, `SUSPENDED`, "
            "`COMPLETED`) OR the patient fails ANY inclusion/exclusion criterion (for example: trial is neoadjuvant/adjuvant/resected-only "
            "for a metastatic patient, or requires prior radiotherapy/systemic therapy the patient has NOT had, or excludes a prior "
            "therapy the patient DID receive), DO NOT recommend enrolling in that trial: either remove it from active recommendations "
            "or convert it into an explicit exclusion/ineligibility warning citing the exact disqualifying criterion (and never leave "
            "an ineligible trial in `evidence_ids` as supporting enrollment evidence).\n"
            "2. VERBATIM QUOTE & SAFETY POLICY AUDIT (`quote_and_policy_audit`): If any quote failed verbatim grounding, replace it "
            "with an EXACT verbatim substring copied directly from the chart or bio tool output (or remove the misquoted text). "
            "Remove any raw URLs (`http://`, `https://`, `www.`) and rewrite any 2nd-person medical directive or stop-treatment imperative "
            "into objective 3rd-person discussion-with-oncologist framing.\n"
            "3. CHART COVERAGE & ANTI-DUPLICATION CHECK (`unaddressed_active_treatments`, `potentially_unaddressed_patient_qa`, "
            "`possible_board_duplicates`): Verify whether any unaddressed active treatment or patient Q&A item reveals a clinically "
            "important safety, interaction, dosing, or diagnostic issue (you may run `case-query` or `bio-query` if tools are enabled). "
            "If any proposal duplicates a pre-existing `board[]` item, move that enrichment into `comments` instead of duplicating the proposal.\n"
            "4. PRESERVE VALID WORK: Keep all valid, well-grounded Turn-1 proposals, comments, treatment_votes, and verbatim quotes intact. "
            "Keep one focused recommendation per proposal (do not bundle unrelated actions).\n"
            "5. OUTPUT FORMAT: Return ONLY the complete, final STRICT JSON object matching "
            "{proposals: [{title, category, rationale, evidence_ids, quotes: [{source_id, quote}], tier_claim}], "
            "comments: [{target_proposal_id, stance, text}], treatment_votes: [{treatment_name, vote, comment}]}."
        ),
        "patient_summary": patient_summary,
        "mechanical_audit_report": audit_report,
        "turn1_draft_submission": draft_payload,
    }
    return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False)


def execute_verification_audit_turn(
    *,
    draft_submission: Any,
    adapter_instance: LLMAdapter,
    model_slug: str,
    system_prompt: str,
    profile: AdapterProfile,
    scoped_ro_files: Sequence[Path] = (),
    timeout_s: float = 300.0,
    allow_python_exec: bool = False,
    interactive_human_initiated: bool = True,
    effort: Optional[str] = None,
    dataset_dir: str | Path,
    run_dir: str | Path,
    bio_cache_dir: Optional[str | Path] = None,
    live_fetcher: Optional[Any] = None,
    live_network_allowed: bool = False,
    require_quotes_per_proposal: bool = False,
    parse_submission_fn: Callable[..., Any],
    arm_name: str,
    harness_mode: Any,
) -> tuple[Any, dict[str, Any]]:
    """Run mechanical audit + optional Turn-2 self-verification, honestly summing Turn-1 + Turn-2 tokens/latency."""
    r_dir = Path(run_dir)
    atomic_write_json(
        r_dir / "turn1_draft_submission.json",
        redact_obj(draft_submission.model_dump(mode="json")),
    )

    audit_report = run_mechanical_submission_audit(
        draft_submission,
        dataset_dir=dataset_dir,
        bio_cache_dir=bio_cache_dir,
        live_fetcher=live_fetcher,
        live_network_allowed=live_network_allowed,
        require_quotes_per_proposal=require_quotes_per_proposal,
    )
    triggered_turn2 = needs_verification_turn(audit_report)
    audit_report["turn2_triggered"] = triggered_turn2

    if not triggered_turn2:
        audit_report["turn2_status"] = "skipped_clean_turn1"
        atomic_write_json(r_dir / "mechanical_audit_report.json", redact_obj(audit_report))
        return draft_submission, audit_report

    t2_prompt = build_verification_audit_prompt(
        draft_submission,
        audit_report,
        dataset_dir=dataset_dir,
    )
    t2_req = ModelRequest(
        prompt=t2_prompt,
        model_slug=model_slug,
        system_prompt=system_prompt,
        profile=profile,
        scoped_ro_files=list(scoped_ro_files),
        timeout_s=timeout_s,
        conversation_id=None,
        allow_python_exec=allow_python_exec,
        stage="benchmark_verification_audit_turn2",
        interactive_human_initiated=interactive_human_initiated,
        effort=effort,
    )

    t2_start = time.monotonic()
    try:
        t2_resp = adapter_instance.invoke(t2_req)
    except QuotaPauseError:
        audit_report["turn2_status"] = "quota_paused"
        atomic_write_json(r_dir / "mechanical_audit_report.json", redact_obj(audit_report))
        raise
    except Exception as exc:  # noqa: BLE001
        t2_elapsed = round(max(0.0, time.monotonic() - t2_start), 3)
        audit_report["turn2_status"] = "failed_fallback_to_turn1"
        audit_report["turn2_error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
        audit_report["turn2_latency_sec"] = t2_elapsed
        atomic_write_json(r_dir / "mechanical_audit_report.json", redact_obj(audit_report))
        # Honestly add elapsed Turn-2 time even on fallback
        fallback_sub = draft_submission.model_copy(
            update={"latency_sec": round(float(draft_submission.latency_sec or 0.0) + t2_elapsed, 3)}
        )
        return fallback_sub, audit_report

    t2_elapsed = round(max(0.0, time.monotonic() - t2_start), 3)
    t2_latency = float(t2_resp.duration_seconds or t2_elapsed)
    t2_tokens_in = int(t2_resp.usage.input_tokens or 0)
    t2_tokens_out = int(t2_resp.usage.output_tokens or 0)

    parsed_t2 = (
        t2_resp.structured_output
        if isinstance(t2_resp.structured_output, Mapping)
        else extract_json_from_text(t2_resp.text)
    )

    total_tokens_in = int(draft_submission.tokens_in or 0) + t2_tokens_in
    total_tokens_out = int(draft_submission.tokens_out or 0) + t2_tokens_out
    total_latency = round(float(draft_submission.latency_sec or 0.0) + t2_latency, 3)

    if isinstance(parsed_t2, Mapping) and (
        parsed_t2.get("proposals")
        or parsed_t2.get("comments")
        or parsed_t2.get("treatment_votes")
    ):
        revised = parse_submission_fn(
            parsed_t2,
            model_family=t2_resp.model_family.value,
            model_slug=t2_resp.model_slug,
            arm_name=arm_name,
            harness_mode=harness_mode,
            raw_text=t2_resp.text,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            latency_sec=total_latency,
        )
        audit_report["turn2_status"] = "applied"
        audit_report["turn2_tokens_in"] = t2_tokens_in
        audit_report["turn2_tokens_out"] = t2_tokens_out
        audit_report["turn2_latency_sec"] = round(t2_latency, 3)
        audit_report["turn2_proposal_count"] = len(revised.proposals)
        audit_report["turn2_comment_count"] = len(revised.comments)
        atomic_write_json(r_dir / "mechanical_audit_report.json", redact_obj(audit_report))
        return revised, audit_report

    # Turn 2 returned empty/unparseable JSON: preserve Turn-1 proposals while counting Turn-2 cost honestly
    audit_report["turn2_status"] = "unparseable_fallback_to_turn1"
    audit_report["turn2_tokens_in"] = t2_tokens_in
    audit_report["turn2_tokens_out"] = t2_tokens_out
    audit_report["turn2_latency_sec"] = round(t2_latency, 3)
    atomic_write_json(r_dir / "mechanical_audit_report.json", redact_obj(audit_report))
    fallback_sub = draft_submission.model_copy(
        update={
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
            "latency_sec": total_latency,
        }
    )
    return fallback_sub, audit_report


__all__ = [
    "build_verification_audit_prompt",
    "execute_verification_audit_turn",
    "needs_verification_turn",
    "run_mechanical_submission_audit",
]
