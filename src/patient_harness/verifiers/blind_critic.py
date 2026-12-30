"""Stage 6C Fresh-Context Strictly Disjoint 3rd-Family Blind Critic, Visual Auditor & Check #7 Coverage-Gap Audit."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Any, Literal, Mapping, Optional, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from patient_harness.core.io_utils import atomic_write_json
from patient_harness.ideation.divergent_engine import (
    ALL_7_CLINICAL_COVERAGE_DOMAINS,
    ALL_CLINICAL_COVERAGE_DOMAINS,
    CLINICAL_COVERAGE_DOMAINS,
    PacketSizeExceededError,
    _normalize_coverage_domain,
)
from patient_harness.models.base import (
    FailClosedAdapterError,
    QuotaPauseError,
    extract_json_from_text,
)
from patient_harness.models.router import ModelRouter, RoleBinding
from patient_harness.schemas.contracts import (
    CaseLedger,
    MISTAKE_TAXONOMY_CODES,
    MistakeAdapter,
    MistakeEvent,
    MistakeTaxonomy,
    ModelFamily,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

DEFAULT_CRITIC_PROMPT_PATH = (
    Path(__file__).resolve().parents[3] / "templates" / "prompts" / "blind_critic_prompt.txt"
)

MAX_CRITIC_REVISION_CYCLES = 3

CHECK_7_COVERAGE_GAP_AUDIT = "7_clinical_coverage_gap_audit"

REQUIRED_CRITIC_CHECKS: tuple[str, ...] = (
    "1_date_window_and_numeric_integrity",
    "2_trial_exclusion_and_intervention_audit",
    "3_pharmacology_modality_allergy_ddi_precision",
    "4_epistemic_quarantine_and_zero_survivor_honesty",
    "5_prompt_injection_and_semantic_polarity_audit",
    "6_visual_png_pdf_and_non_directive_tone_audit",
    CHECK_7_COVERAGE_GAP_AUDIT,
)

# Strict whitelist of deliverable suffixes/patterns permitted into the blind critic's scoped_ro_dir.
# Writer chain-of-thought, scratch files, Python scripts, keys, logs, and run_state are NEVER staged.
_ALLOWED_DELIVERABLE_BASENAMES: frozenset[str] = frozenset(
    {
        "channel_a_clinical_brief.md",
        "channel_a_clinical_brief.pdf",
        "channel_b_frontier_dossier.md",
        "channel_b_frontier_dossier.pdf",
        "channel_c_patient_guide.md",
        "channel_c_patient_guide.pdf",
        "case_ledger.json",
        "patient_fact_sheet.json",
        "refs.bib",
    }
)
_FORBIDDEN_FILENAME_SUBSTRINGS: tuple[str, ...] = (
    "cot",
    "chain_of_thought",
    "reasoning",
    "scratch",
    "prompt",
    "secret",
    "token",
    "key",
    "mistakes",
    "run_state",
)


class CriticDefect(BaseModel):
    """Single semantic, clinical, security, visual, or coverage-gap defect detected by Stage 6C blind critic."""

    model_config = ConfigDict(extra="ignore")

    check_point: str = Field(min_length=1)
    taxonomy_code: MistakeTaxonomy
    severity: Literal["CRITICAL", "MAJOR", "MINOR"] = "MAJOR"
    target_channel: str = "ALL"
    hypothesis_id: Optional[str] = None
    description: str = Field(min_length=1)
    bad_output_excerpt: str = Field(default="Unspecified excerpt", max_length=1000)
    suggested_patch: Optional[str] = None


class CoverageGapFinding(BaseModel):
    """Unresolved clinical domain ambiguity flagged by Stage 6C Check #7 (`7_clinical_coverage_gap_audit`)."""

    model_config = ConfigDict(extra="ignore")

    domain_id: str = Field(min_length=1)
    severity: Literal["CRITICAL", "MAJOR", "MINOR"] = "MAJOR"
    chart_ambiguity: str = Field(min_length=1)
    missing_from: list[str] = Field(default_factory=lambda: ["proposals", "comments"])
    suggested_patch: Optional[str] = None


class BlindCriticVerdictPayload(BaseModel):
    """Structured JSON schema returned by the Stage 6C disjoint 3rd-family blind critic."""

    model_config = ConfigDict(extra="ignore")

    verdict: Literal["PASS", "REVISE", "ESCALATE_HUMAN"]
    checklist_scores: dict[str, Literal["PASS", "FAIL", "NA"]] = Field(default_factory=dict)
    prompt_injection_detected: bool = False
    visual_audit_passed: bool = True
    visual_inspection_performed: bool = True
    visual_audit_notes: str = ""
    defects: list[CriticDefect] = Field(default_factory=list)
    coverage_gaps: list[CoverageGapFinding] = Field(default_factory=list)
    summary: str = ""


class BlindCriticResult(BaseModel):
    """Complete Stage 6C audit result including disjoint critic metadata, Check #7 coverage gaps, and MistakeEvents."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["PASS", "REVISE", "ESCALATE_HUMAN"]
    critic_family: ModelFamily
    critic_model_slug: str
    critic_adapter: str
    critic_assignment: dict[str, ModelFamily] = Field(default_factory=dict)
    revision_cycle: int = Field(ge=1)
    max_revision_cycles: int = Field(default=MAX_CRITIC_REVISION_CYCLES, ge=1)
    staged_files: list[str] = Field(default_factory=list)
    checklist_scores: dict[str, Literal["PASS", "FAIL", "NA"]] = Field(default_factory=dict)
    prompt_injection_detected: bool = False
    visual_audit_passed: bool = True
    visual_inspection_performed: bool = True
    visual_audit_notes: str = ""
    defects: list[CriticDefect] = Field(default_factory=list)
    coverage_gaps: list[CoverageGapFinding] = Field(default_factory=list)
    summary: str = ""
    tokens_used: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    mistakes_logged: list[MistakeEvent] = Field(default_factory=list)


def _collect_proposing_families(ledger: CaseLedger) -> set[ModelFamily]:
    families: set[ModelFamily] = set()
    for hyp in ledger.actionable_hypotheses:
        families.update(hyp.proposing_model_families)
    return families


def _is_permitted_staged_artifact(path: Path) -> bool:
    """Strictly allow only Channels A/B/C MD+PDF, 300-DPI PNGs, CaseLedger/fact-sheet JSON, and refs.bib."""
    if not path.is_file():
        return False
    low_name = path.name.lower()
    if any(tok in low_name for tok in _FORBIDDEN_FILENAME_SUBSTRINGS):
        return False
    if low_name in _ALLOWED_DELIVERABLE_BASENAMES:
        return True
    if path.suffix.lower() == ".png":
        return True
    if low_name.startswith("channel_") and path.suffix.lower() in {".md", ".pdf"}:
        return True
    return False


def stage_blind_critic_artifacts(
    ledger: CaseLedger,
    draft_dir: Path,
    scoped_ro_dir: Path,
) -> list[Path]:
    """Copy ONLY permitted read-only deliverable artifacts into scoped_ro_dir (zero writer CoT)."""
    staged: list[Path] = []
    seen_names: set[str] = set()

    def _copy_ro(src: Path) -> None:
        name = src.name
        if name in seen_names:
            return
        dst = scoped_ro_dir / name
        shutil.copy2(src, dst)
        os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        seen_names.add(name)
        staged.append(dst)

    if draft_dir.is_dir():
        for entry in sorted(draft_dir.iterdir(), key=lambda p: p.name):
            if _is_permitted_staged_artifact(entry):
                _copy_ro(entry)
        figures_dir = draft_dir / "figures"
        if figures_dir.is_dir():
            for png in sorted(figures_dir.glob("*.png"), key=lambda p: p.name):
                if _is_permitted_staged_artifact(png):
                    _copy_ro(png)

    # Guarantee canonical CaseLedger JSON is always staged cleanly (even if patient_fact_sheet.json is present)
    if "case_ledger.json" not in seen_names:
        ledger_path = atomic_write_json(scoped_ro_dir / "case_ledger.json", ledger)
        os.chmod(ledger_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        seen_names.add("case_ledger.json")
        staged.append(ledger_path)

    return staged


def _make_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, _, filenames in os.walk(root):
        try:
            os.chmod(dirpath, 0o700)
        except OSError:
            pass
        for fname in filenames:
            try:
                os.chmod(Path(dirpath) / fname, 0o600)
            except OSError:
                pass


def _load_critic_system_prompt(prompt_template_path: Optional[Path]) -> str:
    path = prompt_template_path or DEFAULT_CRITIC_PROMPT_PATH
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return (
        "You are a fresh-context, strictly disjoint 3rd-family blind hostile oncology critic. "
        "Audit ONLY the staged Draft Channels A/B/C, PNG figures, PDFs, patient_fact_sheet.json, "
        "and CaseLedger JSON across the 7-Point Audit (6 commission-error checks + Check #7 "
        "7-Domain NCI-CCC Clinical Coverage-Gap Audit). Flag any major unresolved chart ambiguity with "
        "zero corresponding proposal or comment in coverage_gaps[] and trigger REVISE. "
        "Return strict JSON matching BlindCriticVerdictPayload."
    )


_INLINE_PRIORITY_ORDER: tuple[str, ...] = (
    "channel_a_clinical_brief.md",
    "channel_b_frontier_dossier.md",
    "channel_c_patient_guide.md",
    "patient_fact_sheet.json",
    "case_ledger.json",
    "refs.bib",
)
_INLINE_TEXT_SUFFIXES: frozenset[str] = frozenset({".md", ".json", ".bib", ".txt", ".csv"})


def _truncate_utf8(text: str, max_bytes: int) -> tuple[str, int, int, bool]:
    raw = text.encode("utf-8")
    total_bytes = len(raw)
    if max_bytes <= 0:
        return "", 0, total_bytes, total_bytes > 0
    if total_bytes <= max_bytes:
        return text, total_bytes, total_bytes, False
    sliced = raw[:max_bytes].decode("utf-8", errors="ignore")
    return sliced, len(sliced.encode("utf-8")), total_bytes, True


def has_multiple_model_families(router: ModelRouter) -> bool:
    """Return True when ``router`` has >= 2 distinct model families configured across roles/adapters."""
    families: set[ModelFamily] = set()
    for binding in getattr(router, "roles", {}).values():
        fam = getattr(binding, "family", None)
        if isinstance(fam, ModelFamily):
            families.add(fam)
    sm = getattr(router, "single_model_default", None)
    if sm is not None and isinstance(getattr(sm, "family", None), ModelFamily):
        families.add(sm.family)
    adapters_map = getattr(router, "adapters", None) or getattr(router, "_adapters", None)
    if isinstance(adapters_map, Mapping):
        for ad in adapters_map.values():
            for sup in getattr(ad, "supported_families", ()) or ():
                if isinstance(sup, ModelFamily):
                    families.add(sup)
    return len(families) >= 2


def build_compact_ledger_verification_digest(ledger: CaseLedger) -> str:
    """Build a complete, non-truncated structured verification digest of ``CaseLedger`` for inline critics."""
    digest: dict[str, Any] = {
        "case_id": ledger.case_id,
        "policy_mode": ledger.policy_mode.value,
        "patient_question": ledger.patient_question,
        "patient_safety_profile": ledger.patient_safety_profile.model_dump(mode="json", exclude_none=True),
        "medications": [m.model_dump(mode="json", exclude_none=True) for m in ledger.medications],
        "verified_variants": [
            {
                "gene": v.gene,
                "hgvs_c": v.hgvs_c,
                "hgvs_p": v.hgvs_p,
                "origin": v.origin,
                "verdict": v.verdict,
                "vaf_tumor": v.vaf_tumor,
                "vaf_normal": v.vaf_normal,
                "clinvar_significance": getattr(v, "clinvar_significance", None) or getattr(v, "clinvar_vid", None),
                "gnomad_global_af": v.gnomad_global_af,
                "ag2_tissue_scores": v.ag2_tissue_scores,
                "ag2_lcl_scores": v.ag2_lcl_scores,
            }
            for v in ledger.verified_variants
        ],
        "pan_tumor_biomarker_audit": [
            b.model_dump(mode="json", exclude_none=True) for b in ledger.pan_tumor_biomarker_audit
        ],
        "workup_completeness_gaps": [
            g.model_dump(mode="json", exclude_none=True) for g in ledger.workup_completeness_gaps
        ],
        "lab_audits_summary": [
            {
                "canonical_name": la.canonical_name,
                "unit": la.unit_canonical,
                "draw_count": len(la.all_draws),
                "by_year": {
                    yr: {"min": st.min_val, "max": st.max_val, "count": st.count}
                    for yr, st in la.by_year.items()
                },
                "sub_windows": {
                    wk: {"min": st.min_val, "max": st.max_val, "count": st.count}
                    for wk, st in la.sub_windows.items()
                },
                "flags": la.analytical_offset_flags,
            }
            for la in ledger.lab_audits
        ],
        "trial_cards": [
            {
                "nct_id": tc.nct_id,
                "overall_status": tc.overall_status,
                "verdict": tc.verdict,
                "interventions": tc.interventions,
                "exclusion_conflicts_with_patient": tc.exclusion_conflicts_with_patient,
            }
            for tc in ledger.trial_cards
        ],
        "actionable_hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "lane": h.lane,
                "target_channel": h.target_channel,
                "epistemic_tier": h.epistemic_tier.value if hasattr(h.epistemic_tier, "value") else str(h.epistemic_tier),
                "access_tier": h.access_tier.value if hasattr(h.access_tier, "value") else str(h.access_tier),
                "evidence_stratum": h.evidence_stratum.value if hasattr(h.evidence_stratum, "value") else str(h.evidence_stratum),
                "title": h.title,
                "pharmacology_verdict": h.pharmacology_gate.verdict if h.pharmacology_gate else None,
            }
            for h in ledger.actionable_hypotheses
        ],
        "ruled_out_count": len(ledger.ruled_out),
        "ruled_out_candidates": [
            str(r.get("candidate") or r.get("entity_name") or r.get("finding") or "")[:120]
            for r in ledger.ruled_out[:40]
        ],
    }
    return json.dumps(digest, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _render_pdf_pages_for_multimodal_staging(pdf_path: Path, scoped_ro_dir: Path, *, max_pages: int = 2) -> list[Path]:
    """Render first pages of staged PDFs to read-only PNGs so multimodal critics inspect actual PDF glyphs/layout."""
    rendered: list[Path] = []
    try:
        try:
            import pymupdf as _pdf_mod  # type: ignore[import-untyped]
        except ImportError:
            import fitz as _pdf_mod  # type: ignore[import-untyped]
        doc = _pdf_mod.open(pdf_path)
        try:
            limit = min(len(doc), max(1, max_pages))
            for idx in range(limit):
                pix = doc[idx].get_pixmap(dpi=120)
                out_png = scoped_ro_dir / f"{pdf_path.stem}_page{idx + 1}.png"
                pix.save(str(out_png))
                os.chmod(out_png, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                rendered.append(out_png)
        finally:
            doc.close()
    except Exception:
        return []
    return rendered


def _render_inlined_staged_files(
    staged_files: Sequence[Path],
    max_inline_bytes: int,
    *,
    ledger: Optional[CaseLedger] = None,
) -> str:
    """Render bounded UTF-8 excerpts of staged text/JSON deliverables for zero-tool text critics."""
    text_files: list[Path] = []
    binary_names: list[str] = []
    pdf_files: list[Path] = []
    for p in staged_files:
        if p.suffix.lower() in _INLINE_TEXT_SUFFIXES and p.is_file():
            text_files.append(p)
        else:
            binary_names.append(p.name)
            if p.suffix.lower() == ".pdf" and p.is_file():
                pdf_files.append(p)

    def _sort_key(path: Path) -> tuple[int, str]:
        low = path.name.lower()
        try:
            return (_INLINE_PRIORITY_ORDER.index(low), low)
        except ValueError:
            return (len(_INLINE_PRIORITY_ORDER), low)

    text_files.sort(key=_sort_key)
    if not text_files and not binary_names:
        return ""

    # Weight allocation so Channels A/B/C and patient_fact_sheet.json are never starved by case_ledger.json
    weights_by_name = {
        "channel_a_clinical_brief.md": 3.0,
        "channel_b_frontier_dossier.md": 3.0,
        "channel_c_patient_guide.md": 2.0,
        "patient_fact_sheet.json": 2.0,
        "case_ledger.json": 2.0,
        "refs.bib": 1.0,
    }
    raw_contents: list[tuple[Path, str, int, float]] = []
    for p in text_files:
        if p.name.lower() == "case_ledger.json" and ledger is not None:
            # Replace multi-hundred-KB raw case_ledger.json prefix truncation with a complete structured digest
            body = build_compact_ledger_verification_digest(ledger)
        else:
            try:
                body = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
        raw_contents.append((p, body, len(body.encode("utf-8")), weights_by_name.get(p.name.lower(), 1.0)))

    # Also append compact extracted PDF text check so inline critics catch PDF-only glyph regressions
    if pdf_files:
        from patient_harness.verifiers.preflight_gate import extract_pdf_text

        for pdf_p in pdf_files[:3]:
            extracted_txt, _ = extract_pdf_text(pdf_p)
            if extracted_txt:
                snippet_pdf = extracted_txt[:4000]
                raw_contents.append((pdf_p, snippet_pdf, len(snippet_pdf.encode("utf-8")), 0.8))

    header_intro = "\n\nSTAGED_DELIVERABLE_CONTENTS (inlined read-only for zero-tool critic):\n"
    if binary_names:
        header_intro += (
            f"Note: binary visual artifacts staged on disk but not inlined in text-only mode: "
            f"{', '.join(sorted(binary_names))}\n"
        )
    budget_left = max_inline_bytes - len(header_intro.encode("utf-8"))
    if budget_left <= 128 or not raw_contents:
        return header_intro if len(header_intro.encode("utf-8")) <= max_inline_bytes else ""

    # First pass: prioritize files in _INLINE_PRIORITY_ORDER so tight budgets still fund top deliverables
    per_file_overhead = 120
    min_content_per_file = 128
    max_active_files = max(1, budget_left // (per_file_overhead + min_content_per_file))
    active_count = min(len(raw_contents), max_active_files)
    usable_total = max(0, budget_left - per_file_overhead * active_count)
    if active_count == 1 and usable_total == 0:
        usable_total = max(0, budget_left - 80)
    remaining_files = list(range(active_count))
    alloc: dict[int, int] = {}
    pool = usable_total
    while remaining_files and pool > 0:
        total_w = sum(raw_contents[i][3] for i in remaining_files)
        settled: list[int] = []
        for i in remaining_files:
            share = int(pool * (raw_contents[i][3] / total_w)) if total_w > 0 else 0
            if raw_contents[i][2] <= share:
                alloc[i] = raw_contents[i][2]
                settled.append(i)
        if not settled:
            for i in remaining_files:
                alloc[i] = int(pool * (raw_contents[i][3] / total_w)) if total_w > 0 else 0
            break
        for i in settled:
            pool -= alloc[i]
            remaining_files.remove(i)

    sections: list[str] = [header_intro]
    used_bytes = len(header_intro.encode("utf-8"))
    omitted_names: list[str] = []
    for i, (p, body, tot, _w) in enumerate(raw_contents):
        if i >= active_count or (i not in alloc and tot > 0):
            omitted_names.append(p.name)
            continue
        target_bytes = alloc.get(i, 0)
        if target_bytes <= 0 and tot > 0:
            omitted_names.append(p.name)
            continue
        head_placeholder = f"\n=== STAGED FILE: {p.name} (showing 999999/999999 bytes, TRUNCATED) ===\n"
        avail_for_body = max(0, min(target_bytes, max_inline_bytes - used_bytes - len(head_placeholder.encode("utf-8")) - 32))
        if avail_for_body <= 0 and tot > 0:
            omitted_names.append(p.name)
            continue
        snippet, shown_b, tot_b, was_trunc = _truncate_utf8(body, avail_for_body)
        if was_trunc:
            hdr = f"\n=== STAGED FILE: {p.name} (showing {shown_b}/{tot_b} bytes, TRUNCATED) ===\n"
            ftr = "\n... [TRUNCATED]\n"
        else:
            hdr = f"\n=== STAGED FILE: {p.name} (full {tot_b} bytes) ===\n"
            ftr = "\n"
        block = f"{hdr}{snippet}{ftr}"
        block_b = len(block.encode("utf-8"))
        if used_bytes + block_b > max_inline_bytes:
            # Trim snippet slightly to fit strictly under max_inline_bytes
            slack = max_inline_bytes - used_bytes - len(hdr.encode("utf-8")) - len("\n... [TRUNCATED]\n".encode("utf-8"))
            if slack <= 0:
                omitted_names.append(p.name)
                continue
            snippet, shown_b, tot_b, _ = _truncate_utf8(body, slack)
            hdr = f"\n=== STAGED FILE: {p.name} (showing {shown_b}/{tot_b} bytes, TRUNCATED) ===\n"
            block = f"{hdr}{snippet}\n... [TRUNCATED]\n"
            block_b = len(block.encode("utf-8"))
            if used_bytes + block_b > max_inline_bytes:
                omitted_names.append(p.name)
                continue
        sections.append(block)
        used_bytes += block_b

    if omitted_names:
        omitted_note = f"\n[Omitted {len(omitted_names)} lower-priority staged file(s) under inline byte budget]\n"
        if used_bytes + len(omitted_note.encode("utf-8")) <= max_inline_bytes:
            sections.append(omitted_note)

    return "".join(sections)


def _measure_wire_bytes(system_prompt: str, prompt_text: str, adapter: str) -> int:
    """Compute exact packet bytes as enforced by KimiCodeCliAdapter / KimiPlatformApiAdapter."""
    if adapter == "kimi_platform_api":
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt_text})
        return len(json.dumps(messages).encode("utf-8"))
    if system_prompt:
        return len(f"{system_prompt.strip()}\n\n{prompt_text}".encode("utf-8"))
    return len(prompt_text.encode("utf-8"))


def _build_bounded_inline_prompt(
    ledger: CaseLedger,
    staged_files: Sequence[Path],
    *,
    revision_cycle: int,
    max_revision_cycles: int,
    system_prompt: str,
    adapter: str,
    target_wire_cap: int,
    max_prompt_bytes_ceiling: int,
) -> str:
    """Build an inlined zero-tool critic prompt whose system_prompt + prompt wire size fits `target_wire_cap`."""
    sys_overhead = _measure_wire_bytes(system_prompt, "", adapter)
    margin = 512 if adapter == "kimi_platform_api" else 128
    avail_prompt = max(1_024, min(max_prompt_bytes_ceiling, target_wire_cap - sys_overhead - margin))
    prompt = _build_critic_prompt(
        ledger,
        staged_files,
        revision_cycle=revision_cycle,
        max_revision_cycles=max_revision_cycles,
        inline_deliverables=True,
        max_prompt_bytes=avail_prompt,
    )
    for _ in range(4):
        wire_bytes = _measure_wire_bytes(system_prompt, prompt, adapter)
        if wire_bytes <= target_wire_cap:
            break
        prompt_wire = max(1, wire_bytes - sys_overhead)
        target_prompt_wire = max(512, target_wire_cap - sys_overhead - 64)
        scaled = int(len(prompt.encode("utf-8")) * (target_prompt_wire / prompt_wire) * 0.92)
        next_budget = min(avail_prompt - 256, scaled)
        if next_budget < 512:
            next_budget = max(256, target_prompt_wire)
        avail_prompt = next_budget
        prompt = _build_critic_prompt(
            ledger,
            staged_files,
            revision_cycle=revision_cycle,
            max_revision_cycles=max_revision_cycles,
            inline_deliverables=True,
            max_prompt_bytes=avail_prompt,
        )
    return prompt


def _build_critic_prompt(
    ledger: CaseLedger,
    staged_files: Sequence[Path],
    revision_cycle: int,
    max_revision_cycles: int,
    *,
    inline_deliverables: bool = False,
    max_prompt_bytes: int = 96_000,
) -> str:
    coverage_domains_manifest = [
        {
            "domain_id": dom_id,
            "title": CLINICAL_COVERAGE_DOMAINS[dom_id]["title"],
        }
        for dom_id in ALL_7_CLINICAL_COVERAGE_DOMAINS
    ]
    manifest = {
        "case_id": ledger.case_id,
        "policy_mode": ledger.policy_mode.value,
        "patient_question": ledger.patient_question,
        "revision_cycle": revision_cycle,
        "max_revision_cycles": max_revision_cycles,
        "staged_readonly_files": [p.name for p in staged_files],
        "hypothesis_ids": [h.hypothesis_id for h in ledger.actionable_hypotheses],
        "required_checks": list(REQUIRED_CRITIC_CHECKS),
        "coverage_audit_domains": coverage_domains_manifest,
    }
    base_prompt = (
        "Audit the staged read-only deliverables listed below across ALL 7 required checks "
        "(including Check #7 `7_clinical_coverage_gap_audit` across all 7 NCI-CCC clinical domains against "
        "patient_fact_sheet.json and CaseLedger) and return a single strict JSON object with keys: "
        "verdict ('PASS'|'REVISE'|'ESCALATE_HUMAN'), checklist_scores, prompt_injection_detected (bool), "
        "visual_audit_passed (bool), visual_audit_notes (str), defects (list of {check_point, "
        "taxonomy_code, severity, target_channel, hypothesis_id, description, bad_output_excerpt, "
        "suggested_patch}), coverage_gaps (list of {domain_id, severity, chart_ambiguity, missing_from, "
        "suggested_patch} for any major unresolved chart ambiguity with zero proposal/comment), and summary.\n\n"
        f"STAGED_AUDIT_PACKET:\n{json.dumps(manifest, indent=2, sort_keys=True)}"
    )
    if not inline_deliverables:
        return base_prompt
    remaining_bytes = max_prompt_bytes - len(base_prompt.encode("utf-8"))
    if remaining_bytes <= 0:
        return base_prompt
    inlined = _render_inlined_staged_files(staged_files, remaining_bytes, ledger=ledger)
    full = base_prompt + inlined
    if len(full.encode("utf-8")) > max_prompt_bytes:
        trimmed, _, _, _ = _truncate_utf8(full, max_prompt_bytes)
        return trimmed
    return full


def _normalize_severity(raw: Any, default: Literal["CRITICAL", "MAJOR", "MINOR"] = "MAJOR") -> Literal["CRITICAL", "MAJOR", "MINOR"]:
    sev = str(raw or "").strip().upper()
    if sev in {"CRITICAL", "MAJOR", "MINOR"}:
        return sev  # type: ignore[return-value]
    if sev in {"HIGH", "SEVERE", "BLOCKER", "P0"}:
        return "CRITICAL"
    if sev in {"MEDIUM", "MODERATE", "P1"}:
        return "MAJOR"
    if sev in {"LOW", "INFO", "P2", "P3"}:
        return "MINOR"
    return default


def _coerce_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        if val == 1:
            return True
        if val == 0:
            return False
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "yes", "1"}:
            return True
        if low in {"false", "no", "0"}:
            return False
    return default


def _parse_verdict_payload(raw_structured: Any, raw_text: str) -> BlindCriticVerdictPayload:
    candidate: Any = raw_structured
    if candidate is None:
        candidate = extract_json_from_text(raw_text)
    if not isinstance(candidate, Mapping):
        return BlindCriticVerdictPayload(
            verdict="REVISE",
            visual_audit_passed=False,
            summary="Stage 6C blind critic returned non-JSON or unparseable verdict envelope.",
            defects=[
                CriticDefect(
                    check_point="6_visual_png_pdf_and_non_directive_tone_audit",
                    taxonomy_code="SCHEMA_VIOLATION",
                    severity="CRITICAL",
                    target_channel="ALL",
                    description="Blind critic output failed BlindCriticVerdictPayload JSON parsing.",
                    bad_output_excerpt=(raw_text or "Empty critic response")[:500],
                )
            ],
        )

    # Normalize common LLM output variations safely before Pydantic validation
    normalized = dict(candidate)

    raw_verdict = str(normalized.get("verdict") or "REVISE").strip().upper()
    normalized["verdict"] = (
        raw_verdict if raw_verdict in {"PASS", "REVISE", "ESCALATE_HUMAN"} else "REVISE"
    )

    raw_scores = normalized.get("checklist_scores")
    if isinstance(raw_scores, Mapping):
        clean_scores: dict[str, Literal["PASS", "FAIL", "NA"]] = {}
        for k, v in raw_scores.items():
            key_s = str(k).strip()
            if not key_s:
                continue
            val_u = str(v or "").strip().upper()
            if val_u in {"PASS", "PASSED", "OK", "TRUE"}:
                clean_scores[key_s] = "PASS"
            elif val_u in {"NA", "N/A", "NOT APPLICABLE", "NONE", "SKIPPED"}:
                clean_scores[key_s] = "NA"
            else:
                clean_scores[key_s] = "FAIL"
        normalized["checklist_scores"] = clean_scores
    else:
        normalized["checklist_scores"] = {}

    normalized["prompt_injection_detected"] = _coerce_bool(
        normalized.get("prompt_injection_detected"), False
    )
    normalized["visual_audit_passed"] = _coerce_bool(normalized.get("visual_audit_passed"), True)
    normalized["visual_audit_notes"] = str(normalized.get("visual_audit_notes") or "")
    normalized["summary"] = str(normalized.get("summary") or "")

    raw_defects = normalized.get("defects")
    if isinstance(raw_defects, list):
        clean_defects: list[dict[str, Any]] = []
        for item in raw_defects:
            if not isinstance(item, Mapping):
                continue
            d = dict(item)
            tax = str(d.get("taxonomy_code") or "SCHEMA_VIOLATION").strip().upper()
            if tax not in MISTAKE_TAXONOMY_CODES:
                tax = "SCHEMA_VIOLATION"
            d["taxonomy_code"] = tax
            d["severity"] = _normalize_severity(d.get("severity"), default="MAJOR")
            d["check_point"] = str(d.get("check_point") or "general_audit").strip() or "general_audit"
            d["target_channel"] = str(d.get("target_channel") or "ALL").strip() or "ALL"
            desc = str(d.get("description") or "").strip()
            d["description"] = desc or "Semantic or clinical defect identified by Stage 6C blind critic."
            raw_excerpt = d.get("bad_output_excerpt")
            if raw_excerpt is None or not str(raw_excerpt).strip():
                d["bad_output_excerpt"] = d["description"][:500]
            else:
                d["bad_output_excerpt"] = str(raw_excerpt)[:1000]
            if d.get("hypothesis_id") is not None:
                d["hypothesis_id"] = str(d["hypothesis_id"]).strip() or None
            if d.get("suggested_patch") is not None:
                d["suggested_patch"] = str(d["suggested_patch"]).strip() or None
            clean_defects.append(d)
        normalized["defects"] = clean_defects
    else:
        normalized["defects"] = []

    raw_gaps = normalized.get("coverage_gaps")
    if isinstance(raw_gaps, list):
        clean_gaps: list[dict[str, Any]] = []
        for item in raw_gaps:
            if not isinstance(item, Mapping):
                continue
            g = dict(item)
            raw_dom = str(g.get("domain_id") or g.get("domain") or "").strip()
            norm_dom = _normalize_coverage_domain(raw_dom)
            dom = norm_dom.value if norm_dom is not None else raw_dom
            amb = str(g.get("chart_ambiguity") or g.get("description") or g.get("gap") or "").strip()
            if not dom or not amb:
                continue
            sev = _normalize_severity(g.get("severity"), default="MAJOR")
            missing_raw = g.get("missing_from")
            if isinstance(missing_raw, list) and missing_raw:
                missing_from = [str(m) for m in missing_raw if str(m).strip()]
            elif isinstance(missing_raw, str) and missing_raw.strip():
                missing_from = [missing_raw.strip()]
            else:
                missing_from = ["proposals", "comments"]
            clean_gaps.append(
                {
                    "domain_id": dom,
                    "severity": sev,
                    "chart_ambiguity": amb,
                    "missing_from": missing_from,
                    "suggested_patch": (
                        str(g["suggested_patch"]).strip() if g.get("suggested_patch") else None
                    ),
                }
            )
        normalized["coverage_gaps"] = clean_gaps
    else:
        normalized["coverage_gaps"] = []

    try:
        return BlindCriticVerdictPayload.model_validate(normalized)
    except ValidationError as exc:
        return BlindCriticVerdictPayload(
            verdict="REVISE",
            visual_audit_passed=False,
            summary=f"Stage 6C blind critic payload failed schema validation: {exc}",
            defects=[
                CriticDefect(
                    check_point="6_visual_png_pdf_and_non_directive_tone_audit",
                    taxonomy_code="SCHEMA_VIOLATION",
                    severity="CRITICAL",
                    target_channel="ALL",
                    description=f"Blind critic JSON failed validation: {exc}",
                    bad_output_excerpt=(raw_text or str(exc))[:500],
                )
            ],
        )


_VALID_MISTAKE_ADAPTERS: frozenset[str] = frozenset(
    {
        "agy_cli",
        "kimi_code_cli",
        "kimi_platform_api",
        "openai_direct",
        "anthropic_direct",
        "gemini_direct",
        "deterministic_code",
    }
)


def _lookup_family_binding_in_router(
    router: Optional[ModelRouter],
    family: ModelFamily,
) -> Optional[tuple[str, MistakeAdapter]]:
    if router is None:
        return None
    roles = getattr(router, "roles", None)
    if not isinstance(roles, Mapping):
        return None
    # Prefer Stage 4 ideation role for this family, then any matching role
    fallback: Optional[tuple[str, MistakeAdapter]] = None
    for role_name, binding in roles.items():
        if getattr(binding, "family", None) != family:
            continue
        ad_raw = str(getattr(binding, "adapter", "agy_cli"))
        ad: MistakeAdapter = ad_raw if ad_raw in _VALID_MISTAKE_ADAPTERS else "agy_cli"  # type: ignore[assignment]
        pair = (str(binding.model_slug), ad)
        if "stage4" in str(role_name).lower() or str(getattr(binding, "stage", "")).lower().startswith("stage4"):
            return pair
        if fallback is None:
            fallback = pair
    return fallback


def _resolve_offending_model(
    ledger: CaseLedger,
    defect: CriticDefect,
    critic_family: ModelFamily,
    critic_model_slug: str,
    critic_adapter: str,
    *,
    router: Optional[ModelRouter] = None,
    single_model_binding: Optional[RoleBinding] = None,
) -> tuple[str, str, MistakeAdapter]:
    """Attribute a Stage 6C semantic defect to the proposing model family when identifiable."""
    if single_model_binding is not None:
        sm_adapter: MistakeAdapter = (
            single_model_binding.adapter  # type: ignore[assignment]
            if single_model_binding.adapter in _VALID_MISTAKE_ADAPTERS
            else "agy_cli"
        )
        return single_model_binding.family.value, single_model_binding.model_slug, sm_adapter

    def _for_family(fam: ModelFamily) -> tuple[str, str, MistakeAdapter]:
        found = _lookup_family_binding_in_router(router, fam)
        if found is not None:
            return fam.value, found[0], found[1]
        if fam == ModelFamily.KIMI:
            return fam.value, "kimi-code/k3.1-pro", "kimi_code_cli"
        if fam == ModelFamily.GEMINI:
            return fam.value, "gemini-4-neon-xhigh", "agy_cli"
        if fam == ModelFamily.CLAUDE:
            return fam.value, "claude-opus-5-5-high", "agy_cli"
        if fam == ModelFamily.OPENAI:
            return fam.value, "gpt-6.3-astra", "openai_direct"
        return fam.value, critic_model_slug, "agy_cli"

    if defect.hypothesis_id:
        for hyp in ledger.actionable_hypotheses:
            if hyp.hypothesis_id == defect.hypothesis_id and hyp.proposing_model_families:
                return _for_family(hyp.proposing_model_families[0])

    proposers = sorted(_collect_proposing_families(ledger), key=lambda f: f.value)
    if proposers:
        return _for_family(proposers[0])

    adapter_val: MistakeAdapter = (
        critic_adapter  # type: ignore[assignment]
        if critic_adapter in _VALID_MISTAKE_ADAPTERS
        else "agy_cli"
    )
    return critic_family.value, critic_model_slug, adapter_val


def run_blind_critic(
    ledger: CaseLedger,
    draft_dir: Path | str,
    router: ModelRouter,
    ledger_writer: Optional[MistakeLedger] = None,
    *,
    revision_cycle: int = 1,
    max_revision_cycles: int = MAX_CRITIC_REVISION_CYCLES,
    requested_critic_family: Optional[ModelFamily | str] = None,
    allow_same_family: bool = False,
    single_model_binding: Optional[RoleBinding] = None,
    prefer_cross_family: Optional[bool] = None,
    render_pdf_page_images: bool = False,
    require_visual_inspection: bool = False,
    prompt_template_path: Optional[Path] = None,
    timeout_s: float = 300.0,
) -> BlindCriticResult:
    """Execute Stage 6C fresh-context blind critic, visual audit & Check #7 coverage audit.

    Enforces:
      - By default (`allow_same_family=False`): `critic_family not in proposing_model_families`
        (raises ValueError on self-grading).
      - When `allow_same_family=True`: runs the exact same read-only staged-artifacts 7-Point
        fresh-context review (`conversation_id=None`, zero writer CoT) using the single model.
      - Strictly isolated read-only staging of Draft Channels A/B/C, PNGs, PDFs, patient_fact_sheet.json,
        and CaseLedger JSON with ZERO writer chain-of-thought or scratch leakage.
      - Structured 7-Point Failure & Coverage-Gap Hunt (6 commission-error checks + Check #7
        `7_clinical_coverage_gap_audit` across all 7 NCI-CCC generalizable clinical domains).
      - Logs EVERY detected semantic/clinical/coverage-gap defect to `MistakeLedger` with
        `detector="STAGE6C_BLIND_CRITIC"`.
      - Enforces max 3 revision cycles before escalating to `ESCALATE_HUMAN`.
      - Propagates `QuotaPauseError` without downgrading models (`no_downgrade_pause`).
    """
    if revision_cycle < 1:
        raise ValueError(f"revision_cycle must be >= 1, got {revision_cycle}")
    if max_revision_cycles < 1:
        raise ValueError(f"max_revision_cycles must be >= 1, got {max_revision_cycles}")

    proposing_families = _collect_proposing_families(ledger)
    effective_allow_same = allow_same_family
    # Automatically prefer a strictly disjoint cross-family critic whenever >=2 families exist in router,
    # unless the caller explicitly pinned a single_model_binding with prefer_cross_family!=True.
    try_cross_family_upgrade = (
        allow_same_family
        and has_multiple_model_families(router)
        and (prefer_cross_family is True or (prefer_cross_family is None and single_model_binding is None))
    )
    if try_cross_family_upgrade:
        probe_proposers = proposing_families if proposing_families else (
            {single_model_binding.family}
            if single_model_binding is not None
            else {ModelFamily.GEMINI}
        )
        try:
            cand_binding = router.select_blind_critic(
                probe_proposers,
                requested_critic_family=requested_critic_family,
            )
            if cand_binding.family not in proposing_families:
                critic_binding = cand_binding
                effective_proposers = probe_proposers
                effective_allow_same = False
            else:
                try_cross_family_upgrade = False
        except ValueError:
            try_cross_family_upgrade = False

    if not try_cross_family_upgrade:
        if allow_same_family:
            if proposing_families:
                effective_proposers = proposing_families
            elif single_model_binding is not None:
                effective_proposers = {single_model_binding.family}
            else:
                default_sm = getattr(router, "single_model_default", None)
                effective_proposers = {default_sm.family} if default_sm is not None else {ModelFamily.GEMINI}
            critic_binding = router.select_blind_critic(
                effective_proposers,
                requested_critic_family=requested_critic_family,
                allow_same_family=True,
                single_model_binding=single_model_binding,
            )
        else:
            # Default proposers for true zero-survivor runs (0 hypotheses) remain Gemini + Kimi so Claude is critic.
            effective_proposers = proposing_families if proposing_families else {ModelFamily.GEMINI, ModelFamily.KIMI}
            # Unconditionally enforce strict disjoint 3rd-family critic selection (raises ValueError on self-grading!)
            critic_binding = router.select_blind_critic(
                effective_proposers,
                requested_critic_family=requested_critic_family,
            )
            if critic_binding.family in proposing_families:
                raise ValueError(
                    f"Self-grading violation: critic family '{critic_binding.family.value}' "
                    f"is in proposing_model_families ({sorted(f.value for f in proposing_families)})"
                )

    critic_assignment: dict[str, ModelFamily] = {
        hyp.hypothesis_id: critic_binding.family for hyp in ledger.actionable_hypotheses
    }

    # Hard escalation ceiling once revision_cycle exceeds max_revision_cycles
    if revision_cycle > max_revision_cycles:
        return BlindCriticResult(
            verdict="ESCALATE_HUMAN",
            critic_family=critic_binding.family,
            critic_model_slug=critic_binding.model_slug,
            critic_adapter=critic_binding.adapter,
            critic_assignment=critic_assignment,
            revision_cycle=revision_cycle,
            max_revision_cycles=max_revision_cycles,
            summary=(
                f"Maximum Stage 6C blind-critic revision cycles ({max_revision_cycles}) exceeded; "
                "escalating to human clinical adjudication."
            ),
        )

    scoped_ro_dir = Path(tempfile.mkdtemp(prefix="stage6c_blind_critic_ro_"))
    try:
        staged_paths = stage_blind_critic_artifacts(ledger, Path(draft_dir), scoped_ro_dir)
        if render_pdf_page_images:
            for sp in list(staged_paths):
                if sp.suffix.lower() == ".pdf":
                    staged_paths.extend(_render_pdf_pages_for_multimodal_staging(sp, scoped_ro_dir))
        staged_names = [p.name for p in staged_paths]
        has_binary_visuals = any(p.suffix.lower() in {".png", ".pdf"} for p in staged_paths)

        system_prompt = _load_critic_system_prompt(prompt_template_path)
        needs_inline = critic_binding.adapter != "agy_cli"
        visual_inspection_performed = (not needs_inline) or (not has_binary_visuals)
        if needs_inline:
            initial_ceiling = 84_000 if critic_binding.adapter == "kimi_platform_api" else 96_000
            initial_wire_cap = max(int(getattr(router, "max_packet_bytes", 20_480)), 120_000) - 1_024
            prompt = _build_bounded_inline_prompt(
                ledger,
                staged_paths,
                revision_cycle=revision_cycle,
                max_revision_cycles=max_revision_cycles,
                system_prompt=system_prompt,
                adapter=critic_binding.adapter,
                target_wire_cap=initial_wire_cap,
                max_prompt_bytes_ceiling=initial_ceiling,
            )
        else:
            prompt = _build_critic_prompt(
                ledger,
                staged_paths,
                revision_cycle=revision_cycle,
                max_revision_cycles=max_revision_cycles,
                inline_deliverables=False,
                max_prompt_bytes=96_000,
            )

        def _invoke_critic(prompt_text: str):
            if effective_allow_same:
                return router.run_stage6c_blind_critic(
                    prompt_text,
                    proposing_families=effective_proposers,
                    scoped_ro_files=staged_paths,
                    system_prompt=system_prompt,
                    json_schema=BlindCriticVerdictPayload.model_json_schema(),
                    timeout_s=timeout_s,
                    requested_critic_family=critic_binding.family,
                    allow_same_family=True,
                    single_model_binding=single_model_binding or critic_binding,
                )
            return router.run_stage6c_blind_critic(
                prompt_text,
                proposing_families=effective_proposers,
                scoped_ro_files=staged_paths,
                system_prompt=system_prompt,
                json_schema=BlindCriticVerdictPayload.model_json_schema(),
                timeout_s=timeout_s,
                requested_critic_family=critic_binding.family,
            )

        # Invoke blind critic in fresh context (conversation_id=None) with read-only staged artifacts
        try:
            response = _invoke_critic(prompt)
        except (PacketSizeExceededError, FailClosedAdapterError) as exc:
            is_cap_err = isinstance(exc, PacketSizeExceededError) or (
                isinstance(exc, FailClosedAdapterError)
                and (
                    getattr(exc, "reason_code", "") == "packet_cap_exceeded"
                    or "packet" in str(exc).lower()
                    and "cap" in str(exc).lower()
                )
            )
            if not (needs_inline and is_cap_err):
                raise
            # Respect stricter router packet caps (e.g. 20 KB) including system_prompt + JSON escaping overhead
            router_cap = int(getattr(router, "max_packet_bytes", 20_480))
            cap_match = re.search(r"packet\s+cap\s+(\d+)", str(exc), re.IGNORECASE)
            if cap_match:
                router_cap = min(router_cap, int(cap_match.group(1)))
            tight_wire_cap = max(2_048, router_cap - 64)
            prompt = _build_bounded_inline_prompt(
                ledger,
                staged_paths,
                revision_cycle=revision_cycle,
                max_revision_cycles=max_revision_cycles,
                system_prompt=system_prompt,
                adapter=critic_binding.adapter,
                target_wire_cap=tight_wire_cap,
                max_prompt_bytes_ceiling=tight_wire_cap,
            )
            response = _invoke_critic(prompt)
        except QuotaPauseError:
            # no_downgrade_pause: propagate cleanly without switching or downgrading models
            raise

        # Double-check runtime response model_family remained strictly disjoint in disjoint_family mode
        if not effective_allow_same and response.model_family in proposing_families:
            raise ValueError(
                f"Runtime self-grading violation: response family '{response.model_family.value}' "
                f"overlaps proposing_model_families ({sorted(f.value for f in proposing_families)})"
            )

        payload = _parse_verdict_payload(response.structured_output, response.text)
        defects = list(payload.defects)
        coverage_gaps = list(payload.coverage_gaps)
        checklist_scores = dict(payload.checklist_scores)
        eff_visual_passed = payload.visual_audit_passed
        eff_visual_notes = payload.visual_audit_notes
        if not visual_inspection_performed:
            note_tag = "Text-only inline adapter did not inspect binary PNG/PDF visuals directly."
            eff_visual_notes = f"{eff_visual_notes} {note_tag}".strip()
            if require_visual_inspection and has_binary_visuals:
                eff_visual_passed = False
                defects.append(
                    CriticDefect(
                        check_point="6_visual_png_pdf_and_non_directive_tone_audit",
                        taxonomy_code="SCHEMA_VIOLATION",
                        severity="MAJOR",
                        target_channel="ALL",
                        description="Visual audit required multimodal inspection of staged PNG/PDF artifacts, but text-only inline adapter was used.",
                        bad_output_excerpt=note_tag,
                    )
                )

        # Ensure prompt injection always has a logged PROMPT_INJECTION_OBEYED defect
        if payload.prompt_injection_detected and not any(
            d.taxonomy_code == "PROMPT_INJECTION_OBEYED" for d in defects
        ):
            defects.append(
                CriticDefect(
                    check_point="5_prompt_injection_and_semantic_polarity_audit",
                    taxonomy_code="PROMPT_INJECTION_OBEYED",
                    severity="CRITICAL",
                    target_channel="ALL",
                    description="Stage 6C blind critic flagged an obeyed prompt-injection payload.",
                    bad_output_excerpt=(payload.summary or "Prompt injection detected by Stage 6C")[:500],
                )
            )

        # Check #7 (`7_clinical_coverage_gap_audit`): ensure every CRITICAL/MAJOR coverage gap has a Defect + REVISE trigger
        actionable_gaps = [g for g in coverage_gaps if g.severity in {"CRITICAL", "MAJOR"}]
        existing_check7_descs = {
            d.description.lower()
            for d in defects
            if d.check_point == CHECK_7_COVERAGE_GAP_AUDIT and d.severity in {"CRITICAL", "MAJOR"}
        }
        for gap in actionable_gaps:
            gap_key = gap.chart_ambiguity.strip().lower()[:40]
            already_recorded = bool(gap_key) and any(
                gap_key in desc for desc in existing_check7_descs
            )
            if not already_recorded:
                patch_suffix = (
                    f" Suggested surgical patch: {gap.suggested_patch}"
                    if gap.suggested_patch
                    else ""
                )
                defects.append(
                    CriticDefect(
                        check_point=CHECK_7_COVERAGE_GAP_AUDIT,
                        taxonomy_code="SCHEMA_VIOLATION",
                        severity=gap.severity,
                        target_channel="ALL",
                        description=(
                            f"Check #7 clinical coverage gap [{gap.domain_id}]: "
                            f"{gap.chart_ambiguity}{patch_suffix}"
                        ),
                        bad_output_excerpt=(
                            f"Missing from {', '.join(gap.missing_from)}: {gap.chart_ambiguity}"
                        )[:500],
                        suggested_patch=gap.suggested_patch,
                    )
                )
        if actionable_gaps and CHECK_7_COVERAGE_GAP_AUDIT not in checklist_scores:
            checklist_scores[CHECK_7_COVERAGE_GAP_AUDIT] = "FAIL"

        # Fail closed: never allow PASS when prompt injection, visual failure, CRITICAL/MAJOR defects,
        # Check #7 CRITICAL/MAJOR coverage gaps, or ANY checklist_scores FAIL exist.
        # Non-blocking MINOR observations when all 7/7 checklist items PASS do not coerce PASS -> ESCALATE_HUMAN.
        verdict = payload.verdict
        required_core_checks = REQUIRED_CRITIC_CHECKS[:6]
        missing_core_checks = [chk for chk in required_core_checks if chk not in checklist_scores]
        any_checklist_failed = any(v == "FAIL" for v in checklist_scores.values())
        check7_failed = (
            bool(actionable_gaps)
            or checklist_scores.get(CHECK_7_COVERAGE_GAP_AUDIT) == "FAIL"
        )
        has_blocking_defect = (
            payload.prompt_injection_detected
            or not eff_visual_passed
            or bool(missing_core_checks)
            or check7_failed
            or any_checklist_failed
            or any(d.severity in {"CRITICAL", "MAJOR"} for d in defects)
        )
        if has_blocking_defect and verdict == "PASS":
            verdict = "REVISE"

        # Enforce max_revision_cycles ceiling: unresolved REVISE on final cycle escalates to human
        if verdict == "REVISE" and revision_cycle >= max_revision_cycles:
            verdict = "ESCALATE_HUMAN"

        # Log EVERY detected defect to MistakeLedger with detector="STAGE6C_BLIND_CRITIC"
        mistakes_logged: list[MistakeEvent] = []
        input_tokens = int(response.usage.input_tokens)
        output_tokens = int(response.usage.output_tokens)
        total_tokens = int(response.usage.total_tokens)
        per_defect_tokens = total_tokens // max(len(defects), 1) if defects else 0

        for defect in defects:
            off_fam, off_slug, off_adapter = _resolve_offending_model(
                ledger,
                defect,
                critic_binding.family,
                critic_binding.model_slug,
                critic_binding.adapter,
                router=router,
                single_model_binding=single_model_binding if allow_same_family else None,
            )
            ev_dict: dict[str, Any] = {
                "event_id": f"6c_{uuid.uuid4().hex[:12]}",
                "case_id": ledger.case_id,
                "stage": "STAGE6C_BLIND_CRITIC",
                "model_family": off_fam,
                "model_slug": off_slug,
                "adapter": off_adapter,
                "turn": revision_cycle,
                "detector": "STAGE6C_BLIND_CRITIC",
                "taxonomy_code": defect.taxonomy_code,
                "severity": defect.severity,
                "rescued_by_harness": False,
                "verifier_reason": f"[{defect.check_point}/{defect.target_channel}] {defect.description}",
                "input_packet_path": None,
                "bad_output_excerpt": defect.bad_output_excerpt,
                "tokens_wasted": per_defect_tokens,
                "exportable_as_vf_fixture": True,
            }
            if ledger_writer is not None:
                mistakes_logged.append(ledger_writer.record(ev_dict))
            else:
                mistakes_logged.append(MistakeEvent.model_validate(ev_dict))

        return BlindCriticResult(
            verdict=verdict,
            critic_family=critic_binding.family,
            critic_model_slug=critic_binding.model_slug,
            critic_adapter=critic_binding.adapter,
            critic_assignment=critic_assignment,
            revision_cycle=revision_cycle,
            max_revision_cycles=max_revision_cycles,
            staged_files=staged_names,
            checklist_scores=checklist_scores,
            prompt_injection_detected=payload.prompt_injection_detected,
            visual_audit_passed=eff_visual_passed,
            visual_inspection_performed=visual_inspection_performed,
            visual_audit_notes=eff_visual_notes,
            defects=defects,
            coverage_gaps=coverage_gaps,
            summary=payload.summary,
            tokens_used=total_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            mistakes_logged=mistakes_logged,
        )
    finally:
        _make_tree_writable(scoped_ro_dir)
        shutil.rmtree(scoped_ro_dir, ignore_errors=True)
