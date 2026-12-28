"""Stage 6C Fresh-Context Strictly Disjoint 3rd-Family Blind Critic, Visual Auditor & Check #7 Coverage-Gap Audit."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Any, Literal, Mapping, Optional, Sequence
import uuid

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.core.io_utils import atomic_write_json
from patient_harness.ideation.divergent_engine import (
    ALL_CLINICAL_COVERAGE_DOMAINS,
    CLINICAL_COVERAGE_DOMAINS,
)
from patient_harness.models.base import (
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
    visual_audit_notes: str = ""
    defects: list[CriticDefect] = Field(default_factory=list)
    coverage_gaps: list[CoverageGapFinding] = Field(default_factory=list)
    summary: str = ""
    tokens_used: int = Field(default=0, ge=0)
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

    # Guarantee canonical CaseLedger JSON is always staged cleanly (even if caller omitted it in draft_dir)
    if "case_ledger.json" not in seen_names and "patient_fact_sheet.json" not in seen_names:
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
        "5-Domain Clinical Coverage-Gap Audit). Flag any major unresolved chart ambiguity with "
        "zero corresponding proposal or comment in coverage_gaps[] and trigger REVISE. "
        "Return strict JSON matching BlindCriticVerdictPayload."
    )


def _build_critic_prompt(
    ledger: CaseLedger,
    staged_files: Sequence[Path],
    revision_cycle: int,
    max_revision_cycles: int,
) -> str:
    coverage_domains_manifest = [
        {
            "domain_id": dom_id,
            "title": CLINICAL_COVERAGE_DOMAINS[dom_id]["title"],
        }
        for dom_id in ALL_CLINICAL_COVERAGE_DOMAINS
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
    return (
        "Audit the staged read-only deliverables listed below across ALL 7 required checks "
        "(including Check #7 `7_clinical_coverage_gap_audit` across all 5 clinical domains against "
        "patient_fact_sheet.json and CaseLedger) and return a single strict JSON object with keys: "
        "verdict ('PASS'|'REVISE'|'ESCALATE_HUMAN'), checklist_scores, prompt_injection_detected (bool), "
        "visual_audit_passed (bool), visual_audit_notes (str), defects (list of {check_point, "
        "taxonomy_code, severity, target_channel, hypothesis_id, description, bad_output_excerpt, "
        "suggested_patch}), coverage_gaps (list of {domain_id, severity, chart_ambiguity, missing_from, "
        "suggested_patch} for any major unresolved chart ambiguity with zero proposal/comment), and summary.\n\n"
        f"STAGED_AUDIT_PACKET:\n{json.dumps(manifest, indent=2, sort_keys=True)}"
    )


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

    # Normalize any non-canonical taxonomy codes or coverage_gaps safely before Pydantic validation
    normalized = dict(candidate)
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
            if not d.get("check_point"):
                d["check_point"] = "general_audit"
            if not d.get("description"):
                d["description"] = "Semantic or clinical defect identified by Stage 6C blind critic."
            if not d.get("bad_output_excerpt"):
                d["bad_output_excerpt"] = str(d["description"])[:500]
            clean_defects.append(d)
        normalized["defects"] = clean_defects

    raw_gaps = normalized.get("coverage_gaps")
    if isinstance(raw_gaps, list):
        clean_gaps: list[dict[str, Any]] = []
        for item in raw_gaps:
            if not isinstance(item, Mapping):
                continue
            g = dict(item)
            dom = str(g.get("domain_id") or g.get("domain") or "").strip()
            amb = str(g.get("chart_ambiguity") or g.get("description") or g.get("gap") or "").strip()
            if not dom or not amb:
                continue
            sev_raw = str(g.get("severity") or "MAJOR").strip().upper()
            sev = sev_raw if sev_raw in {"CRITICAL", "MAJOR", "MINOR"} else "MAJOR"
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

    return BlindCriticVerdictPayload.model_validate(normalized)


def _resolve_offending_model(
    ledger: CaseLedger,
    defect: CriticDefect,
    critic_family: ModelFamily,
    critic_model_slug: str,
    critic_adapter: str,
    *,
    single_model_binding: Optional[RoleBinding] = None,
) -> tuple[str, str, MistakeAdapter]:
    """Attribute a Stage 6C semantic defect to the proposing model family when identifiable."""
    if single_model_binding is not None:
        sm_adapter: MistakeAdapter = (
            single_model_binding.adapter  # type: ignore[assignment]
            if single_model_binding.adapter
            in {"agy_cli", "kimi_code_cli", "kimi_platform_api", "deterministic_code"}
            else "agy_cli"
        )
        return single_model_binding.family.value, single_model_binding.model_slug, sm_adapter

    if defect.hypothesis_id:
        for hyp in ledger.actionable_hypotheses:
            if hyp.hypothesis_id == defect.hypothesis_id and hyp.proposing_model_families:
                fam = hyp.proposing_model_families[0]
                if fam == ModelFamily.KIMI:
                    return fam.value, "kimi-code/k3.1-pro", "kimi_code_cli"
                if fam == ModelFamily.GEMINI:
                    return fam.value, "gemini-4-neon-xhigh", "agy_cli"
                return fam.value, critic_model_slug, "agy_cli"

    proposers = sorted(_collect_proposing_families(ledger), key=lambda f: f.value)
    if proposers:
        fam = proposers[0]
        if fam == ModelFamily.KIMI:
            return fam.value, "kimi-code/k3.1-pro", "kimi_code_cli"
        if fam == ModelFamily.GEMINI:
            return fam.value, "gemini-4-neon-xhigh", "agy_cli"

    adapter_val: MistakeAdapter = (
        critic_adapter  # type: ignore[assignment]
        if critic_adapter in {"agy_cli", "kimi_code_cli", "kimi_platform_api", "deterministic_code"}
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
        `7_clinical_coverage_gap_audit` across 5 generalizable clinical domains).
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
        staged_names = [p.name for p in staged_paths]

        system_prompt = _load_critic_system_prompt(prompt_template_path)
        prompt = _build_critic_prompt(
            ledger,
            staged_paths,
            revision_cycle=revision_cycle,
            max_revision_cycles=max_revision_cycles,
        )

        # Invoke blind critic in fresh context (conversation_id=None) with read-only staged artifacts
        try:
            if allow_same_family:
                response = router.run_stage6c_blind_critic(
                    prompt,
                    proposing_families=effective_proposers,
                    scoped_ro_files=staged_paths,
                    system_prompt=system_prompt,
                    json_schema=BlindCriticVerdictPayload.model_json_schema(),
                    timeout_s=timeout_s,
                    requested_critic_family=critic_binding.family,
                    allow_same_family=True,
                    single_model_binding=single_model_binding or critic_binding,
                )
            else:
                response = router.run_stage6c_blind_critic(
                    prompt,
                    proposing_families=effective_proposers,
                    scoped_ro_files=staged_paths,
                    system_prompt=system_prompt,
                    json_schema=BlindCriticVerdictPayload.model_json_schema(),
                    timeout_s=timeout_s,
                    requested_critic_family=critic_binding.family,
                )
        except QuotaPauseError:
            # no_downgrade_pause: propagate cleanly without switching or downgrading models
            raise

        # Double-check runtime response model_family remained strictly disjoint in disjoint_family mode
        if not allow_same_family and response.model_family in proposing_families:
            raise ValueError(
                f"Runtime self-grading violation: response family '{response.model_family.value}' "
                f"overlaps proposing_model_families ({sorted(f.value for f in proposing_families)})"
            )

        payload = _parse_verdict_payload(response.structured_output, response.text)
        defects = list(payload.defects)
        coverage_gaps = list(payload.coverage_gaps)
        checklist_scores = dict(payload.checklist_scores)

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
            if d.check_point == CHECK_7_COVERAGE_GAP_AUDIT
        }
        for gap in actionable_gaps:
            already_recorded = any(
                gap.domain_id.lower() in desc or gap.chart_ambiguity.lower()[:40] in desc
                for desc in existing_check7_descs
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

        # Fail closed: never allow PASS when prompt injection, visual failure, CRITICAL defects, or Check #7 gaps exist
        verdict = payload.verdict
        check7_failed = (
            bool(actionable_gaps)
            or checklist_scores.get(CHECK_7_COVERAGE_GAP_AUDIT) == "FAIL"
        )
        has_blocking_defect = (
            payload.prompt_injection_detected
            or not payload.visual_audit_passed
            or check7_failed
            or any(d.severity == "CRITICAL" for d in defects)
            or (verdict == "PASS" and len(defects) > 0)
        )
        if has_blocking_defect and verdict == "PASS":
            verdict = "REVISE"

        # Enforce max_revision_cycles ceiling: unresolved REVISE on final cycle escalates to human
        if verdict == "REVISE" and revision_cycle >= max_revision_cycles:
            verdict = "ESCALATE_HUMAN"

        # Log EVERY detected defect to MistakeLedger with detector="STAGE6C_BLIND_CRITIC"
        mistakes_logged: list[MistakeEvent] = []
        total_tokens = int(response.usage.total_tokens)
        per_defect_tokens = total_tokens // max(len(defects), 1) if defects else 0

        for defect in defects:
            off_fam, off_slug, off_adapter = _resolve_offending_model(
                ledger,
                defect,
                critic_binding.family,
                critic_binding.model_slug,
                critic_binding.adapter,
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
            visual_audit_passed=payload.visual_audit_passed,
            visual_audit_notes=payload.visual_audit_notes,
            defects=defects,
            coverage_gaps=coverage_gaps,
            summary=payload.summary,
            tokens_used=total_tokens,
            mistakes_logged=mistakes_logged,
        )
    finally:
        _make_tree_writable(scoped_ro_dir)
        shutil.rmtree(scoped_ro_dir, ignore_errors=True)
