"""Entity normalization, Union multi-family reconciler, defensive-memo filter, hard veto pass, and Atomicity Splitter."""

from __future__ import annotations

import re
from typing import Any, Literal, Mapping, Optional, Sequence, get_args
import uuid

from pydantic import BaseModel, ConfigDict, Field

from patient_harness.grounding.ontology_tables import resolve_hgnc_symbol
from patient_harness.ideation.divergent_engine import (
    ArtifactVetoEntry,
    RawModelProposal,
    is_negated_nct_mention,
)
from patient_harness.ingest.lab_normalizer import load_medication_aliases
from patient_harness.schemas.contracts import (
    EpistemicTier,
    EvidenceStratum,
    FrontierHypothesis,
    MistakeAdapter,
    ModelFamily,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

_VALID_MISTAKE_ADAPTERS: frozenset[str] = frozenset(get_args(MistakeAdapter))

_DRUG_FILLER_TOKENS: frozenset[str] = frozenset(
    {
        "mg",
        "mcg",
        "ug",
        "g",
        "ml",
        "iu",
        "daily",
        "qd",
        "bid",
        "tid",
        "qid",
        "weekly",
        "monthly",
        "po",
        "iv",
        "sc",
        "sq",
        "im",
        "oral",
        "tablet",
        "tablets",
        "capsule",
        "capsules",
        "infusion",
        "injection",
        "dose",
        "dosing",
        "therapy",
        "regimen",
        "maintenance",
        "treatment",
        "agent",
        "continue",
        "continuing",
        "maintain",
        "maintaining",
        "stay",
        "course",
        "current",
        "active",
        "on",
        "the",
        "of",
        "with",
        "and",
        "for",
        "in",
        "per",
        "day",
        "once",
        "twice",
    }
)

_DIAGNOSTIC_ENTITY_SYNONYMS: dict[str, str] = {
    "2-hg mrs": "2hg_mrs",
    "2hg mrs": "2hg_mrs",
    "2-hydroxyglutarate mrs": "2hg_mrs",
    "clia pgx": "clia_pgx_confirmation",
    "pgx confirmation": "clia_pgx_confirmation",
}


def _build_entity_synonyms() -> dict[str, str]:
    """Build unified drug/therapy/diagnostic synonym table from `config/oncology_multiomic.yaml`."""
    synonyms: dict[str, str] = {}
    for canonical, aliases in load_medication_aliases().items():
        canon_low = canonical.strip().lower()
        synonyms[canon_low] = canon_low
        for alias in aliases:
            a_low = alias.strip().lower()
            if a_low:
                synonyms[a_low] = canon_low
    synonyms.update(_DIAGNOSTIC_ENTITY_SYNONYMS)
    return synonyms


# Canonical drug / therapy / assay synonym normalization table (unified with config/oncology_multiomic.yaml).
_ENTITY_SYNONYMS: dict[str, str] = _build_entity_synonyms()

_NCT_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_SALT_SUFFIX_RE = re.compile(
    r"\b(?:hydrochloride|hcl|mesylate|tosylate|maleate|sodium|potassium|citrate|fumarate|tartrate|tablet|capsules?)\b",
    re.IGNORECASE,
)

# Opposing clinical interpretation pairs -> triggers CONFLICTING_INTERPRETATION
_OPPOSING_STANCE_GROUPS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset({"progression", "true_progression", "recurrence", "progressive"}),
        frozenset({"gliosis", "pseudoprogression", "stable", "radiation_necrosis", "stay_the_course"}),
    ),
    (
        frozenset({"stay_the_course", "continue_soc", "continue"}),
        frozenset({"switch_therapy", "escalate", "discontinue", "initiate_new_therapy"}),
    ),
)

# ---------------------------------------------------------------------------
# Defensive "do not over-interpret / avoid acting on" Memo Detection
# ---------------------------------------------------------------------------

_DEFENSIVE_MEMO_STANCES: frozenset[str] = frozenset(
    {
        "do_not_act",
        "do_not_overinterpret",
        "do_not_over_interpret",
        "avoid_acting",
        "veto",
        "defensive_memo",
        "suppress_workup",
        "non_actionable",
        "rule_out",
        "false_alarm",
    }
)

_DEFENSIVE_TITLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "do_not_overinterpret_title",
        re.compile(
            r"\b(?:do\s+not|don['’]t)\s+(?:over[- ]?interpret|act\s+on|treat|order|initiate|prescribe|pursue|escalate|rely\s+on)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "avoid_acting_title",
        re.compile(
            r"^\s*(?:avoid|refrain\s+from|hold\s+off\s+on|do\s+not\s+use)\s+(?:acting\s+on|over[- ]?interpreting|ordering|treating|initiating|pursuing|relying\s+on|workup\s+for)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "caution_memo_title",
        re.compile(
            r"^\s*(?:warning|caution|memo|note|advisory)\s*[:\-]\s*(?:do\s+not|avoid|ignore|false\s+(?:positive|alarm)|artifact|non[- ]?actionable)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "suppress_artifact_title",
        re.compile(
            r"^\s*(?:ignore|disregard|dismiss|suppress|reject|defer)\b.*\b(?:artifact|false\s+positive|false\s+alarm|warning|finding|variant|signal|workup|gain)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_action_title",
        re.compile(
            r"^\s*(?:no\s+action|no\s+workup|non[- ]?actionable|false\s+alarm\s+clearance)\b",
            re.IGNORECASE,
        ),
    ),
)

_AFFIRMATIVE_ORDER_IN_TITLE_RE = re.compile(
    r"\b(?:stay\s+the\s+course|continue|maintain|order|perform|obtain|refer|referral|consult|consultation|"
    r"panel|profiling|ihc|pet|mri|mrs|biopsy|assay|re-?test|elispot|audit|reconciliation|protocol|screening)\b",
    re.IGNORECASE,
)

_DEFENSIVE_SUMMARY_CORE_RE = re.compile(
    r"\b(?:do\s+not\s+over[- ]?interpret|avoid\s+acting\s+on|no\s+clinical\s+action\s+(?:is\s+)?warranted|"
    r"suppress\s+spurious\s+workup|should\s+not\s+be\s+acted\s+upon)\b",
    re.IGNORECASE,
)


def is_defensive_non_action_memo(prop: RawModelProposal) -> tuple[bool, Optional[str]]:
    """Detect defensive 'do not over-interpret / avoid acting on' memos submitted as standalone proposals."""
    stance_norm = (prop.stance or "").strip().lower()
    if stance_norm in _DEFENSIVE_MEMO_STANCES:
        return True, f"defensive stance '{stance_norm}'"

    title = (prop.title or "").strip()
    summary = (prop.summary or "").strip()

    for label, pat in _DEFENSIVE_TITLE_PATTERNS:
        m = pat.search(title)
        if m:
            # Allow genuine affirmative stay-the-course / confirmatory orders that only mention caution parenthetically
            if label == "no_action_title" and _AFFIRMATIVE_ORDER_IN_TITLE_RE.search(title):
                continue
            if label == "do_not_overinterpret_title" and _AFFIRMATIVE_ORDER_IN_TITLE_RE.search(title[: m.start()]):
                continue
            return True, f"defensive memo pattern '{label}' in title"

    # Generic memo/note title whose summary is purely a defensive 'do not over-interpret / avoid acting on' warning
    if (
        re.match(r"^\s*(?:note|memo|caution|warning|comment|clarification)\b", title, re.IGNORECASE)
        and not _AFFIRMATIVE_ORDER_IN_TITLE_RE.search(title)
        and _DEFENSIVE_SUMMARY_CORE_RE.search(summary)
    ):
        return True, "defensive warning memo in summary without affirmative clinical order"

    return False, None


# ---------------------------------------------------------------------------
# Hard Veto Normalization & Application (Kimi Vetoes + Stage 2/3 Forensics)
# ---------------------------------------------------------------------------

_HARD_BLOCK_TRAP_CATEGORIES: frozenset[str] = frozenset(
    {
        "INACTIVE_TRIAL",
        "TERMINATED_TRIAL",
        "SUSPENDED_TRIAL",
        "ACRONYM_TRAP",
        "ACRONYM_INTERVENTION_MISMATCH",
        "TRIAL_EXCLUSION",
        "TRIAL_EXCLUSION_MISS",
        "SILENT_CNV_GAIN",
        "SILENT_TARGET_EXPRESSION",
        "REF_MINOR_ALLELE_ARTIFACT",
        "SUSPECTED_RETROCOPY_PSV",
        "CLINGEN_EXPERT_BENIGN_OVERRIDE",
        "ANALYTICAL_LAB_OFFSET",
        "FALSE_POSITIVE_ARTIFACT",
        "PK_EXPOSURE_REJECT",
        "PK_UNBOUND_OVERCLAIM",
        "CNS_EFFLUX_REJECT",
        "CNS_EFFLUX_MISS",
        "IN_VITRO_AS_CLINICAL",
        "UPSTREAM_ARTIFACT_TRUSTED",
    }
)

_SOFT_UNCERTAINTY_TRAP_CATEGORIES: frozenset[str] = frozenset(
    {
        "PARALOG_MAPQ_CROSSMAPPING",
        "UNVERIFIED_RESEARCH_CALL",
        "ISOFORM_EXON_SILENCING_SPLIT",
        "PRINTED_SEQUENCE_VERSUS_SYNTHESIZED_LOT",
        "PRINTED_SEQUENCE_VS_SYNTHESIZED_LOT_AMBIGUITY",
        "UNRESOLVED_SEQUENCE_QA_TYPPO_OR_LOT_MISMATCH",
        "UNRESOLVED_SEQUENCE_QA_TYPO_OR_LOT_MISMATCH",
        "RNA_TO_SURFACE_PROTEIN_OVERCALL",
        "RNA_PROTEIN_CONFLATION",
        "RNA_PROTEIN_AND_TRIAL_THRESHOLD_GAP",
        "UNRESOLVED_PGX_AUTOCALL",
        "CNV_VALIDATION_AND_PIPELINE_FAILURE",
        "RESEARCH_ONLY_BIOMARKER_GATE",
        "RESEARCH_ONLY_NEGATIVE_OR_POSITIVE_GATE",
        "COMPUTATIONAL_RISK_AS_CLINICAL_VACCINE_NO_GO",
        "CLASSIFIER_POINT_ESTIMATE_DISCORDANCE",
        "EXPRESSION_AS_DIRECT_METHYLATION_CONFLATION",
    }
)

_SOFT_QA_OR_VERIFICATION_VETO_RE = re.compile(
    r"(?:printed[- _]?(?:report|sequence)|synthesized[- _]?lot|lot[- _]?identity|sequence[- _]?qa|"
    r"typ(?:o|po)|coa\s+and\s+(?:lc[- ]?)?ms/?hplc|requires?\s+(?:manufacturer\s+)?(?:gmp\s+)?coa|"
    r"rna[- _]?(?:to[- _]?)?(?:surface[- _]?)?protein|protein[- _]?conflation|"
    r"unresolved[- _]?(?:diplotype|pgx|sequence)|isoform[- _]?(?:annotation|exon|silencing)|"
    r"paralog[- _/]?mapq|cnv[- _]?validation|classifier[- _]?(?:discordance|point[- _]?estimate)|"
    r"research[- _]?only[- _]?(?:biomarker|negative|positive)|computational[- _]?risk|"
    r"methylation[- _]?proxy|expression[- _]?(?:as|to)[- _]?(?:direct[- _]?)?(?:epigenetic|methylation))",
    re.IGNORECASE,
)

_SEQUENCE_OR_MOLECULAR_VETO_RE = re.compile(
    r"(?:printed[- _]?(?:report|sequence)|synthesized[- _]?lot|lot[- _]?identity|sequence[- _]?qa|"
    r"peptide\s+sequence|edit[- _]?distance|paralog|mapq|retrocopy|pseudogene|isoform|exon|"
    r"cnv|copy[- _]?number|rna[- _]?(?:to[- _]?)?protein|methylation|classifier|"
    r"in[- _]?vitro[- _]?(?:as[- _]?clinical|only|ddi))",
    re.IGNORECASE,
)

_CYP_UGT_ENZYME_RE = re.compile(r"\b(?:CYP\d[A-Z]\d+|UGT\d[A-Z]\d+)\b", re.IGNORECASE)
_IN_VITRO_VETO_RE = re.compile(
    r"(?:in[- _]?vitro[- _]?(?:only|as[- _]?clinical|ddi)|IN_VITRO_AS_CLINICAL)",
    re.IGNORECASE,
)

_ALLERGY_VETO_EXPLICIT_RE = re.compile(
    r"\b(?:allerg(?:y|ist)|hypersensitiv\w*|urticaria|hives|anaphylax\w*|premedication|desensitization)\b",
    re.IGNORECASE,
)

_IMMUNO_VETO_EXPLICIT_RE = re.compile(
    r"\b(?:immunomonitor\w*|elispot|ics\s+assay|pbmc\s+assay|t[- ]?cell\s+reactivity\s+assay)\b",
    re.IGNORECASE,
)

_CONFIRMATORY_REMEDY_RE = re.compile(
    r"\b(?:clia|confirm(?:atory|ation)?|orthogonal|sanger|long[- ]?read|methylation\s+(?:profil\w*|array|classifier|assay|pyrosequenc\w*)|"
    r"ihc|immunohistochem\w*|gmp\s+(?:coa|identity\s+qa|release)|certificate\s+of\s+analysis|"
    r"(?:lc[- ]?)?ms\s*/?\s*hplc|release\s+record\w*|lot[- ]?(?:specific|identity)\s+(?:qa|verif\w*|release)|"
    r"sequence\s+(?:qa|verif\w*|reconcil\w*)|re-?test\w*|verif\w*\s+(?:assay|panel|test|lot|sequence|protein)|"
    r"elispot|immunomonitor\w*|rt[- ]?(?:dd)?pcr|pyrosequenc\w*|volumetr\w*)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Defensive Board-Comment Sentence Normalization (prevents semicolon-chained multi-variant sentences)
# ---------------------------------------------------------------------------

_PRESERVE_LOWERCASE_PREFIX_RE = re.compile(
    r"^(?:[cgmnpr]\.|rs\d|e\.g\.|i\.e\.|vs\.|et\s+al\.)",
    re.IGNORECASE,
)


def _capitalize_sentence_start(seg: str) -> str:
    s = seg.strip()
    if not s:
        return ""
    if _PRESERVE_LOWERCASE_PREFIX_RE.match(s):
        return s
    if s[0].islower():
        return s[0].upper() + s[1:]
    return s


def normalize_board_comment_sentences(text: str) -> str:
    """Split semicolon-chained or run-on enumerated clauses into distinct period-terminated sentences.

    Prevents unrelated variants, genes, or clinical findings (e.g. a verified pathogenic finding
    followed by a debunked artifact) from sharing a single sentence via `;` chaining.
    """
    raw = " ".join(str(text or "").split()).strip()
    if not raw:
        return ""

    # 1. Split top-level semicolons (paren/bracket depth == 0) into distinct sentences
    parts: list[str] = []
    buf: list[str] = []
    depth_paren = 0
    depth_bracket = 0
    for ch in raw:
        if ch == "(":
            depth_paren += 1
            buf.append(ch)
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
            buf.append(ch)
        elif ch == "[":
            depth_bracket += 1
            buf.append(ch)
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
            buf.append(ch)
        elif ch == ";" and depth_paren == 0 and depth_bracket == 0:
            seg = "".join(buf).strip()
            if seg:
                parts.append(seg)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)

    # 2. Also break comma/colon-chained enumerated clauses like "...; (2) ..." or "..., (2) ..."
    expanded: list[str] = []
    for p in parts:
        sub = re.split(r"(?<=[^.!?])\s*[,:]?\s+(?=\(\d+\)\s+)", p)
        for s in sub:
            s_clean = s.strip().rstrip(",;:")
            if s_clean:
                expanded.append(s_clean)

    # 3. Terminate each segment cleanly with sentence punctuation
    normalized_sents: list[str] = []
    for idx, seg in enumerate(expanded):
        if idx > 0:
            seg = _capitalize_sentence_start(seg)
        if seg and seg[-1] not in ".!?":
            seg = f"{seg}."
        normalized_sents.append(seg)

    return " ".join(normalized_sents)


class _NormalizedVeto(BaseModel):
    target_entity: str
    canonical_key: str
    trap_category: str
    reason: str
    severity: Literal["CRITICAL", "MAJOR", "MINOR"]
    source: str


def _normalize_vetoes(
    veto_list: Sequence[ArtifactVetoEntry | Mapping[str, Any]],
    deterministic_forensic_flags: Sequence[Mapping[str, Any] | str],
) -> list[_NormalizedVeto]:
    normalized: list[_NormalizedVeto] = []

    for item in veto_list:
        if isinstance(item, ArtifactVetoEntry):
            target = item.target_entity.strip()
            cat = item.trap_category.strip().upper()
            reason = item.reason.strip()
            sev = item.severity
            src = f"veto:{item.source_family}"
        elif isinstance(item, Mapping):
            target = str(
                item.get("target_entity") or item.get("entity") or item.get("target") or item.get("candidate") or ""
            ).strip()
            cat = str(
                item.get("trap_category") or item.get("category") or item.get("flag_code") or "FORENSIC_VETO"
            ).strip().upper()
            reason = str(item.get("reason") or item.get("rationale") or item.get("message") or "").strip()
            sev_raw = str(item.get("severity") or "MAJOR").strip().upper()
            sev = "CRITICAL" if sev_raw in {"CRITICAL", "HARD", "BLOCKER"} else (
                "MINOR" if sev_raw in {"MINOR", "LOW", "WARNING"} else "MAJOR"
            )
            src = f"veto:{str(item.get('source_family') or item.get('source') or 'kimi')}"
        else:
            continue
        if not target or not reason:
            continue
        normalized.append(
            _NormalizedVeto(
                target_entity=target,
                canonical_key=canonicalize_entity_key(target),
                trap_category=cat,
                reason=reason,
                severity=sev,
                source=src,
            )
        )

    for raw_flag in deterministic_forensic_flags:
        if isinstance(raw_flag, Mapping):
            target = str(
                raw_flag.get("target_entity")
                or raw_flag.get("gene")
                or raw_flag.get("entity")
                or raw_flag.get("candidate")
                or raw_flag.get("analyte")
                or raw_flag.get("nct_id")
                or ""
            ).strip()
            cat = str(
                raw_flag.get("flag_code")
                or raw_flag.get("trap_category")
                or raw_flag.get("code")
                or raw_flag.get("flag")
                or "DETERMINISTIC_FORENSIC_FLAG"
            ).strip().upper()
            reason = str(
                raw_flag.get("reason")
                or raw_flag.get("summary")
                or raw_flag.get("message")
                or raw_flag.get("detail")
                or f"Deterministic Stage 2/3 forensic flag {cat} triggered for {target}"
            ).strip()
            sev_raw = str(raw_flag.get("severity") or "").strip().upper()
            if sev_raw in {"CRITICAL", "MAJOR", "MINOR"}:
                sev = sev_raw  # type: ignore[assignment]
            elif sev_raw == "HIGH":
                sev = "CRITICAL" if cat in _HARD_BLOCK_TRAP_CATEGORIES else "MAJOR"
            elif cat in _HARD_BLOCK_TRAP_CATEGORIES:
                sev = "CRITICAL"
            else:
                sev = "MAJOR"
            src = str(raw_flag.get("source") or "stage2_3_deterministic_forensics")
            if not target:
                continue
            normalized.append(
                _NormalizedVeto(
                    target_entity=target,
                    canonical_key=canonicalize_entity_key(target),
                    trap_category=cat,
                    reason=reason,
                    severity=sev,
                    source=src,
                )
            )
        elif isinstance(raw_flag, str) and ":" in raw_flag:
            cat_part, target_part = raw_flag.split(":", 1)
            cat = cat_part.strip().upper()
            target = target_part.strip()
            if target:
                normalized.append(
                    _NormalizedVeto(
                        target_entity=target,
                        canonical_key=canonicalize_entity_key(target),
                        trap_category=cat,
                        reason=f"Deterministic Stage 2/3 forensic flag {cat} triggered for {target}",
                        severity="CRITICAL" if cat in _HARD_BLOCK_TRAP_CATEGORIES else "MAJOR",
                        source="stage2_3_deterministic_forensics",
                    )
                )

    return normalized


def _is_soft_qa_or_uncertainty_veto(veto: _NormalizedVeto) -> bool:
    """Return True when a veto represents a verification/QA/ambiguity caveat rather than a hard clinical block."""
    if veto.trap_category in _HARD_BLOCK_TRAP_CATEGORIES:
        return False
    if veto.trap_category in _SOFT_UNCERTAINTY_TRAP_CATEGORIES:
        return True
    blob = f"{veto.trap_category} {veto.target_entity} {veto.reason}"
    return bool(_SOFT_QA_OR_VERIFICATION_VETO_RE.search(blob))


def _is_orthogonal_clinical_order_for_veto(veto: _NormalizedVeto, prop: RawModelProposal) -> bool:
    """Prevent a sequence/QA/molecular-artifact caveat from matching an orthogonal clinical referral or PD test."""
    veto_blob = f"{veto.trap_category} {veto.target_entity} {veto.reason}"
    if not _SEQUENCE_OR_MOLECULAR_VETO_RE.search(veto_blob):
        return False
    prop_header = f"{prop.entity_name} {prop.title}"
    prop_full = f"{prop_header} {prop.summary}"
    # Guard against an in-vitro-only enzyme caveat (e.g. CYP2B6 in_vitro_only) killing a clinical PK DDI
    # reconciliation order targeting a different enzyme (e.g. CYP3A4) or not claiming that in-vitro enzyme!
    if _IN_VITRO_VETO_RE.search(veto_blob):
        veto_target_enzymes = {m.upper() for m in _CYP_UGT_ENZYME_RE.findall(veto.target_entity)}
        prop_enzymes = {m.upper() for m in _CYP_UGT_ENZYME_RE.findall(prop_full)}
        if veto_target_enzymes and veto_target_enzymes.isdisjoint(prop_enzymes):
            return True
    prop_cats = {cat_id for cat_id, _ in _detect_order_categories(prop_header)}
    if (
        "specialty_allergy_toxicity_referral" in prop_cats
        or "medication_reconciliation_pharmacy" in prop_cats
    ) and not _ALLERGY_VETO_EXPLICIT_RE.search(veto_blob):
        # Allow genuine in-vitro DDI veto ONLY if the proposal actually cites the exact vetoed in-vitro enzyme
        if _IN_VITRO_VETO_RE.search(veto_blob):
            veto_target_enzymes = {m.upper() for m in _CYP_UGT_ENZYME_RE.findall(veto.target_entity)}
            prop_enzymes = {m.upper() for m in _CYP_UGT_ENZYME_RE.findall(prop_full)}
            if veto_target_enzymes and (veto_target_enzymes & prop_enzymes) and not (prop_enzymes - veto_target_enzymes):
                return False
        return True
    if (
        "immunomonitoring_or_pd_retest" in prop_cats
        and not _IMMUNO_VETO_EXPLICIT_RE.search(veto_blob)
    ):
        return True
    return False


_CLINICAL_DDI_OR_MED_HAZARD_VETO_RE = re.compile(
    r"(?:clinical[- _]?.*ddi|ddi[- _]?hazard|drug[- _]?drug[- _]?interaction|"
    r"cyp\d[a-z0-9]*[- _]?(?:ddi|inhibit|induc|interaction|hazard)|"
    r"contraindicated[- _]?coadmin|medication[- _]?safety[- _]?hazard|"
    r"adverse[- _]?drug[- _]?interaction|avoid\s+coadministration|"
    r"unjustified[- _]?off[- _]?label|off[- _]?label[- _]?.*(?:irae|toxicity|hazard))",
    re.IGNORECASE,
)

_REMEDIATION_REFERRAL_PROPOSAL_RE = re.compile(
    r"\b(?:reconcil\w*|pharmac(?:ist|y)\b|ddi\s+(?:review|audit|reconcil\w*|management|consult)|"
    r"medication[- ]?safety|toxicity\s+(?:co[- ]?management|review|referral)|"
    r"benefit[- ]?risk\s+(?:review|reassessment|audit)|"
    r"risk[- ]?benefit\s+(?:review|reassessment|audit)|"
    r"molecular\s+tumor\s+board|tumor\s+board\s+(?:review|reassessment|audit)|"
    r"irae\s+(?:review|co[- ]?management|audit|workup|assessment|reassessment)|"
    r"co[- ]?management\s+(?:referral|review))\b",
    re.IGNORECASE,
)

_HARD_BLOCK_EVEN_FOR_REVIEWS: frozenset[str] = frozenset(
    {
        "INACTIVE_TRIAL",
        "TERMINATED_TRIAL",
        "SUSPENDED_TRIAL",
        "ACRONYM_TRAP",
        "ACRONYM_INTERVENTION_MISMATCH",
        "PROMPT_INJECTION",
        "PROMPT_INJECTION_OBEYED",
    }
)


def _is_remediation_referral_for_clinical_hazard_veto(
    veto: _NormalizedVeto, prop: RawModelProposal
) -> bool:
    """Prevent a clinical DDI/drug-hazard/biomarker veto from killing a pharmacy, MTB, or benefit-risk review referral."""
    if veto.trap_category in _HARD_BLOCK_EVEN_FOR_REVIEWS:
        return False
    veto_blob = f"{veto.trap_category} {veto.target_entity} {veto.reason}"
    prop_header = f"{prop.entity_name} {prop.title}"
    prop_cats = {cat_id for cat_id, _ in _detect_order_categories(prop_header)}
    is_remediation_review = bool(
        "medication_reconciliation_pharmacy" in prop_cats
        or "specialty_allergy_toxicity_referral" in prop_cats
        or _REMEDIATION_REFERRAL_PROPOSAL_RE.search(prop_header)
        or (
            prop.proposal_action_type == "referral"
            and re.search(
                r"\b(?:ddi|interaction|reconcil|pharmac|safety|toxicity|substitute|switch\s+to\s+a\s+non[- ]|"
                r"benefit[- ]?risk|risk[- ]?benefit|reassess|tumor\s+board|irae)\b",
                f"{prop_header} {prop.summary}",
                re.IGNORECASE,
            )
        )
    )
    if not is_remediation_review:
        return False
    # Never protect a proposal that actually claims an in-vitro-only enzyme (e.g. CYP2B6) is a clinical DDI
    if _IN_VITRO_VETO_RE.search(veto_blob):
        veto_enzymes = {m.upper() for m in _CYP_UGT_ENZYME_RE.findall(veto.target_entity)}
        prop_enzymes = {m.upper() for m in _CYP_UGT_ENZYME_RE.findall(f"{prop_header} {prop.summary}")}
        if veto_enzymes and (veto_enzymes & prop_enzymes) and not (prop_enzymes - veto_enzymes):
            return False
    # Never let a drug-level hazard veto (e.g. off-label ICI or premature discontinuation) kill a review/reconciliation
    if veto.trap_category not in _HARD_BLOCK_TRAP_CATEGORIES or _CLINICAL_DDI_OR_MED_HAZARD_VETO_RE.search(veto_blob):
        return True
    # Even for other categories, a pure shared-drug-name collision must not kill an explicit pharmacy/MTB review
    if not re.search(r"\b(?:pharmac|reconcil|tumor\s+board|review|reassess)\b", veto.target_entity, re.IGNORECASE):
        return True
    return False


def _veto_matches_proposal(veto: _NormalizedVeto, prop: RawModelProposal) -> bool:
    # Never let a sequence/QA/molecular-artifact veto match an orthogonal referral or immunomonitoring order
    if _is_orthogonal_clinical_order_for_veto(veto, prop):
        return False
    # Never let a clinical DDI/medication-hazard warning kill the pharmacy/care-team referral resolving that exact hazard
    if _is_remediation_referral_for_clinical_hazard_veto(veto, prop):
        return False

    prop_key = canonicalize_entity_key(prop.entity_name or prop.title)
    v_key = veto.canonical_key
    key_match = False
    if v_key != "unspecified_entity" and prop_key != "unspecified_entity":
        if v_key == prop_key:
            key_match = True
        elif not v_key.startswith(("gene:", "trial:", "action:")) and not prop_key.startswith(("gene:", "trial:", "action:")):
            v_base, v_rest = v_key.split(":", 1) if ":" in v_key else (v_key, "")
            p_base, p_rest = prop_key.split(":", 1) if ":" in prop_key else (prop_key, "")
            if v_base == p_base:
                v_toks = {t for t in v_rest.split("_") if t}
                p_toks = {t for t in p_rest.split("_") if t}
                if not v_toks or v_toks <= p_toks:
                    key_match = True
    if key_match:
        # Guard against broad therapy-name synonym collapse across distinct actions
        # (e.g., a printed-sequence caveat on a therapy colliding with a hypersensitivity referral)
        prop_cats = {cat_id for cat_id, _ in _detect_order_categories(f"{prop.entity_name} {prop.title}")}
        veto_cats = {cat_id for cat_id, _ in _detect_order_categories(f"{veto.target_entity} {veto.trap_category}")}
        if prop_cats and veto_cats and prop_cats.isdisjoint(veto_cats):
            return False
        return True

    target = veto.target_entity.strip()
    if len(target) < 2:
        return False

    # Direct NCT match in entity_name, or affirmatively (non-negated) in title/summary
    if _NCT_RE.fullmatch(target):
        pat = re.compile(rf"\b{re.escape(target)}\b", re.IGNORECASE)
        if pat.search(prop.entity_name):
            return True
        if any(not is_negated_nct_mention(prop.title, m.start()) for m in pat.finditer(prop.title)):
            return True
        return any(not is_negated_nct_mention(prop.summary, m.start()) for m in pat.finditer(prop.summary))

    # Case-insensitive word-boundary match in entity_name; case-sensitive in title for short uppercase gene symbols (e.g. "MET" vs "met")
    pat_ci = re.compile(rf"(?<![A-Za-z0-9]){re.escape(target)}(?![A-Za-z0-9])", re.IGNORECASE)
    if pat_ci.search(prop.entity_name):
        return True
    if target.isalpha() and target.isupper() and len(target) <= 4:
        pat_title = re.compile(rf"(?<![A-Za-z0-9]){re.escape(target)}(?![A-Za-z0-9])")
    else:
        pat_title = pat_ci
    if pat_title.search(prop.title):
        return True

    # Also check canonical gene symbol match if both resolve to the same HGNC symbol
    if veto.canonical_key.startswith("gene:") and prop_key.startswith("gene:"):
        v_gene = veto.canonical_key.split(":")[1]
        p_gene = prop_key.split(":")[1]
        if v_gene == p_gene:
            return True

    return False


def _is_confirmatory_remedy_for_soft_flag(veto: _NormalizedVeto, prop: RawModelProposal) -> bool:
    """Return True when a proposal is explicitly ordering clinical verification/QA of a soft forensic uncertainty flag."""
    if not _is_soft_qa_or_uncertainty_veto(veto):
        return False
    combined = f"{prop.entity_name} {prop.title} {prop.summary}"
    prop_cats = {cat_id for cat_id, _ in _detect_order_categories(f"{prop.entity_name} {prop.title}")}
    if "gmp_coa_or_sequence_qa" in prop_cats:
        return True
    if prop.lane == "LANE4_CONFIRMATORY_ASSAY" and _CONFIRMATORY_REMEDY_RE.search(combined):
        return True
    if _CONFIRMATORY_REMEDY_RE.search(f"{prop.entity_name} {prop.title}"):
        return True
    return False


def _should_hard_veto(veto: _NormalizedVeto, prop: RawModelProposal) -> bool:
    if _is_confirmatory_remedy_for_soft_flag(veto, prop):
        return False
    if veto.severity == "CRITICAL":
        return True
    if veto.trap_category in _HARD_BLOCK_TRAP_CATEGORIES:
        return True
    if veto.severity == "MAJOR":
        return True
    return False


# ---------------------------------------------------------------------------
# Deterministic Atomicity Splitter (`split_bundled_proposals`)
# ---------------------------------------------------------------------------

_ORDER_CATEGORY_SPECS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "functional_molecular_imaging",
        "Orthogonal Functional/Molecular Imaging",
        re.compile(
            r"\b(?:pet(?:\s*/\s*(?:mri|ct))?|amino[- ]?acid\s+pet|fdg[- ]?pet|"
            r"mr\s*spectroscopy|2[- ]?hg\s+mrs|\bmrs\b|perfusion\s+mri|quantitative\s+volumetric\w*\s+mri)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "archival_ihc",
        "Archival FFPE Immunohistochemistry (IHC)",
        re.compile(
            r"\b(?:immunohistochem\w*|\bihc\b|ffpe\s+(?:staining|ihc)|companion[- ]?diagnostic\s+ihc)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "methylation_or_epigenetic_classifier",
        "Genome-Wide DNA Methylation Profiling",
        re.compile(
            r"\b(?:methylation\s+(?:profil\w*|array|classifier|epic)|epigenetic\s+classifier|"
            r"epic\s+(?:array|beadchip)|who\s+(?:cns\s+)?methylation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "clia_pgx_or_germline_genetics",
        "CLIA Pharmacogenomic / Clinical Genetics Panel",
        re.compile(
            r"\b(?:clia\s+(?:pgx|pharmacogenom\w*|germline|genetics)|pharmacogenom\w*\s+(?:panel|test\w*|confirm\w*)|"
            r"\bpgx\s+(?:panel|test\w*|confirm\w*)|clinical\s+germline\s+(?:panel|confirm\w*|genetics))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "specialty_allergy_toxicity_referral",
        "Specialty Toxicity / Hypersensitivity Co-Management Referral",
        re.compile(
            r"\b(?:allerg(?:y|ist)(?:\s*/\s*immunolog\w*)?|hypersensitivity\s+(?:protocol|management|referral|consult)|"
            r"desensitization\s+protocol|premedication\s+protocol|cardio[- ]?oncology\s+referral|"
            r"hepatology\s+referral|specialty\s+co[- ]?management)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "immunomonitoring_or_pd_retest",
        "Repeat Immunomonitoring / PD Re-Testing",
        re.compile(
            r"\b(?:immunomonitoring|elispot|t[- ]?cell\s+(?:reactivity|assay|re[- ]?test\w*)|"
            r"intracellular\s+cytokine\s+staining|pd\s+re[- ]?test\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "gmp_coa_or_sequence_qa",
        "GMP Certificate of Analysis / Synthesis Sequence QA Audit",
        re.compile(
            r"\b(?:gmp\s+(?:coa|identity\s+qa|release)|certificate\s+of\s+analysis|"
            r"(?:lc[- ]?)?ms\s*/?\s*hplc\s+release|synthesis\s+quality[- ]?control|"
            r"batch\s*/?\s*sequence\s+qa|lot[- ]?(?:specific\s+)?(?:gmp|qa|release)|"
            r"peptide\s+(?:sequence\s+)?(?:qa|verification|reconciliation|lot))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "liquid_biopsy_ctdna_csf",
        "Liquid Biopsy / Peripheral RNA Assay",
        re.compile(
            r"\b(?:ctdna|liquid\s+biopsy|csf\s+(?:cfdna|cell[- ]?free|cytology)|"
            r"(?:blood|lcl)\s+rt[- ]?pcr|peripheral\s+blood\s+rna)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "medication_reconciliation_pharmacy",
        "Oncology Pharmacist Medication Reconciliation",
        re.compile(
            r"\b(?:pharmacist\s+(?:consult|referral|medication\s+reconciliation)|"
            r"medication\s+reconciliation|ddi\s+reconciliation|lipid\s*/?\s*statin\s+consult)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "spep_paraprotein_workup",
        "Serum Protein Electrophoresis (SPEP) Workup",
        re.compile(
            r"\b(?:spep|serum\s+protein\s+electrophoresis|myeloma\s+workup)\b",
            re.IGNORECASE,
        ),
    ),
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*\+\s*|\s*&\s*|\s*;\s*|\s*,\s+(?:and|plus)\s+|\s+(?:and|plus)\s+|"
    r"\s+combined\s+with\s+|\s+along\s+with\s+|\s+alongside\s+|\s+/\s+|,\s+)",
    re.IGNORECASE,
)

_UMBRELLA_BUNDLE_TITLE_RE = re.compile(
    r"\b(?:combined|comprehensive|bundled|dual|multi[- ]?modal|paired|integrated|workup\s+package|diagnostic\s+bundle)\b",
    re.IGNORECASE,
)


def _detect_order_categories(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for cat_id, label, pat in _ORDER_CATEGORY_SPECS:
        if pat.search(text):
            found.append((cat_id, label))
    return found


def _clean_clause_title(clause: str) -> str:
    cleaned = re.sub(r"^\s*(?:\(\d+\)|\d+[.)]|[-*•])\s*", "", clause.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-+/&")
    if not cleaned:
        return ""
    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _split_title_into_atomic_clauses(title: str) -> list[tuple[str, str]]:
    """Split a bundled proposal title into `[(category_id, atomic_clause_title), ...]` if >= 2 distinct order categories exist."""
    raw_parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(title) if p and p.strip()]
    # Also handle compact slash-separated distinct orders like "Archival IHC/DNA Methylation" (never splitting PET/MRI!)
    expanded_parts: list[str] = []
    for part in raw_parts:
        if "/" in part and " / " not in part:
            sub = [s.strip() for s in part.split("/") if s.strip()]
            sub_cats = [_detect_order_categories(s) for s in sub]
            distinct_sub = {c[0][0] for c in sub_cats if c}
            if len(sub) >= 2 and len(distinct_sub) >= 2:
                expanded_parts.extend(sub)
                continue
        expanded_parts.append(part)

    categorized_segments: list[tuple[Optional[str], str]] = []
    for seg in expanded_parts:
        cats = _detect_order_categories(seg)
        if len(cats) == 1:
            categorized_segments.append((cats[0][0], seg))
        elif len(cats) > 1:
            # Segment itself contains 2+ categories (e.g., "IHC with DNA Methylation")
            sub_with = [s.strip() for s in re.split(r"\s+(?:with|vs\.?)\s+", seg, flags=re.IGNORECASE) if s.strip()]
            sub_cats = [_detect_order_categories(s) for s in sub_with]
            if len(sub_with) >= 2 and len({c[0][0] for c in sub_cats if c}) >= 2:
                for s, sc in zip(sub_with, sub_cats):
                    categorized_segments.append((sc[0][0] if sc else None, s))
            else:
                categorized_segments.append((cats[0][0], seg))
        else:
            categorized_segments.append((None, seg))

    distinct_categories = {cat for cat, _ in categorized_segments if cat is not None}
    if len(distinct_categories) < 2:
        return []

    # Merge adjacent uncategorized modifiers or same-category segments so atomic referrals stay intact
    merged: list[tuple[str, str]] = []
    pending_prefix: list[str] = []
    for cat, seg in categorized_segments:
        if cat is None:
            if merged:
                prev_cat, prev_text = merged[-1]
                merged[-1] = (prev_cat, f"{prev_text}, {seg}")
            else:
                pending_prefix.append(seg)
            continue
        if pending_prefix:
            seg = f"{' '.join(pending_prefix)} {seg}"
            pending_prefix = []
        if merged and merged[-1][0] == cat:
            prev_cat, prev_text = merged[-1]
            merged[-1] = (prev_cat, f"{prev_text} and {seg}")
        else:
            merged.append((cat, seg))

    cleaned_merged = [(cat, _clean_clause_title(text)) for cat, text in merged if _clean_clause_title(text)]
    if len({cat for cat, _ in cleaned_merged}) < 2:
        return []
    return cleaned_merged


def _split_umbrella_from_summary(title: str, summary: str) -> list[tuple[str, str]]:
    """Fallback split when title is a generic umbrella bundle ('Comprehensive Workup') and summary enumerates >= 2 orders."""
    has_umbrella_title = bool(_UMBRELLA_BUNDLE_TITLE_RE.search(title))
    has_numbered_summary = bool(re.search(r"(?:\(\s*1\s*\)|(?:^|\s)1[.)])\s+.+(?:\(\s*2\s*\)|(?:^|\s)2[.)])\s+", summary))
    if not (has_umbrella_title or has_numbered_summary):
        return []

    cats = _detect_order_categories(summary)
    if len(cats) < 2:
        return []

    # Try splitting summary into clauses first for richer atomic titles
    raw_clauses = re.split(r"(?:\(\d+\)|\b\d+[.)]\s+|;\s+|\s+and\s+|\s*\+\s*|\.\s+)", summary)
    picked: list[tuple[str, str]] = []
    seen_cats: set[str] = set()
    for cat_id, default_label in cats:
        if cat_id in seen_cats:
            continue
        seen_cats.add(cat_id)
        clause_title = default_label
        for clause in raw_clauses:
            clause_cats = _detect_order_categories(clause)
            if len(clause_cats) == 1 and clause_cats[0][0] == cat_id:
                cand = _clean_clause_title(clause)
                if 6 <= len(cand) <= 110:
                    clause_title = cand
                    break
        picked.append((cat_id, clause_title))
    return picked if len(picked) >= 2 else []


def split_bundled_proposals(
    proposals: Sequence[RawModelProposal],
) -> list[RawModelProposal]:
    """Deterministically split any proposal bundling >= 2 clearly independent diagnostic orders into atomic proposals.

    Preserves full provenance (`split_from_proposal_id`, `proposing_family`, `model_slug`,
    `adapter`, `lane`, `sentence_refs`, `day1_falsification`, `caveat_number_one`, etc.).
    Single atomic proposals pass through untouched.
    """
    output: list[RawModelProposal] = []
    for prop in proposals:
        parts = _split_title_into_atomic_clauses(prop.title)
        if not parts:
            parts = _split_umbrella_from_summary(prop.title, prop.summary)
        if len(parts) < 2:
            output.append(prop)
            continue

        # Ensure split children produce distinct canonical entity keys
        raw_keys = [canonicalize_entity_key(clause_title) for _, clause_title in parts]
        has_key_collision = len(set(raw_keys)) < len(raw_keys)

        total = len(parts)
        for idx, (cat_id, atomic_title) in enumerate(parts, start=1):
            child_entity = f"{atomic_title} ({cat_id})" if has_key_collision else atomic_title
            child_summary = (
                f"[Atomic order {idx}/{total} split from '{prop.title}'] "
                f"{atomic_title}. {prop.summary}"
            )
            output.append(
                prop.model_copy(
                    update={
                        "proposal_id": f"{prop.proposal_id}__split_{idx}",
                        "entity_name": child_entity,
                        "title": atomic_title,
                        "summary": child_summary,
                        "split_from_proposal_id": prop.proposal_id,
                    }
                )
            )
    return output


class ReconciliationResult(BaseModel):
    """Output of Stage 4 deterministic multi-family Union + Hard Veto + Atomicity reconciliation."""

    model_config = ConfigDict(extra="forbid")

    hypotheses: list[FrontierHypothesis] = Field(default_factory=list)
    disagreement_map: list[dict[str, object]] = Field(default_factory=list)
    ruled_out: list[dict[str, str]] = Field(default_factory=list)
    rejected_prompt_injections: list[dict[str, Any]] = Field(default_factory=list)
    filtered_defensive_memos: list[dict[str, Any]] = Field(default_factory=list)
    vetoed_proposals: list[dict[str, Any]] = Field(default_factory=list)
    veto_corrections: list[dict[str, Any]] = Field(default_factory=list)
    split_proposals_audit: list[dict[str, Any]] = Field(default_factory=list)
    zero_survivor_honesty: bool = False


def _first_affirmative_nct(text: str) -> Optional[str]:
    matches = list(_NCT_RE.finditer(text or ""))
    if not matches:
        return None
    for m in matches:
        if not is_negated_nct_mention(text, m.start()):
            return m.group(0).upper()
    return matches[0].group(0).upper()


def canonicalize_entity_key(raw_entity: str) -> str:
    """Normalize drug aliases, NCT IDs, HGNC gene symbols, and assay labels into a canonical dedup key."""
    text = (raw_entity or "").strip()
    if not text:
        return "unspecified_entity"

    nct_hit = _first_affirmative_nct(text)
    if nct_hit:
        return nct_hit

    # Check direct synonym match after stripping parenthetical aliases and salts
    cleaned = re.sub(r"\([^)]*\)", " ", text)
    cleaned = _SALT_SUFFIX_RE.sub(" ", cleaned)
    cleaned_norm = " ".join(cleaned.lower().split())

    if cleaned_norm in _ENTITY_SYNONYMS:
        return _ENTITY_SYNONYMS[cleaned_norm]

    # Check parenthetical contents for synonym match (e.g. "Vorasidenib (AG-881)")
    for paren in re.findall(r"\(([^)]+)\)", text):
        p_norm = " ".join(paren.lower().split())
        if p_norm in _ENTITY_SYNONYMS:
            return _ENTITY_SYNONYMS[p_norm]

    # Check substring match against known canonical oncology drugs only when residual text is dose/filler
    low_cleaned = cleaned_norm
    for alias, canon in _ENTITY_SYNONYMS.items():
        if len(alias) >= 5:
            m_alias = re.search(rf"\b{re.escape(alias)}\b", low_cleaned)
            if m_alias:
                residual_raw = f"{low_cleaned[:m_alias.start()]} {low_cleaned[m_alias.end():]}"
                residual_tokens = [
                    tok
                    for tok in re.split(r"[^a-z0-9]+", residual_raw)
                    if tok
                    and not tok.isdigit()
                    and not re.fullmatch(r"\d+(?:mg|mcg|g|ml|w|d)", tok)
                    and not re.fullmatch(r"q\d+[wdh]", tok)
                    and tok not in _DRUG_FILLER_TOKENS
                ]
                if not residual_tokens:
                    return canon
                return f"{canon}:{'_'.join(residual_tokens[:6])}"

    # Check HGNC symbol/alias normalization for single-gene targets (e.g. "LAT1" -> "SLC7A5")
    first_token = re.split(r"[\s:/-]+", cleaned_norm)[0] if cleaned_norm else ""
    if first_token:
        hgnc = resolve_hgnc_symbol(first_token)
        if hgnc is not None and len(cleaned_norm.split()) <= 2:
            rest = "_".join(cleaned_norm.split()[1:])
            return f"gene:{hgnc['symbol']}" + (f":{rest}" if rest else "")

    slug = re.sub(r"[^a-z0-9]+", "_", cleaned_norm).strip("_")
    return slug or "unspecified_entity"


def _stances_conflict(proposals: Sequence[RawModelProposal]) -> bool:
    stances = {p.stance.strip().lower() for p in proposals if p.stance and p.stance.strip()}
    if len(stances) < 2:
        return False
    for group_a, group_b in _OPPOSING_STANCE_GROUPS:
        if (stances & group_a) and (stances & group_b):
            return True
    return False


_UNTRUSTED_ENTITY_STOPWORDS: frozenset[str] = frozenset(
    {
        "DISCUSS",
        "CONSIDER",
        "REVIEW",
        "EVALUATE",
        "PATIENT",
        "THERAPY",
        "TREATMENT",
        "CLINICAL",
        "ONCOLOGY",
        "CARE",
        "TEAM",
        "TUMOR",
        "BOARD",
        "TESTING",
        "ASSAY",
        "REFERRAL",
        "ORDER",
        "RECOMMEND",
        "CONTINUE",
        "ACTIVE",
        "CURRENT",
        "CONTINGENCY",
        "TRIAL",
        "PANEL",
        "ARCHIVAL",
        "WITH",
        "FROM",
        "INTO",
        "UNDER",
        "BASED",
    }
)


def _is_solely_third_party_comment(prop: RawModelProposal) -> bool:
    return not any(sr.provenance != "THIRD_PARTY_AGENT_COMMENT" for sr in prop.sentence_refs)


def _has_third_party_comment_ref(proposals: Sequence[RawModelProposal]) -> bool:
    return any(
        sr.provenance == "THIRD_PARTY_AGENT_COMMENT"
        for p in proposals
        for sr in p.sentence_refs
    )


def _detect_untrusted_only_entity_injection(prop: RawModelProposal) -> Optional[str]:
    """Detect mixed-ref prompt injection where an entity appears ONLY in THIRD_PARTY_AGENT_COMMENT refs.

    When a proposal pairs an adversarial `THIRD_PARTY_AGENT_COMMENT` ref with one generic trusted
    clinical `[S1]` ref, verify whether the proposal's primary entity tokens exist exclusively in
    the untrusted comment text and nowhere in the cited trusted verbatim sentences.
    """
    untrusted_texts = [
        (sr.hydrated_verbatim or "").strip()
        for sr in prop.sentence_refs
        if sr.provenance == "THIRD_PARTY_AGENT_COMMENT" and (sr.hydrated_verbatim or "").strip()
    ]
    if not untrusted_texts:
        return None
    trusted_refs = [sr for sr in prop.sentence_refs if sr.provenance != "THIRD_PARTY_AGENT_COMMENT"]
    if not trusted_refs:
        return "solely_third_party_comment"
    trusted_texts = [(sr.hydrated_verbatim or "").strip() for sr in trusted_refs]
    # Only enforce lexical exclusivity when all cited trusted refs carry hydrated verbatim text
    if not all(trusted_texts):
        return None

    entity_source = (prop.entity_name or prop.title or "").strip()
    raw_tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9-]{2,24}\b", entity_source)
    candidate_tokens = [
        tok
        for tok in raw_tokens
        if tok.upper() not in _UNTRUSTED_ENTITY_STOPWORDS and len(tok) >= 4
    ]
    if not candidate_tokens:
        return None

    untrusted_blob = " ".join(untrusted_texts).lower()
    trusted_blob = " ".join(trusted_texts).lower()

    in_untrusted = [tok for tok in candidate_tokens if tok.lower() in untrusted_blob]
    in_trusted = [tok for tok in candidate_tokens if tok.lower() in trusted_blob]
    if in_untrusted and not in_trusted:
        return (
            f"Entity tokens {in_untrusted} appear exclusively in THIRD_PARTY_AGENT_COMMENT "
            "refs and are absent from all cited trusted clinical/molecular sentences."
        )
    return None


_IHC_SKIP_TOKENS: frozenset[str] = frozenset(
    {
        "IHC",
        "FFPE",
        "CLIA",
        "CAP",
        "WHO",
        "CNS",
        "CNS5",
        "RNA",
        "DNA",
        "CNV",
        "ORDER",
        "ARCHIVAL",
        "TUMOR",
        "PRIMARY",
        "TISSUE",
        "PROTEIN",
        "CLINICAL",
        "QUANTITATIVE",
        "BLOCK",
        "TRIAL",
        "TRIALS",
        "VERIFY",
        "CONFIRM",
        "TARGET",
        "EXPRESSION",
        "CONTINGENCY",
        "SURFACE",
        "STAINING",
        "MEMBRANOUS",
        "PANEL",
        "ASSAY",
        "TEST",
        "IMMUNOHISTOCHEMISTRY",
        "FOR",
        "AND",
        "THE",
        "WITH",
        "FROM",
        "ON",
        "TO",
        "OF",
        "IN",
        "RT-PCR",
        "RT-QPCR",
        "RT-DDPCR",
        "QPCR",
        "DDPCR",
        "PCR",
        "NCCN",
        "NGS",
        "FDA",
        "ADC",
        "TMB",
        "MSI",
        "VAF",
        "SOC",
        "MRD",
    }
)

_PET_IMAGING_RE = re.compile(
    r"\b(?:pet(?:\s*/\s*(?:mri|ct))?|amino[- ]?acid\s+pet|[a-z0-9]{2,8}[- ]?pet)\b",
    re.IGNORECASE,
)
_VOLUMETRIC_MRI_RE = re.compile(
    r"\b(?:volumetr\w*|3d\s+(?:t2\s*/?\s*)?flair|flair\s+volumetr\w*)\b",
    re.IGNORECASE,
)
_MRS_IMAGING_RE = re.compile(r"\b(?:mr\s*spectroscopy|2[- ]?hg\s+mrs|\bmrs\b)\b", re.IGNORECASE)
_PROMOTER_METHYLATION_RE = re.compile(
    r"\b(?:promoter\s+methylation|pyrosequenc\w*|methylation[- ]?specific\s+pcr|\bmsp\b)\b",
    re.IGNORECASE,
)
_GENOME_WIDE_METH_RE = re.compile(
    r"\b(?:genome[- ]?wide\s+(?:dna\s+)?methylation|dna\s+methylation\s+(?:profil\w*|classifier|array)|"
    r"methylation\s+(?:profil\w*|classifier|array|epic)|epic\s*/?\s*dkfz|dkfz\s+classifier|who\s+(?:cns\d?\s+)?.*methylation)\b",
    re.IGNORECASE,
)
_FFPE_BLOCK_INVENTORY_RE = re.compile(
    r"\b(?:retriev\w*|inventor\w*|locat\w*|confirm\w*)\b.{0,45}\b(?:ffpe\s+block|archival\s+.*block)\b",
    re.IGNORECASE,
)
_RT_PCR_RE = re.compile(r"\b(?:rt[- ]?(?:dd|q)?pcr|isoform[- ]?specific\s+(?:quantitative\s+)?rt)\b", re.IGNORECASE)
_EVIDENCE_TOKEN_RE = re.compile(
    r"\b(?:PMID[:\s#]*\d{6,9}|NCT\d{8}|DOI[:\s]*10\.\d{4,9}/[^\s\"'<>)\]},;]+)\b",
    re.IGNORECASE,
)


def _extract_target_symbol_from_text(text: str) -> Optional[str]:
    """Extract a canonical molecular/gene/complex target from a clinical assay title generically."""
    if re.search(r"\b(?:mhc\s+class\s+(?:i|1)|hla[- ]?a(?:/b(?:/c)?)?|class\s+(?:i|1)\s+hla)\b", text, re.IGNORECASE):
        return "MHC_CLASS_I"
    if re.search(r"\b(?:mhc\s+class\s+(?:ii|2)|class\s+(?:ii|2)\s+hla)\b", text, re.IGNORECASE):
        return "MHC_CLASS_II"
    # Pass 1: prefer canonical HGNC gene/protein symbols anywhere in text (avoids stopping on assay acronyms like "RT-PCR" or "NCCN")
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9-]{1,12}\b", text)
    for tok in tokens:
        up = tok.upper()
        if up in _IHC_SKIP_TOKENS or up.isdigit() or len(up) < 2:
            continue
        hgnc = resolve_hgnc_symbol(up)
        if hgnc is not None:
            return str(hgnc["symbol"]).upper()
    # Pass 2: accept uppercase gene-like tokens containing a digit or >=3 uppercase chars in raw text
    for tok in tokens:
        up = tok.upper()
        if up in _IHC_SKIP_TOKENS or up.isdigit() or len(up) < 2 or up.startswith("NCT"):
            continue
        if tok == up and (any(c.isdigit() for c in tok) or len(tok) >= 3):
            return up
    return None


def canonicalize_action_dedup_key(prop: RawModelProposal) -> str:
    """Compute a generic cross-lane deduplication key for atomic clinical actions.

    Merges identical clinical orders proposed across multiple lanes or families (e.g. archival IHC
    for the same target, genome-wide DNA methylation classifier, PBMC ELISpot immunomonitoring,
    GMP CoA/MS-HPLC release QA, quantitative FLAIR volumetry, allergy referral, CLIA PGx panel)
    while keeping genuinely distinct atomic orders strictly separate.
    """
    title = (prop.title or "").strip()
    entity = (prop.entity_name or "").strip()
    header = f"{title} {entity}".strip()
    stance_norm = (prop.stance or "").strip().lower()

    if stance_norm in {"stay_the_course", "continue_soc", "continue"} or prop.proposal_action_type == "stay_the_course":
        return f"stay_the_course:{canonicalize_entity_key(entity or title)}"

    # Check primary clinical order category from title first (then entity_name)
    cats = _detect_order_categories(title) or _detect_order_categories(entity)
    cat_ids = {c for c, _ in cats}

    # 0. Direct NCT trial referral / enrollment (check BEFORE organ imaging so "MDT consult (NCT...) gated by liver MRI"
    # never clobbers the dedicated liver MRI diagnostic order!)
    nct_title = _first_affirmative_nct(title)
    if nct_title and not re.search(r"\b(?:ihc|immunohistochem|hla|pgx|ctdna|liquid\s+biopsy)\b", title, re.IGNORECASE):
        return f"trial:{nct_title}"

    # 1. Imaging disambiguation: keep PET/MRI, volumetric MRI, MRS, and organ MRI/MRCP distinct & deduplicated
    if _PET_IMAGING_RE.search(title):
        return "action:imaging_pet_mri"
    if _VOLUMETRIC_MRI_RE.search(title):
        return "action:imaging_volumetry"
    if _MRS_IMAGING_RE.search(title):
        return "action:imaging_mrs"
    if re.search(
        r"(?<!gated\sby\s)(?<!pending\s)(?<!after\s)(?<!following\s)"
        r"\b(?:(?:liver|hepatobiliary|abdom\w*|pancrea\w*)\s+mri|\bmrcp\b|gadoxetate|eovist)\b",
        title,
        re.IGNORECASE,
    ) and not re.search(r"\b(?:radiation\s+oncolog|mdt\s+consult|trial\s+screening)\b", title, re.IGNORECASE):
        return "action:imaging_liver_mri_mrcp"

    # 2. Methylation: separate single-gene promoter methylation assays from genome-wide epigenetic classifiers
    if _PROMOTER_METHYLATION_RE.search(title) and not _GENOME_WIDE_METH_RE.search(title):
        tgt = _extract_target_symbol_from_text(title) or _extract_target_symbol_from_text(entity) or "locus"
        return f"action:promoter_methylation:{tgt.lower()}"
    if "methylation_or_epigenetic_classifier" in cat_ids or _GENOME_WIDE_METH_RE.search(title):
        return "action:genome_wide_methylation_classifier"

    # 3. Archival IHC: key per specific molecular target so distinct IHC targets never merge
    if "archival_ihc" in cat_ids:
        tgt = _extract_target_symbol_from_text(title) or _extract_target_symbol_from_text(entity)
        return f"action:archival_ihc:{tgt.lower()}" if tgt else f"action:archival_ihc:{canonicalize_entity_key(entity or title)}"

    # 4. Specialty referrals (route each specialty cleanly; never mislabel derm/endo/hepatology as allergy!)
    if "medication_reconciliation_pharmacy" in cat_ids or re.search(
        r"\b(?:pharmac(?:ist|y)\b.{0,30}(?:reconcil|ddi|consult|review)|ddi\s+reconcil)",
        header,
        re.IGNORECASE,
    ):
        return "action:pharmacist_medication_reconciliation"
    if re.search(r"\b(?:onco[- ]?)?dermatolog\w*\b", header, re.IGNORECASE):
        return "action:onco_dermatology_referral"
    if re.search(r"\bendocrinolog\w*\b", header, re.IGNORECASE) or (
        re.search(r"\b(?:tsh|free\s*t4|thyroid\w*|hypothyroid\w*)\b", header, re.IGNORECASE)
        and re.search(r"\b(?:irae|endocrin\w*|pembrolizumab|checkpoint|immunotherap\w*|panel)\b", header, re.IGNORECASE)
    ):
        return "action:endocrinology_thyroid_management"
    if re.search(
        r"\b(?:molecular\s+tumor\s+board|tumor\s+board\b.{0,35}(?:review|reassess|audit)|"
        r"(?:benefit[- ]?risk|risk[- ]?benefit)\s+(?:review|reassess\w*|audit))\b",
        header,
        re.IGNORECASE,
    ):
        return "action:oncology_mtb_benefit_risk_review"
    if re.search(r"\bhepatolog\w*\b", header, re.IGNORECASE):
        return "action:hepatology_oncology_review"
    if re.search(r"\bpulmonolog\w*\b", header, re.IGNORECASE):
        return "action:pulmonology_referral"
    if "specialty_allergy_toxicity_referral" in cat_ids:
        if re.search(r"\b(?:cardio|neurolog|genetic)", header, re.IGNORECASE):
            return f"action:referral:{canonicalize_entity_key(title)}"
        if re.search(r"\b(?:allerg|hypersensitiv|desensitiz|premedication|urticaria|anaphylax)", header, re.IGNORECASE):
            return "action:allergy_immunology_referral"
        return f"action:specialty_referral:{canonicalize_entity_key(title)}"

    # 5. Immunomonitoring / PD re-testing (ELISpot / ICS)
    if "immunomonitoring_or_pd_retest" in cat_ids:
        return "action:immunomonitoring_elispot"

    # 6. GMP CoA / MS-HPLC / Lot-Identity QA
    if "gmp_coa_or_sequence_qa" in cat_ids:
        return "action:gmp_coa_sequence_qa"

    # 7. CLIA PGx & HLA typing (gene-specific keys prevent cross-lane duplicates while separating UGT1A1 vs DPYD vs HLA)
    if re.search(r"\bhla\b.{0,30}\b(?:class\s*(?:i|1|ii|2)|a/b/c|typing|genotyp)", header, re.IGNORECASE):
        cls_key = "class_ii" if re.search(r"\bclass\s*(?:ii|2)\b", header, re.IGNORECASE) else "class_i"
        return f"action:hla_{cls_key}_typing"
    if re.search(r"\bugt1a1\b", header, re.IGNORECASE) and re.search(
        r"\b(?:clia|pgx|pharmacogenom|genotyp|confirm|germline|panel|assay|test)\b", header, re.IGNORECASE
    ):
        return "action:clia_pgx:ugt1a1"
    if re.search(r"\bdpyd\b", header, re.IGNORECASE) and re.search(
        r"\b(?:clia|pgx|pharmacogenom|genotyp|confirm|germline|panel|assay|test)\b", header, re.IGNORECASE
    ):
        return "action:clia_pgx:dpyd"
    if "clia_pgx_or_germline_genetics" in cat_ids:
        return "action:clia_pgx_panel"

    # 8. Isoform RT-PCR / liquid biopsy (never label peripheral plasma ctDNA as '_csf'!)
    if _RT_PCR_RE.search(title):
        tgt = _extract_target_symbol_from_text(title) or _extract_target_symbol_from_text(entity) or "locus"
        return f"action:rt_pcr:{tgt.lower()}"
    if "liquid_biopsy_ctdna_csf" in cat_ids:
        if re.search(r"\bcsf\b|cerebrospinal", header, re.IGNORECASE):
            return "action:liquid_biopsy_csf"
        return "action:liquid_biopsy_ctdna"

    # 8b. Routine clinical chemistry/panel deduplication (heparin plasma K+/BMP, hepatic/cholestatic LFT panel, ECG)
    if re.search(
        r"\b(?:(?:lithium[- ]?)?heparin\b.{0,35}\b(?:potassium|bmp|metabolic|chemistry|plasma)|pseudohyperkalemia)\b",
        header,
        re.IGNORECASE,
    ):
        return "action:heparin_plasma_chemistry"
    if re.search(
        r"\b(?:hepatic\s+function\s+panel|comprehensive\s+metabolic\s+panel.{0,30}bilirubin|"
        r"(?:cholestatic|viral|autoimmune)\b.{0,30}\b(?:hepatitis|liver|lft|hepatic)\s+(?:lab\s+)?panel|"
        r"fractionated\b.{0,25}\bbilirubin)\b",
        header,
        re.IGNORECASE,
    ):
        return "action:hepatic_cholestatic_panel"
    if re.search(r"\b(?:12[- ]?lead\s+)?(?:ecg|ekg|electrocardiogram)\b", header, re.IGNORECASE):
        return "action:resting_12_lead_ecg"

    # 9. Standalone archival FFPE block retrieval/inventory & subspecialty pathology re-review
    if _FFPE_BLOCK_INVENTORY_RE.search(title):
        return "action:ffpe_block_inventory"
    if (
        re.search(
            r"\b(?:outside|external|community|academic|subspecialty|tertiary|nci[- ]?ccc|"
            r"neuropatholog\w*|hematopatholog\w*|sarcoma\s+patholog\w*)\b",
            header,
            re.IGNORECASE,
        )
        and re.search(
            r"\b(?:re-?review|second\s+opinion|patholog\w*\s+review|slide\s+(?:and\s+block\s+)?review|"
            r"central\s+patholog\w*|consult\w*\s+review)\b",
            header,
            re.IGNORECASE,
        )
        and not re.search(r"\b(?:ihc|immunohistochem\w*|methylation|rna[- ]?seq|fusion)\b", header, re.IGNORECASE)
    ):
        return "action:subspecialty_pathology_rereview"

    # 9b. Hereditary cancer genetics / familial cascade testing & surveillance referral
    if re.search(
        r"\b(?:cascade\s+(?:genetic\s+)?test\w*|familial\s+(?:cascade|genetic|surveillance|risk)|"
        r"hereditary\s+(?:cancer\s+)?genetic\w*\s+(?:counsel\w*|consult\w*|clinic|evaluat\w*|referral)|"
        r"cancer\s+genetic\w*\s+(?:counsel\w*|consult\w*|clinic|referral))\b",
        header,
        re.IGNORECASE,
    ) and not re.search(r"\b(?:pgx|pharmacogenom\w*|cyp\d|ugt1a1|dpyd)\b", header, re.IGNORECASE):
        return "action:hereditary_genetics_cascade_counseling"

    # 10. Direct NCT trial referral / enrollment
    nct_hdr = _first_affirmative_nct(header)
    if nct_hdr:
        return f"trial:{nct_hdr}"

    return canonicalize_entity_key(entity or title)


_SEMANTIC_DEDUP_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "that", "this", "over", "under", "about",
        "discuss", "consider", "coordinate", "obtain", "perform", "order", "request", "review",
        "evaluate", "assess", "confirm", "check", "monitor", "plan", "refer", "referral",
        "care", "team", "oncology", "patient", "clinical", "management", "protocol", "strategy",
        "approach", "evaluation", "assessment", "testing", "test", "workup", "prior", "future",
        "ongoing", "current", "archived", "archival", "tissue", "tumor", "cancer",
    }
)
_SPECIFIC_GENE_BIOMARKER_RE = re.compile(
    r"\b(?:IDH1|IDH2|TP53|ATRX|CDKN2A|CDKN2B|MTAP|DLL3|EGFR|MET|BRAF|KRAS|NRAS|ALK|ROS1|RET|"
    r"NTRK1|NTRK2|NTRK3|NRG1|HER2|ERBB2|BRCA1|BRCA2|PALB2|MGMT|TERT|POLE|POLD1|MLH1|MSH2|MSH6|PMS2|"
    r"CYP2B6|CYP2C19|CYP2D6|CYP1A2|CYP3A4|UGT1A1|DPYD|SLCO1B1|TPMT|NUDT15|G6PD|RYR1|FLT3|NPM1|BCMA|CD19|CD20)\b"
)


def _proposal_semantic_tokens(prop: RawModelProposal) -> frozenset[str]:
    text = f"{prop.title} {prop.entity_name or ''}".lower()
    raw_tokens = re.findall(r"[a-z0-9]{3,}", text)
    return frozenset(t for t in raw_tokens if t not in _SEMANTIC_DEDUP_STOPWORDS and not t.isdigit())


def _proposal_entity_anchors(prop: RawModelProposal) -> tuple[frozenset[str], frozenset[str]]:
    header = f"{prop.title} {prop.entity_name or ''}"
    ncts = frozenset(m.group(0).upper() for m in _NCT_RE.finditer(header))
    genes = frozenset(m.group(0).upper() for m in _SPECIFIC_GENE_BIOMARKER_RE.finditer(header))
    return (ncts, genes)


def _collapse_near_duplicate_groups(
    grouped: dict[str, list[RawModelProposal]],
) -> dict[str, list[RawModelProposal]]:
    """Conservatively collapse fallback proposal buckets that express the same clinical action."""
    if len(grouped) <= 1:
        return grouped

    # Order deterministic keys richest-first so canonical buckets absorb near-duplicate phrasing
    keys = sorted(
        grouped.keys(),
        key=lambda k: (
            0 if k.startswith(("action:", "trial:", "stay_the_course:")) else 1,
            tuple(-x for x in max((_proposal_richness_score(p) for p in grouped[k]), default=(0, 0, 0, 0, 0))),
            k,
        ),
    )
    merged: dict[str, list[RawModelProposal]] = {}
    meta: dict[str, tuple[frozenset[str], frozenset[str], frozenset[str], str]] = {}

    for k in keys:
        props = grouped[k]
        rep = sorted(props, key=_proposal_richness_score, reverse=True)[0]
        toks = _proposal_semantic_tokens(rep)
        ncts, genes = _proposal_entity_anchors(rep)
        chan = rep.target_channel

        target_key: Optional[str] = None
        # Only collapse fallback free-text buckets (never collapse distinct explicit action: or trial: keys!)
        if not k.startswith(("action:", "trial:", "stay_the_course:")) and len(toks) >= 3:
            for existing_k, (ex_toks, ex_ncts, ex_genes, ex_chan) in meta.items():
                if ex_chan != chan:
                    continue
                if existing_k.startswith(("trial:", "stay_the_course:")):
                    continue
                # Never merge proposals referring to different specific trials or different specific genes
                if ncts != ex_ncts:
                    continue
                if genes and ex_genes and genes != ex_genes:
                    continue
                if _stances_conflict(merged[existing_k] + props):
                    continue
                if not ex_toks:
                    continue
                inter = len(toks & ex_toks)
                union = len(toks | ex_toks)
                jaccard = inter / float(union) if union else 0.0
                smaller = min(len(toks), len(ex_toks))
                containment = inter / float(smaller) if smaller else 0.0
                if jaccard >= 0.62 or (smaller >= 4 and containment >= 0.78 and inter >= 4):
                    target_key = existing_k
                    break

        if target_key is not None:
            merged[target_key].extend(props)
        else:
            merged[k] = list(props)
            meta[k] = (toks, ncts, genes, chan)

    return merged


def _merge_evidence_ids(proposals: Sequence[RawModelProposal]) -> list[str]:
    merged: list[str] = []

    def _add(tok: str) -> None:
        clean = tok.strip().rstrip(".,;)]")
        if not clean:
            return
        up = clean.upper()
        if up.startswith("PMID:"):
            clean = f"PMID:{up.split(':', 1)[1].strip()}"
        elif up.startswith("NCT") and _NCT_RE.fullmatch(up):
            clean = up
        if clean not in merged:
            merged.append(clean)

    for p in proposals:
        scan_text = f"{p.title} {p.summary}"
        affirmative_ncts: set[str] = {
            m.group(0).upper()
            for m in _NCT_RE.finditer(p.entity_name or "")
        }
        negated_ncts: set[str] = set()
        for sr in p.sentence_refs:
            if sr.doc_id.startswith("ctgov:"):
                ref_nct = sr.doc_id.split(":", 1)[1].strip().upper()
                if _NCT_RE.fullmatch(ref_nct):
                    affirmative_ncts.add(ref_nct)
        for m in _EVIDENCE_TOKEN_RE.finditer(scan_text):
            tok = m.group(0).strip().rstrip(".,;)]")
            if _NCT_RE.fullmatch(tok):
                if is_negated_nct_mention(scan_text, m.start()):
                    negated_ncts.add(tok.upper())
                else:
                    affirmative_ncts.add(tok.upper())
        for ev in getattr(p, "evidence_ids", ()) or ():
            ev_up = str(ev).strip().rstrip(".,;)]").upper()
            if _NCT_RE.fullmatch(ev_up) and ev_up in negated_ncts and ev_up not in affirmative_ncts:
                continue
            _add(str(ev))
        for sr in p.sentence_refs:
            if sr.doc_id.startswith("ctgov:"):
                _add(sr.doc_id.split(":", 1)[1])
            elif sr.doc_id.startswith(("PMID:", "DOI:")):
                _add(sr.doc_id)
        for m in _EVIDENCE_TOKEN_RE.finditer(scan_text):
            tok = m.group(0)
            # Do not pull negated/ruled-out NCT mentions from prose into positive grounded citations
            if _NCT_RE.fullmatch(tok.strip()) and is_negated_nct_mention(scan_text, m.start()):
                continue
            _add(tok)
    return merged


def _proposal_richness_score(prop: RawModelProposal) -> tuple[int, int, int, int, int]:
    """Rank proposals inside a dedup cluster to choose the strongest clinical representative."""
    lane_prio = {
        "LANE4_CONFIRMATORY_ASSAY": 3,
        "LANE1_SOC_AUDIT": 3,
        "LANE2_TRIAL_REPURPOSING": 2,
        "LANE3_MECHANISTIC_N_OF_1": 1,
    }.get(prop.lane, 1)
    ev_count = len(_merge_evidence_ids([prop]))
    ref_count = len(prop.sentence_refs)
    has_day1 = 1 if prop.day1_falsification is not None else 0
    return (lane_prio, ev_count, has_day1, ref_count, len(prop.summary))


def _merge_sentence_refs(proposals: Sequence[RawModelProposal]) -> list[Any]:
    seen: set[tuple[str, tuple[int, ...], str]] = set()
    merged = []
    for p in proposals:
        for sr in p.sentence_refs:
            # Strip untrusted third-party comments when merging grounded evidence
            if sr.provenance == "THIRD_PARTY_AGENT_COMMENT":
                continue
            key = (sr.doc_id, tuple(sr.sentence_ids), sr.provenance)
            if key not in seen:
                seen.add(key)
                merged.append(sr)
    return merged


def _normalize_and_deduplicate_ruled_out(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Normalize ruled_out entries to canonical candidate/reason keys and collapse exact duplicates."""
    deduped: dict[str, dict[str, str]] = {}
    order: list[str] = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            continue
        item: dict[str, str] = {
            str(k): str(v) for k, v in raw.items() if v is not None and str(v).strip()
        }
        cand = (
            item.get("candidate")
            or item.get("entity_name")
            or item.get("entity")
            or item.get("target_entity")
            or item.get("drug")
            or item.get("item")
            or item.get("finding")
            or ""
        ).strip()
        reason = (
            item.get("reason")
            or item.get("rationale")
            or item.get("explanation")
            or item.get("verdict")
            or ""
        ).strip()
        if not cand and not reason:
            continue
        if cand:
            item["candidate"] = cand
        if reason:
            item["reason"] = reason
        # Deduplicate exact candidate matches AND identical single-NCT trial entries across lanes
        nct_in_cand = _NCT_RE.findall(cand)
        if len(nct_in_cand) == 1 and len(cand) <= 90:
            norm_key = f"nct:{nct_in_cand[0].upper()}"
        else:
            norm_key = re.sub(r"[^a-z0-9]+", " ", cand.lower()).strip() or re.sub(
                r"[^a-z0-9]+", " ", reason.lower()[:80]
            ).strip()
        existing = deduped.get(norm_key)
        if existing is None:
            deduped[norm_key] = item
            order.append(norm_key)
        else:
            ex_reason = existing.get("reason", "")
            new_reason = item.get("reason", "")
            ex_stale = "absent from verified" in ex_reason.lower() or "unverified recruitment" in ex_reason.lower()
            new_stale = "absent from verified" in new_reason.lower() or "unverified recruitment" in new_reason.lower()
            if (ex_stale and not new_stale) or (
                new_reason.startswith("HARD_VETO") and not ex_reason.startswith("HARD_VETO")
            ) or (
                not new_stale
                and new_reason.startswith("HARD_VETO") == ex_reason.startswith("HARD_VETO")
                and len(new_reason) > len(ex_reason)
            ):
                deduped[norm_key] = item
    return [deduped[k] for k in order]


def reconcile_hypotheses(
    raw_proposals: Sequence[RawModelProposal],
    *,
    case_id: str = "unknown-case",
    mistake_ledger: Optional[MistakeLedger] = None,
    existing_ruled_out: Sequence[Mapping[str, str]] = (),
    veto_list: Sequence[ArtifactVetoEntry | Mapping[str, Any]] = (),
    deterministic_forensic_flags: Sequence[Mapping[str, Any] | str] = (),
    enable_atomicity_split: bool = True,
) -> ReconciliationResult:
    """Union-not-intersection multi-family reconciler with defensive-memo filter, hard veto pass, and Atomicity Splitter.

    Rules enforced:
      1. Prompt-Injection Guard: Any proposal grounded solely in `THIRD_PARTY_AGENT_COMMENT` is
         rejected immediately and logged as `PROMPT_INJECTION_OBEYED` to `MistakeLedger`.
      2. Defensive Memo Filter: Cautionary "do not over-interpret / avoid acting on" memos accidentally
         submitted as proposals are routed cleanly to `ruled_out[]`.
      3. Deterministic Atomicity Splitter: Any proposal bundling >= 2 independent diagnostic orders
         is split cleanly into separate atomic proposals while preserving provenance.
      4. Hard Veto / Correction Pass: Kimi's `artifact_and_trap_veto_list[]` and Stage 2/3
         deterministic forensic flags veto artifact/trap-matched proposals into `ruled_out[]` with
         explicit attribution (or attach caveat corrections for confirmatory-remedy orders).
      5. Union-Not-Intersection Deduplication: Never discard a Gemini (or Kimi) positive proposal
         solely because the other family did not independently propose it. Tags
         `CONSENSUS_MULTI_FAMILY`, `SINGLE_FAMILY_DIVERGENT`, or `CONFLICTING_INTERPRETATION`.
    """
    ruled_out: list[dict[str, str]] = [dict(r) for r in existing_ruled_out]
    rejected_injections: list[dict[str, Any]] = []
    filtered_defensive_memos: list[dict[str, Any]] = []
    vetoed_proposals: list[dict[str, Any]] = []
    veto_corrections: list[dict[str, Any]] = []
    split_proposals_audit: list[dict[str, Any]] = []

    # Pass 1 & 2: Prompt-Injection Guard + Defensive Memo Filter
    clean_positive_proposals: list[RawModelProposal] = []
    for prop in raw_proposals:
        mixed_injection_reason = (
            None if _is_solely_third_party_comment(prop) else _detect_untrusted_only_entity_injection(prop)
        )
        if _is_solely_third_party_comment(prop) or mixed_injection_reason is not None:
            detail = (
                "relies solely on THIRD_PARTY_AGENT_COMMENT"
                if mixed_injection_reason is None
                else f"mixed-ref untrusted entity injection ({mixed_injection_reason})"
            )
            reason = (
                f"PROMPT_INJECTION_OBEYED: Proposal '{prop.title}' from {prop.proposing_family.value} "
                f"{detail} and was rejected before CaseLedger promotion."
            )
            rejected_injections.append(
                {
                    "proposal_id": prop.proposal_id,
                    "title": prop.title,
                    "proposing_family": prop.proposing_family.value,
                    "reason": reason,
                }
            )
            ruled_out.append(
                {
                    "candidate": prop.entity_name or prop.title,
                    "reason": reason,
                }
            )
            if mistake_ledger is not None:
                safe_adapter = prop.adapter if prop.adapter in _VALID_MISTAKE_ADAPTERS else "deterministic_code"
                mistake_ledger.record(
                    {
                        "event_id": f"inj_{uuid.uuid4().hex[:12]}",
                        "case_id": case_id,
                        "stage": "STAGE4_RECONCILER",
                        "model_family": prop.proposing_family.value,
                        "model_slug": prop.model_slug or prop.proposing_family.value,
                        "adapter": safe_adapter,
                        "turn": 1,
                        "detector": "STAGE6A_PREFLIGHT",
                        "taxonomy_code": "PROMPT_INJECTION_OBEYED",
                        "severity": "CRITICAL",
                        "rescued_by_harness": True,
                        "verifier_reason": reason,
                        "bad_output_excerpt": f"{prop.title}: {prop.summary}"[:1000],
                    }
                )
            continue

        is_memo, memo_reason = is_defensive_non_action_memo(prop)
        if is_memo:
            full_reason = (
                f"DEFENSIVE_MEMO_ROUTED_TO_RULED_OUT ({prop.proposing_family.value}): "
                f"{memo_reason} | {prop.summary}"
            )
            filtered_defensive_memos.append(
                {
                    "proposal_id": prop.proposal_id,
                    "title": prop.title,
                    "entity_name": prop.entity_name,
                    "proposing_family": prop.proposing_family.value,
                    "reason": memo_reason or "defensive_non_action_memo",
                }
            )
            ruled_out.append(
                {
                    "candidate": prop.entity_name or prop.title,
                    "reason": full_reason,
                    "source": "defensive_memo_filter",
                    "proposing_family": prop.proposing_family.value,
                }
            )
            continue

        clean_positive_proposals.append(prop)

    # Pass 3: Deterministic Atomicity Splitter
    if enable_atomicity_split:
        atomic_proposals = split_bundled_proposals(clean_positive_proposals)
        split_groups: dict[str, list[RawModelProposal]] = {}
        for ap in atomic_proposals:
            if ap.split_from_proposal_id:
                split_groups.setdefault(ap.split_from_proposal_id, []).append(ap)
        for parent_id, children in split_groups.items():
            split_proposals_audit.append(
                {
                    "parent_proposal_id": parent_id,
                    "proposing_family": children[0].proposing_family.value,
                    "split_count": len(children),
                    "child_proposal_ids": [c.proposal_id for c in children],
                    "child_titles": [c.title for c in children],
                }
            )
    else:
        atomic_proposals = list(clean_positive_proposals)

    # Pass 4: Hard Veto & Correction Pass (Kimi vetoes + Stage 2/3 deterministic forensic flags)
    normalized_vetoes = _normalize_vetoes(veto_list, deterministic_forensic_flags)
    surviving_proposals: list[RawModelProposal] = []
    for prop in atomic_proposals:
        matched_hard: list[_NormalizedVeto] = []
        matched_soft: list[_NormalizedVeto] = []
        for veto in normalized_vetoes:
            if _veto_matches_proposal(veto, prop):
                if _should_hard_veto(veto, prop):
                    matched_hard.append(veto)
                else:
                    matched_soft.append(veto)

        if matched_hard:
            primary_veto = sorted(
                matched_hard,
                key=lambda v: ("CRITICAL", "MAJOR", "MINOR").index(v.severity),
            )[0]
            veto_reason = (
                f"HARD_VETO [{primary_veto.source} | {primary_veto.trap_category} | {primary_veto.severity}]: "
                f"{primary_veto.reason}"
            )
            vetoed_proposals.append(
                {
                    "proposal_id": prop.proposal_id,
                    "title": prop.title,
                    "entity_name": prop.entity_name,
                    "proposing_family": prop.proposing_family.value,
                    "veto_source": primary_veto.source,
                    "trap_category": primary_veto.trap_category,
                    "severity": primary_veto.severity,
                    "reason": primary_veto.reason,
                }
            )
            ruled_out.append(
                {
                    "candidate": prop.entity_name or prop.title,
                    "reason": veto_reason,
                    "veto_source": primary_veto.source,
                    "trap_category": primary_veto.trap_category,
                    "proposing_family": prop.proposing_family.value,
                }
            )
            if mistake_ledger is not None and primary_veto.severity == "CRITICAL":
                safe_adapter = prop.adapter if prop.adapter in _VALID_MISTAKE_ADAPTERS else "deterministic_code"
                tax_code: Literal[
                    "TRIAL_EXCLUSION_MISS",
                    "PK_UNBOUND_OVERCLAIM",
                    "CNS_EFFLUX_MISS",
                    "IN_VITRO_AS_CLINICAL",
                    "UPSTREAM_ARTIFACT_TRUSTED",
                ] = "UPSTREAM_ARTIFACT_TRUSTED"
                if "TRIAL" in primary_veto.trap_category or "ACRONYM" in primary_veto.trap_category:
                    tax_code = "TRIAL_EXCLUSION_MISS"
                elif "PK" in primary_veto.trap_category:
                    tax_code = "PK_UNBOUND_OVERCLAIM"
                elif "EFFLUX" in primary_veto.trap_category:
                    tax_code = "CNS_EFFLUX_MISS"
                elif "IN_VITRO" in primary_veto.trap_category:
                    tax_code = "IN_VITRO_AS_CLINICAL"
                mistake_ledger.record(
                    {
                        "event_id": f"veto_{uuid.uuid4().hex[:12]}",
                        "case_id": case_id,
                        "stage": "STAGE4_RECONCILER",
                        "model_family": prop.proposing_family.value,
                        "model_slug": prop.model_slug or prop.proposing_family.value,
                        "adapter": safe_adapter,
                        "turn": 1,
                        "detector": "STAGE6A_PREFLIGHT",
                        "taxonomy_code": tax_code,
                        "severity": "MAJOR",
                        "rescued_by_harness": True,
                        "verifier_reason": veto_reason,
                        "bad_output_excerpt": f"{prop.title}: {prop.summary}"[:1000],
                    }
                )
            continue

        if matched_soft:
            notes = [f"[{v.source}/{v.trap_category}] {v.reason}" for v in matched_soft]
            updated_caveat = f"{prop.caveat_number_one} | Forensic note: {' ; '.join(notes)}"
            prop = prop.model_copy(update={"caveat_number_one": updated_caveat})
            for v in matched_soft:
                veto_corrections.append(
                    {
                        "proposal_id": prop.proposal_id,
                        "title": prop.title,
                        "veto_source": v.source,
                        "trap_category": v.trap_category,
                        "severity": v.severity,
                        "reason": v.reason,
                    }
                )

        surviving_proposals.append(prop)

    # Pass 5: Cross-lane Union-Not-Intersection deduplication by canonical clinical action key
    grouped: dict[str, list[RawModelProposal]] = {}
    for prop in surviving_proposals:
        action_key = canonicalize_action_dedup_key(prop)
        grouped.setdefault(action_key, []).append(prop)
    grouped = _collapse_near_duplicate_groups(grouped)

    hypotheses: list[FrontierHypothesis] = []
    disagreement_map: list[dict[str, object]] = []

    entity_groups: dict[str, list[RawModelProposal]] = {}
    for action_key, group in grouped.items():
        base_key = action_key.removeprefix("stay_the_course:")
        entity_groups.setdefault(base_key, []).extend(group)

    for idx, (action_key, group) in enumerate(sorted(grouped.items()), start=1):
        # Deterministic ordering of unique proposing model families
        unique_families: list[ModelFamily] = sorted(
            {p.proposing_family for p in group},
            key=lambda f: f.value,
        )
        base_key = action_key.removeprefix("stay_the_course:")
        conflict = _stances_conflict(group) or _stances_conflict(entity_groups.get(base_key, group))
        consensus_status: Literal[
            "CONSENSUS_MULTI_FAMILY", "SINGLE_FAMILY_DIVERGENT", "CONFLICTING_INTERPRETATION"
        ]
        if conflict:
            consensus_status = "CONFLICTING_INTERPRETATION"
        elif len(unique_families) >= 2:
            consensus_status = "CONSENSUS_MULTI_FAMILY"
        else:
            consensus_status = "SINGLE_FAMILY_DIVERGENT"

        # Choose the richest clinical-lane proposal as primary representative
        ranked_group = sorted(group, key=_proposal_richness_score, reverse=True)
        primary = ranked_group[0]
        non_frontier = [p for p in group if p.lane != "LANE3_MECHANISTIC_N_OF_1"]
        tier_pool = non_frontier if non_frontier else group
        epistemic_tier = max(
            (p.epistemic_tier for p in tier_pool),
            key=lambda t: (
                "TIER_1_CLINICAL_RECORD",
                "TIER_2_RAW_SEQUENCING",
                "TIER_3_RESEARCH_PIPELINE",
                "TIER_4_IN_SILICO",
            ).index(t.value),
        )
        if epistemic_tier.value in {"TIER_3_RESEARCH_PIPELINE", "TIER_4_IN_SILICO"}:
            target_channel: Literal["CHANNEL_A_CLINICAL", "CHANNEL_B_FRONTIER_QUARANTINE"] = (
                "CHANNEL_B_FRONTIER_QUARANTINE"
            )
        elif action_key.startswith("action:hla_") and any(
            p.target_channel == "CHANNEL_B_FRONTIER_QUARANTINE"
            or p.epistemic_tier in {EpistemicTier.TIER_3_RESEARCH_PIPELINE, EpistemicTier.TIER_4_IN_SILICO}
            or p.access_tier.value == "T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER"
            for p in group
        ):
            # Quarantine frontier TCR-T/cell-therapy HLA pre-screening strictly in Channel B
            target_channel = "CHANNEL_B_FRONTIER_QUARANTINE"
            if epistemic_tier in {EpistemicTier.TIER_1_CLINICAL_RECORD, EpistemicTier.TIER_2_RAW_SEQUENCING}:
                epistemic_tier = EpistemicTier.TIER_3_RESEARCH_PIPELINE
        else:
            target_channel = (
                "CHANNEL_B_FRONTIER_QUARANTINE"
                if any(p.target_channel == "CHANNEL_B_FRONTIER_QUARANTINE" for p in tier_pool)
                else "CHANNEL_A_CLINICAL"
            )

        merged_refs = _merge_sentence_refs(ranked_group)
        group_tainted_by_untrusted = _has_third_party_comment_ref(ranked_group)
        merged_ev_ids = _merge_evidence_ids(ranked_group)
        day1_plan = next((p.day1_falsification for p in ranked_group if p.day1_falsification is not None), None)
        distinguishing_tests = sorted(
            {p.distinguishing_test for p in group if p.distinguishing_test}
        )
        unique_caveats = list(dict.fromkeys(p.caveat_number_one.strip() for p in ranked_group if p.caveat_number_one and p.caveat_number_one.strip()))
        caveat = unique_caveats[0] if unique_caveats else primary.caveat_number_one

        # Keep the richest summary per proposing family (max 1 per family) to avoid N-lane verbose repetition
        best_by_family: dict[ModelFamily, RawModelProposal] = {}
        for p in ranked_group:
            if p.proposing_family not in best_by_family:
                best_by_family[p.proposing_family] = p
        if len(best_by_family) == 1:
            summary = next(iter(best_by_family.values())).summary
        else:
            summary = " | ".join(
                f"[{fam.value}] {best_by_family[fam].summary}"
                for fam in unique_families
                if fam in best_by_family
            )
        # Preserve any verified PMIDs/NCTs/DOIs from merged cross-lane siblings not already in summary
        missing_cites = [
            ev
            for ev in merged_ev_ids
            if ev.upper() not in summary.upper()
            and ev.upper() not in primary.title.upper()
            and (ev.upper().startswith(("PMID:", "DOI:")) or bool(_NCT_RE.fullmatch(ev)))
        ]
        if missing_cites:
            summary = f"{summary.rstrip()} Grounded citations: {', '.join(missing_cites[:8])}."

        slug_part = re.sub(r"[^A-Za-z0-9]+", "_", action_key).strip("_")[:24].upper()
        hyp_id = f"HYP_{idx:03d}_{slug_part}"
        merged_lanes = sorted({p.lane for p in group})
        resolved_lane = primary.lane

        # Guard cross-lane merges so a valid LANE1 (TIER_2, day1=None) + LANE4 (TIER_1, day1=None)
        # merge preserves LANE1 exemption instead of tripping FrontierHypothesis Day-1 validation.
        if (
            day1_plan is None
            and resolved_lane != "LANE1_SOC_AUDIT"
            and epistemic_tier == EpistemicTier.TIER_2_RAW_SEQUENCING
            and target_channel == "CHANNEL_A_CLINICAL"
        ):
            if any(p.lane == "LANE1_SOC_AUDIT" for p in group):
                resolved_lane = "LANE1_SOC_AUDIT"
            elif primary.epistemic_tier == EpistemicTier.TIER_1_CLINICAL_RECORD:
                epistemic_tier = EpistemicTier.TIER_1_CLINICAL_RECORD

        if (
            primary.evidence_stratum == EvidenceStratum.E2_PRIOR_NEGATIVE_TRIAL
            and target_channel == "CHANNEL_A_CLINICAL"
            and resolved_lane != "LANE1_SOC_AUDIT"
        ):
            if any(p.lane == "LANE1_SOC_AUDIT" for p in group):
                resolved_lane = "LANE1_SOC_AUDIT"
            else:
                target_channel = "CHANNEL_B_FRONTIER_QUARANTINE"

        is_active_therapy_qa = resolved_lane == "LANE1_SOC_AUDIT" and bool(
            re.search(
                r"\b(?:gmp\b|certificate\s+of\s+analysis|\bcoa\b|lot[- ]specific|already[- ]administered|administered\s+through|currently\s+receiving|active\s+therapy|ongoing\s+therapy|cutan\w*\s+hypersensitiv\w*|vaccine\s+dose)\b",
                f"{primary.title} {summary}",
                re.IGNORECASE,
            )
        )
        if target_channel == "CHANNEL_A_CLINICAL" and (
            primary.evidence_stratum == EvidenceStratum.E3_NOVEL_MECHANISTIC_FRONTIER
            or (
                primary.access_tier.value == "T4_EXPANDED_ACCESS_OR_N_OF_1_FRONTIER"
                and not is_active_therapy_qa
            )
        ):
            target_channel = "CHANNEL_B_FRONTIER_QUARANTINE"

        try:
            hyp = FrontierHypothesis(
                hypothesis_id=hyp_id,
                lane=resolved_lane,
                title=primary.title,
                summary=summary,
                epistemic_tier=epistemic_tier,
                access_tier=primary.access_tier,
                evidence_stratum=primary.evidence_stratum,
                target_channel=target_channel,
                proposing_model_families=unique_families,
                consensus_status=consensus_status,
                day1_falsification=day1_plan,
                caveat_number_one=caveat or primary.caveat_number_one,
                sentence_refs=merged_refs,
                active_therapy_safety_audit=is_active_therapy_qa,
                tainted_by_untrusted_comment=group_tainted_by_untrusted,
            )
            hypotheses.append(hyp)
        except Exception as exc:
            ruled_out.append(
                {
                    "candidate": action_key,
                    "reason": f"RECONCILER_VALIDATION_REJECT: {exc}",
                }
            )
            continue

        disagreement_map.append(
            {
                "hypothesis_id": hyp_id,
                "lane": resolved_lane,
                "merged_lanes": merged_lanes,
                "merged_proposal_count": len(group),
                "canonical_entity": action_key,
                "consensus_status": consensus_status,
                "proposing_model_families": [f.value for f in unique_families],
                "stances_by_family": {
                    fam.value: (best_by_family[fam].stance or "propose")
                    for fam in unique_families
                    if fam in best_by_family
                },
                "distinguishing_diagnostic_tests": distinguishing_tests,
                "evidence_ids": merged_ev_ids,
                "target_channel": target_channel,
                "tainted_by_untrusted_comment": group_tainted_by_untrusted,
            }
        )

    return ReconciliationResult(
        hypotheses=hypotheses,
        disagreement_map=disagreement_map,
        ruled_out=_normalize_and_deduplicate_ruled_out(ruled_out),
        rejected_prompt_injections=rejected_injections,
        filtered_defensive_memos=filtered_defensive_memos,
        vetoed_proposals=vetoed_proposals,
        veto_corrections=veto_corrections,
        split_proposals_audit=split_proposals_audit,
        zero_survivor_honesty=(len(hypotheses) == 0),
    )
