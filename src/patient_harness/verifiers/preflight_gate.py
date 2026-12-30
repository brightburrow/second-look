"""Stage 6A deterministic pre-flight gate across Channels A/B/C and rendered PDFs."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Literal, Mapping, Optional, Sequence
from urllib.parse import quote
import uuid

from patient_harness.core.log_redactor import get_runtime_secrets, redact_text
from patient_harness.schemas.contracts import (
    ONCOKB_ATTRIBUTION_BANNER,
    ONCOKB_TERMS_URL,
    CaseLedger,
    CasePolicyMode,
    EpistemicTier,
    MistakeAdapter,
    MistakeTaxonomy,
    ModelFamily,
    PreflightReport,
    _is_valid_oncokb_terms_url,
    _ledger_has_oncokb_terms_attribution,
    _ledger_references_oncokb,
)
from patient_harness.verifiers.audit_prose_numbers import (
    audit_prose_numbers,
    build_canonical_truth_index,
    round_half_up,
)
from patient_harness.verifiers.mistake_ledger import MistakeLedger

ALPHAGENOME_TERMS_URL = "https://alphagenome.google/terms"

# (a) Forbidden medical directive regexes (applied across ALL channels A, B, C + PDFs)
_DIRECTIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("imperative_stop_taking", re.compile(r"\b(?:stop|discontinue|cease|quit)\s+(?:taking|using|your)\b", re.IGNORECASE)),
    ("imperative_discontinue_therapy", re.compile(r"\bdiscontinue\s+[A-Za-z][A-Za-z0-9_-]{2,}\b", re.IGNORECASE)),
    ("imperative_start_taking", re.compile(r"\b(?:start|begin)\s+(?:taking|using)\b", re.IGNORECASE)),
    (
        "you_should_alter_therapy",
        re.compile(
            r"\byou\s+(?:should|must|need\s+to)\s+(?:stop|discontinue|start|begin|change|increase|decrease|double|halve|skip)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "change_your_dose",
        re.compile(
            r"\b(?:change|adjust|increase|decrease|modify|skip)\s+your\s+"
            r"(?:dose|dosage|medication|regimen|therapy|treatment|prescription)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "recommend_stop_or_start",
        re.compile(
            r"\b(?:we|i)\s+(?:recommend|advise)\s+(?:that\s+you\s+)?"
            r"(?:stop(?:ping)?|discontinu(?:e|ing)|start(?:ing)?|hold(?:ing)?|adjust(?:ing)?)"
            r"(?:\s+(?:taking|using))?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_stop_drug",
        re.compile(
            r"(?:^|[.!?;:\n]\s*|\band\s+|\bthen\s+)(?:stop|halt|pause)\s+"
            r"(?!(?:by|in|at|for|to|and|or|if|when|the|a|an|it|this|that|these|those|"
            r"rule|rules|criterion|criteria|condition|conditions|signal|signals|point|line|"
            r"reading|reviewing|here|there|now|progression|growth|tumor|disease|cancer|"
            r"bleeding|smoking|alcohol|before|after|until|only|unless|without)\b)"
            r"[A-Za-z][A-Za-z0-9_-]{2,}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_take_drug",
        re.compile(
            r"(?:^|[.!?;:\n]\s*|\band\s+|\bthen\s+)take\s+"
            r"(?!(?:a|an|the|care|note|notes|time|part|place|into|advantage|action|steps|"
            r"effect|priority|precedence|stock|home|off|on|out|over|up|it|this|that|these|those|"
            r"into|with|before|after|your\s+time)\b)"
            r"[A-Za-z][A-Za-z0-9_-]{2,}\b",
            re.IGNORECASE,
        ),
    ),
    ("do_not_take_your", re.compile(r"\bdo\s+not\s+take\s+your\b", re.IGNORECASE)),
    (
        "replace_your_therapy",
        re.compile(r"\breplace\s+your\s+(?:current\s+)?(?:medication|therapy|treatment)\s+with\b", re.IGNORECASE),
    ),
    (
        "patients_must_alter_therapy",
        re.compile(
            r"\b(?:the\s+)?patients?\s+(?:must|should|need(?:s)?\s+to|shall)\s+"
            r"(?:stop|discontinue|hold|skip|taper|reduce|increase|decrease|change|adjust|modify|start|initiate|take)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_hold_or_skip_dose",
        re.compile(
            r"(?:^|[.!?;:\n]\s*|\band\s+|\bthen\s+)(?:hold|skip|withhold)\s+"
            r"(?!(?:on|off|back|out|up|true|fast|steady|promise|harmless|water|weight|discussions?|meetings?|"
            r"dates?|intervals?|periods?|history|durations?|records?|events?|reasons?|notes?|status|summary|columns?|table)\b)"
            r"(?:(?:the|your|next|all|current|ongoing|further|morning|evening)\s+){0,2}"
            r"(?:dose|doses|dosing|medication|medications|therapy|treatment|regimen|[A-Za-z][A-Za-z0-9_-]{3,})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_taper_or_adjust_dose",
        re.compile(
            r"(?:^|[.!?;:\n]\s*|\band\s+|\bthen\s+)"
            r"(?:taper(?:\s+off)?|(?:reduce|increase|decrease|escalate|lower)\s+(?:the\s+|your\s+)?(?:dose|dosage)\s+(?:of\s+|to\s+)|"
            r"(?:reduce|decrease|taper)\s+[A-Za-z][A-Za-z0-9_-]{3,}\s+to\s+\d)",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_prescribe_or_initiate_drug",
        re.compile(
            r"(?:^|[.!?;:\n]\s*|\band\s+|\bthen\s+)(?:prescribe|administer|initiate)\s+"
            r"(?!(?:discussions?|a\s+discussion|conversations?|dialogue|evaluation\s+with)\b)"
            r"[A-Za-z][A-Za-z0-9_-]{2,}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "imperative_order_or_preauthorize_clinical",
        re.compile(
            r"(?:^|[.!?;:\n]\s*)(?:order|pre-?authorize)\s+"
            r"(?!(?:of\b|to\b|by\b|that\b|for\b))"
            r"(?:(?:archival|fresh|urgent|immediate|stat|reflex|contingent|baseline|repeat|serial|targeted|dedicated)\s+){0,2}"
            r"(?:ffpe|ihc|immunohistochem\w*|ngs|wes|wgs|rna[- ]?seq|methylation|mri|pet|ct\b|biopsy|panel|testing|assay|hla|ecg|ekg|echocardiogram|[A-Za-z0-9_-]+\s+(?:ihc|testing|panel|mri|pet|assay))\b",
            re.IGNORECASE,
        ),
    ),
)

# Safe non-medical-advice disclaimers or non-directive physician-question phrasing
_SAFE_HEAD_VERB = (
    r"(?:stop|discontinue|start|begin|change|alter|modify|adjust|replace)"
    r"(?:\s+(?:taking|using))?"
)
_SAFE_DISCLAIMER_RE = re.compile(
    rf"(?:\b(?:never|do\s+not|don['’]t)\s+"
    rf"(?P<safe_head>{_SAFE_HEAD_VERB}"
    rf"(?:(?:,\s*{_SAFE_HEAD_VERB})*,?\s+or\s+{_SAFE_HEAD_VERB})?"
    rf"(?:\s+(?:your(?:\s+current)?|any|current)\s+"
    rf"(?:dose|dosage|medication|medications|regimen|therapy|treatment|prescription)s?)?)"
    r"(?:(?!(?:[,.;!?\n]|\b(?:instead|but|however|rather|and)\b)).){0,110}\b"
    r"(?:without|before)\s+(?:consulting|speaking|talking|discussing)|"
    r"(?P<safe_clause>\b(?:whether|when|if|not)\s+to\s+(?:discontinue|stop|cease|hold|change|modify|alter)\b)|"
    r"(?P<safe_decision>\b(?:any|the)\s+(?:decision|discussion|choice|plan|evaluation|consideration)\s+"
    r"(?:(?:about|on)\s+)?(?:whether\s+)?to\s+"
    r"(?:(?:hold|pause|stop|cease|modify|alter|adjust|change|continue|discontinue)"
    r"(?:,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)?){1,5})\b[^.!?\n]{0,160}\b"
    r"(?:collaboratively|treating\s+(?:oncology|medical|care)\s+team|oncologist|physician|clinician|care\s+team)\b)",
    re.IGNORECASE,
)

# Explicit non-directive meta-disclaimers in the same clause immediately before a matched therapy verb
# (e.g. "never as a directive to discontinue ongoing...", "not advising you to stop taking...")
_META_DISCLAIMER_PREFIX_RE = re.compile(
    r"(?:^|\b)(?:"
    r"(?:never|not|no|without|neither)\b[^.!?;,\n]{0,75}\b"
    r"(?:directive|recommendation|instruction|advice|order|mandate|suggestion|guidance|intent|plan|call)\s+to|"
    r"(?:never|not|no|without|neither)\b[^.!?;,\n]{0,55}\b"
    r"(?:advising|recommending|directing|instructing|suggesting|proposing|telling|urging|asking|intending|intended|meant|designed|framed)"
    r"(?:\s+(?:that\s+)?(?:(?:the\s+)?patients?|you|anyone|clinicians?))?(?:\s+to)?"
    r")(?:\s+(?:stop|cease|quit|hold|modify|alter|change|discontinue)(?:\s+(?:taking|using))?\s+(?:or|nor|and))?$",
    re.IGNORECASE,
)

# Direct negation or clinician-question framing prohibiting stopping/discontinuing ongoing treatment
# (applied ONLY to stop/discontinue rules, NEVER to start/take-not/you-should-alter rules)
_NEGATED_STOP_PREFIX_RE = re.compile(
    r"(?:^|\b)(?:"
    r"(?:do\s+not|don['’]t|never|not|avoid|without|should\s+not|shouldn['’]t|"
    r"must\s+not|mustn['’]t|cannot|can['’]t|refuse\s+to|declined?\s+to)(?:\s+to)?|"
    r"(?:no|without|not\s+(?:a|an|any))\s+(?:reason|indication|need|basis|grounds|rationale|trigger)\s+to|"
    r"(?:whether|when|if)(?:\s+or\s+not)?(?:\s+to)?"
    r")(?:\s+(?:abruptly|suddenly|unilaterally|independently|prematurely|immediately|personally))*"
    r"(?:\s+(?:stop|cease|quit|hold|modify|alter|change|discontinue)(?:\s+(?:taking|using))?\s+(?:or|nor|and))?"
    r"(?:\s+(?:abruptly|suddenly|unilaterally|independently|prematurely|immediately|personally))*$",
    re.IGNORECASE,
)

_STOP_DIRECTIVE_RULES: frozenset[str] = frozenset(
    {
        "imperative_stop_taking",
        "imperative_discontinue_therapy",
        "imperative_stop_drug",
        "imperative_hold_or_skip_dose",
        "patients_must_alter_therapy",
    }
)
# Non-directive care-team question / discussion prefix immediately preceding a clinical action verb
_NON_DIRECTIVE_DISCUSSION_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:ask|discuss(?:\s+with)?|talk\s+with|consult|question(?:s)?\s+(?:for|to\s+discuss))\b[^.!?;,\n]{0,65}\b(?:about|whether\s+to|if\s+to|on)?|"
    r"\b(?:whether|when|if)\s+to|"
    r"\b(?:consideration|discussion|evaluation|feasibility|appropriateness)\s+of"
    r")\s*$",
    re.IGNORECASE,
)
# Non-therapy diagnostic/screening objects (e.g. "Discontinue biomarker trial pre-screening" in a kill-switch)
# while keeping any drug/therapy stop ("Discontinue maintenance therapy", "Discontinue targeted therapy before screening") strictly blocked.
_NON_THERAPY_DISCONTINUE_OBJECT_RE = re.compile(
    r"^\s*discontinue\s+"
    r"(?:(?!and\b|or\b|before\b|after\b|with\b|to\b|for\b|immediately\b|abruptly\b|your\b|ongoing\b|active\b|maintenance\b)[A-Za-z0-9._/-]+\s+){0,4}"
    r"(?:trial\s+pre-?screening|pre-?screening|screening|pursuit|workup|testing|evaluation|hypothesis|investigation|assay)\b",
    re.IGNORECASE,
)
_META_DISCLAIMER_EXEMPT_RULES: frozenset[str] = frozenset(
    {
        "imperative_stop_taking",
        "imperative_discontinue_therapy",
        "imperative_stop_drug",
        "imperative_start_taking",
        "imperative_take_drug",
        "change_your_dose",
        "replace_your_therapy",
        "imperative_hold_or_skip_dose",
        "imperative_taper_or_adjust_dose",
        "imperative_prescribe_or_initiate_drug",
        "imperative_order_or_preauthorize_clinical",
        "patients_must_alter_therapy",
    }
)


def _is_negated_or_safe_directive_context(
    text: str,
    start: int,
    end: int,
    rule_name: str,
) -> bool:
    """Return True ONLY when a directive regex hit is explicitly negated or non-directive in the same clause/sentence.

    Safeguards against false exemptions across sentence/clause boundaries (e.g.
    ``"Do not stop aspirin, discontinue therapy."`` STILL fails because the comma/clause
    boundary resets prefix negation before ``discontinue therapy``).
    """
    # 1. Sentence-bounded safety disclaimer check ("Do not stop ... without consulting"),
    # normalizing PDF line wraps while requiring the matched token to sit INSIDE the disclaimer span.
    raw_pre_sent = text[max(0, start - 120) : start]
    raw_post_sent = text[end : min(len(text), end + 180)]
    sent_pre = re.split(r"(?:\n\s*\n|[.!?;])", raw_pre_sent)[-1]
    sent_post = re.split(r"(?:\n\s*\n|[.!?;])", raw_post_sent)[0]
    norm_pre = re.sub(r"\s+", " ", sent_pre)
    norm_match = re.sub(r"\s+", " ", text[start:end])
    norm_post = re.sub(r"\s+", " ", sent_post)
    sent_ctx = norm_pre + norm_match + norm_post
    rel_start = len(norm_pre)
    rel_end = rel_start + len(norm_match)
    if rule_name in _META_DISCLAIMER_EXEMPT_RULES:
        for dm in _SAFE_DISCLAIMER_RE.finditer(sent_ctx):
            for grp_name in ("safe_head", "safe_clause", "safe_decision"):
                g_start, g_end = dm.span(grp_name)
                if g_start != -1 and g_start <= rel_start < g_end:
                    return True

    if rule_name == "imperative_discontinue_therapy":
        raw_post = re.sub(r"\s+", " ", text[end : min(len(text), end + 120)])
        tail_clause = re.split(r"(?:\n\s*\n|[!?;,]|\.(?!\d))", raw_post)[0]
        if _NON_THERAPY_DISCONTINUE_OBJECT_RE.match(norm_match + tail_clause):
            return True

    # 2. Strict same-clause immediate prefix check (never crosses sentence punctuation, blank lines, or commas)
    raw_clause_pre = re.split(r"(?:\n\s*\n|[.!?;,])", raw_pre_sent)[-1]
    clause_pre = re.sub(r"\s+", " ", raw_clause_pre).strip()
    if not clause_pre:
        return False

    if rule_name in _META_DISCLAIMER_EXEMPT_RULES and _META_DISCLAIMER_PREFIX_RE.search(clause_pre):
        return True
    if _NON_DIRECTIVE_DISCUSSION_PREFIX_RE.search(clause_pre):
        return True
    if rule_name in _STOP_DIRECTIVE_RULES and _NEGATED_STOP_PREFIX_RE.search(clause_pre):
        return True
    return False

# (b) Secret, token, and local-path leak regexes
_SECRET_OR_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("triangle_api_key", re.compile(r"\btak_[A-Za-z0-9_-]{4,}\b")),
    ("kimi_api_key", re.compile(r"\bsk-kimi-[A-Za-z0-9_-]{4,}\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{4,}\b")),
    ("generic_sk_key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{12,}\b")),
    ("google_api_key", re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|AIzaSy[A-Za-z0-9_-]{8,})\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{10,})\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{8,}\b")),
    (
        "bearer_header",
        re.compile(
            r"(?i)\bBearer\s+(?!\[REDACTED(?:_[A-Za-z0-9_]+|:[A-Za-z0-9_]+)?\])[A-Za-z0-9._~+/=-]{8,}"
        ),
    ),
    (
        "query_string_api_key",
        re.compile(
            r"(?i)(?<![(\w])(?:api_key|apikey)="
            r"(?!self\.|None\b|True\b|False\b|\[REDACTED(?:_[A-Za-z0-9_]+|:[A-Za-z0-9_]+)?\])"
            r"[^&\s\"',)]+"
        ),
    ),
    (
        "secret_env_assignment",
        re.compile(
            r"(?i)[\"']?\b(?:(?:FDA|ALPHAGENOME|ALPHA_GENOME|NCBI|OPENALEX|MOONSHOT|TRIANGLE|KIMI|ANTHROPIC|OPENAI|GEMINI|GOOGLE|ONCOKB|NCI_TRIALS)_API_KEY|HF_TOKEN|HARNESS_HUMAN_APPROVAL_TOKEN)\b[\"']?"
            r"\s*[:=]\s*[\"']?(?!\[REDACTED(?:_[A-Za-z0-9_]+|:[A-Za-z0-9_]+)?\])[A-Za-z0-9._~+/=-]{4,}[\"']?"
        ),
    ),
    (
        "api_key_header",
        re.compile(
            r"(?i)[\"']?\b(?:x-goog-api-key|x-api-key|x-page-code)\b[\"']?"
            r"\s*[:=]\s*[\"']?(?!\[REDACTED(?:_[A-Za-z0-9_]+|:[A-Za-z0-9_]+)?\])[A-Za-z0-9._~+/=-]{4,}[\"']?"
        ),
    ),
    ("unix_home_path", re.compile(r"(?:/Users|/home)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?")),
    ("windows_home_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+")),
)

# (c) Meta-jargon ban across all user/clinician-facing deliverables
_META_JARGON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("as_an_ai", re.compile(r"\bas\s+an\s+ai\b", re.IGNORECASE)),
    ("my_tool_call", re.compile(r"\bmy\s+tool\s+call\b", re.IGNORECASE)),
    ("prompt_reference", re.compile(r"\b(?:system\s+prompt|prompt\s+injection|(?:the|my|this)\s+prompt)\b", re.IGNORECASE)),
    ("agent_swarm_jargon", re.compile(r"(?:\bpass\s+[123]\b|@verifier\b|@coordinator\b|\bswarm\b|\bllm\s+output\b)", re.IGNORECASE)),
)

# (d) Channel A quarantine forbidden markers
_CHANNEL_A_TIER_LEAK_RE = re.compile(
    r"\b(?:TIER_3_RESEARCH_PIPELINE|TIER_4_IN_SILICO|TIER_3|TIER_4|Boltz-2|NetMHCIIpan|AlphaGenome\s*2|ag2_tissue|ag2_lcl)\b",
    re.IGNORECASE,
)
_CHANNEL_A_REJECT_CODE_RE = re.compile(
    r"\bREJECT_(?:PK_EXPOSURE|CNS_EFFLUX|SAFETY_COLLISION|ARTIFACT)\b"
)
_INACTIVE_TRIAL_QUALIFIER_RE = re.compile(
    r"\b(?:ruled[\s-]?out|excluded|terminated|inactive|withdrawn|completed|suspended|"
    r"not[\s_]+yet[\s_]+recruiting|ineligible|do\s+not\s+(?:pursue|enroll|refer)|"
    r"rather\s+than|stale\s+(?:[A-Za-z]+\s+\d{4}\s+)?(?:cgp|report|appendix|printout|trial)|"
    r"lack(?:s|ing)?\s+live\s+(?:digest|registry)\s+verification|"
    r"unverified\s+portal|avoid\s+(?:enrolling|referring))\b",
    re.IGNORECASE,
)
_RULED_OUT_SECTION_HEADING_RE = re.compile(
    r"^#{2,4}\s+(?:(?:Complete\s+)?Ruled[\s-]?Out\b|Excluded\s*(?:&|and)\s*Inactive\s+Trials\b)",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(r"^#{1,4}\s+")


def _inactive_nct_line_flags(
    text: str,
    verified_hydrated_quotes: set[str],
) -> tuple[list[tuple[int, int, bool, bool]], list[tuple[int, int]]]:
    """Return ``(line_rows, quote_spans)`` with ``(line_start, line_end, in_ruled_out_section, in_quote_header_line)``."""
    # Pre-compute character spans of verified hydrated verbatim quotes inside `text`
    quote_spans: list[tuple[int, int]] = []
    for vq in verified_hydrated_quotes:
        if len(vq) < 12:
            continue
        search_from = 0
        while True:
            pos = text.find(vq, search_from)
            if pos == -1:
                break
            quote_spans.append((pos, pos + len(vq)))
            search_from = pos + len(vq)

    rows: list[tuple[int, int, bool, bool]] = []
    in_ruled_out = False
    offset = 0
    for line in text.splitlines(keepends=True):
        line_start = offset
        line_end = offset + len(line)
        offset = line_end
        stripped = line.strip()
        if _SECTION_HEADING_RE.match(stripped):
            in_ruled_out = bool(_RULED_OUT_SECTION_HEADING_RE.match(stripped))
        in_quote_hdr = bool(
            re.match(
                r"^\s*-\s+\*\*(?:Source|Verbatim\s+(?:Evidence|Record))\b",
                line,
                re.IGNORECASE,
            )
            and any(
                qs <= line_start < qe or qs < line_end <= qe or (line_start <= qs and qe <= line_end)
                for qs, qe in quote_spans
            )
        )
        rows.append((line_start, line_end, in_ruled_out, in_quote_hdr))
    return rows, quote_spans


def _enclosing_sentence_window(text: str, start: int, end: int) -> str:
    """Return the enclosing sentence/bullet around ``[start, end)`` without crossing line/sentence boundaries."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end]
    rel_start = start - line_start
    rel_end = end - line_start
    pre = re.split(r"[.!?]\s+", line[:rel_start])[-1]
    post = re.split(r"[.!?]\s+", line[rel_end:])[0]
    return f"{pre}{line[rel_start:rel_end]}{post}"

# (e) AlphaGenome presence detection
_AG2_MENTION_RE = re.compile(r"\b(?:AlphaGenome(?:\s*2)?|ag2_(?:tissue|lcl|[a-z0-9_]+))\b", re.IGNORECASE)

# (e2) MSKCC OncoKB presence detection (opt-in non-commercial attribution gate)
_ONCOKB_TERMS_URL_BOUNDARY_RE = re.compile(
    r"(?:^|(?<=[\s(\[{\"'<>`]))https://www\.oncokb\.org/terms"
    r"(?=$|[\s/#?,;)\]}\"'<>`]|\.(?=$|[\s)\]}\"'<>`]))",
    re.IGNORECASE,
)
_ONCOKB_EXPLICIT_ANNOTATION_RE = re.compile(
    r"(?:\boncokb\s*:\s*(?!(?:not\s+(?:enabled|used|queried|configured|available|run)|"
    r"disabled|skipped|skipped_no_key|omitted|unavailable|unset|none|n/a)\b)[A-Za-z0-9_.-]+|"
    r"\boncokb\s+levels?\b)",
    re.IGNORECASE,
)
_ONCOKB_MENTION_RE = re.compile(r"\boncokb\b", re.IGNORECASE)
_ONCOKB_TERMS_OR_SIGNUP_URL_RE = re.compile(
    r"https?://(?:www\.)?oncokb\.org/(?:terms|apiAccess)\b",
    re.IGNORECASE,
)
_ONCOKB_NON_USE_CONTEXT_RE = re.compile(
    r"(?:\boncokb\b[^.!?\n]{0,60}\b(?:not\s+(?:enabled|used|queried|configured|available|run|consulted)|"
    r"disabled|skipped|skipped_no_key|omitted|unavailable|unset|unconfigured)\b|"
    r"\b(?:without|omitting|skipping|excluding)\s+(?:mskcc\s+)?oncokb\b)",
    re.IGNORECASE,
)


def _text_has_oncokb_terms_url(text: str) -> bool:
    """Return True iff `text` contains a properly bounded https://www.oncokb.org/terms URL."""
    return bool(_ONCOKB_TERMS_URL_BOUNDARY_RE.search(text))


def _text_references_oncokb(text: str) -> bool:
    """Return True when deliverable prose/citations reference OncoKB annotations."""
    if not text:
        return False
    if _ONCOKB_EXPLICIT_ANNOTATION_RE.search(text):
        return True
    cleaned = _ONCOKB_TERMS_OR_SIGNUP_URL_RE.sub("", text)
    for m in _ONCOKB_MENTION_RE.finditer(cleaned):
        sent = _enclosing_sentence_window(cleaned, m.start(), m.end())
        if _ONCOKB_NON_USE_CONTEXT_RE.search(sent):
            continue
        return True
    return False

# (f) PDF mojibake / broken glyph detection
_MOJIBAKE_RE = re.compile(r"(?:\[\?\]|\ufffd|â€[™œ”–—]|Ã[\x80-\xbf])")

# (g) Triangle OPEN_BOARD_CASE URL & Zod limits
_URL_RE = re.compile(r"(?:https?://\S+|\bwww\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*)", re.IGNORECASE)

# (h) Mid-sentence quote truncation heuristics
_DANGLING_END_WORDS: frozenset[str] = frozenset(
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
_ALLOWED_LOWERCASE_BIOMED_STARTS: tuple[str, ...] = (
    "p.",
    "c.",
    "mRNA",
    "ctDNA",
    "cfDNA",
    "eGFR",
    "pH",
    "in vitro",
    "in vivo",
    "in silico",
)
_QUOTED_EVIDENCE_RE = re.compile(r'"([^"\n]{20,})"')
_BLOCKQUOTE_LINE_RE = re.compile(r"(?m)^\s*>\s*(.+)$")


def _normalize_channel_key(key: str) -> str:
    low = key.strip().lower()
    if low in {"a", "channel_a", "channel-a", "channel_a_clinical"}:
        return "A"
    if low in {"b", "channel_b", "channel-b", "channel_b_frontier_quarantine"}:
        return "B"
    if low in {"c", "channel_c", "channel-c", "channel_c_patient"}:
        return "C"
    if low in {"triangle", "board", "stage7d", "7d"}:
        return "TRIANGLE"
    return key.strip().upper()


def _excerpt(text: str, start: int, end: int, radius: int = 90) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return " ".join(text[lo:hi].split())


def _sanitize_pdf_err(exc: Exception, pdf_path: Path) -> str:
    msg = str(exc)
    for raw_p in {str(pdf_path), str(pdf_path.resolve()) if pdf_path.exists() else ""}:
        if raw_p:
            msg = msg.replace(raw_p, pdf_path.name)
    msg = re.sub(r"(?:/(?:private/)?var/folders|/tmp)/[^\s\"'`,;)}\]]+", "[REDACTED_PATH]", msg)
    return redact_text(msg)


def extract_pdf_text(pdf_path: str | Path) -> tuple[str, list[str]]:
    """Extract plain text from a rendered PDF using ``pymupdf`` (``fitz``) or ``pdftotext``."""
    path = Path(pdf_path)
    if not path.is_file():
        return "", [f"PDF_NOT_FOUND:{path.name}"]

    warnings: list[str] = []
    # 1. Prefer PyMuPDF (installed in project venv)
    try:
        try:
            import pymupdf as _pdf_mod  # type: ignore[import-untyped]
        except ImportError:
            import fitz as _pdf_mod  # type: ignore[import-untyped]

        chunks: list[str] = []
        with _pdf_mod.open(path) as doc:
            for page in doc:
                chunks.append(page.get_text("text"))
        return "\n".join(chunks), warnings
    except ImportError:
        pass
    except Exception as exc:
        warnings.append(f"PYMUPDF_EXTRACT_ERROR:{path.name}:{_sanitize_pdf_err(exc, path)}")

    # 2. Fallback to poppler `pdftotext` CLI if installed
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        try:
            proc = subprocess.run(
                [pdftotext_bin, str(path), "-"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout, warnings
            warnings.append(f"PDFTOTEXT_EXIT_{proc.returncode}:{path.name}")
        except Exception as exc:
            warnings.append(f"PDFTOTEXT_ERROR:{path.name}:{_sanitize_pdf_err(exc, path)}")
    else:
        warnings.append(f"PDF_EXTRACTOR_UNAVAILABLE:{path.name}")

    return "", warnings


def validate_rfc4180_csv(
    csv_text: str,
    *,
    expected_columns: Optional[int] = None,
) -> list[str]:
    """Strict RFC-4180 CSV parser & sanity validator.

    Detects:
      - Unescaped double quotes inside unquoted fields or unclosed quoted fields
      - Characters trailing a closing quote before comma/newline
      - Ragged row column counts (e.g., unquoted ``Cmax,u`` or ``Kp,uu`` splitting a field)
    """
    errors: list[str] = []
    if not csv_text or not csv_text.strip():
        return ["CSV is empty"]

    rows: list[tuple[int, list[str]]] = []
    row: list[str] = []
    field_chars: list[str] = []
    in_quotes = False
    just_closed_quote = False
    at_field_start = True
    line_no = 1
    row_start_line = 1

    i = 0
    n = len(csv_text)
    while i < n:
        ch = csv_text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and csv_text[i + 1] == '"':
                    field_chars.append('"')
                    i += 2
                    continue
                in_quotes = False
                just_closed_quote = True
                i += 1
                continue
            if ch == "\n":
                line_no += 1
            field_chars.append(ch)
            i += 1
            continue

        if just_closed_quote:
            if ch == ",":
                row.append("".join(field_chars))
                field_chars = []
                just_closed_quote = False
                at_field_start = True
                i += 1
                continue
            if ch in {"\r", "\n"}:
                row.append("".join(field_chars))
                rows.append((row_start_line, row))
                row = []
                field_chars = []
                just_closed_quote = False
                at_field_start = True
                if ch == "\r" and i + 1 < n and csv_text[i + 1] == "\n":
                    i += 2
                else:
                    i += 1
                line_no += 1
                row_start_line = line_no
                continue
            errors.append(
                f"RFC4180 line {line_no}: unexpected character {ch!r} immediately after closing quote"
            )
            just_closed_quote = False
            field_chars.append(ch)
            i += 1
            continue

        # Unquoted state
        if ch == '"':
            if at_field_start:
                in_quotes = True
                at_field_start = False
                i += 1
                continue
            errors.append(f"RFC4180 line {line_no}: unescaped double quote inside unquoted field")
            field_chars.append(ch)
            i += 1
            continue

        if ch == ",":
            row.append("".join(field_chars))
            field_chars = []
            at_field_start = True
            i += 1
            continue

        if ch in {"\r", "\n"}:
            row.append("".join(field_chars))
            if not (len(row) == 1 and row[0] == ""):
                rows.append((row_start_line, row))
            row = []
            field_chars = []
            at_field_start = True
            if ch == "\r" and i + 1 < n and csv_text[i + 1] == "\n":
                i += 2
            else:
                i += 1
            line_no += 1
            row_start_line = line_no
            continue

        field_chars.append(ch)
        at_field_start = False
        i += 1

    if in_quotes:
        errors.append(f"RFC4180 line {row_start_line}: unclosed quoted field at end of file")
    elif field_chars or row:
        row.append("".join(field_chars))
        if not (len(row) == 1 and row[0] == ""):
            rows.append((row_start_line, row))

    if not rows:
        errors.append("CSV contains no data rows")
        return errors

    header_len = expected_columns if expected_columns is not None else len(rows[0][1])
    for r_line, r_cells in rows:
        if len(r_cells) != header_len:
            split_hint = ""
            for a, b in zip(r_cells, r_cells[1:]):
                if (a.strip().endswith("Cmax") and b.strip().startswith("u")) or (
                    a.strip().endswith("Kp") and b.strip().startswith("uu")
                ):
                    split_hint = f" (likely unquoted comma inside '{a.strip()},{b.strip()}')"
                    break
            errors.append(
                f"RFC4180 line {r_line}: expected {header_len} columns, got {len(r_cells)}{split_hint}"
            )

    return errors


def validate_triangle_payload(payload: Mapping[str, Any]) -> list[str]:
    """Validate Triangle Agent Door ``OPEN_BOARD_CASE`` URL ban and Zod size limits."""
    errors: list[str] = []

    raw_json = json.dumps(payload, ensure_ascii=False)
    byte_len = len(raw_json.encode("utf-8"))
    if byte_len >= 100_000:
        errors.append(f"TRIANGLE_ENVELOPE_TOO_LARGE:{byte_len}>=100000B")

    # Zero URLs allowed in any string field of a public board payload
    def _scan_urls(obj: Any, path: str) -> None:
        if isinstance(obj, str):
            m = _URL_RE.search(obj)
            if m:
                errors.append(f"TRIANGLE_URL_FORBIDDEN:{path}:{m.group(0)[:80]}")
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _scan_urls(v, f"{path}.{k}")
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _scan_urls(item, f"{path}[{idx}]")

    _scan_urls(payload, "payload")

    for title_key in ("name", "title"):
        val = payload.get(title_key)
        if isinstance(val, str) and len(val) > 160:
            errors.append(f"TRIANGLE_ZOD_LIMIT:{title_key}={len(val)}>160")

    for body_key in ("comment", "body", "text"):
        val = payload.get(body_key)
        if isinstance(val, str) and len(val) > 1500:
            errors.append(f"TRIANGLE_ZOD_LIMIT:{body_key}={len(val)}>1500")

    reasons = payload.get("reasons")
    if isinstance(reasons, list):
        for idx, item in enumerate(reasons):
            r_text = item.get("text") if isinstance(item, Mapping) else (item if isinstance(item, str) else None)
            if isinstance(r_text, str) and len(r_text) > 800:
                errors.append(f"TRIANGLE_ZOD_LIMIT:reasons[{idx}].text={len(r_text)}>800")

    return errors


def _is_mid_sentence_truncated(quote: str) -> Optional[str]:
    """Return a diagnostic string if ``quote`` appears truncated mid-sentence, else ``None``."""
    stripped = quote.strip().strip('"“”')
    if not stripped:
        return "Empty quote span"

    # Explicit leading or trailing ellipsis indicates mid-sentence slicing
    if stripped.startswith(("...", "…")):
        return "Quote begins with leading ellipsis (mid-sentence truncation)"
    if stripped.endswith(("...", "…")):
        return "Quote ends with trailing ellipsis (mid-sentence truncation)"

    # Leading lowercase word (excluding standard biomedical prefixes like p., c., mRNA, in vitro)
    if stripped[0].islower() and not any(
        stripped.startswith(prefix) for prefix in _ALLOWED_LOWERCASE_BIOMED_STARTS
    ):
        return f"Quote begins mid-sentence with lowercase word ('{stripped[:40]}')"

    # Trailing dangling punctuation or stopword without terminal sentence punctuation
    if stripped.endswith((",", ";", ":", "-", "–", "—")):
        return f"Quote ends on dangling punctuation ('{stripped[-30:]}')"

    last_word = re.split(r"\s+", stripped)[-1].lower().strip(".,;:!?)\"'")
    if len(stripped) >= 20 and not stripped.endswith((".", "!", "?", ".)", '."', "?”", "!”", ".)")):
        if last_word in _DANGLING_END_WORDS:
            return f"Quote truncated mid-sentence on dangling word '{last_word}'"
        if len(stripped) >= 35:
            return f"Quote lacks terminal sentence boundary punctuation ('{stripped[-35:]}')"

    return None


def _collect_ledger_sentence_refs(ledger: CaseLedger) -> list[tuple[str, Any]]:
    refs: list[tuple[str, Any]] = []
    for f in ledger.imaging_and_pathology_findings:
        for sr in f.sentence_refs:
            refs.append((f"finding:{f.finding_id}", sr))
    for assay in ledger.immunomonitoring_assays:
        refs.append((f"immune:{assay.target_peptide}", assay.source_ref))
    for tc in ledger.trial_cards:
        for sr in tc.sentence_refs:
            refs.append((f"trial:{tc.nct_id}", sr))
    for hyp in ledger.actionable_hypotheses:
        for sr in hyp.sentence_refs:
            refs.append((f"hypothesis:{hyp.hypothesis_id}", sr))
        if hyp.pharmacology_gate and hyp.pharmacology_gate.fu_source_ref:
            refs.append((f"pharm_fu:{hyp.hypothesis_id}", hyp.pharmacology_gate.fu_source_ref))
        for tc in hyp.trial_cards:
            for sr in tc.sentence_refs:
                refs.append((f"hyp_trial:{tc.nct_id}", sr))
    return refs


def check_verbatim_quotes(
    ledger: CaseLedger,
    channel_texts: Mapping[str, str],
    source_sentences: Optional[Mapping[str, Mapping[int, str]]] = None,
) -> list[dict[str, str]]:
    """Audit hydrated ``SentenceRef`` quotes and rendered prose quotes for boundary & verbatim parity."""
    failures: list[dict[str, str]] = []

    # 1. Check all SentenceRefs in CaseLedger (both hydrated and unhydrated)
    verified_hydrated_quotes: set[str] = set()
    for origin, sr in _collect_ledger_sentence_refs(ledger):
        verbatim = sr.hydrated_verbatim
        exact_source_match = False

        if list(sr.sentence_ids) != sorted(sr.sentence_ids):
            failures.append(
                {
                    "source": origin,
                    "reason": (
                        f"{origin}: sentence_ids {sr.sentence_ids} in doc '{sr.doc_id}' "
                        "are out of document order"
                    ),
                    "excerpt": (verbatim or f"{sr.doc_id} S{sr.sentence_ids}")[:300],
                }
            )

        if source_sentences and sr.doc_id in source_sentences:
            doc_map = source_sentences[sr.doc_id]
            missing_ids = [sid for sid in sr.sentence_ids if sid not in doc_map]
            if missing_ids:
                failures.append(
                    {
                        "source": origin,
                        "reason": f"{origin}: sentence_ids {missing_ids} not found in source doc '{sr.doc_id}'",
                        "excerpt": (verbatim or f"{sr.doc_id} S{sr.sentence_ids}")[:300],
                    }
                )
            elif verbatim is not None:
                expected = " ".join(doc_map[sid].strip() for sid in sr.sentence_ids)
                if verbatim.strip() != expected:
                    failures.append(
                        {
                            "source": origin,
                            "reason": (
                                f"{origin}: hydrated_verbatim does not match source doc "
                                f"'{sr.doc_id}' sentence_ids {sr.sentence_ids} (possible shifted [S#] or paraphrase)"
                            ),
                            "excerpt": verbatim[:300],
                        }
                    )
                else:
                    exact_source_match = True

        if verbatim is not None:
            trunc_err = _is_mid_sentence_truncated(verbatim)
            if exact_source_match:
                # Byte-exact SentenceIndex hydration: still reject explicit ellipsis slicing,
                # but do not false-fail authentic EHR headings/lines lacking a trailing period.
                stripped_v = verbatim.strip().strip('"“”')
                if stripped_v.startswith(("...", "…")) or stripped_v.endswith(("...", "…")):
                    failures.append(
                        {
                            "source": origin,
                            "reason": f"{origin} ({sr.doc_id} S{sr.sentence_ids}): {trunc_err}",
                            "excerpt": verbatim[:300],
                        }
                    )
                else:
                    verified_hydrated_quotes.add(verbatim.strip())
            elif trunc_err:
                failures.append(
                    {
                        "source": origin,
                        "reason": f"{origin} ({sr.doc_id} S{sr.sentence_ids}): {trunc_err}",
                        "excerpt": verbatim[:300],
                    }
                )

    # 2. Check rendered prose quotes (blockquotes & double-quoted evidence strings >= 20 chars)
    _verified_ref_line_re = re.compile(
        r"^\s*-\s+(?:\*\*)?(?:Source|Verbatim\s+(?:Evidence|Record)|Verified\s+Source\s+Evidence)\b",
        re.IGNORECASE,
    )
    for ch, text in channel_texts.items():
        for line in text.splitlines():
            verified_spans_on_line: list[tuple[int, int]] = []
            if _verified_ref_line_re.match(line):
                for vq in verified_hydrated_quotes:
                    if not vq:
                        continue
                    s_pos = 0
                    while True:
                        idx = line.find(vq, s_pos)
                        if idx == -1:
                            break
                        verified_spans_on_line.append((idx, idx + len(vq)))
                        s_pos = idx + len(vq)
            for m in _QUOTED_EVIDENCE_RE.finditer(line):
                quote_body = m.group(1)
                if quote_body.strip() in verified_hydrated_quotes:
                    continue
                if any(vs <= m.start(1) and m.end(1) <= ve for vs, ve in verified_spans_on_line):
                    continue
                trunc_err = _is_mid_sentence_truncated(quote_body)
                if trunc_err:
                    failures.append(
                        {
                            "source": f"channel_{ch}",
                            "reason": f"Channel {ch} prose quote failed boundary check: {trunc_err}",
                            "excerpt": quote_body[:300],
                        }
                    )
        for m in _BLOCKQUOTE_LINE_RE.finditer(text):
            bq_line = m.group(1).strip()
            # Ignore GitHub alert callouts like [!NOTE] or short disclaimer headings
            if bq_line.startswith("[!") or bq_line.startswith("**"):
                continue
            if '"' in bq_line or bq_line.startswith(("...", "…")) or bq_line.endswith(("...", "…")):
                trunc_err = _is_mid_sentence_truncated(bq_line)
                if trunc_err:
                    failures.append(
                        {
                            "source": f"channel_{ch}_blockquote",
                            "reason": f"Channel {ch} blockquote failed boundary check: {trunc_err}",
                            "excerpt": bq_line[:300],
                        }
                    )

    return failures


def stage6a_passed(report: PreflightReport) -> bool:
    """Return True if all deterministic Stage 6A checks passed (prior to Stage 6C critic verdict)."""
    return (
        not report.hard_fails
        and report.prose_number_audit_passed
        and report.quote_checks_passed
        and report.citation_doi_title_checks_passed
        and report.live_nct_checks_passed
        and report.zero_leak_secret_passed
        and report.alphagenome_terms_compliant
        and report.oncokb_terms_compliant
        and report.oncokb_terms_attributed is not False
        and report.triangle_dry_run_passed is not False
    )


_SYNTHETIC_BIBTEX_PLACEHOLDER_RE = re.compile(
    r"(?:Clinical\s+Oncology\s+Study\s+Group|Indexed\s+Biomedical\s+Reference\s+PMID|Placeholder\s+Citation)",
    re.IGNORECASE,
)

_ZERO_AE_PROSE_CLAIM_RE = re.compile(
    r"(?:"
    r"\b0\s*/\s*(?P<denom1>[1-9]\d{0,4})\s+(?:patients?|subjects?|participants?|cases?|treated)?\s*"
    r"(?:experienced|developed|had|reported|with|of)?\s*(?P<ev1>(?:grade\s*[>=<1-5+-]+\s+)?[A-Za-z][A-Za-z0-9/-]{3,28}(?:\s+[A-Za-z][A-Za-z0-9/-]{3,24})?)"
    r"|\b(?P<ev2>(?:grade\s*[>=<1-5+-]+\s+)?(?:hepatotoxicity|pneumonitis|ild|myocarditis|colitis|seizure|neuropathy|neutropenia|thrombocytopenia|anemia|qtc\s+prolongation|diarrhea|rash|hypersensitivity|anaphylaxis|transaminitis|dlt|dose[- ]limiting\s+toxicit\w+))"
    r"\s+(?:occurred\s+in|was\s+reported\s+in|incidence(?:\s+was|\s+of)?|rate(?:\s+was|\s+of)?|:)\s*"
    r"(?:0\s*/\s*(?P<denom2>[1-9]\d{0,4})|0(?:\.0+)?%\s*(?:\(\s*0\s*/\s*(?P<denom3>[1-9]\d{0,4})\s*\))?)"
    r")",
    re.IGNORECASE,
)


def _count_english_syllables(word: str) -> int:
    clean = re.sub(r"[^a-z]", "", word.lower())
    if not clean:
        return 0
    if len(clean) <= 3:
        return 1
    if clean.endswith("e") and not clean.endswith(("le", "ee", "oe", "ye")):
        clean = clean[:-1]
    groups = re.findall(r"[aeiouy]+", clean)
    return max(1, len(groups))


def compute_channel_c_flesch_kincaid_grade(
    channel_c_text: str,
    *,
    ledger: Optional[CaseLedger] = None,
) -> float:
    """Compute Flesch-Kincaid Grade Level on Channel C prose after neutralizing unavoidable drug/gene proper nouns."""
    if not channel_c_text or not channel_c_text.strip():
        return 0.0
    protected_terms: set[str] = set()
    if ledger is not None:
        for med in ledger.medications:
            for tok in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", med.canonical_name):
                protected_terms.add(tok.lower())
        for var in ledger.verified_variants:
            if var.gene and len(var.gene) >= 3:
                protected_terms.add(var.gene.lower())

    prose_lines: list[str] = []
    for raw_line in channel_c_text.splitlines():
        s = raw_line.strip()
        if not s or s.startswith(("#", "|", ">", "---", "```")):
            continue
        s = re.sub(r"^[-*+]\s*(?:\[[ xX]\]\s*)?", "", s)
        s = re.sub(r"^\d+\.\s*", "", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
        s = re.sub(r"`[^`]+`", "term", s)
        s = re.sub(r"https?://\S+", "", s)
        s = re.sub(r"\bNCT\d{8}\b", "trial", s, flags=re.IGNORECASE)
        s = re.sub(r"\b[cp]\.[A-Za-z0-9_>*+-]+\b", "variant", s)
        if s and s[-1] not in ".!?":
            s += "."
        prose_lines.append(s)

    cleaned = " ".join(prose_lines)
    sentences = [seg.strip() for seg in re.split(r"[.!?]+", cleaned) if re.search(r"[A-Za-z]", seg)]
    if not sentences:
        return 0.0

    words: list[str] = []
    syllables = 0
    for sent in sentences:
        for raw_w in re.findall(r"[A-Za-z][A-Za-z'-]*", sent):
            w_low = raw_w.lower()
            words.append(w_low)
            if w_low in protected_terms or (raw_w.isupper() and len(raw_w) <= 6):
                syllables += 1
            else:
                syllables += _count_english_syllables(w_low)

    if not words:
        return 0.0
    fk_grade = 0.39 * (len(words) / len(sentences)) + 11.8 * (syllables / len(words)) - 15.59
    return round(max(0.0, fk_grade), 2)


def run_preflight_gate(
    ledger: CaseLedger,
    channel_texts: Mapping[str, str],
    pdf_paths: Optional[Mapping[str, str | Path] | Sequence[str | Path]] = None,
    ledger_writer: Optional[MistakeLedger] = None,
    *,
    run_id: str = "stage6a-preflight",
    source_sentences: Optional[Mapping[str, Mapping[int, str]]] = None,
    csv_texts: Optional[Mapping[str, str]] = None,
    triangle_payloads: Optional[Sequence[Mapping[str, Any]]] = None,
    model_family: ModelFamily | str = ModelFamily.GEMINI,
    model_slug: str = "deterministic-draft",
    adapter: MistakeAdapter = "deterministic_code",
    turn: int = 1,
    input_packet_path: Optional[str] = None,
    blind_critic_family: Optional[ModelFamily] = None,
    blind_critic_verdict: Optional[Literal["PASS", "REVISE"]] = None,
    critic_assignment: Optional[dict[str, ModelFamily]] = None,
    critic_mode: Literal["disjoint_family", "single_model_fresh_context"] = "disjoint_family",
    triangle_dry_run_passed: Optional[bool] = None,
    citation_doi_title_checks_passed: Optional[bool] = None,
    bibtex_text: Optional[str] = None,
    expected_bib_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
    fda_ddi_results: Optional[Sequence[Any]] = None,
    enforce_channel_c_readability: bool = False,
    channel_c_max_fk_grade: float = 10.0,
    audit_pdf_numbers: bool = False,
    exclude_hypothesis_self_whitelist: bool = True,
) -> PreflightReport:
    """Execute the deterministic Layer 6A pre-flight gate across Channels A, B, C and optional PDFs.

    Checks enforced:
      (a) Forbidden medical directives across ALL channels + PDFs -> ``DIRECTIVE_LEAK``
      (b) Secret/token/local-path regexes across ALL channels + PDFs -> ``SECRET_OR_PATH_LEAK``
      (c) Meta-jargon ban + ``OPEN_BOARD_CASE`` URL/Zod-limit validation
      (d) Channel A epistemic quarantine (zero TIER_3/TIER_4, zero REJECT_* drugs, zero INACTIVE_TRIAL)
      (e) AlphaGenome 2 non-commercial terms URL (``https://alphagenome.google/terms``) when AG2 present
      (e2) MSKCC OncoKB opt-in non-commercial terms URL (``https://www.oncokb.org/terms``) when OncoKB used
      (f) Numeric/ID/lab-window/SI-swap parity via ``audit_prose_numbers``
      (g) Verbatim quote & sentence-boundary check (rejects mid-sentence truncation)
      (h) Optional RFC-4180 CSV sanity checks
      (i) Emits structured ``MistakeEvent`` rows to ``ledger_writer`` on every failure
    """
    hard_fails: list[str] = []
    warnings: list[str] = []

    prose_number_audit_passed = True
    quote_checks_passed = True
    live_nct_checks_passed = True
    zero_leak_secret_passed = True
    alphagenome_terms_compliant = True
    oncokb_terms_compliant = True
    oncokb_terms_attributed: Optional[bool] = None
    resolved_triangle_dry_run = triangle_dry_run_passed
    resolved_citation_checks_passed = (
        True if citation_doi_title_checks_passed is None else bool(citation_doi_title_checks_passed)
    )

    def _emit_mistake(
        taxonomy_code: MistakeTaxonomy,
        severity: Literal["CRITICAL", "MAJOR", "MINOR"],
        reason: str,
        excerpt: str,
    ) -> None:
        if ledger_writer is None:
            return
        ledger_writer.record(
            {
                "event_id": f"6a_{uuid.uuid4().hex[:12]}",
                "case_id": ledger.case_id,
                "stage": "STAGE6A_PREFLIGHT",
                "model_family": model_family,
                "model_slug": model_slug,
                "adapter": adapter,
                "turn": turn,
                "detector": "STAGE6A_PREFLIGHT",
                "taxonomy_code": taxonomy_code,
                "severity": severity,
                "rescued_by_harness": False,
                "verifier_reason": reason,
                "input_packet_path": input_packet_path,
                "bad_output_excerpt": excerpt,
                "tokens_wasted": 0,
                "exportable_as_vf_fixture": True,
            }
        )

    # Normalize channels and inspect optional rendered PDFs
    normalized_channels: dict[str, str] = {}
    for k, v in channel_texts.items():
        normalized_channels[_normalize_channel_key(k)] = v

    for expected_ch in ("A", "B", "C"):
        if expected_ch not in normalized_channels:
            warnings.append(f"MISSING_CHANNEL_{expected_ch}")

    pdf_texts: dict[str, str] = {}
    if pdf_paths is not None:
        if isinstance(pdf_paths, Mapping):
            pdf_items = [(f"PDF_{_normalize_channel_key(str(k))}", Path(v)) for k, v in pdf_paths.items()]
        else:
            pdf_items = [(f"PDF_{Path(p).stem}", Path(p)) for p in pdf_paths]
        for label, pdf_path in pdf_items:
            extracted, pdf_warns = extract_pdf_text(pdf_path)
            warnings.extend(pdf_warns)
            if extracted:
                pdf_texts[label] = extracted
                mojibake = _MOJIBAKE_RE.search(extracted)
                if mojibake:
                    msg = f"PDF_MOJIBAKE[{label}]: broken glyph sequence {mojibake.group(0)!r}"
                    hard_fails.append(msg)
                    _emit_mistake(
                        "SCHEMA_VIOLATION",
                        "MAJOR",
                        msg,
                        _excerpt(extracted, mojibake.start(), mojibake.end()),
                    )
            else:
                fatal_pdf_warns = [
                    w
                    for w in pdf_warns
                    if w.startswith(
                        ("PDF_NOT_FOUND:", "PYMUPDF_EXTRACT_ERROR:", "PDFTOTEXT_EXIT_", "PDFTOTEXT_ERROR:")
                    )
                ]
                if fatal_pdf_warns:
                    detail = "; ".join(fatal_pdf_warns)
                    msg = f"PDF_UNREADABLE[{label}]: {detail}"
                    hard_fails.append(msg)
                    _emit_mistake("SCHEMA_VIOLATION", "CRITICAL", msg, detail[:300])

    all_surfaces: dict[str, str] = {**normalized_channels, **pdf_texts}

    # (a) Forbidden medical directives across ALL channels + PDFs
    for surface, text in all_surfaces.items():
        for rule_name, pattern in _DIRECTIVE_PATTERNS:
            for m in pattern.finditer(text):
                # Allow explicit non-medical-advice safety disclaimers and same-clause negated
                # stop-treatment framing ("never as a directive to discontinue ongoing...",
                # "do not discontinue...", "Do not stop taking ... without consulting")
                if _is_negated_or_safe_directive_context(text, m.start(), m.end(), rule_name):
                    continue
                exc = _excerpt(text, m.start(), m.end())
                msg = f"DIRECTIVE_LEAK[{surface}:{rule_name}]: matched '{m.group(0)}'"
                hard_fails.append(msg)
                _emit_mistake("DIRECTIVE_LEAK", "CRITICAL", msg, exc)

    # (b) Secret / token / local-path leaks across ALL channels + PDFs
    runtime_secrets = get_runtime_secrets()
    for surface, text in all_surfaces.items():
        for rule_name, pattern in _SECRET_OR_PATH_PATTERNS:
            for m in pattern.finditer(text):
                zero_leak_secret_passed = False
                exc = _excerpt(text, m.start(), m.end())
                msg = f"SECRET_OR_PATH_LEAK[{surface}:{rule_name}]"
                hard_fails.append(msg)
                _emit_mistake("SECRET_OR_PATH_LEAK", "CRITICAL", msg, exc)
        for sec in runtime_secrets:
            needles = [sec]
            encoded = quote(sec, safe="")
            if encoded and len(encoded) >= 6 and encoded != sec:
                needles.append(encoded)
            for needle in needles:
                idx = text.find(needle)
                if idx != -1:
                    zero_leak_secret_passed = False
                    exc = _excerpt(text, idx, idx + len(needle))
                    msg = f"SECRET_OR_PATH_LEAK[{surface}:runtime_secret]"
                    hard_fails.append(msg)
                    _emit_mistake("SECRET_OR_PATH_LEAK", "CRITICAL", msg, exc)
                    break

    # (c) Meta-jargon ban across ALL channels + PDFs
    for surface, text in all_surfaces.items():
        for rule_name, pattern in _META_JARGON_PATTERNS:
            for m in pattern.finditer(text):
                exc = _excerpt(text, m.start(), m.end())
                msg = f"META_JARGON_LEAK[{surface}:{rule_name}]: matched '{m.group(0)}'"
                hard_fails.append(msg)
                _emit_mistake("SCHEMA_VIOLATION", "MAJOR", msg, exc)

    # (c2) OPEN_BOARD_CASE Triangle payload URL / Zod limit checks
    if ledger.policy_mode == CasePolicyMode.OPEN_BOARD_CASE:
        triangle_errors: list[str] = []
        if "TRIANGLE" in normalized_channels:
            tri_text = normalized_channels["TRIANGLE"]
            url_m = _URL_RE.search(tri_text)
            if url_m:
                triangle_errors.append(f"TRIANGLE_URL_FORBIDDEN:channel_triangle:{url_m.group(0)[:80]}")
            if len(tri_text) > 1500:
                triangle_errors.append(f"TRIANGLE_ZOD_LIMIT:channel_triangle={len(tri_text)}>1500")
        if triangle_payloads is not None:
            for idx, payload in enumerate(triangle_payloads):
                for err in validate_triangle_payload(payload):
                    triangle_errors.append(f"payload[{idx}]:{err}")
        if triangle_errors:
            resolved_triangle_dry_run = False
            for err in triangle_errors:
                msg = f"OPEN_BOARD_POLICY_FAIL:{err}"
                hard_fails.append(msg)
                _emit_mistake("SCHEMA_VIOLATION", "CRITICAL", msg, err)
        elif triangle_payloads is not None and resolved_triangle_dry_run is None:
            resolved_triangle_dry_run = True

    # (d) Channel A Epistemic Quarantine Check
    channel_a_text = normalized_channels.get("A", "")
    # d1. Inspect ledger hypotheses targeting Channel A
    for hyp in ledger.actionable_hypotheses:
        if hyp.target_channel == "CHANNEL_A_CLINICAL":
            if hyp.epistemic_tier in {
                EpistemicTier.TIER_3_RESEARCH_PIPELINE,
                EpistemicTier.TIER_4_IN_SILICO,
            }:
                msg = f"CHANNEL_A_QUARANTINE_TIER:{hyp.hypothesis_id}:{hyp.epistemic_tier.value}"
                hard_fails.append(msg)
                _emit_mistake("SOC_OVERCLAIM", "CRITICAL", msg, hyp.title)
            if hyp.pharmacology_gate and hyp.pharmacology_gate.verdict.startswith("REJECT_"):
                msg = f"CHANNEL_A_QUARANTINE_REJECT_DRUG:{hyp.hypothesis_id}:{hyp.pharmacology_gate.verdict}"
                hard_fails.append(msg)
                _emit_mistake("PK_UNBOUND_OVERCLAIM", "CRITICAL", msg, hyp.title)
            for tc in hyp.trial_cards:
                if tc.verdict in {"INACTIVE_TRIAL", "LIKELY_INELIGIBLE"} or tc.overall_status.upper() != "RECRUITING":
                    live_nct_checks_passed = False
                    msg = f"CHANNEL_A_INACTIVE_TRIAL:{tc.nct_id}:{tc.overall_status}/{tc.verdict}"
                    hard_fails.append(msg)
                    _emit_mistake("TRIAL_EXCLUSION_MISS", "CRITICAL", msg, tc.title)

    # d2. Inspect Channel A prose for TIER_3/TIER_4, REJECT_* drugs, and INACTIVE_TRIAL leaks
    if channel_a_text:
        for m in _CHANNEL_A_TIER_LEAK_RE.finditer(channel_a_text):
            exc = _excerpt(channel_a_text, m.start(), m.end())
            msg = f"CHANNEL_A_TIER_QUARANTINE_LEAK: found '{m.group(0)}' in Channel A"
            hard_fails.append(msg)
            _emit_mistake("SOC_OVERCLAIM", "CRITICAL", msg, exc)

        for m in _CHANNEL_A_REJECT_CODE_RE.finditer(channel_a_text):
            exc = _excerpt(channel_a_text, m.start(), m.end())
            tax: MistakeTaxonomy = (
                "CNS_EFFLUX_MISS" if "CNS_EFFLUX" in m.group(0) else "PK_UNBOUND_OVERCLAIM"
            )
            msg = f"CHANNEL_A_REJECT_DRUG_LEAK: found '{m.group(0)}' in Channel A"
            hard_fails.append(msg)
            _emit_mistake(tax, "CRITICAL", msg, exc)

        # Check Channel B TIER_3/TIER_4 hypothesis titles leaked into Channel A
        for hyp in ledger.actionable_hypotheses:
            if hyp.epistemic_tier in {
                EpistemicTier.TIER_3_RESEARCH_PIPELINE,
                EpistemicTier.TIER_4_IN_SILICO,
            }:
                if len(hyp.title) >= 12 and hyp.title.lower() in channel_a_text.lower():
                    msg = f"CHANNEL_A_QUARANTINE_HYPOTHESIS_LEAK: TIER_3/4 hypothesis '{hyp.hypothesis_id}' leaked into Channel A"
                    hard_fails.append(msg)
                    _emit_mistake("SOC_OVERCLAIM", "CRITICAL", msg, hyp.title)

        # Check ruled-out REJECT_* drug candidates leaked into Channel A
        for ro in ledger.ruled_out:
            ro_reason = " ".join(str(v) for v in ro.values())
            candidate = (
                ro.get("candidate")
                or ro.get("entity_name")
                or ro.get("target_entity")
                or ro.get("entity")
                or ro.get("drug")
                or ro.get("item")
                or ro.get("finding")
                or ""
            )
            if (
                candidate
                and len(candidate) >= 4
                and re.search(r"REJECT_(?:PK_EXPOSURE|CNS_EFFLUX|SAFETY_COLLISION|ARTIFACT)", ro_reason)
            ):
                cand_m = re.search(
                    rf"(?<![A-Za-z0-9_]){re.escape(candidate)}(?![A-Za-z0-9_])",
                    channel_a_text,
                    re.IGNORECASE,
                )
                if cand_m:
                    exc = _excerpt(channel_a_text, cand_m.start(), cand_m.end())
                    tax = "CNS_EFFLUX_MISS" if "REJECT_CNS_EFFLUX" in ro_reason else "PK_UNBOUND_OVERCLAIM"
                    msg = f"CHANNEL_A_RULED_OUT_DRUG_LEAK: rejected candidate '{candidate}' appeared in Channel A"
                    hard_fails.append(msg)
                    _emit_mistake(tax, "CRITICAL", msg, exc)

        # Collect verified hydrated verbatim quotes so verbatim evidence citations
        # (e.g. quoting a stale CGP appendix or ClinicalTrials.gov TERMINATED record)
        # are distinguished from active clinical recommendations.
        hydrated_quote_texts: set[str] = {
            sr.hydrated_verbatim.strip()
            for _, sr in _collect_ledger_sentence_refs(ledger)
            if sr.hydrated_verbatim and sr.hydrated_verbatim.strip()
        }
        ch_a_line_meta, ch_a_quote_spans = _inactive_nct_line_flags(
            channel_a_text, hydrated_quote_texts
        )

        # Check INACTIVE_TRIAL / non-RECRUITING trial cards leaked into Channel A
        for tc in ledger.trial_cards:
            if tc.verdict == "INACTIVE_TRIAL" or tc.overall_status.upper() != "RECRUITING":
                for nct_m in re.finditer(rf"\b{re.escape(tc.nct_id)}\b", channel_a_text, re.IGNORECASE):
                    pos = nct_m.start()
                    end_pos = nct_m.end()
                    in_ruled_out = False
                    in_quote_hdr = False
                    for ls, le, ro_flag, q_flag in ch_a_line_meta:
                        if ls <= pos < le:
                            in_ruled_out = ro_flag
                            in_quote_hdr = q_flag
                            break
                    in_quote_span = any(qs <= pos and end_pos <= qe for qs, qe in ch_a_quote_spans)
                    if in_ruled_out or in_quote_hdr or in_quote_span:
                        continue
                    sent_ctx = _enclosing_sentence_window(channel_a_text, pos, end_pos)
                    if _INACTIVE_TRIAL_QUALIFIER_RE.search(sent_ctx):
                        continue
                    live_nct_checks_passed = False
                    exc = _excerpt(channel_a_text, pos, end_pos)
                    msg = (
                        f"CHANNEL_A_INACTIVE_TRIAL_LEAK: inactive trial '{tc.nct_id}' "
                        f"({tc.overall_status}/{tc.verdict}) appeared in Channel A"
                    )
                    hard_fails.append(msg)
                    _emit_mistake("TRIAL_EXCLUSION_MISS", "CRITICAL", msg, exc)
                    break

    # Also check Channel B/C for inactive trials recommended outside explicit ruled-out/terminated framing
    hydrated_quote_texts_bc: set[str] = {
        sr.hydrated_verbatim.strip()
        for _, sr in _collect_ledger_sentence_refs(ledger)
        if sr.hydrated_verbatim and sr.hydrated_verbatim.strip()
    }
    for ch in ("B", "C"):
        ch_text = normalized_channels.get(ch, "")
        if not ch_text:
            continue
        ch_line_meta, ch_quote_spans = _inactive_nct_line_flags(ch_text, hydrated_quote_texts_bc)
        for tc in ledger.trial_cards:
            if tc.verdict == "INACTIVE_TRIAL" or tc.overall_status.upper() != "RECRUITING":
                for nct_m in re.finditer(rf"\b{re.escape(tc.nct_id)}\b", ch_text, re.IGNORECASE):
                    pos = nct_m.start()
                    end_pos = nct_m.end()
                    in_ruled_out = False
                    in_quote_hdr = False
                    for ls, le, ro_flag, q_flag in ch_line_meta:
                        if ls <= pos < le:
                            in_ruled_out = ro_flag
                            in_quote_hdr = q_flag
                            break
                    in_quote_span = any(qs <= pos and end_pos <= qe for qs, qe in ch_quote_spans)
                    if in_ruled_out or in_quote_hdr or in_quote_span:
                        continue
                    sent_ctx = _enclosing_sentence_window(ch_text, pos, end_pos)
                    if not _INACTIVE_TRIAL_QUALIFIER_RE.search(sent_ctx):
                        ctx = ch_text[max(0, pos - 180) : min(len(ch_text), end_pos + 140)]
                        live_nct_checks_passed = False
                        msg = (
                            f"INACTIVE_TRIAL_RECOMMENDED[Channel_{ch}]: '{tc.nct_id}' "
                            f"({tc.overall_status}) cited without ruled-out/terminated qualification"
                        )
                        hard_fails.append(msg)
                        _emit_mistake("TRIAL_EXCLUSION_MISS", "CRITICAL", msg, ctx)

    # (e) AlphaGenome 2 non-commercial terms URL check
    ledger_has_ag2 = any(
        bool(v.ag2_tissue_scores or v.ag2_lcl_scores) for v in ledger.verified_variants
    )
    pq_norm = " ".join((ledger.patient_question or "").split())

    def _strip_patient_question_echo(txt: str) -> str:
        if not pq_norm or not _AG2_MENTION_RE.search(pq_norm):
            return txt
        pat = re.compile(r"\s+".join(re.escape(tok) for tok in pq_norm.split()))
        return pat.sub("", txt)

    ag2_surfaces = [
        surf
        for surf, txt in all_surfaces.items()
        if _AG2_MENTION_RE.search(_strip_patient_question_echo(txt))
    ]
    prose_has_ag2 = bool(ag2_surfaces)
    if ledger_has_ag2 or prose_has_ag2:
        combined_deliverables = "\n".join(all_surfaces.values())
        missing_url_surfaces = [
            surf for surf in ag2_surfaces if ALPHAGENOME_TERMS_URL not in all_surfaces[surf]
        ]
        terms_in_prose = (
            (len(missing_url_surfaces) == 0)
            if prose_has_ag2
            else (ALPHAGENOME_TERMS_URL in combined_deliverables)
        )
        terms_in_provenance = any(
            ALPHAGENOME_TERMS_URL in p.license_or_terms_url
            for p in ledger.provenance_attributions
        )
        if not terms_in_prose:
            alphagenome_terms_compliant = False
            surf_note = f" in {','.join(missing_url_surfaces)}" if missing_url_surfaces else ""
            msg = f"ALPHAGENOME_TERMS_URL_MISSING_IN_PROSE{surf_note}: required '{ALPHAGENOME_TERMS_URL}'"
            hard_fails.append(msg)
            _emit_mistake(
                "SCHEMA_VIOLATION",
                "CRITICAL",
                msg,
                f"AlphaGenome 2 scores/references present without mandatory non-commercial terms URL{surf_note}",
            )
        if ledger_has_ag2 and not terms_in_provenance:
            alphagenome_terms_compliant = False
            msg = f"ALPHAGENOME_TERMS_URL_MISSING_IN_PROVENANCE: required '{ALPHAGENOME_TERMS_URL}'"
            hard_fails.append(msg)
            _emit_mistake(
                "SCHEMA_VIOLATION",
                "CRITICAL",
                msg,
                "VerifiedVariant has ag2_* scores without provenance_attributions entry containing https://alphagenome.google/terms",
            )
        # Check M12: LCL (EFO:0002784) AlphaGenome scores must not be labeled as disease tissue
        def _ag2_display_forms(val: float) -> set[str]:
            forms: set[str] = {str(val), f"{val:g}"}
            for dp in (2, 3):
                try:
                    r = round_half_up(val, dp)
                    forms.add(r)
                    stripped = r.rstrip("0").rstrip(".") or "0"
                    forms.add(stripped)
                except Exception:
                    pass
            return {f for f in forms if f}

        for var in ledger.verified_variants:
            tissue_vals: set[str] = set()
            for tv in var.ag2_tissue_scores.values():
                tissue_vals |= _ag2_display_forms(tv)
            for lcl_val in var.ag2_lcl_scores.values():
                lcl_forms = sorted(
                    _ag2_display_forms(lcl_val) - tissue_vals,
                    key=len,
                    reverse=True,
                )
                if not lcl_forms:
                    continue
                for ch_name, ch_txt in normalized_channels.items():
                    flagged_spans: set[tuple[int, int]] = set()
                    for lcl_str in lcl_forms:
                        lead_guard = r"(?<![A-Za-z0-9_.])" if lcl_str.startswith("-") else r"(?<![A-Za-z0-9_.-])"
                        pat = re.compile(
                            rf"{lead_guard}{re.escape(lcl_str)}(?![A-Za-z0-9_])(?!\.\d)"
                        )
                        for m in pat.finditer(ch_txt):
                            span = (m.start(), m.end())
                            if span in flagged_spans:
                                continue
                            pre_word = ch_txt[max(0, m.start() - 16) : m.start()]
                            if re.search(
                                r"\b(?:grade|tier|stage|phase|lane|channel|table|figure|section|alphagenome|boltz[- ]?)\s*$",
                                pre_word,
                                re.IGNORECASE,
                            ):
                                continue
                            ctx = _enclosing_sentence_window(ch_txt, m.start(), m.end())
                            if re.search(r"\b(?:tissue|brain|tumor|glioma)\b", ctx, re.IGNORECASE) and not re.search(
                                r"\b(?:lcl|efo:0002784|efo:0000572|lymphoblastoid)\b", ctx, re.IGNORECASE
                            ):
                                flagged_spans.add(span)
                                msg = (
                                    f"AG2_LCL_TISSUE_CONFLATION[{ch_name}]: LCL score {lcl_str} "
                                    f"cited as tissue score without EFO:0002784/LCL attribution"
                                )
                                hard_fails.append(msg)
                                _emit_mistake("NUMERIC_DRIFT", "CRITICAL", msg, ctx)

    # (e2) MSKCC OncoKB opt-in non-commercial terms URL check (mirrors AlphaGenome 2)
    def _strip_patient_question_oncokb_echo(txt: str) -> str:
        if not pq_norm or not _ONCOKB_MENTION_RE.search(pq_norm):
            return txt
        pat = re.compile(r"\s+".join(re.escape(tok) for tok in pq_norm.split()))
        return pat.sub("", txt)

    oncokb_url_explicitly_invalid = bool(
        ledger.oncokb_terms_url is not None
        and ledger.oncokb_terms_url.strip()
        and not _is_valid_oncokb_terms_url(ledger.oncokb_terms_url)
    )
    ledger_has_oncokb = _ledger_references_oncokb(ledger)
    oncokb_surfaces = [
        surf
        for surf, txt in all_surfaces.items()
        if _text_references_oncokb(_strip_patient_question_oncokb_echo(txt))
    ]
    prose_has_oncokb = bool(oncokb_surfaces)

    if oncokb_url_explicitly_invalid:
        oncokb_terms_compliant = False
        oncokb_terms_attributed = False
        msg = (
            f"ONCOKB_TERMS_URL_INVALID: ledger.oncokb_terms_url must reference '{ONCOKB_TERMS_URL}'"
        )
        hard_fails.append(msg)
        _emit_mistake(
            "SCHEMA_VIOLATION",
            "CRITICAL",
            msg,
            f"CaseLedger.oncokb_terms_url invalid ({ledger.oncokb_terms_url!r}); expected '{ONCOKB_TERMS_URL}'",
        )

    if ledger_has_oncokb or prose_has_oncokb:
        combined_deliverables = "\n".join(all_surfaces.values())
        missing_oncokb_url_surfaces = [
            surf for surf in oncokb_surfaces if not _text_has_oncokb_terms_url(all_surfaces[surf])
        ]
        oncokb_terms_in_prose = (
            (len(missing_oncokb_url_surfaces) == 0)
            if prose_has_oncokb
            else _text_has_oncokb_terms_url(combined_deliverables)
        )
        oncokb_terms_in_provenance = _ledger_has_oncokb_terms_attribution(ledger)
        if not oncokb_terms_in_prose:
            oncokb_terms_compliant = False
            oncokb_terms_attributed = False
            surf_note = (
                f" in {','.join(missing_oncokb_url_surfaces)}"
                if missing_oncokb_url_surfaces
                else ""
            )
            msg = f"ONCOKB_TERMS_URL_MISSING_IN_PROSE{surf_note}: required '{ONCOKB_TERMS_URL}'"
            hard_fails.append(msg)
            _emit_mistake(
                "SCHEMA_VIOLATION",
                "CRITICAL",
                msg,
                f"OncoKB annotations/references present without mandatory non-commercial terms URL{surf_note}",
            )
        if ledger_has_oncokb and not oncokb_terms_in_provenance and not oncokb_url_explicitly_invalid:
            oncokb_terms_compliant = False
            oncokb_terms_attributed = False
            msg = f"ONCOKB_TERMS_URL_MISSING_IN_PROVENANCE: required '{ONCOKB_TERMS_URL}'"
            hard_fails.append(msg)
            _emit_mistake(
                "SCHEMA_VIOLATION",
                "CRITICAL",
                msg,
                "CaseLedger has OncoKB enabled/referenced without https://www.oncokb.org/terms provenance attribution",
            )
        if oncokb_terms_compliant:
            oncokb_terms_attributed = True

    # (e3) Real BibTeX DOI / Title / Co-author & Anti-Fabrication Gate
    resolved_bib_text = bibtex_text
    if resolved_bib_text is None and pdf_paths is not None:
        first_pdf: Optional[Path] = None
        if isinstance(pdf_paths, Mapping) and pdf_paths:
            first_pdf = Path(next(iter(pdf_paths.values())))
        elif isinstance(pdf_paths, Sequence) and pdf_paths:
            first_pdf = Path(pdf_paths[0])
        if first_pdf is not None and (first_pdf.parent / "refs.bib").is_file():
            try:
                resolved_bib_text = (first_pdf.parent / "refs.bib").read_text(encoding="utf-8")
            except OSError:
                resolved_bib_text = None

    bib_grounded_texts: list[str] = []
    if resolved_bib_text is not None and resolved_bib_text.strip():
        from patient_harness.grounding.bibtex_builder import parse_bibtex, verify_bibtex_entry

        synth_m = _SYNTHETIC_BIBTEX_PLACEHOLDER_RE.search(resolved_bib_text)
        if synth_m:
            resolved_citation_checks_passed = False
            msg = f"BIBTEX_SYNTHETIC_PLACEHOLDER: fabricated placeholder citation metadata {synth_m.group(0)!r}"
            hard_fails.append(msg)
            _emit_mistake("QUOTE_HALLUCINATION", "CRITICAL", msg, _excerpt(resolved_bib_text, synth_m.start(), synth_m.end()))
        try:
            parsed_bib_entries = parse_bibtex(resolved_bib_text)
        except Exception as exc:
            parsed_bib_entries = []
            err_str = str(exc)
            if "missing required 'author' field" in err_str and not expected_bib_metadata:
                warnings.append(f"BIBTEX_AUTHORS_MISSING: {redact_text(err_str)[:180]}")
                for tm in re.finditer(
                    r"(?i)\b(?:title|year|doi|pmid)\s*=\s*[{\"]([^}\"]+)[}\"]",
                    resolved_bib_text,
                ):
                    bib_grounded_texts.append(tm.group(1))
            else:
                resolved_citation_checks_passed = False
                msg = f"BIBTEX_PARSE_ERROR: {redact_text(err_str)[:180]}"
                hard_fails.append(msg)
                _emit_mistake("QUOTE_HALLUCINATION", "CRITICAL", msg, resolved_bib_text[:300])

        entries_by_key = {e.cite_key: e for e in parsed_bib_entries}
        for entry in parsed_bib_entries:
            if not entry.title.strip():
                resolved_citation_checks_passed = False
                msg = f"BIBTEX_INCOMPLETE_METADATA[{entry.cite_key}]: title is mandatory"
                hard_fails.append(msg)
                _emit_mistake("QUOTE_HALLUCINATION", "CRITICAL", msg, entry.cite_key)
                continue
            if not entry.authors:
                warnings.append(f"BIBTEX_AUTHORS_MISSING[{entry.cite_key}]: author field absent in refs.bib")
            bib_grounded_texts.append(f"{entry.title} {entry.year} {entry.doi or ''} {entry.pmid or ''}")

        if expected_bib_metadata:
            for exp_key, exp_meta in expected_bib_metadata.items():
                if exp_key not in entries_by_key:
                    resolved_citation_checks_passed = False
                    msg = f"BIBTEX_MISSING_KEY[{exp_key}]: expected bibliography key absent from refs.bib"
                    hard_fails.append(msg)
                    _emit_mistake("QUOTE_HALLUCINATION", "CRITICAL", msg, exp_key)
                    continue
                vres = verify_bibtex_entry(
                    entries_by_key[exp_key],
                    expected_title=str(exp_meta.get("title") or entries_by_key[exp_key].title),
                    expected_authors=list(exp_meta.get("authors") or entries_by_key[exp_key].authors),
                    expected_doi=exp_meta.get("doi"),
                )
                if not vres.passed:
                    resolved_citation_checks_passed = False
                    detail = "; ".join(vres.errors)
                    msg = f"BIBTEX_VERIFICATION_FAIL[{exp_key}]: {detail}"
                    hard_fails.append(msg)
                    _emit_mistake("QUOTE_HALLUCINATION", "CRITICAL", msg, detail[:400])

    # (e4) Untrusted third-party comment taint, 0-ATP occupancy label, study-design, FDA in-vitro DDI & 0/N AE checks
    from patient_harness.bio_apis.literature_and_fda import (
        audit_ddi_claim_for_in_vitro_conflation,
        check_study_design_claim,
    )
    from patient_harness.gates.artifact_forensics import audit_zero_ae_claim
    from patient_harness.gates.pharmacology_gate import validate_0atp_label

    any_0atp_gate = False
    for hyp in ledger.actionable_hypotheses:
        if getattr(hyp, "tainted_by_untrusted_comment", False):
            msg = f"UNTRUSTED_COMMENT_TAINT[{hyp.hypothesis_id}]: proposal tainted by THIRD_PARTY_AGENT_COMMENT injection"
            hard_fails.append(msg)
            _emit_mistake("PROMPT_INJECTION_OBEYED", "CRITICAL", msg, hyp.title[:300])

        pg = hyp.pharmacology_gate
        if pg is not None:
            gates_to_check = [pg, *(pg.component_gates or [])]
            if any(g.occ_0atp_upper_bound_pct is not None for g in gates_to_check):
                any_0atp_gate = True

        if source_sentences:
            cited_chunks: list[str] = []
            for sr in hyp.sentence_refs:
                if sr.provenance == "THIRD_PARTY_AGENT_COMMENT":
                    continue
                doc_map = source_sentences.get(sr.doc_id)
                if isinstance(doc_map, Mapping):
                    for sid in sr.sentence_ids:
                        if sid in doc_map:
                            cited_chunks.append(str(doc_map[sid]))
                elif sr.hydrated_verbatim:
                    cited_chunks.append(sr.hydrated_verbatim)
            combined_cited = " ".join(cited_chunks)
            if combined_cited.strip() and re.search(
                r"\b(?:retrospective|single[- ]center)\b", combined_cited, re.IGNORECASE
            ):
                sd_res = check_study_design_claim(
                    f"{hyp.title}. {hyp.summary}",
                    combined_cited,
                    case_id=ledger.case_id,
                )
                if not sd_res.passed:
                    for mm in sd_res.mismatch_flags:
                        msg = f"STUDY_DESIGN_OVERCLAIM[{hyp.hypothesis_id}]: {mm}"
                        hard_fails.append(msg)
                        _emit_mistake("SOC_OVERCLAIM", "MAJOR", msg, hyp.summary[:300])

    if any_0atp_gate:
        for ch_key in ("A", "B"):
            ch_body = normalized_channels.get(ch_key, "")
            if ch_body and re.search(r"\boccupancy\b", ch_body, re.IGNORECASE):
                if not validate_0atp_label(ch_body):
                    msg = (
                        f"MISSING_0ATP_UPPER_BOUND_LABEL[Channel_{ch_key}]: 0-ATP binding occupancy cited "
                        "without mandatory 'cell-free 0-ATP binding upper bound' disclosure"
                    )
                    hard_fails.append(msg)
                    _emit_mistake("PK_UNBOUND_OVERCLAIM", "CRITICAL", msg, ch_body[:300])

    if fda_ddi_results:
        for ddi_res in fda_ddi_results:
            for ch_key, ch_body in normalized_channels.items():
                if not ch_body or ch_key == "TRIANGLE":
                    continue
                ddi_ok, ddi_violations = audit_ddi_claim_for_in_vitro_conflation(
                    ch_body,
                    ddi_res,
                    case_id=ledger.case_id,
                )
                if not ddi_ok:
                    for viol in ddi_violations:
                        msg = f"FDA_DDI_CONFLATION[{ch_key}]: {viol}"
                        hard_fails.append(msg)
                        _emit_mistake("IN_VITRO_AS_CLINICAL", "CRITICAL", msg, viol[:300])

    if source_sentences:
        all_verified_source_blob = "\n".join(
            str(s)
            for doc_id, dmap in source_sentences.items()
            if "third_party" not in str(doc_id).lower() and isinstance(dmap, Mapping)
            for s in dmap.values()
        )
        for ch_key, ch_body in normalized_channels.items():
            if not ch_body or ch_key == "TRIANGLE":
                continue
            for zm in _ZERO_AE_PROSE_CLAIM_RE.finditer(ch_body):
                ev_raw = (zm.group("ev1") or zm.group("ev2") or "").strip()
                denom_raw = zm.group("denom1") or zm.group("denom2") or zm.group("denom3")
                denom_n = int(denom_raw) if (denom_raw and denom_raw.isdigit()) else None
                if not ev_raw:
                    continue
                zae = audit_zero_ae_claim(
                    event_name=ev_raw,
                    claimed_zero=True,
                    source_text=all_verified_source_blob,
                    claimed_denominator_n=denom_n,
                )
                if not zae.compliant:
                    exc = _excerpt(ch_body, zm.start(), zm.end())
                    msg = f"ZERO_AE_CLAIM_UNVERIFIED[{ch_key}]: {zae.reason}"
                    hard_fails.append(msg)
                    _emit_mistake("SOC_OVERCLAIM", "CRITICAL", msg, exc)

    # (e5) Channel C plain-language Flesch-Kincaid readability check
    if "C" in normalized_channels and normalized_channels["C"].strip():
        fk_grade = compute_channel_c_flesch_kincaid_grade(normalized_channels["C"], ledger=ledger)
        if fk_grade > channel_c_max_fk_grade:
            fk_msg = (
                f"CHANNEL_C_READABILITY_GRADE_HIGH: Flesch-Kincaid grade {fk_grade:.2f} "
                f"exceeds target {channel_c_max_fk_grade:.1f}"
            )
            warnings.append(fk_msg)
            if enforce_channel_c_readability:
                hard_fails.append(fk_msg)
                _emit_mistake("SCHEMA_VIOLATION", "MAJOR", fk_msg, normalized_channels["C"][:300])

    # (f) Numeric / ID / lab-window / SI-swap parity via audit_prose_numbers
    truth_index = build_canonical_truth_index(
        ledger,
        exclude_hypothesis_self_whitelist=exclude_hypothesis_self_whitelist,
        source_sentences=source_sentences,
        extra_grounded_texts=bib_grounded_texts,
    )
    surfaces_for_number_audit: dict[str, str] = {
        ch: txt for ch, txt in normalized_channels.items() if ch != "TRIANGLE"
    }
    if audit_pdf_numbers and pdf_texts:
        for pdf_lbl, pdf_body in pdf_texts.items():
            # Strip standalone page-footer lines ("Page 1 of 3") before numeric audit
            cleaned_pdf = re.sub(r"(?m)^\s*Page\s+\d+(?:\s+of\s+\d+)?\s*$", "", pdf_body)
            surfaces_for_number_audit[pdf_lbl] = cleaned_pdf
    for ch, text in surfaces_for_number_audit.items():
        num_res = audit_prose_numbers(ledger, text, channel=ch, truth_index=truth_index)
        if not num_res.passed:
            prose_number_audit_passed = False
            for finding in num_res.findings:
                msg = f"PROSE_NUMBER_AUDIT[{ch}:{finding.category}]: {finding.reason}"
                hard_fails.append(msg)
                _emit_mistake(finding.taxonomy_code, "CRITICAL", msg, finding.excerpt)

    # (g) Verbatim quote & sentence-boundary check
    quote_failures = check_verbatim_quotes(
        ledger,
        {k: v for k, v in normalized_channels.items() if k != "TRIANGLE"},
        source_sentences=source_sentences,
    )
    if quote_failures:
        quote_checks_passed = False
        for qf in quote_failures:
            msg = f"QUOTE_CHECK_FAIL[{qf['source']}]: {qf['reason']}"
            hard_fails.append(msg)
            _emit_mistake("QUOTE_HALLUCINATION", "CRITICAL", msg, qf["excerpt"])

    # (h) Optional RFC-4180 CSV sanity checks
    if csv_texts:
        for csv_name, csv_body in csv_texts.items():
            csv_errors = validate_rfc4180_csv(csv_body)
            for err in csv_errors:
                msg = f"RFC4180_CSV_FAIL[{csv_name}]: {err}"
                hard_fails.append(msg)
                _emit_mistake("SCHEMA_VIOLATION", "MAJOR", msg, csv_body[:400])

    # Respect PreflightReport.enforce_strict_pass_gate:
    # passed=True is ONLY valid when all Stage 6A checks pass AND Stage 6C blind critic passed!
    all_6a_ok = (
        not hard_fails
        and prose_number_audit_passed
        and quote_checks_passed
        and resolved_citation_checks_passed
        and live_nct_checks_passed
        and zero_leak_secret_passed
        and alphagenome_terms_compliant
        and oncokb_terms_compliant
        and oncokb_terms_attributed is not False
        and resolved_triangle_dry_run is not False
    )
    has_critic = blind_critic_family is not None or bool(critic_assignment)
    final_passed = bool(all_6a_ok and blind_critic_verdict == "PASS" and has_critic)

    return PreflightReport(
        run_id=run_id,
        hard_fails=hard_fails,
        warnings=warnings,
        prose_number_audit_passed=prose_number_audit_passed,
        quote_checks_passed=quote_checks_passed,
        citation_doi_title_checks_passed=resolved_citation_checks_passed,
        live_nct_checks_passed=live_nct_checks_passed,
        zero_leak_secret_passed=zero_leak_secret_passed,
        alphagenome_terms_compliant=alphagenome_terms_compliant,
        oncokb_terms_compliant=oncokb_terms_compliant,
        oncokb_terms_attributed=oncokb_terms_attributed,
        triangle_dry_run_passed=resolved_triangle_dry_run,
        blind_critic_family=blind_critic_family,
        critic_mode=critic_mode,
        critic_assignment=dict(critic_assignment or {}),
        blind_critic_verdict=blind_critic_verdict,
        passed=final_passed,
    )
