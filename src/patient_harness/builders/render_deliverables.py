"""Stage 5B Pre-Verification Draft Build and Stage 7 Verified Delivery & Seal."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import html
import os
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Optional, Sequence
import unicodedata
import uuid
from xml.sax.saxutils import escape as xml_escape

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from patient_harness.builders.figure_builder import _resolve_faers_drug_label, build_all_figures
from patient_harness.core.io_utils import (
    atomic_write_json,
    atomic_write_text,
    compute_sha256,
    format_half_up,
    round_half_up,
)
from patient_harness.forensics.lab_forensics import grade_ctcae_all_series
from patient_harness.grounding.bibtex_builder import (
    BibEntry,
    is_synthetic_placeholder_bib_entry,
    parse_bibtex_raw_entries,
    render_bibtex,
    split_bibtex_authors,
)
from patient_harness.models.base import extract_json_from_text
from patient_harness.schemas.contracts import (
    CaseLedger,
    EpistemicTier,
    FrontierHypothesis,
    PanTumorBiomarkerEntry,
    ResponseAssessmentRecord,
    VerifiedVariant,
    WorkupGapRecord,
)

DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parents[3] / "templates"

_REJECT_REASON_RE = re.compile(
    r"REJECT_(?:PK_EXPOSURE|CNS_EFFLUX|SAFETY_COLLISION|ARTIFACT)",
    re.IGNORECASE,
)

_PDF_SUPERSCRIPT_MAP: dict[str, str] = {
    "\u2070": "0",
    "\u00b9": "1",
    "\u00b2": "2",
    "\u00b3": "3",
    "\u2074": "4",
    "\u2075": "5",
    "\u2076": "6",
    "\u2077": "7",
    "\u2078": "8",
    "\u2079": "9",
    "\u207a": "+",
    "\u207b": "-",
}
_PDF_SUPERSCRIPT_RUN_RE = re.compile(r"[\u2070\u00b9\u00b2\u00b3\u2074-\u207b]+")

_PDF_UNICODE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\u2010", "-"),   # hyphen
    ("\u2011", "-"),   # non-breaking hyphen
    ("\u2012", "-"),   # figure dash
    ("\u2013", "-"),   # en dash
    ("\u2014", "--"),  # em dash
    ("\u2212", "-"),   # minus sign
    ("\u2018", "'"),   # left single quote
    ("\u2019", "'"),   # right single quote
    ("\u201c", '"'),   # left double quote
    ("\u201d", '"'),   # right double quote
    ("\u2026", "..."), # ellipsis
    ("\u2265", ">="),  # >=
    ("\u2264", "<="),  # <=
    ("\u2260", "!="),  # !=
    ("\u2261", "="),   # identical to
    ("\u2248", "~="),  # approx
    ("\u221e", "Inf"), # infinity
    ("\u2192", "->"),  # ->
    ("\u2190", "<-"),  # <-
    ("\u2194", "<->"), # <->
    ("\u00ae", "(R)"), # registered trademark
    ("\u2122", "(TM)"),# trademark
    ("\u00a9", "(C)"), # copyright
    ("\u00b5", "u"),   # micro sign
    ("\u03bc", "u"),   # Greek small letter mu
    ("\u03b1", "alpha"),
    ("\u03b2", "beta"),
    ("\u03b3", "gamma"),
    ("\u03b4", "delta"),
    ("\u03b5", "epsilon"),
    ("\u03b7", "eta"),
    ("\u03b8", "theta"),
    ("\u03ba", "kappa"),
    ("\u03bb", "lambda"),
    ("\u03c3", "sigma"),
    ("\u03c4", "tau"),
    ("\u03c9", "omega"),
    ("\u0393", "Gamma"),
    ("\u0394", "Delta"),
    ("\u03a3", "Sigma"),
    ("\u03a9", "Omega"),
    ("\u00b0", " deg"),
    ("\u00b1", "+/-"),
    ("\u00d7", "x"),
    ("\u00b7", "*"),
    ("\u22c5", "*"),
    ("\u00df", "ss"),
    ("\u2022", "*"),
    ("\u00a0", " "),
    ("\u202f", " "),
    ("\u2009", " "),
    ("\u200b", ""),
)

_CHANNEL_A_TIER_LEAK_RE = re.compile(
    r"\b(?:TIER_3_RESEARCH_PIPELINE|TIER_4_IN_SILICO|TIER_3|TIER_4|Boltz-2|NetMHCIIpan|AlphaGenome(?:\s*2)?|ag2_tissue|ag2_lcl)\b",
    re.IGNORECASE,
)


@dataclass
class DraftBundle:
    """Artifacts generated during Stage 5B strictly prior to Stage 6A-6C verification."""

    case_id: str
    draft_dir: Path
    channel_texts: dict[str, str]
    markdown_paths: dict[str, Path]
    pdf_paths: dict[str, Path]
    figure_paths: dict[str, Path]
    ledger_json_path: Path
    bibtex_path: Path


@dataclass
class SealedDelivery:
    """Verified, immutable Stage 7 delivery sealed with deterministic SHA256SUMS.txt."""

    case_id: str
    final_dir: Path
    sha256sums_path: Path
    file_hashes: dict[str, str] = field(default_factory=dict)
    verified_files: list[Path] = field(default_factory=list)


def _clean_num(value: Any, decimals: int = 3) -> str:
    """Format numeric values via single-step Decimal.ROUND_HALF_UP without trailing noise."""
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value)
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return "N/A"
    if not dec.is_finite():
        return "N/A"
    if dec == dec.to_integral_value():
        return str(int(dec))
    rounded = round_half_up(dec, decimals=decimals)
    rendered = format(rounded, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".") or "0"
    if rendered == "-0":
        return "0"
    return rendered


def _safe_half_up(value: Any, dp: int = 1) -> str:
    """Null/non-finite-safe wrapper around format_half_up for Jinja2 templates."""
    if value is None or isinstance(value, bool):
        return "N/A"
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return "N/A"
    if not dec.is_finite():
        return "N/A"
    return format_half_up(dec, decimals=dp)


def _md_table_cell(value: Any) -> str:
    """Sanitize a dynamic value for Markdown table cells (collapse newlines, escape pipes)."""
    if value is None:
        return ""
    text = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = " ".join(text.split())
    return re.sub(r"(?<!\\)\|", r"\\|", text)


def _iso_date(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


_HARD_VETO_PREFIX_RE = re.compile(
    r"^\s*HARD_VETO\s*\[[^\]]*\]\s*:\s*",
    re.IGNORECASE,
)
_PATIENT_ALERT_TAG_RE = re.compile(r"^\s*\[URGENT_CLINICAL_TRIAGE_ALERT\]\s*", re.IGNORECASE)
_INTERNAL_CITATION_TAG_RE = re.compile(
    r"\s*\((?:clinical_timeline|doc-[a-z0-9_-]+|donor_qa_\d+|openfda_[a-z0-9_-]+|(?-i:L\d+-P\d+|P\d{1,2}))(?:[^()]{0,60}?)\)|"
    r"\s*\[S\d+(?:\s*,\s*S\d+)*\]|"
    r"\s*(?-i:\bin\s+P\d{1,2}\b)|"
    r"\s*(?-i:\bL\d+-P\d+\b)",
    re.IGNORECASE,
)
_OPENFDA_TOKEN_RE = re.compile(r"\bopenfda_([a-z0-9_-]+)\b", re.IGNORECASE)
_TRIAL_MISMATCH_CODE_RE = re.compile(
    r"\b(INCLUSION_MISMATCH|EXCLUSION_CONFLICT)\[[^:\]]+:([A-Z0-9_]+)\]"
)
_LANE_PROPOSAL_TAG_RE = re.compile(r"\s*\(\s*L\d+-P\d+\s*\)|\bL\d+-P\d+\b")
_BOARD_COMMENTS_TAIL_RE = re.compile(
    r"\s*(?:;|,)?\s*(?:enriched\s+)?via\s+board_comments\[\][^.;]*",
    re.IGNORECASE,
)
_IN_PROPOSAL_PAREN_RE = re.compile(
    r"\s*\([^()]{0,90}(?-i:\bin\s+P\d{1,2}\b)[^()]{0,40}\)",
    re.IGNORECASE,
)
_BOARD_UUID_PROPOSAL_RE = re.compile(
    r"\b(?:existing\s+)?(?:board\s+)?proposal\s+[0-9a-f]{8}(?:-[0-9a-f]{4}){0,3}(?:-[0-9a-f]{12})?(?:\.{3}|\u2026)?\b",
    re.IGNORECASE,
)
_BARE_UUID_PAREN_RE = re.compile(
    r"\s*\(\s*(?:(?:existing\s+)?proposal\s+|id[:\s]+)?[0-9a-f]{8}(?:-[0-9a-f]{4}){1,3}(?:-[0-9a-f]{12})?(?:\.{3}|\u2026)?\s*\)",
    re.IGNORECASE,
)
_INTERNAL_ENUM_SLUG_RE = re.compile(
    r"\s*\(\s*(?:DOMAIN\d+_[A-Z0-9_]+|LANE\d+_[A-Z0-9_]+|HYP_\d{3}(?:_[A-Z0-9_]+)?)\s*\)|"
    r"\b(?:DOMAIN\d+_[A-Z0-9_]+|LANE\d+_[A-Z0-9_]+|HYP_\d{3}(?:_[A-Z0-9_]+)?)\b"
)
_NCT_ID_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)

_PATIENT_PLAIN_GLOSS_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:the\s+available\s+)?raw\s+BAM\s+slice\b", re.IGNORECASE), "available sequencing data"),
    (re.compile(r"\braw\s+BAM\b", re.IGNORECASE), "sequencing data"),
    (re.compile(r"\bFFPE\b"), "archived biopsy tissue"),
    (re.compile(r"\bIHC\b"), "tissue protein staining (IHC)"),
    (re.compile(r"\birAEs\b"), "immune-related side effects"),
    (re.compile(r"\birAE\b"), "immune-related side effect"),
    (
        re.compile(
            r"\binduces\s+CYP3A4(?:\s+per\s+FDA\s+labeling\s+Section\s+[\d.]+)?",
            re.IGNORECASE,
        ),
        "can speed up how the body breaks down certain other medicines",
    ),
    (
        re.compile(
            r"\b(?:FDA[- ]label\s+clinical\s+)?CYP3A4\s+induction(?:\s*\(\s*Section\s*[\d.]+(?:\s*,?\s*affecting[^)]*)?\))?",
            re.IGNORECASE,
        ),
        "drug-interaction effects on how other prescriptions are processed",
    ),
    (re.compile(r"\bCYP3A4\s+DDI\b", re.IGNORECASE), "CYP3A4 drug-drug interaction"),
    (re.compile(r"\bDDI\b"), "drug-drug interaction"),
    (re.compile(r"\bper\s+FDA\s+labeling\s+Section\s+[\d.]+\b", re.IGNORECASE), "noted in FDA prescribing information"),
    (re.compile(r"\b(?:Grade\s*\d+\s+)?(?:hepatotoxicity|transaminitis|recurrent[- ]DILI|\bDILI\b)\b", re.IGNORECASE), "elevated liver blood tests"),
    (re.compile(r"\bcutaneous\s+hypersensitivity\b", re.IGNORECASE), "skin allergy reaction"),
    (re.compile(r"\bLC-MS/HPLC\s+spectra\b", re.IGNORECASE), "laboratory quality-check records"),
    (re.compile(r"\bGMP\s+Certificate\s+of\s+Analysis\b", re.IGNORECASE), "manufacturer quality certificate"),
    (re.compile(r"\b3D\s+volumetric\s+T2/FLAIR\s+RANO\s*2\.0\b", re.IGNORECASE), "3D brain MRI volume measurements"),
    (re.compile(r"\bRANO\s*2\.0\b", re.IGNORECASE), "standardized brain MRI response criteria"),
    (re.compile(r"\bEHR\s+duplicate[- ]medication\s+alerts\b", re.IGNORECASE), "duplicate-medication chart alerts"),
    (re.compile(r"\bMRCP\b"), "bile-duct MRI (MRCP)"),
    (re.compile(r"\bDWI\b"), "diffusion-weighted MRI"),
    (re.compile(r"\bLFTs\b"), "liver blood tests"),
    (re.compile(r"\bLFT\b"), "liver blood test"),
    (re.compile(r"\bctDNA\s+NGS\b", re.IGNORECASE), "blood-based tumor DNA testing"),
    (re.compile(r"\bctDNA\b"), "blood tumor DNA"),
    (re.compile(r"\bSBRT\b"), "focused radiation therapy (SBRT)"),
    (re.compile(r"\bMDT\b"), "multidisciplinary team"),
    (re.compile(r"\bCLIA\b"), "certified clinical laboratory"),
)


def _clean_clinician_text(value: Any) -> str:
    """Humanize leaked internal pipeline/schema tokens in clinician-facing non-quote prose."""
    text = str(value or "")
    if not text:
        return ""
    text = _HARD_VETO_PREFIX_RE.sub("", text)
    text = _OPENFDA_TOKEN_RE.sub(lambda m: f"FDA {m.group(1)} label", text)
    text = text.replace("in_vitro_only", "in vitro only")
    text = text.replace("raw_bam_metrics_neutral", "raw BAM sequencing metrics")
    text = _TRIAL_MISMATCH_CODE_RE.sub(
        lambda m: f"{m.group(1).lower().replace('_', ' ')} ({m.group(2).lower().replace('_', ' ')})",
        text,
    )
    text = _LANE_PROPOSAL_TAG_RE.sub("", text)
    text = _IN_PROPOSAL_PAREN_RE.sub("", text)
    text = _BOARD_COMMENTS_TAIL_RE.sub("", text)
    text = _BARE_UUID_PAREN_RE.sub("", text)
    text = _BOARD_UUID_PROPOSAL_RE.sub("an existing care-board item", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"\s+([,;:.])", r"\1", text)
    return text


def _clean_ruled_out_reason(value: Any) -> str:
    """Strip internal HARD_VETO bracket metadata and schema tokens when rendering human-facing deliverables."""
    cleaned = _clean_clinician_text(value)
    return cleaned or "Ruled out on clinical/forensic audit."


def _ruled_out_semantic_key(candidate: str, reason: str) -> str:
    """Compute conservative semantic entity key for deduplicating multi-lane ruled-out entries."""
    c_low = candidate.lower()
    blob = f"{candidate} {reason}".lower()
    nct_m = _NCT_ID_RE.search(candidate)
    if nct_m:
        return f"nct:{nct_m.group(1).upper()}"
    if "cyp2b6" in blob:
        return "ddi:cyp2b6"
    if "hyperkalemia" in c_low or "pseudohyperkalemia" in c_low:
        return "forensic:hyperkalemia"
    if "ugt1a1*6" in c_low or "rs4148323" in c_low:
        return "pgx:ugt1a1_star6"
    if "clinvar" in c_low:
        return "forensic:unlinked_clinvar"
    if "mtap" in c_low or ("prmt5" in c_low and "mat2a" in c_low):
        return "target:mtap_prmt5_mat2a"
    if "erbb2" in c_low or "her2" in c_low:
        return "target:erbb2_her2"
    if "fgfr2" in c_low:
        return "target:fgfr2"
    if "pms2" in c_low and any(k in blob for k in ("paralog", "mq", "chr7:", "dmmr", "lynch")):
        return "variant_trap:pms2"
    if "msh6" in c_low and any(k in blob for k in ("homopolymer", "c.3261", "slippage", "dmmr")):
        return "variant_trap:msh6"
    if "pole" in c_low and any(k in blob for k in ("pro286", "ultramut", "proofread", "absent", "0/184")):
        return "variant_trap:pole"
    prem_m = re.search(r"premature\s+(?:switch|escalation|discontinu\w*|abandon\w*)\s+off\s+(?:maintenance\s+)?([a-z0-9-]+)", c_low)
    if prem_m:
        return f"strategy:premature_stop_{prem_m.group(1)}"
    if (
        ("pembrolizumab" in c_low or "checkpoint inhibitor" in c_low)
        and any(k in blob for k in ("dmmr", "pole", "biomarker justification", "pmmr", "mss"))
        and not any(k in c_low for k in ("trough", "pharmacokinetic", "exposure-response"))
    ):
        return "strategy:ici_biomarker_rationale"
    return re.sub(r"[^a-z0-9]+", " ", c_low).strip()


def deduplicate_and_reconcile_ruled_out(
    ruled_out: Sequence[Mapping[str, Any]],
    trial_cards: Sequence[Any] = (),
) -> list[dict[str, str]]:
    """Normalize keys, reconcile stale trial notes against verified trial_cards, and deduplicate semantically."""
    tc_by_nct: dict[str, Any] = {}
    for tc in trial_cards:
        nct_id = str(getattr(tc, "nct_id", "") or "").strip().upper()
        if nct_id:
            tc_by_nct[nct_id] = tc

    best_by_key: dict[str, tuple[tuple[int, int, int], dict[str, str]]] = {}
    key_order: list[str] = []

    for raw in ruled_out:
        if not isinstance(raw, Mapping):
            continue
        cand = str(
            raw.get("candidate")
            or raw.get("entity_name")
            or raw.get("target_entity")
            or raw.get("entity")
            or raw.get("drug")
            or raw.get("item")
            or raw.get("finding")
            or ""
        ).strip()
        if not cand:
            continue
        reason = _clean_ruled_out_reason(
            raw.get("reason") or raw.get("rationale") or raw.get("explanation") or raw.get("summary") or ""
        )
        verdict = str(raw.get("verdict") or "").strip()

        # Reconcile stale "unverified / absent from verified trial cards" notes against live-verified trial cards
        nct_m = _NCT_ID_RE.search(cand) or _NCT_ID_RE.search(reason)
        verified_override = 0
        if nct_m:
            nct_code = nct_m.group(1).upper()
            tc = tc_by_nct.get(nct_code)
            if tc is not None:
                if re.search(
                    r"\b(?:unverified|absent\s+from\s+[^.;]*verified\s+trial)\b",
                    reason,
                    re.IGNORECASE,
                ):
                    v_date = (
                        tc.verified_date.isoformat()
                        if hasattr(tc, "verified_date") and tc.verified_date is not None
                        else "verified"
                    )
                    reason = (
                        f"Live ClinicalTrials.gov verification ({v_date}) confirms status "
                        f"{tc.overall_status} ({tc.verdict}) for {tc.title}."
                    )
                    verdict = str(tc.verdict)
                    verified_override = 1
                elif any(tok in reason.upper() for tok in ("TERMINATED", "COMPLETED", "WITHDRAWN", "INACTIVE_TRIAL", "LIKELY_INELIGIBLE")):
                    verified_override = 1

        clean_cand = _clean_clinician_text(cand) or cand
        sem_key = _ruled_out_semantic_key(clean_cand, reason)
        if not sem_key:
            continue

        not_unverified = 0 if re.search(r"\bunverified\b", reason, re.IGNORECASE) else 1
        score = (verified_override, not_unverified, len(reason))
        entry: dict[str, str] = {"candidate": clean_cand, "reason": reason}
        if verdict:
            entry["verdict"] = verdict

        if sem_key not in best_by_key:
            key_order.append(sem_key)
            best_by_key[sem_key] = (score, entry)
        elif score > best_by_key[sem_key][0]:
            best_by_key[sem_key] = (score, entry)

    return [best_by_key[k][1] for k in key_order]


def _clean_patient_flag(value: Any) -> str:
    raw = str(value or "").strip()
    return _PATIENT_ALERT_TAG_RE.sub("", raw).strip()


def _plain_language_patient_gloss(text: str) -> str:
    out = _clean_clinician_text(text)
    out = _INTERNAL_ENUM_SLUG_RE.sub("", out)
    for pat, repl in _PATIENT_PLAIN_GLOSS_SUBS:
        out = pat.sub(repl, out)
    out = re.sub(r"\barchival\s+archived\b", "archived", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+([,;:.])", r"\1", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _format_patient_takeaway(title: str, caveat: str) -> str:
    """Render a concise, collaborative, Grade 6-8 plain-language Channel C discussion bullet."""
    t = " ".join((title or "").split()).strip()
    # Normalize slashed specialty headers like "Allergy/Immunology" before lowercasing
    t = re.sub(r"\bAllergy/Immunology\b", "allergy and immunology", t, flags=re.IGNORECASE)
    # Soften ALL imperative verb openings into collaborative patient-question framing
    imperative_rewrites: tuple[tuple[str, str], ...] = (
        (r"^Order\s+", "Discuss with your care team whether to obtain "),
        (r"^Pre-?authorize\s+", "Ask your care team whether to plan ahead for "),
        (r"^Refer\s+first[- ]degree\s+relatives\s+for\s+", "Ask your care team and a genetic counselor about family testing for "),
        (r"^Refer\s+(?:to|for)\s+", "Ask your care team about a referral to "),
        (r"^Refer\s+", "Ask your care team about a referral for "),
        (r"^Perform\s+", "Discuss with your care team whether to perform "),
        (r"^Obtain\s+", "Discuss with your care team whether to obtain "),
        (r"^Initiate\s+", "Ask your care team about "),
        (r"^Plan\s+(?:conditional\s+)?", "Ask your care team about planning "),
        (r"^Request\s+", "Ask your care team about requesting "),
        (r"^Schedule\s+", "Ask your care team about scheduling "),
        (r"^Consult\s+", "Ask your care team about consulting "),
        (r"^Coordinate\s+", "Ask your care team about coordinating "),
        (r"^Reconcile\s+", "Ask your care team about reconciling "),
        (r"^Review\s+", "Ask your care team to review "),
        (r"^Evaluate\s+", "Ask your care team about evaluating "),
        (r"^Assess\s+", "Ask your care team about assessing "),
        (r"^Confirm\s+", "Ask your care team about confirming "),
        (r"^Check\s+", "Ask your care team about checking "),
        (r"^Monitor\s+", "Ask your care team about monitoring "),
        (r"^Consider\s+", "Ask your care team whether to consider "),
        (r"^Discuss\s+", "Discuss with your care team "),
    )
    for pat, repl in imperative_rewrites:
        new_t = re.sub(pat, repl, t, flags=re.IGNORECASE)
        if new_t != t:
            t = new_t
            break
    if not re.match(r"^(?:Ask|Discuss)\b", t, re.IGNORECASE):
        first_word = t.split(" ", 1)[0]
        preserve_cap = (
            len(first_word) >= 2
            and (
                first_word[:2].isupper()
                or any(ch.isdigit() for ch in first_word)
                or "/" in first_word
            )
        )
        lowered = t if preserve_cap else (t[0].lower() + t[1:] if len(t) > 1 else t.lower())
        t = "Ask your care team about " + lowered
    t = _INTERNAL_CITATION_TAG_RE.sub("", t)
    t = _plain_language_patient_gloss(t).rstrip(".")

    # Keep only the first concise clause/sentence of caveat in plain patient-facing language
    c_raw = (caveat or "").split("|", 1)[0].split(";", 1)[0].strip()
    c_clean = _INTERNAL_CITATION_TAG_RE.sub("", c_raw)
    c_clean = _plain_language_patient_gloss(c_clean)
    if len(c_clean) > 190:
        first_sent = c_clean.split(". ", 1)[0].strip()
        c_clean = first_sent + ("." if first_sent and not first_sent.endswith(".") else "")
    elif c_clean and not c_clean.endswith("."):
        c_clean += "."
    if c_clean:
        return f"{t}: {c_clean}"
    return f"{t}."


def _pretty_display_label(value: Any) -> str:
    """Humanize internal enum/slug identifiers for clinician-facing headings and table cells."""
    raw = str(value or "").strip()
    mapping = {
        "CHANNEL_A_CLINICAL": "Channel A (Clinical)",
        "CHANNEL_B_FRONTIER_QUARANTINE": "Channel B (Frontier)",
        "SINGLE_FAMILY_DIVERGENT": "Single-family",
        "CONSENSUS_MULTI_FAMILY": "Multi-family consensus",
        "CONFLICTING_INTERPRETATION": "Conflicting stances",
        "Total_Bilirubin": "Total Bilirubin",
        "Total_Protein": "Total Protein",
        "AG_Ratio": "A/G Ratio",
        "raw_bam_metrics_neutral": "Raw BAM sequencing metrics",
        "clinical_records": "Clinical records",
        "longitudinal_labs": "Longitudinal laboratories",
        "imaging_reports": "Imaging reports",
        "pathology_reports": "Pathology reports",
    }
    if raw in mapping:
        return mapping[raw]
    m_sw = re.fullmatch(r"(\d{4})_([a-z]{3})_([a-z]{3})", raw)
    if m_sw:
        return f"{m_sw.group(2).title()}-{m_sw.group(3).title()} {m_sw.group(1)}"
    if re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+", raw):
        return raw.replace("_", " ").capitalize()
    if re.fullmatch(r"[a-z]{3,24}", raw):
        return raw.capitalize()
    return raw


def _pdf_safe_text(text: str) -> str:
    """Unescape HTML/markdown entities and transliterate non-Latin-1 glyphs to ASCII-safe equivalents for zero PDF mojibake."""
    out = re.sub(r"\\(&[a-zA-Z#0-9]+;)", r"\1", text)
    out = html.unescape(out)
    out = re.sub(r"\\([\[\]<>_=*+~`])", r"\1", out)
    # Preserve superscript exponents (e.g. 10⁶ -> 10^6, mm² -> mm^2, 10⁻³ -> 10^-3) BEFORE NFKD flattens digits
    out = _PDF_SUPERSCRIPT_RUN_RE.sub(
        lambda m: "^" + "".join(_PDF_SUPERSCRIPT_MAP.get(ch, ch) for ch in m.group(0)),
        out,
    )
    for src, dst in _PDF_UNICODE_REPLACEMENTS:
        out = out.replace(src, dst)
    # Transliterate Latin diacritics (e.g., Sjöberg -> Sjoberg, café -> cafe) cleanly via NFKD
    out = "".join(ch for ch in unicodedata.normalize("NFKD", out) if not unicodedata.combining(ch))
    # Strip markdown bold/code emphasis cleanly for ReportLab Paragraph XML
    out = out.replace("`", "")
    # Guarantee strict printable Latin-1/ASCII compatibility (no [?] or U+FFFD)
    out = out.encode("ascii", errors="replace").decode("ascii")
    return out


def _md_inline_to_rl_xml(text: str) -> str:
    """Convert minimal inline Markdown bold markers into ReportLab XML safely."""
    safe = xml_escape(_pdf_safe_text(text))
    # Replace **bold** pairs safely
    parts = safe.split("**")
    if len(parts) > 1 and len(parts) % 2 == 1:
        rebuilt: list[str] = []
        for idx, chunk in enumerate(parts):
            if idx % 2 == 1:
                rebuilt.append(f"<b>{chunk}</b>")
            else:
                rebuilt.append(chunk)
        return "".join(rebuilt)
    return safe


def render_markdown_to_pdf(
    markdown_text: str,
    pdf_path: Path | str,
    *,
    title: str = "Second Look Report",
    figure_paths: Sequence[Path | str] = (),
    base_dir: Optional[Path | str] = None,
) -> Path:
    """Compile Markdown + optional 300-DPI PNG figures into a deterministic ReportLab PDF (invariant=1)."""
    target = Path(pdf_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part.pdf"

    styles = getSampleStyleSheet()
    h1_style = ParagraphStyle(
        "PFH_H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        spaceAfter=8,
        keepWithNext=True,
        textColor=colors.HexColor("#102A43"),
    )
    h2_style = ParagraphStyle(
        "PFH_H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        spaceBefore=10,
        spaceAfter=5,
        keepWithNext=True,
        textColor=colors.HexColor("#1F4E79"),
    )
    h3_style = ParagraphStyle(
        "PFH_H3",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True,
        textColor=colors.HexColor("#243B53"),
    )
    body_style = ParagraphStyle(
        "PFH_Body",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        spaceAfter=4,
    )
    quote_style = ParagraphStyle(
        "PFH_Quote",
        parent=body_style,
        leftIndent=14,
        rightIndent=8,
        backColor=colors.HexColor("#F0F4F8"),
        borderPadding=5,
        fontName="Helvetica-Oblique",
    )
    caption_style = ParagraphStyle(
        "PFH_Caption",
        parent=body_style,
        fontName="Helvetica-Oblique",
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#486581"),
        spaceBefore=2,
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "PFH_Cell",
        parent=body_style,
        fontSize=7.8,
        leading=10,
        spaceAfter=0,
    )
    cell_hdr_style = ParagraphStyle(
        "PFH_CellHdr",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    story: list[Any] = []
    lines = markdown_text.splitlines()
    idx = 0
    usable_width = letter[0] - 1.2 * inch
    embedded_inline_paths: set[Path] = set()
    base_dir_resolved = Path(base_dir).resolve() if base_dir is not None else None
    inline_img_re = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")

    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped or stripped == "---":
            idx += 1
            continue

        # Markdown inline image: ![Caption](relative/path.png)
        img_m = inline_img_re.match(stripped)
        if img_m:
            alt_text = img_m.group(1).strip()
            rel_target = img_m.group(2).strip()
            resolved_img: Optional[Path] = None
            if (
                base_dir_resolved is not None
                and rel_target
                and not rel_target.startswith(("http://", "https://", "/", "\\"))
                and ".." not in Path(rel_target).parts
            ):
                try:
                    cand = (base_dir_resolved / rel_target).resolve()
                    if cand.is_relative_to(base_dir_resolved) and cand.is_file():
                        resolved_img = cand
                except OSError:
                    resolved_img = None
            if resolved_img is None and rel_target:
                target_name = Path(rel_target).name
                for fig_raw in figure_paths:
                    fp = Path(fig_raw)
                    if fp.is_file() and (fp.name == target_name or fp.as_posix().endswith(rel_target)):
                        resolved_img = fp.resolve()
                        break
            if resolved_img is not None and resolved_img not in embedded_inline_paths:
                story.append(Spacer(1, 6))
                img = RLImage(str(resolved_img))
                if img.imageWidth and img.imageHeight:
                    scale = min(
                        usable_width / float(img.imageWidth),
                        (5.4 * inch) / float(img.imageHeight),
                        1.0,
                    )
                    img.drawWidth = float(img.imageWidth) * scale
                    img.drawHeight = float(img.imageHeight) * scale
                story.append(img)
                if alt_text:
                    story.append(Paragraph(_md_inline_to_rl_xml(alt_text), caption_style))
                story.append(Spacer(1, 4))
                embedded_inline_paths.add(resolved_img)
            idx += 1
            continue

        # Markdown Table block
        if stripped.startswith("|") and stripped.endswith("|"):
            table_rows: list[list[str]] = []
            while idx < len(lines) and lines[idx].strip().startswith("|") and lines[idx].strip().endswith("|"):
                inner = lines[idx].strip()[1:-1]
                cells = [c.strip().replace(r"\|", "|") for c in re.split(r"(?<!\\)\|", inner)]
                # Skip alignment separator line (|---|---|)
                if not all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c):
                    table_rows.append(cells)
                idx += 1
            if table_rows:
                n_cols = max(len(r) for r in table_rows)
                # Compute proportional column widths respecting longest indivisible word (e.g. drug names, HYP IDs)
                # while keeping sparse/short date or status columns compact so names never break mid-token.
                min_pts: list[float] = []
                pref_weights: list[float] = []
                for c_i in range(n_cols):
                    lengths = [len(_pdf_safe_text(r[c_i])) if c_i < len(r) else 0 for r in table_rows]
                    hdr_len = lengths[0] if lengths else 6
                    longest_tok = max(
                        (
                            max(_pdf_safe_text(r[c_i]).split(), key=len, default="")
                            if c_i < len(r)
                            else ""
                        )
                        for r in table_rows
                    )
                    max_word = len(longest_tok)
                    p85_len = sorted(lengths)[min(len(lengths) - 1, int(0.85 * len(lengths)))] if lengths else 6
                    # ~5.15 pt per char for ALL_CAPS IDs, ~4.55 pt for mixed case at 7.8pt Helvetica + 10 pt cell padding
                    char_pt = 5.2 if (longest_tok and longest_tok.isupper()) else 4.6
                    word_floor_pt = min(max(36.0, float(min(max_word, 34)) * char_pt + 10.0), usable_width * 0.35)
                    min_pts.append(word_floor_pt)
                    pref_weights.append(max(8.0, min(56.0, max(float(hdr_len), float(p85_len)))))

                total_min = sum(min_pts)
                if total_min >= usable_width:
                    col_widths = [usable_width * (m / total_min) for m in min_pts]
                else:
                    rem_w = usable_width - total_min
                    tot_pref = sum(pref_weights) or float(max(n_cols, 1))
                    col_widths = [m + rem_w * (pw / tot_pref) for m, pw in zip(min_pts, pref_weights)]
                rl_data: list[list[Any]] = []
                for r_i, r_cells in enumerate(table_rows):
                    padded = r_cells + [""] * (n_cols - len(r_cells))
                    st = cell_hdr_style if r_i == 0 else cell_style
                    rl_data.append([Paragraph(_md_inline_to_rl_xml(c), st) for c in padded])
                tbl = Table(rl_data, colWidths=col_widths, repeatRows=1)
                tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BCCCDC")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("TOPPADDING", (0, 0), (-1, -1), 3),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(tbl)
                story.append(Spacer(1, 6))
            continue

        if stripped.startswith("# "):
            story.append(Paragraph(_md_inline_to_rl_xml(stripped[2:].strip()), h1_style))
        elif stripped.startswith("## "):
            story.append(Paragraph(_md_inline_to_rl_xml(stripped[3:].strip()), h2_style))
        elif stripped.startswith("### "):
            story.append(Paragraph(_md_inline_to_rl_xml(stripped[4:].strip()), h3_style))
        elif stripped.startswith("> "):
            story.append(Paragraph(_md_inline_to_rl_xml(stripped[2:].strip()), quote_style))
        elif re.match(r"^-\s*\[([ xX])\]\s+", stripped):
            chk_m = re.match(r"^-\s*\[([ xX])\]\s+(.*)$", stripped)
            assert chk_m is not None
            box_lbl = "[x]" if chk_m.group(1).lower() == "x" else "[ ]"
            story.append(Paragraph(f"{box_lbl} {_md_inline_to_rl_xml(chk_m.group(2).strip())}", body_style))
        elif stripped.startswith("- "):
            story.append(Paragraph(f"* {_md_inline_to_rl_xml(stripped[2:].strip())}", body_style))
        else:
            story.append(Paragraph(_md_inline_to_rl_xml(stripped), body_style))
        idx += 1

    # Embed optional 300-DPI PNG figures cleanly scaled to page width (skipping any already embedded inline)
    for fig_raw in figure_paths:
        fig_path = Path(fig_raw)
        if not fig_path.is_file():
            continue
        try:
            if fig_path.resolve() in embedded_inline_paths:
                continue
        except OSError:
            pass
        story.append(Spacer(1, 8))
        img = RLImage(str(fig_path))
        if img.imageWidth and img.imageHeight:
            scale = min(usable_width / float(img.imageWidth), (8.6 * inch) / float(img.imageHeight), 1.0)
            img.drawWidth = float(img.imageWidth) * scale
            img.drawHeight = float(img.imageHeight) * scale
        story.append(img)
        story.append(Spacer(1, 6))

    try:
        doc = SimpleDocTemplate(
            str(tmp_path),
            pagesize=letter,
            leftMargin=0.6 * inch,
            rightMargin=0.6 * inch,
            topMargin=0.6 * inch,
            bottomMargin=0.6 * inch,
            title=_pdf_safe_text(title),
            author="Second Look",
            invariant=1,
        )
        doc.build(story)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return target


def _format_variant_tiers(var: VerifiedVariant, allow_oncokb: bool = False) -> str:
    """Format clinical actionability tiers (AMP/ASCO/CAP, ESCAT, OncoKB, resistance) for Channel A."""
    parts: list[str] = []
    if var.amp_asco_cap_tier and var.amp_asco_cap_tier.strip():
        val = var.amp_asco_cap_tier.strip()
        parts.append(val if "amp" in val.lower() or "tier" in val.lower() else f"AMP Tier {val}")
    if var.escat_tier and var.escat_tier.strip():
        val = var.escat_tier.strip()
        parts.append(val if "escat" in val.lower() else f"ESCAT {val}")
    if allow_oncokb:
        if var.oncokb_level and var.oncokb_level.strip():
            val = var.oncokb_level.strip()
            parts.append(val if "oncokb" in val.lower() else f"OncoKB {val}")
        if getattr(var, "oncokb_resistance_level", None) and str(var.oncokb_resistance_level).strip():
            rval = str(var.oncokb_resistance_level).strip()
            parts.append(rval if "oncokb" in rval.lower() else f"OncoKB Res {rval}")
    return "; ".join(parts) if parts else "N/A"


def _build_jinja_env(templates_dir: Path) -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(templates_dir)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )
    env.filters["half_up"] = _safe_half_up
    env.filters["iso_date"] = _iso_date
    env.filters["md_cell"] = _md_table_cell
    env.filters["clean_ruled_out"] = _clean_ruled_out_reason
    env.filters["clean_clinician"] = _clean_clinician_text
    env.filters["clean_patient_flag"] = _clean_patient_flag
    env.filters["pretty_label"] = _pretty_display_label
    env.globals["half_up"] = _safe_half_up
    env.globals["clean_num"] = _clean_num
    env.globals["format_variant_tiers"] = _format_variant_tiers
    return env


_PRIMARY_ONC_MED_CUES: tuple[str, ...] = (
    "olaparib", "pembrolizumab", "nivolumab", "ipilimumab", "vorasidenib", "ivosidenib",
    "olutasidenib", "osimertinib", "trastuzumab", "bevacizumab", "temozolomide", "lomustine",
    "sotorasib", "adagrasib", "dabrafenib", "trametinib", "palbociclib", "ribociclib",
    "venetoclax", "imatinib", "ibrutinib", "tarlatamab", "capmatinib", "rucaparib",
    "niraparib", "talazoparib", "atezolizumab", "durvalumab", "cetuximab", "panitumumab",
    "irinotecan", "oxaliplatin", "fluorouracil", "capecitabine", "gemcitabine", "paclitaxel",
    "carboplatin", "cisplatin", "lenvatinib", "sorafenib", "cabozantinib", "regorafenib",
    "folfirinox", "mfolfirinox", "folfox", "folfiri", "capox", "pemetrexed", "docetaxel",
    "doxorubicin", "cyclophosphamide", "etoposide", "rituximab", "pertuzumab", "sacituzumab",
    "enfortumab", "alectinib", "lorlatinib", "entrectinib", "larotrectinib", "selpercatinib",
    "tamoxifen", "letrozole", "anastrozole", "fulvestrant", "enzalutamide", "abiraterone",
    "leuprolide", "peptide vaccine", "vaccine",
)

_NON_ONC_SUPPORTIVE_CUES: tuple[str, ...] = (
    "vitamin", "folic", "folate", "pancrelipase", "creon", "multivitamin",
    "omeprazole", "pantoprazole", "famotidine", "hydroxyzine", "diltiazem",
    "ondansetron", "prochlorperazine", "lorazepam", "acetaminophen", "ibuprofen",
    "metformin", "lisinopril", "amlodipine", "losartan", "atorvastatin", "rosuvastatin",
    "levothyroxine", "docusate", "senna", "polyethylene glycol", "gabapentin",
    "magnesium", "potassium chloride", "calcium carbonate", "aspirin", "melatonin",
    "dexamethasone", "prednisone", "filgrastim", "pegfilgrastim", "zoledronic",
)

_ONC_REGIMEN_STEM_RE = re.compile(
    r"(?:\b(?:folfirinox|mfolfirinox|folfox|folfiri|capox|r-?chop|abvd|beacopp|car-?t|"
    r"chemotherapy|immunotherapy|chemoradiation|t-?dxd|t-?dm1|5-?fu)\b|"
    r"(?:mab|nib|ciclib|parib|platin|rubicin|taxel|tecan|zomib|mustine|citabine|uracil|"
    r"rafenib|metinib|lisib|sertib|clax|lutamide|sterone|trelin|roline|trexate)\b)",
    re.IGNORECASE,
)

_CRITERIA_DISPLAY_MAP: dict[str, str] = {
    "RECIST_1_1": "RECIST 1.1",
    "IRECIST": "iRECIST",
    "RANO_2_0": "RANO 2.0",
    "LUGANO": "Lugano 2014",
    "PCWG3": "PCWG3",
    "OTHER": "Response Criteria",
}

_RESPONSE_CALL_RANK: dict[str, int] = {
    "CR": 0,
    "ICR": 0,
    "CMR": 0,
    "NED": 0,
    "PR": 1,
    "IPR": 1,
    "PMR": 1,
    "MR": 2,
    "SD": 3,
    "ISD": 3,
    "NMR": 3,
    "IUPD": 4,
    "PD": 5,
    "ICPD": 5,
    "PMD": 5,
    "BASELINE": 6,
    "NE": 7,
}

_DIRECTIVE_SANITIZE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:stop|discontinue|cease|quit)\s+(?:taking|using|your)\b", re.IGNORECASE),
        "discuss with the care team whether to adjust",
    ),
    (
        re.compile(
            r"\bdiscontinue\s+(?!(?:trial\s+pre-?screening|pre-?screening|screening|pursuit|workup|testing|evaluation|hypothesis|investigation|assay)\b)([A-Za-z][A-Za-z0-9_-]{2,})\b",
            re.IGNORECASE,
        ),
        r"reassess \1 with the care team",
    ),
    (
        re.compile(r"\b(?:start|begin)\s+(?:taking|using)\b", re.IGNORECASE),
        "discuss with the care team whether to initiate",
    ),
    (
        re.compile(
            r"\byou\s+(?:should|must|need\s+to)\s+(?:stop|discontinue|start|begin|change|increase|decrease|double|halve|skip)\b",
            re.IGNORECASE,
        ),
        "consider asking your care team whether to adjust",
    ),
    (
        re.compile(
            r"\b(?:change|adjust|increase|decrease|modify|skip)\s+your\s+"
            r"(?:dose|dosage|medication|regimen|therapy|treatment|prescription)\b",
            re.IGNORECASE,
        ),
        "discuss any potential regimen adjustments with your care team",
    ),
    (
        re.compile(
            r"\b(?:we|i)\s+(?:recommend|advise)\s+(?:that\s+you\s+)?"
            r"(?:stop(?:ping)?|discontinu(?:e|ing)|start(?:ing)?|hold(?:ing)?|adjust(?:ing)?)"
            r"(?:\s+(?:taking|using))?\b",
            re.IGNORECASE,
        ),
        "consider discussing with the care team",
    ),
    (
        re.compile(r"\bdo\s+not\s+take\s+your\b", re.IGNORECASE),
        "confirm with your care team regarding your",
    ),
    (
        re.compile(r"\breplace\s+your\s+(?:current\s+)?(?:medication|therapy|treatment)\s+with\b", re.IGNORECASE),
        "discuss with your care team comparing your current therapy with",
    ),
    (
        re.compile(r"(?:^|(?<=[.!?;:\n]\s))take\s+(?!(?:a|an|the|care|note|notes|time|part|place|into|advantage|action|steps)\b)([A-Za-z][A-Za-z0-9_-]{2,})\b", re.IGNORECASE),
        r"review \1",
    ),
    (
        re.compile(r"(?:^|(?<=[.!?;:\n]\s))(?:stop|halt|pause)\s+(?!(?:by|in|at|for|to|and|or|if|when|the|a|an|it|this|that|rule|rules|criterion|criteria|condition|signal|progression|growth|tumor|disease|cancer|bleeding|smoking|alcohol)\b)([A-Za-z][A-Za-z0-9_-]{2,})\b", re.IGNORECASE),
        r"reassess \1 with the care team",
    ),
)


def _is_channel_a_quarantine_safe(
    text: str,
    *,
    rejected_drug_names: set[str],
    inactive_nct_ids: set[str],
) -> bool:
    """Return False if `text` contains any TIER_3/TIER_4, REJECT_*, rejected drug, or inactive NCT token."""
    if not text:
        return True
    if _CHANNEL_A_TIER_LEAK_RE.search(text):
        return False
    if _REJECT_REASON_RE.search(text):
        return False
    up = text.upper()
    if any(nct in up for nct in inactive_nct_ids):
        return False
    if any(
        re.search(rf"(?<![A-Za-z0-9_]){re.escape(drug)}(?![A-Za-z0-9_])", text, re.IGNORECASE)
        for drug in rejected_drug_names
    ):
        return False
    return True


def _sanitize_non_directive(
    value: Any,
    *,
    patient_facing: bool = False,
    allow_oncokb: bool = True,
) -> str:
    """Sanitize non-quote summary/gap/checklist prose to guarantee non-directive Stage 6A compliance."""
    text = _clean_clinician_text(value)
    if not text:
        return ""
    if patient_facing:
        text = _INTERNAL_CITATION_TAG_RE.sub("", text)
        text = _plain_language_patient_gloss(text)
    if not allow_oncokb:
        text = re.sub(r"\b(?:MSKCC\s+)?OncoKB\b", "clinical actionability reference", text, flags=re.IGNORECASE)
    # Avoid double-quoted spans in non-quote synthesized prose so verbatim-quote auditor only inspects SentenceRefs
    text = text.replace('"', "'")
    for pat, repl in _DIRECTIVE_SANITIZE_SUBS:
        text = pat.sub(repl, text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def _is_oncology_medication(med: Any) -> bool:
    name_low = str(getattr(med, "canonical_name", "") or "").strip().lower()
    if not name_low:
        return False
    if any(cue in name_low for cue in _NON_ONC_SUPPORTIVE_CUES):
        return False
    if any(cue in name_low for cue in _PRIMARY_ONC_MED_CUES):
        return True
    if _ONC_REGIMEN_STEM_RE.search(name_low):
        return True
    note_low = str(getattr(med, "source_note", "") or "").lower()
    if any(k in note_low for k in ("chemo", "line", "maintenance", "adjuvant", "neoadjuvant", "oncolog", "immunotherap", "targeted", "trial", "cycle")):
        return True
    return False


def _format_response_brief(ra: ResponseAssessmentRecord) -> str:
    """Format a compact, exact-value response label from a canonical ResponseAssessmentRecord."""
    crit = _CRITERIA_DISPLAY_MAP.get(ra.criteria_system, ra.criteria_system)
    parts: list[str] = [ra.response_call]
    details: list[str] = []
    if ra.pct_change_from_baseline is not None and ra.response_call.upper() != "BASELINE":
        sign = "+" if ra.pct_change_from_baseline > 0 else ""
        details.append(f"{sign}{_clean_num(ra.pct_change_from_baseline, 1)}% vs baseline")
    elif ra.deauville_score is not None:
        details.append(f"Deauville {ra.deauville_score}")
    if crit:
        details.append(crit)
    if details:
        return f"{parts[0]} ({', '.join(details)})"
    return parts[0]


def _build_ctcae_and_organ_function_summary(
    ledger: CaseLedger,
    *,
    draw_ref_bounds: Optional[Mapping[Any, Any]] = None,
) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    """Build deterministic Page-1 CTCAE / Organ-Function rows and compact one-liner organ snapshot."""
    psp = ledger.patient_safety_profile
    rows: list[dict[str, str]] = []
    snapshot_parts: list[str] = []

    # Performance status
    perf_bits: list[str] = []
    if psp.ecog_ps is not None:
        perf_bits.append(f"ECOG {psp.ecog_ps}")
    if psp.kps_score is not None:
        perf_bits.append(f"KPS {psp.kps_score}")
    if perf_bits:
        val_str = " / ".join(perf_bits)
        rows.append(
            {
                "parameter": "Performance Status",
                "value": val_str,
                "context": "Baseline/latest documented functional status",
            }
        )
        snapshot_parts.append(val_str)

    # Anthropometrics & BSA
    anthro_bits: list[str] = []
    if psp.bsa_m2 is not None:
        anthro_bits.append(f"BSA {_clean_num(psp.bsa_m2, 2)} m2")
    if psp.weight_kg is not None:
        anthro_bits.append(f"Weight {_clean_num(psp.weight_kg, 1)} kg")
    if psp.height_cm is not None:
        anthro_bits.append(f"Height {_clean_num(psp.height_cm, 1)} cm")
    if anthro_bits:
        rows.append(
            {
                "parameter": "Anthropometrics / BSA",
                "value": "; ".join(anthro_bits),
                "context": "Mosteller BSA / dosing reference",
            }
        )
        if psp.bsa_m2 is not None:
            snapshot_parts.append(f"BSA {_clean_num(psp.bsa_m2, 2)} m2")

    # Renal function (Cockcroft-Gault CrCl & eGFR)
    renal_bits: list[str] = []
    if psp.cockcroft_gault_crcl_ml_min is not None:
        renal_bits.append(f"Cockcroft-Gault CrCl {_clean_num(psp.cockcroft_gault_crcl_ml_min, 1)} mL/min")
    if psp.egfr_ml_min is not None:
        renal_bits.append(f"eGFR {_clean_num(psp.egfr_ml_min, 1)} mL/min")
    if renal_bits:
        rows.append(
            {
                "parameter": "Renal Function",
                "value": "; ".join(renal_bits),
                "context": "Renal dosing and platinum/targeted eligibility reference",
            }
        )
        if psp.cockcroft_gault_crcl_ml_min is not None:
            snapshot_parts.append(f"CrCl {_clean_num(psp.cockcroft_gault_crcl_ml_min, 1)} mL/min")
        elif psp.egfr_ml_min is not None:
            snapshot_parts.append(f"eGFR {_clean_num(psp.egfr_ml_min, 1)} mL/min")

    # Hepatic function (NCI-ODWG + hepatic summary)
    hep_bits: list[str] = []
    if psp.nci_odwg_hepatic_group:
        hep_bits.append(f"NCI-ODWG {psp.nci_odwg_hepatic_group}")
    if psp.hepatic_status_summary:
        hep_bits.append(_sanitize_non_directive(psp.hepatic_status_summary))
    if hep_bits:
        rows.append(
            {
                "parameter": "Hepatic Function",
                "value": "; ".join(hep_bits),
                "context": "NCI-ODWG hepatic dysfunction classification / liver panel status",
            }
        )
        if psp.nci_odwg_hepatic_group:
            snapshot_parts.append(f"NCI-ODWG {psp.nci_odwg_hepatic_group}")

    # Cardiac baseline (LVEF & QTc)
    cardiac_bits: list[str] = []
    if psp.baseline_lvef_pct is not None:
        cardiac_bits.append(f"LVEF {_clean_num(psp.baseline_lvef_pct, 1)}%")
    if psp.baseline_qtc_ms is not None:
        cardiac_bits.append(f"Baseline QTc {_clean_num(psp.baseline_qtc_ms, 1)} ms")
    if cardiac_bits:
        rows.append(
            {
                "parameter": "Cardiac Baseline",
                "value": "; ".join(cardiac_bits),
                "context": "Cardiotoxicity and QTc monitoring baseline",
            }
        )
        if psp.baseline_lvef_pct is not None:
            snapshot_parts.append(f"LVEF {_clean_num(psp.baseline_lvef_pct, 1)}%")

    # HBV Serology
    if psp.hbv_serology_status:
        hbv_clean = _sanitize_non_directive(psp.hbv_serology_status)
        rows.append(
            {
                "parameter": "HBV Serology",
                "value": hbv_clean,
                "context": "Pre-immunosuppression / anti-CD20 / cytotoxic reactivation screen",
            }
        )
        snapshot_parts.append(f"HBV: {hbv_clean}")

    # Platelet / bleeding note
    if psp.platelet_bleeding_risk_note:
        rows.append(
            {
                "parameter": "Platelet / Bleeding Risk",
                "value": _sanitize_non_directive(psp.platelet_bleeding_risk_note),
                "context": "Hemostasis and procedural safety context",
            }
        )

    # Fertility preservation relevance
    if psp.fertility_preservation_relevant is True:
        rows.append(
            {
                "parameter": "Fertility Preservation",
                "value": "Flagged relevant",
                "context": "Consider discussing oncology fertility counseling prior to gonadotoxic therapy",
            }
        )

    # Family cancer history
    if psp.family_cancer_history_summary:
        rows.append(
            {
                "parameter": "Family Cancer History",
                "value": _sanitize_non_directive(psp.family_cancer_history_summary),
                "context": "Hereditary cancer syndrome and cascade testing context",
            }
        )

    # Deterministic CTCAE lab grades computed directly from canonical ledger.lab_audits
    ctcae_details: dict[str, Any] = {"summaries": {}, "elevated": []}
    if ledger.lab_audits:
        try:
            ctcae_map = grade_ctcae_all_series(
                ledger.lab_audits,
                draw_ref_bounds=draw_ref_bounds,
            )
        except Exception:
            ctcae_map = {}

        # Map canonical lab draws by (upper_name, draw_date) so rendered numbers match ledger.lab_audits verbatim
        raw_draws_by_key: dict[str, Any] = {}
        for audit in ledger.lab_audits:
            raw_draws_by_key[audit.canonical_name.strip().upper()] = audit
            raw_draws_by_key[audit.canonical_name.strip().upper().replace("_", " ")] = audit

        def _find_canonical_draw_str(
            analyte_name: str,
            target_dt: Optional[date],
            *,
            direction: str = "HIGH",
            draw_grades: Sequence[Any] = (),
            target_grade: Optional[int] = None,
        ) -> str:
            audit_obj = raw_draws_by_key.get(analyte_name.strip().upper())
            if audit_obj is None:
                audit_obj = raw_draws_by_key.get(analyte_name.strip().upper().replace(" ", "_"))
            if audit_obj is None:
                return ""
            if target_dt is not None:
                same_day = [d for d in audit_obj.all_draws if d.draw_date == target_dt and d.value_num is not None]
                if same_day:
                    matched_val: Optional[float] = None
                    if target_grade is not None:
                        for dg in draw_grades:
                            if getattr(dg, "draw_date", None) == target_dt and getattr(dg, "grade", None) == target_grade:
                                mv = getattr(dg, "measured_value", None)
                                if mv is not None:
                                    matched_val = float(mv)
                                    break
                    if matched_val is not None:
                        chosen = min(same_day, key=lambda d: abs(float(d.value_num or 0.0) - matched_val))
                    elif direction == "LOW":
                        chosen = min(same_day, key=lambda d: float(d.value_num or 0.0))
                    else:
                        chosen = max(same_day, key=lambda d: abs(float(d.value_num or 0.0)))
                    return f"{_clean_num(chosen.value_num)} {audit_obj.unit_canonical}"
            return ""

        elevated: list[dict[str, Any]] = []
        for analyte_key, summary in ctcae_map.items():
            if summary.max_grade >= 1:
                peak_val_str = _find_canonical_draw_str(
                    analyte_key,
                    summary.max_grade_date,
                    direction=getattr(summary, "max_grade_direction", "HIGH"),
                    draw_grades=summary.draw_grades,
                    target_grade=summary.max_grade,
                )
                latest_lbl = f"Grade {summary.latest_grade}" if (summary.latest_grade or 0) >= 1 else "WNL"
                elevated.append(
                    {
                        "analyte": _pretty_display_label(analyte_key),
                        "raw_analyte": analyte_key,
                        "max_grade": summary.max_grade,
                        "max_grade_date": summary.max_grade_date,
                        "max_grade_term": summary.max_grade_term,
                        "peak_val_str": peak_val_str,
                        "latest_label": latest_lbl,
                        "latest_date": summary.latest_date,
                        "draw_grades": summary.draw_grades,
                    }
                )
        elevated.sort(key=lambda item: (-int(item["max_grade"]), str(item["analyte"])))
        ctcae_details = {"summaries": ctcae_map, "elevated": elevated, "raw_draws_by_key": raw_draws_by_key}

        if elevated:
            top_items = elevated[:6]
            parts_str: list[str] = []
            for item in top_items:
                val_part = f" ({item['peak_val_str']})" if item["peak_val_str"] else ""
                dt_part = f" on {item['max_grade_date'].isoformat()}" if item["max_grade_date"] else ""
                parts_str.append(
                    f"{item['analyte']} Grade {item['max_grade']}{val_part}{dt_part}; latest {item['latest_label']}"
                )
            rows.append(
                {
                    "parameter": "Highest CTCAE Lab Grades",
                    "value": "; ".join(parts_str),
                    "context": "CTCAE v5.0/v6.0 deterministic lab toxicity audit across longitudinal draws",
                }
            )
            high_g3 = [e for e in elevated if e["max_grade"] >= 3]
            if high_g3:
                snapshot_parts.append(
                    "Peak CTCAE: " + ", ".join(f"{e['analyte']} Grade {e['max_grade']}" for e in high_g3[:2])
                )
        elif ctcae_map:
            rows.append(
                {
                    "parameter": "CTCAE Lab Toxicity Screen",
                    "value": "All audited labs WNL",
                    "context": "No elevated CTCAE lab abnormalities detected in audited draws",
                }
            )

    return rows, snapshot_parts, ctcae_details


def _build_lines_of_therapy_rows(
    ledger: CaseLedger,
    ctcae_details: Mapping[str, Any],
    *,
    rejected_drug_names: set[str],
    inactive_nct_ids: set[str],
    allow_oncokb: bool,
) -> list[dict[str, str]]:
    """Build chronological Lines-of-Therapy table rows from medications, radiation courses, and response assessments."""
    onc_meds = [m for m in ledger.medications if _is_oncology_medication(m)]
    if not onc_meds:
        # Graceful fallback for legacy fixtures with non-classified systemic Rx meds (still excluding OTC supplements)
        onc_meds = [
            m
            for m in ledger.medications
            if not any(cue in m.canonical_name.lower() for cue in _NON_ONC_SUPPORTIVE_CUES)
        ]

    # Collect sortable timeline items: (has_no_date, sort_date, kind_order, payload)
    raw_items: list[tuple[int, date, int, str, Any]] = []
    for med in onc_meds:
        check_blob = f"{med.canonical_name} {med.dose_and_schedule} {med.source_note or ''}"
        if not _is_channel_a_quarantine_safe(
            check_blob, rejected_drug_names=rejected_drug_names, inactive_nct_ids=inactive_nct_ids
        ):
            continue
        sort_dt = med.start_date or med.end_date or date.max
        raw_items.append((0 if (med.start_date or med.end_date) else 1, sort_dt, 0, "med", med))

    for rt in ledger.prior_radiation_courses:
        check_blob = f"{rt.target_site} {rt.modality or ''} {rt.prior_oar_constraints_notes or ''} {rt.concurrent_systemic_agent or ''}"
        if not _is_channel_a_quarantine_safe(
            check_blob, rejected_drug_names=rejected_drug_names, inactive_nct_ids=inactive_nct_ids
        ):
            continue
        sort_dt = rt.start_date or rt.end_date or date.max
        raw_items.append((0 if (rt.start_date or rt.end_date) else 1, sort_dt, 1, "rt", rt))

    if not raw_items:
        return []

    raw_items.sort(key=lambda t: (t[0], t[1], t[2]))
    sorted_responses = sorted(ledger.response_assessments, key=lambda r: r.scan_date)
    elevated_ctcae = list(ctcae_details.get("elevated") or [])

    # Precompute next systemic start dates so completed undated-end lines don't absorb later lines' scans
    systemic_starts = sorted(
        m.start_date for _, _, _, k, m in raw_items if k == "med" and m.start_date is not None
    )

    def _window_end_for_med(med: Any) -> Optional[date]:
        if med.end_date is not None:
            return med.end_date
        if med.status in {"ACTIVE", "OFF_EHR_ACTIVE"}:
            return None
        if med.start_date is not None:
            later = [d for d in systemic_starts if d > med.start_date]
            if later:
                return later[0]
        return None

    def _match_best_response(start_dt: Optional[date], end_dt: Optional[date], *, is_only_line: bool) -> str:
        if not sorted_responses:
            return "Not recorded"
        matched: list[ResponseAssessmentRecord] = []
        for ra in sorted_responses:
            if start_dt is not None and ra.scan_date < start_dt:
                continue
            if end_dt is not None and ra.scan_date > end_dt:
                continue
            matched.append(ra)
        if not matched and is_only_line:
            matched = list(sorted_responses)
        if not matched:
            return "Not recorded"
        non_base = [r for r in matched if r.response_call.upper() != "BASELINE"]
        pool = non_base if non_base else matched
        best = min(pool, key=lambda r: (_RESPONSE_CALL_RANK.get(r.response_call.upper(), 8), r.scan_date))
        return _format_response_brief(best)

    def _match_key_toxicities(start_dt: Optional[date], end_dt: Optional[date], note: str, hold_dates: Sequence[date]) -> str:
        tox_bits: list[str] = []
        if hold_dates:
            hd_str = ", ".join(d.isoformat() for d in hold_dates)
            tox_bits.append(f"Dose hold ({hd_str})")
        # Never attribute out-of-window perioperative/historical CTCAE labs when start_date is unrecorded
        if start_dt is not None:
            for item in elevated_ctcae:
                if int(item["max_grade"]) < 2:
                    continue
                dt_g = item.get("max_grade_date")
                if dt_g is not None:
                    if dt_g < start_dt:
                        continue
                    if end_dt is not None and dt_g > end_dt:
                        continue
                val_part = f" ({item['peak_val_str']})" if item.get("peak_val_str") else ""
                tox_bits.append(f"{item['analyte']} Grade {item['max_grade']}{val_part}")
                if len(tox_bits) >= 3:
                    break
        note_clean = _sanitize_non_directive(note, allow_oncokb=allow_oncokb)
        if note_clean and re.search(
            r"\b(?:toxicit|rash|neuropath|hepatotox|transaminit|neutropen|thrombocytopen|anemia|pneumonit|colit|diarrhea|fatigue|pruritus|mucositis|nausea|infusion reaction|irae)\w*\b",
            note_clean,
            re.IGNORECASE,
        ):
            if not any(note_clean.lower() in t.lower() for t in tox_bits):
                tox_bits.append(note_clean[:120])
        if tox_bits:
            return "; ".join(tox_bits)
        if start_dt is None:
            return "Dates unrecorded — see Longitudinal Lab Audit"
        return "None documented"

    rows: list[dict[str, str]] = []
    med_line_num = 0
    rt_num = 0
    total_med_lines = sum(1 for item in raw_items if item[3] == "med")

    for _, _, _, kind, obj in raw_items:
        if kind == "med":
            med_line_num += 1
            dose_txt = (
                f" ({obj.dose_and_schedule})"
                if obj.dose_and_schedule and obj.dose_and_schedule.strip().lower() != "unspecified"
                else ""
            )
            regimen = _sanitize_non_directive(f"{obj.canonical_name}{dose_txt}", allow_oncokb=allow_oncokb)
            if obj.start_date and obj.end_date:
                dates_str = f"{obj.start_date.isoformat()} to {obj.end_date.isoformat()}"
            elif obj.start_date and obj.status in {"ACTIVE", "OFF_EHR_ACTIVE"}:
                dates_str = f"{obj.start_date.isoformat()} to Ongoing"
            elif obj.start_date:
                dates_str = f"{obj.start_date.isoformat()} ({obj.status.lower().replace('_', ' ')})"
            elif obj.end_date:
                dates_str = f"Ended {obj.end_date.isoformat()}"
            else:
                dates_str = "Not recorded"

            win_end = _window_end_for_med(obj)
            best_resp = _match_best_response(obj.start_date, win_end, is_only_line=(total_med_lines == 1))

            note_clean = _sanitize_non_directive(obj.source_note or "", allow_oncokb=allow_oncokb)
            if obj.status in {"ACTIVE", "OFF_EHR_ACTIVE"}:
                disc_reason = "Ongoing (prior hold)" if obj.hold_dates else "Ongoing"
            elif obj.status == "HELD":
                disc_reason = f"Held ({note_clean[:80]})" if note_clean else "Treatment held"
            else:
                if note_clean and re.search(
                    r"\b(?:progress|toxicit|intoleran|complet|finish|adjuvant|neoadjuvant|maintenance|switch)\w*\b",
                    note_clean,
                    re.IGNORECASE,
                ):
                    disc_reason = note_clean[:100]
                else:
                    disc_reason = "Completed / prior line"

            tox_str = _match_key_toxicities(obj.start_date, win_end, obj.source_note or "", obj.hold_dates)
            rows.append(
                {
                    "line_label": f"Line {med_line_num}",
                    "regimen": regimen,
                    "dates": dates_str,
                    "best_response": best_resp,
                    "discontinuation_reason": disc_reason,
                    "key_toxicities": tox_str,
                }
            )
        else:
            rt_num += 1
            mod_lbl = obj.modality or "Radiation therapy"
            dose_bits: list[str] = []
            if obj.total_dose_gy is not None:
                dose_bits.append(f"{_clean_num(obj.total_dose_gy)} Gy")
            if obj.fractions is not None:
                dose_bits.append(f"{obj.fractions} fx")
            dose_suffix = f" ({' / '.join(dose_bits)})" if dose_bits else ""
            conc_suffix = f" + {obj.concurrent_systemic_agent}" if obj.concurrent_systemic_agent else ""
            regimen = _sanitize_non_directive(
                f"{mod_lbl} to {obj.target_site}{dose_suffix}{conc_suffix}",
                allow_oncokb=allow_oncokb,
            )
            if obj.start_date and obj.end_date:
                dates_str = f"{obj.start_date.isoformat()} to {obj.end_date.isoformat()}"
            elif obj.start_date:
                dates_str = obj.start_date.isoformat()
            elif obj.end_date:
                dates_str = f"Ended {obj.end_date.isoformat()}"
            else:
                dates_str = "Not recorded"

            best_resp = (
                _sanitize_non_directive(f"Intent: {obj.intent}", allow_oncokb=allow_oncokb)
                if obj.intent
                else "Local therapy"
            )
            disc_reason = "Completed course" if obj.end_date else "Documented RT course"
            tox_str = (
                _sanitize_non_directive(obj.prior_oar_constraints_notes, allow_oncokb=allow_oncokb)
                if obj.prior_oar_constraints_notes
                else "OAR dose records requested"
            )
            rows.append(
                {
                    "line_label": f"RT-{rt_num}",
                    "regimen": regimen,
                    "dates": dates_str,
                    "best_response": best_resp,
                    "discontinuation_reason": disc_reason,
                    "key_toxicities": tox_str,
                }
            )

    return rows


_PRIMARY_CNS_GLIOMA_CUE_RE = re.compile(
    r"\b(?:astrocytoma|oligodendroglioma|glioblastoma|\bgbm\b|diffuse\s+glioma|low[- ]grade\s+glioma|high[- ]grade\s+glioma|idh[12]?[- ]mutant\s+glioma|ependymoma)\b",
    re.IGNORECASE,
)

_FALLBACK_DIAGNOSIS_PHRASE_RE = re.compile(
    r"\b((?:WHO\s+(?:CNS\d?\s+)?Grade\s+[1-4]\s+|Grade\s+[1-4]\s+|right\s+frontal\s+|left\s+frontal\s+|temporal\s+|parietal\s+|metastatic\s+|locally\s+advanced\s+|recurrent\s+|stage\s+[I1-4V]+[A-C]?\s+){0,3}"
    r"(?:IDH[12]?[- ]mutant\s+|HER2[- ](?:positive|negative|low)\s+|BRCA[12]?[- ]mutant\s+|KRAS[^,;.]*\s+|EGFR[- ]mutant\s+)?"
    r"(?:astrocytoma|oligodendroglioma|glioblastoma|glioma|pancreatic\s+(?:ductal\s+)?adenocarcinoma|colorectal\s+(?:adeno)?carcinoma|colon\s+cancer|rectal\s+cancer|non[- ]small\s+cell\s+lung\s+cancer|lung\s+adenocarcinoma|breast\s+(?:adeno)?carcinoma|breast\s+cancer|ovarian\s+carcinoma|prostate\s+adenocarcinoma|melanoma|cholangiocarcinoma|hepatocellular\s+carcinoma|renal\s+cell\s+carcinoma|sarcoma|lymphoma|myeloma|leukemia))\b",
    re.IGNORECASE,
)


def _infer_primary_condition_fallback(
    ledger: CaseLedger,
    primary_condition: Optional[str] = None,
) -> Optional[str]:
    """Resolve primary tumor diagnosis when structured pathology/imaging findings are absent."""
    if primary_condition and primary_condition.strip():
        return primary_condition.strip()
    search_pool: list[str] = [ledger.patient_question or ""]
    for hyp in ledger.actionable_hypotheses:
        for sr in hyp.sentence_refs:
            if sr.provenance in {"CLINICAL_RECORD", "DONOR_VERIFIED_UPDATE"} and sr.hydrated_verbatim:
                search_pool.append(sr.hydrated_verbatim)
    for row in ledger.ruled_out[:12]:
        if isinstance(row, Mapping):
            search_pool.append(str(row.get("reason") or ""))
    for text in search_pool:
        m = _FALLBACK_DIAGNOSIS_PHRASE_RE.search(text)
        if m:
            found = " ".join(m.group(1).split()).strip()
            return found[0].upper() + found[1:] if found else None
    return None


def _is_primary_cns_glioma_case(
    ledger: CaseLedger,
    primary_condition: Optional[str] = None,
) -> bool:
    """Return True if clinical records establish a primary CNS glioma/astrocytoma diagnosis."""
    probes: list[str] = [primary_condition or "", ledger.patient_question or ""]
    for f in ledger.imaging_and_pathology_findings:
        probes.append(f.summary or "")
    for s in ledger.pathology_specimens:
        probes.extend([s.histology or "", s.anatomical_site or ""])
    inferred = _infer_primary_condition_fallback(ledger, primary_condition=primary_condition)
    if inferred:
        probes.append(inferred)
    return bool(_PRIMARY_CNS_GLIOMA_CUE_RE.search(" ".join(probes)))


def _is_unverified_or_refuted_pan_tumor_positive(
    entry: PanTumorBiomarkerEntry,
    ledger: CaseLedger,
) -> bool:
    """Detect `(notes)`-only unverified or forensically refuted `TESTED_POSITIVE` pan-tumor rows."""
    if entry.status != "TESTED_POSITIVE":
        return False
    assay_txt = f"{entry.assay_used or ''} {entry.observed_value or ''} {entry.result_summary or ''}".strip()
    if re.search(r"\(notes\)\s*$", (entry.assay_used or "").strip(), re.IGNORECASE) or re.search(
        r"\(notes\)", assay_txt, re.IGNORECASE
    ):
        return True
    bname_low = entry.biomarker.lower()
    # Cross-check whether clinical hypotheses or ruled_out explicitly refute unverified note mentions of this marker
    refutation_texts = [
        *(f"{h.title} {h.summary}" for h in ledger.actionable_hypotheses),
        *(f"{r.get('candidate', '')} {r.get('reason', '')}" for r in ledger.ruled_out if isinstance(r, Mapping)),
    ]
    marker_tokens = [tok for tok in re.split(r"[^a-z0-9]+", bname_low) if len(tok) >= 3 and tok not in {"fusions", "positive"}]
    for rtxt in refutation_texts:
        rlow = rtxt.lower()
        if any(mt in rlow for mt in marker_tokens) and re.search(
            r"\b(?:unverified\s+note|lack\s+clinical\s+assay\s+confirmation|pathwayflagoverride|false[- ]positive\s+note|mss\s+status)\b",
            rlow,
        ):
            return True
    return False


def _is_biomarker_discouraged_for_case(
    biomarker_text: str,
    ledger: CaseLedger,
    *,
    is_cns_glioma: bool,
) -> bool:
    """Return True if requesting tissue testing for `biomarker_text` contradicts histology or ruled_out."""
    b_low = biomarker_text.lower()
    # Check explicit ruled_out warnings against depleting tissue on this biomarker
    for row in ledger.ruled_out:
        if not isinstance(row, Mapping):
            continue
        cand_low = str(row.get("candidate") or "").lower()
        reas_low = str(row.get("reason") or "").lower()
        if ("her2" in b_low or "erbb2" in b_low) and ("her2" in cand_low or "erbb2" in cand_low):
            return True
        if ("pole" in b_low or "pold1" in b_low) and ("pole" in cand_low or "pold1" in cand_low):
            return True
        if any(k in reas_low for k in ("tissue depletion", "scarce archival", "do not deplete", "tissue stewardship")):
            if ("her2" in b_low and "her2" in reas_low) or ("pole" in b_low and "pole" in reas_low):
                return True
    if is_cns_glioma:
        if "her2" in b_low:
            return True
        if "pole" in b_low or "pold1" in b_low:
            tmb_neg = any(
                "tmb" in b.biomarker.lower() and b.status == "TESTED_NEGATIVE"
                for b in ledger.pan_tumor_biomarker_audit
            )
            if tmb_neg:
                return True
    return False


def _build_channel_a_biomarker_and_gap_scorecards(
    ledger: CaseLedger,
    *,
    rejected_drug_names: set[str],
    inactive_nct_ids: set[str],
    allow_oncokb: bool,
    primary_condition: Optional[str] = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Build strictly quarantined Channel A Pan-Tumor Biomarker & Workup Completeness Scorecard rows."""
    is_cns_glioma = _is_primary_cns_glioma_case(ledger, primary_condition=primary_condition)
    biomarker_rows: list[dict[str, str]] = []
    for entry in ledger.pan_tumor_biomarker_audit:
        blob = " ".join(
            str(x or "")
            for x in (
                entry.biomarker,
                entry.assay_used,
                entry.observed_value,
                entry.result_summary,
                entry.clinical_caveat,
                entry.discussion_cue,
                " ".join(entry.histology_and_assay_caveats),
            )
        )
        if not _is_channel_a_quarantine_safe(
            blob, rejected_drug_names=rejected_drug_names, inactive_nct_ids=inactive_nct_ids
        ):
            continue
        unverified_note_pos = _is_unverified_or_refuted_pan_tumor_positive(entry, ledger)
        display_status = "UNVERIFIED_NOTE_MENTION" if unverified_note_pos else entry.status
        assay_result_parts: list[str] = []
        if entry.assay_used:
            assay_result_parts.append(_sanitize_non_directive(entry.assay_used, allow_oncokb=allow_oncokb))
        if entry.observed_value:
            assay_result_parts.append(_sanitize_non_directive(entry.observed_value, allow_oncokb=allow_oncokb))
        elif entry.result_summary:
            assay_result_parts.append(_sanitize_non_directive(entry.result_summary, allow_oncokb=allow_oncokb))
        caveat_parts: list[str] = []
        if unverified_note_pos:
            caveat_parts.append(
                "Unverified clinical-note mention without primary laboratory assay confirmation; verify original molecular report before clinical interpretation."
            )
        if entry.clinical_caveat:
            caveat_parts.append(_sanitize_non_directive(entry.clinical_caveat, allow_oncokb=allow_oncokb))
        elif entry.histology_and_assay_caveats:
            caveat_parts.append(
                _sanitize_non_directive("; ".join(entry.histology_and_assay_caveats), allow_oncokb=allow_oncokb)
            )
        if entry.discussion_cue:
            cue_clean = _sanitize_non_directive(entry.discussion_cue, allow_oncokb=allow_oncokb)
            if cue_clean and cue_clean not in " ".join(caveat_parts):
                caveat_parts.append(cue_clean)
        biomarker_rows.append(
            {
                "biomarker": _sanitize_non_directive(entry.biomarker, allow_oncokb=allow_oncokb),
                "status": display_status,
                "assay_and_result": " — ".join(p for p in assay_result_parts if p) or "Not documented",
                "caveat_and_cue": " ".join(p for p in caveat_parts if p) or "Review testing status with oncology team.",
                "verified_positive": "false" if unverified_note_pos else ("true" if entry.status == "TESTED_POSITIVE" else "false"),
            }
        )

    sev_rank = {"CRITICAL": 0, "MAJOR": 1, "MINOR": 2, "INFO": 3}
    status_rank = {"OPEN": 0, "DEFERRED": 1, "ADDRESSED": 2, "NOT_APPLICABLE": 3}
    ordered_gaps = sorted(
        ledger.workup_completeness_gaps,
        key=lambda g: (status_rank.get(g.status, 4), sev_rank.get(g.severity, 4), g.gap_id),
    )
    gap_rows: list[dict[str, str]] = []
    for gap in ordered_gaps:
        blob = f"{gap.category} {gap.title} {gap.rationale} {gap.suggested_discussion_prompt or ''}"
        if not _is_channel_a_quarantine_safe(
            blob, rejected_drug_names=rejected_drug_names, inactive_nct_ids=inactive_nct_ids
        ):
            continue
        if _is_biomarker_discouraged_for_case(blob, ledger, is_cns_glioma=is_cns_glioma):
            continue
        title_clean = _sanitize_non_directive(gap.title, allow_oncokb=allow_oncokb)
        rat_clean = _sanitize_non_directive(gap.rationale, allow_oncokb=allow_oncokb)
        finding_text = f"{title_clean} — {rat_clean}" if (rat_clean and rat_clean.lower() not in title_clean.lower()) else title_clean
        cue_clean = _sanitize_non_directive(
            gap.suggested_discussion_prompt or "Discuss with multidisciplinary care team whether additional workup is indicated.",
            allow_oncokb=allow_oncokb,
        )
        sev_display = f"{gap.severity} ({gap.status})" if gap.status != "OPEN" else gap.severity
        gap_rows.append(
            {
                "gap_id": gap.gap_id,
                "severity": sev_display,
                "category": _pretty_display_label(gap.category),
                "finding": finding_text,
                "discussion_cue": cue_clean,
            }
        )

    return biomarker_rows, gap_rows


def _build_tumor_board_one_liner(
    ledger: CaseLedger,
    *,
    clinical_variants: Sequence[VerifiedVariant],
    active_medications: Sequence[Any],
    channel_a_biomarker_audit: Sequence[Mapping[str, str]],
    organ_snapshot_parts: Sequence[str],
    rejected_drug_names: set[str],
    inactive_nct_ids: set[str],
    allow_oncokb: bool,
    primary_condition: Optional[str] = None,
) -> dict[str, str]:
    """Assemble a concise, 100%-ledger-grounded Page-1 Tumor Board Executive One-Liner."""
    psp = ledger.patient_safety_profile
    demo_bits = [f"Age {psp.age_years_or_bracket}"]
    if psp.sex:
        demo_bits.append(psp.sex)

    # Diagnosis / pathology summary (with fallback to primary_condition / verified clinical-record diagnosis)
    diag_bits: list[str] = []
    for f in ledger.imaging_and_pathology_findings:
        if f.category in {"DIAGNOSIS", "PATHOLOGY"} and f.summary:
            cand = _sanitize_non_directive(f.summary, allow_oncokb=allow_oncokb)
            if cand and _is_channel_a_quarantine_safe(
                cand, rejected_drug_names=rejected_drug_names, inactive_nct_ids=inactive_nct_ids
            ):
                diag_bits.append(cand.split(". ", 1)[0].rstrip("."))
                break
    if not diag_bits and ledger.pathology_specimens:
        spec = ledger.pathology_specimens[0]
        spec_parts = [p for p in (spec.histology, spec.grade, spec.anatomical_site) if p]
        if spec_parts:
            diag_bits.append(_sanitize_non_directive(" / ".join(spec_parts), allow_oncokb=allow_oncokb))
    if not diag_bits:
        fallback_cond = _infer_primary_condition_fallback(ledger, primary_condition=primary_condition)
        if fallback_cond:
            cand = _sanitize_non_directive(fallback_cond, allow_oncokb=allow_oncokb)
            if cand and _is_channel_a_quarantine_safe(
                cand, rejected_drug_names=rejected_drug_names, inactive_nct_ids=inactive_nct_ids
            ):
                diag_bits.append(cand)

    # Key verified positive biomarkers & verified actionable/germline variants (excluding unverified note artifacts)
    bm_bits: list[str] = []
    for var in clinical_variants[:4]:
        prot = f" {var.hgvs_p}" if var.hgvs_p else f" {var.hgvs_c}"
        bm_bits.append(f"{var.gene}{prot} ({var.origin})")
    if not any(v.origin == "germline" for v in clinical_variants[:4]) and psp.germline_predisposition_hazards:
        g_clean = _sanitize_non_directive(psp.germline_predisposition_hazards[0], allow_oncokb=allow_oncokb)
        if g_clean:
            bm_bits.append(g_clean)
    for row in channel_a_biomarker_audit:
        if row.get("status") == "TESTED_POSITIVE" and row.get("verified_positive", "true") != "false":
            bm_bits.append(f"{row['biomarker']} positive")
    diag_bm_str = "; ".join([*diag_bits, *bm_bits[:5]])

    # Active therapy & latest response
    onc_active = [m for m in active_medications if _is_oncology_medication(m)]
    chosen_active = onc_active[:3] if onc_active else list(active_medications[:2])
    therapy_bits: list[str] = []
    if chosen_active:
        med_str = ", ".join(
            f"{m.canonical_name} ({m.dose_and_schedule})"
            if m.dose_and_schedule and m.dose_and_schedule.strip().lower() != "unspecified"
            else m.canonical_name
            for m in chosen_active
        )
        therapy_bits.append(f"Active: {_sanitize_non_directive(med_str, allow_oncokb=allow_oncokb)}")
    elif ledger.medications:
        therapy_bits.append("Prior systemic therapy recorded; no active systemic agent listed")
    if ledger.response_assessments:
        latest_ra = max(ledger.response_assessments, key=lambda r: r.scan_date)
        therapy_bits.append(f"Latest scan ({latest_ra.scan_date.isoformat()}): {_format_response_brief(latest_ra)}")
    therapy_str = "; ".join(therapy_bits)

    organ_str = "; ".join(organ_snapshot_parts[:6])

    headline_parts = [", ".join(demo_bits)]
    if diag_bm_str:
        headline_parts.append(diag_bm_str)
    if therapy_str:
        headline_parts.append(therapy_str)
    if organ_str:
        headline_parts.append(organ_str)
    headline = " | ".join(headline_parts)

    return {
        "headline": headline,
        "diagnosis_biomarkers": diag_bm_str,
        "therapy_status": therapy_str,
        "organ_snapshot": organ_str,
    }


def _build_patient_records_checklist(
    ledger: CaseLedger,
    *,
    imaging_comparability_hints: Optional[Sequence[Any]] = None,
    allow_oncokb: bool = False,
    primary_condition: Optional[str] = None,
) -> list[dict[str, str]]:
    """Build a warm, plain-language, strictly non-directive Channel C 'Records & Tests to Request' checklist."""
    is_cns_glioma = _is_primary_cns_glioma_case(ledger, primary_condition=primary_condition)
    items: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    def _add_item(key: str, category: str, request_text: str, why_text: str) -> None:
        if key in seen_keys:
            return
        seen_keys.add(key)
        items.append(
            {
                "category": category,
                "request": _sanitize_non_directive(request_text, patient_facing=True, allow_oncokb=allow_oncokb),
                "why": _sanitize_non_directive(why_text, patient_facing=True, allow_oncokb=allow_oncokb),
            }
        )

    # 1. Outside pathology slides/blocks for subspecialty re-review
    unreviewed_specs = [
        s for s in ledger.pathology_specimens if s.outside_pathology_reviewed is not True
    ]
    if unreviewed_specs:
        spec_labels: list[str] = []
        for s in unreviewed_specs[:3]:
            bits = [b for b in (s.anatomical_site, s.collection_date.isoformat() if s.collection_date else None) if b]
            spec_labels.append(" ".join(bits) if bits else s.specimen_id)
        spec_desc = ", ".join(spec_labels)
        _add_item(
            "pathology_slides",
            "Outside Pathology Slides & Blocks",
            f"Ask the pathology department for unstained tissue slides or archived tissue blocks and the full written pathology report ({spec_desc}).",
            "Second-opinion cancer centers often ask a subspecialty pathologist to review the original biopsy tissue directly.",
        )
    else:
        _add_item(
            "pathology_slides",
            "Pathology Reports & Archived Tissue Slides",
            "Ask your hospital's pathology department for the full written pathology report and whether archived biopsy slides or tissue blocks can be sent for subspecialty review.",
            "Confirming the exact tissue diagnosis and checking tissue availability helps guide biomarker and treatment discussions.",
        )

    # Pre-analytical specimen quality note (acid decalcification or low cellularity)
    quality_specs = [
        s
        for s in ledger.pathology_specimens
        if (s.decalcification_method and "acid" in s.decalcification_method.lower())
        or (s.tumor_purity_pct is not None and s.tumor_purity_pct < 20.0)
    ]
    if quality_specs:
        _add_item(
            "pathology_quality",
            "Alternative Tissue Block for Molecular Testing",
            "Ask your pathology and oncology team whether another non-decalcified or higher-cellularity tissue block is archived if repeat molecular profiling is ever needed.",
            "Acid-treated bone samples or specimens with low tumor cellularity can limit DNA and RNA sequencing accuracy.",
        )

    # 2. Scan DICOM CDs & full radiology reports (tailored with imaging comparability hints when present)
    hint_texts: list[str] = []
    for raw_hint in imaging_comparability_hints or ():
        if isinstance(raw_hint, Mapping):
            txt = str(raw_hint.get("message") or raw_hint.get("hint") or raw_hint.get("detail") or "").strip()
            if txt:
                hint_texts.append(txt)
        elif str(raw_hint or "").strip():
            hint_texts.append(str(raw_hint).strip())
    gap_img_hints = [
        g for g in ledger.workup_completeness_gaps
        if g.status == "OPEN"
        and re.search(r"\b(?:dicom|slice\s+thickness|contrast\s+protocol|comparabilit|imaging)\b", f"{g.category} {g.title} {g.rationale}", re.IGNORECASE)
    ]
    if hint_texts or gap_img_hints:
        _add_item(
            "imaging_dicom",
            "Scan Images (DICOM CD / Electronic Share) & Full Radiology Reports",
            "Ask each imaging center for the actual scan files on a DICOM CD or electronic image transfer, together with the full written radiology reports for your baseline and recent scans.",
            "Some scans appear to differ in imaging protocol, slice thickness, or contrast timing, so having the original DICOM images allows the second-opinion radiologist to compare scans side by side.",
        )
    else:
        _add_item(
            "imaging_dicom",
            "Scan Images (DICOM CD / Electronic Share) & Full Radiology Reports",
            "Ask your imaging facility for full written radiology reports along with the original scan images (DICOM CD or electronic transfer) for your baseline and most recent scans.",
            "Reviewing the actual scan images alongside the written reports helps the care team track response accurately over time.",
        )

    # 3. Prior radiation treatment summary & dose map
    if ledger.prior_radiation_courses:
        rt_sites = ", ".join(dict.fromkeys(rt.target_site for rt in ledger.prior_radiation_courses[:3]))
        _add_item(
            "radiation_records",
            "Prior Radiation Treatment Summary & Dose Map",
            f"Ask your radiation oncology clinic for the complete Radiation Treatment Summary, beam/dose-distribution map (DICOM-RT plan), and nearby organ-dose records for your prior treatment ({rt_sites}).",
            "Knowing exact prior radiation fields and doses helps radiation and medical oncologists evaluate safe local options if needed in the future.",
        )

    # 4. Missing or inadequate pan-tumor biomarkers (synchronized against histology & ruled_out tissue stewardship)
    missing_bms = [
        b
        for b in ledger.pan_tumor_biomarker_audit
        if b.status in {"NOT_TESTED", "INADEQUATE_ASSAY"}
        and not _is_biomarker_discouraged_for_case(b.biomarker, ledger, is_cns_glioma=is_cns_glioma)
    ]
    if missing_bms:
        bm_names = ", ".join(dict.fromkeys(b.biomarker for b in missing_bms[:5]))
        has_inadequate = any(b.status == "INADEQUATE_ASSAY" for b in missing_bms)
        inadeq_clause = (
            " (including whether RNA-based fusion or tissue protein testing would add helpful information beyond DNA-only panels)"
            if has_inadequate
            else ""
        )
        _add_item(
            "biomarker_testing",
            "Tumor Biomarker & Genomic Profiling Reports",
            f"Ask your oncology team for copies of all commercial genomic/molecular reports and whether additional biomarker testing for {bm_names} is appropriate{inadeq_clause}.",
            "Completing relevant biomarker tests helps confirm whether targeted therapies, immunotherapies, or clinical trials apply to your diagnosis.",
        )

    # 5. Baseline safety screenings & open workup completeness gaps (HBV, LVEF, PGx, and other open gaps)
    open_gaps = [g for g in ledger.workup_completeness_gaps if g.status == "OPEN"]
    gap_blob_all = " ".join(f"{g.category} {g.title} {g.rationale}" for g in open_gaps).lower()

    if "hbv" in gap_blob_all or "hepatitis b" in gap_blob_all:
        _add_item(
            "safety_hbv",
            "Hepatitis B (HBV) Baseline Blood Screen",
            "Ask your care team whether baseline Hepatitis B blood screening (HBsAg and anti-HBc) has already been completed or should be checked on file.",
            "Baseline Hepatitis B results are commonly reviewed before immune-modulating, antibody, or chemotherapy treatments.",
        )
    if any(k in gap_blob_all for k in ("lvef", "echocardiogram", "cardiac", "muga", "qtc")):
        _add_item(
            "safety_cardiac",
            "Baseline Heart-Function Records (Echocardiogram / EKG)",
            "Ask your care team for copies of any recent echocardiogram (heart-function / LVEF) or EKG results, or whether baseline cardiac testing is helpful.",
            "Having a baseline heart-function record on file helps your care team safely monitor therapies that can affect the heart.",
        )
    if any(k in gap_blob_all for k in ("pgx", "dpyd", "ugt1a1", "pharmacogen")):
        _add_item(
            "safety_pgx",
            "Pharmacogenomic (Medication-Processing) Testing",
            "Ask your care team or oncology pharmacist whether pharmacogenomic testing (such as DPYD or UGT1A1, if relevant to any planned chemotherapy) is on file or worth discussing.",
            "Inherited differences in drug-metabolizing enzymes can help care teams personalize safe dosing for certain cancer medicines.",
        )

    # Additional open CRITICAL/MAJOR gaps not already covered above
    handled_keywords = ("hbv", "hepatitis b", "lvef", "echocardiogram", "cardiac", "muga", "qtc", "pgx", "dpyd", "ugt1a1", "pharmacogen", "dicom", "slice thickness", "contrast protocol", "outside pathology", "decalcif")
    for gap in open_gaps:
        if gap.severity not in {"CRITICAL", "MAJOR"}:
            continue
        g_low = f"{gap.category} {gap.title} {gap.rationale}".lower()
        if _is_biomarker_discouraged_for_case(g_low, ledger, is_cns_glioma=is_cns_glioma):
            continue
        if any(kw in g_low for kw in handled_keywords):
            continue
        if missing_bms and any(b.biomarker.lower() in g_low for b in missing_bms):
            continue
        prompt_txt = gap.suggested_discussion_prompt or f"Ask your care team about {gap.title}."
        if not re.match(r"^(?:Ask|Discuss|Consider\s+asking|Request)\b", prompt_txt.strip(), re.IGNORECASE):
            prompt_txt = f"Ask your care team about {prompt_txt.strip().rstrip('.')}."
        why_txt = gap.rationale.strip() if gap.rationale.strip() else "Reviewing this item helps ensure your second-opinion team has complete records."
        _add_item(
            f"gap_{gap.gap_id}",
            _pretty_display_label(gap.category),
            prompt_txt,
            why_txt,
        )
        if len(items) >= 8:
            break

    # Universal baseline safety / medication reconciliation item if checklist is still short
    if len(items) < 4:
        _add_item(
            "meds_allergies_labs",
            "Current Medication, Supplement & Lab History",
            "Bring an updated list of all prescription medicines, over-the-counter supplements, documented allergies, and any outside blood test results.",
            "A complete medication and lab list helps your oncologist and clinical pharmacist check for drug interactions and baseline organ function.",
        )

    return items


def _prioritize_active_meds_for_display(meds: Sequence[Any]) -> list[Any]:
    """Order primary antineoplastic therapies first, followed by Rx drugs, then vitamins/supplements."""
    otc_cues = ("vitamin", "folic", "folate", "pancrelipase", "creon", "multivitamin")

    def _rank(m: Any) -> tuple[int, str]:
        low = str(getattr(m, "canonical_name", "")).strip().lower()
        if any(cue in low for cue in _PRIMARY_ONC_MED_CUES):
            return (0, low)
        if any(cue in low for cue in otc_cues):
            return (2, low)
        return (1, low)

    return sorted(meds, key=_rank)


def _build_default_channel_c_questions(ledger: CaseLedger) -> list[str]:
    """Generate deterministic, non-directive, 100%-ledger-grounded patient care-team questions."""
    questions: list[str] = []

    active_meds = _prioritize_active_meds_for_display(
        [m for m in ledger.medications if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}]
    )
    if active_meds:
        onc_meds = [
            m for m in active_meds if any(c in m.canonical_name.lower() for c in _PRIMARY_ONC_MED_CUES)
        ]
        chosen_meds = onc_meds[:2] if onc_meds else active_meds[:2]
        med_parts = [
            f"{m.canonical_name} ({m.dose_and_schedule})"
            if m.dose_and_schedule and m.dose_and_schedule.strip().lower() != "unspecified"
            else m.canonical_name
            for m in chosen_meds
        ]
        med_desc = " and ".join(med_parts) if len(med_parts) == 2 else ", ".join(med_parts)
        has_ddi_review = any(
            re.search(r"\b(?:ddi|drug[- ]?drug|pharmac(?:ist|y)|cyp3a|reconcil)\b", f"{h.title} {h.summary}", re.IGNORECASE)
            for h in ledger.actionable_hypotheses
        )
        questions.append(
            f"Given my recent records, how is my current cancer treatment ({med_desc}) working, "
            "and what signs or test changes would lead us to adjust this plan?"
        )
        if has_ddi_review:
            questions.append(
                "Could our clinical pharmacist review my current prescription and over-the-counter medicine list "
                "to check for any drug interactions?"
            )
    else:
        questions.append(
            "Based on my complete pathology, imaging, and laboratory records, does my current care plan remain optimal?"
        )

    if ledger.patient_safety_profile.germline_predisposition_hazards:
        hazard = re.sub(r"\s*\((?:pathogenic|likely\s+pathogenic)\)\s*", " ", ledger.patient_safety_profile.germline_predisposition_hazards[0], flags=re.IGNORECASE).strip()
        questions.append(
            f"How does the inherited genetic finding ({hazard}) shape my long-term screening plan, "
            "future treatment choices, and genetic-counseling options for my family?"
        )

    if ledger.patient_safety_profile.documented_allergies_hypersensitivities:
        allergy = ledger.patient_safety_profile.documented_allergies_hypersensitivities[0]
        questions.append(
            f"Considering the documented reaction ({allergy}), what precautions or monitoring should be noted "
            "before any future therapies?"
        )

    offset_labs = [la for la in ledger.lab_audits if la.suspected_analytical_lab_offset]
    if offset_labs:
        lab_names = ", ".join(la.canonical_name for la in offset_labs)
        questions.append(
            f"Could variations in {lab_names} reflect assay or specimen-handling differences between outside laboratories "
            "rather than a true biological change, and should repeat testing be standardized at one hospital lab?"
        )

    if any(v.verdict in {"FALSE_ALARM_CLEARANCE", "FALSE_POSITIVE_ARTIFACT"} for v in ledger.verified_variants):
        questions.append(
            "Which sequencing findings in my commercial reports require CLIA confirmation versus those already "
            "clarified as benign or technical artifacts?"
        )

    ruled_out_ncts: set[str] = set()
    for row in ledger.ruled_out:
        if not isinstance(row, Mapping):
            continue
        blob = " ".join(str(v) for v in row.values() if v is not None)
        for m in _NCT_ID_RE.finditer(blob):
            ruled_out_ncts.add(m.group(1).upper())

    def _trial_has_clinical_conflict(tc: Any) -> bool:
        conflicts = list(getattr(tc, "exclusion_conflicts_with_patient", None) or ())
        return any("ZERO_US_RECRUITING_SITES" not in str(c).upper() for c in conflicts)

    def _trial_has_active_us_site(tc: Any) -> bool:
        us_rec = getattr(tc, "us_recruiting_sites_count", None)
        if us_rec is not None:
            return int(us_rec) > 0
        return int(getattr(tc, "us_sites_count", 0) or 0) > 0 and not bool(
            getattr(tc, "global_recruiting_zero_us_sites", False)
        )

    def _trial_has_closed_us_sites(tc: Any) -> bool:
        return bool(getattr(tc, "global_recruiting_zero_us_sites", False)) and int(
            getattr(tc, "us_sites_count", 0) or 0
        ) > 0

    is_cns_glioma = _is_primary_cns_glioma_case(ledger)
    active_trials = [
        tc
        for tc in ledger.trial_cards
        if tc.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"}
        and tc.overall_status.upper() == "RECRUITING"
        and tc.nct_id.upper() not in ruled_out_ncts
        and not _trial_has_clinical_conflict(tc)
        and not _trial_has_closed_us_sites(tc)
        and not _trial_is_excluded_by_ledger(
            tc,
            ledger,
            ruled_out_ncts,
            is_cns_glioma=is_cns_glioma,
        )[0]
    ]
    us_active_trials = [tc for tc in active_trials if _trial_has_active_us_site(tc)]
    chosen_trials = us_active_trials if us_active_trials else active_trials
    if chosen_trials:
        nct_list = ", ".join(tc.nct_id for tc in chosen_trials[:2])
        loc_note = "" if us_active_trials else " (noting international site locations)"
        questions.append(
            f"For future contingency planning if imaging ever changes, are studies such as {nct_list}{loc_note} worth "
            "keeping on file for tumor-board review?"
        )

    if not any("monitoring" in q.lower() for q in questions):
        questions.append(
            "What imaging and laboratory monitoring cadence should we follow over the coming months?"
        )

    return questions


def build_default_bibtex(
    ledger: CaseLedger,
    *,
    verified_bib_entries: Optional[Sequence[BibEntry]] = None,
    require_verified_literature: bool = False,
) -> str:
    """Deterministically compile a valid BibTeX file from verified literature entries, trial cards, and provenance.

    Never fabricates synthetic placeholder `@article` records (such as 'Clinical Oncology Study Group'
    or 'Indexed Biomedical Reference PMID ...'). When `require_verified_literature=True`, fails closed
    if PMIDs are cited in the ledger without corresponding verified `BibEntry` metadata.
    """
    entries: list[str] = []
    seen_keys: set[str] = set()

    pmid_re = re.compile(r"\bPMID[:\s#]*(\d{5,9})\b", re.IGNORECASE)
    pmids: set[str] = set()
    for tc in ledger.trial_cards:
        for sr in tc.sentence_refs:
            if sr.hydrated_verbatim:
                pmids.update(pmid_re.findall(sr.hydrated_verbatim))
    for hyp in ledger.actionable_hypotheses:
        pmids.update(pmid_re.findall(hyp.summary))
        for sr in hyp.sentence_refs:
            if sr.hydrated_verbatim:
                pmids.update(pmid_re.findall(sr.hydrated_verbatim))

    covered_pmids: set[str] = set()
    if verified_bib_entries:
        rendered_lit = render_bibtex(list(verified_bib_entries)).strip()
        if rendered_lit:
            entries.append(rendered_lit)
        for b_ent in verified_bib_entries:
            seen_keys.add(b_ent.cite_key)
            if b_ent.pmid:
                covered_pmids.add(re.sub(r"^PMID:\s*", "", b_ent.pmid.strip(), flags=re.IGNORECASE))

    unresolved_pmids = sorted(pmids - covered_pmids)
    if require_verified_literature and unresolved_pmids:
        raise ValueError(
            f"build_default_bibtex refused to fabricate placeholder BibTeX metadata for unverified PMIDs: {unresolved_pmids}"
        )

    for tc in ledger.trial_cards:
        key = tc.nct_id.lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        entries.append(
            f"@misc{{{key},\n"
            f"  title = {{{_escape_bibtex_value(tc.title)}}},\n"
            f"  author = {{ClinicalTrials.gov Registry}},\n"
            f"  year = {{{tc.verified_date.year}}},\n"
            f"  note = {{{_escape_bibtex_value(f'{tc.nct_id} ({tc.overall_status})')}}}\n"
            f"}}"
        )

    for idx, prov in enumerate(ledger.provenance_attributions, start=1):
        slug = re.sub(r"[^a-z0-9]+", "_", prov.database_name.lower()).strip("_") or f"source_{idx}"
        key = f"prov_{slug}"
        if key in seen_keys:
            key = f"{key}_{idx}"
        seen_keys.add(key)
        entries.append(
            f"@misc{{{key},\n"
            f"  title = {{{_escape_bibtex_value(f'{prov.database_name} ({prov.version_or_snapshot_date})')}}},\n"
            f"  author = {{{_escape_bibtex_value(f'{prov.database_name} Consortium')}}},\n"
            f"  year = {{{ledger.coverage_manifest.captured_at_utc.year}}},\n"
            f"  howpublished = {{{_escape_bibtex_value(prov.license_or_terms_url)}}},\n"
            f"  note = {{{_escape_bibtex_value(prov.disclaimer_text)}}}\n"
            f"}}"
        )

    if not entries:
        entries.append(
            f"@misc{{case_{re.sub(r'[^a-z0-9]+', '_', ledger.case_id.lower())},\n"
            f"  title = {{{_escape_bibtex_value(f'Canonical CaseLedger Snapshot for {ledger.case_id}')}}},\n"
            f"  author = {{Second Look}},\n"
            f"  year = {{{ledger.coverage_manifest.captured_at_utc.year}}}\n"
            f"}}"
        )

    return "\n\n".join(entries) + "\n"


_BIBTEX_ESCAPE_MAP: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "%": r"\%",
    "&": r"\&",
}
_BIBTEX_ESCAPE_RE = re.compile(r"([\\{}%&])")


def _escape_bibtex_value(value: Any) -> str:
    """Escape BibTeX/LaTeX structural characters in single-line generated field values."""
    text = " ".join(str(value or "").splitlines()).strip()
    return _BIBTEX_ESCAPE_RE.sub(lambda m: _BIBTEX_ESCAPE_MAP[m.group(1)], text)


def _normalize_bib_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[{}]", "", value)).strip().lower()


_BIB_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def _normalize_bib_doi(value: str) -> str:
    return _BIB_DOI_PREFIX_RE.sub("", _normalize_bib_text(value)).strip()


def verify_bibtex_metadata(
    bibtex_text: str,
    expected_records: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Verify refs.bib entries match API ground-truth title, DOI, and exact co-author list (catches M04)."""
    errors: list[str] = []
    parsed: dict[str, dict[str, str]] = {}
    for _, key, fields in parse_bibtex_raw_entries(bibtex_text):
        parsed[key] = fields
        if is_synthetic_placeholder_bib_entry(fields):
            errors.append(
                f"BIBTEX_SYNTHETIC_PLACEHOLDER:{key}: fabricated placeholder author/title forbidden in refs.bib"
            )

    for key, expected in expected_records.items():
        if key not in parsed:
            errors.append(f"BIBTEX_MISSING_ENTRY:{key}")
            continue
        fields = parsed[key]
        if "doi" in expected and expected["doi"]:
            exp_doi = _normalize_bib_doi(str(expected["doi"]))
            got_doi = _normalize_bib_doi(fields.get("doi", ""))
            if got_doi != exp_doi:
                errors.append(f"BIBTEX_DOI_MISMATCH:{key}: expected '{exp_doi}', got '{got_doi}'")
        if "title" in expected and expected["title"]:
            exp_title = _normalize_bib_text(str(expected["title"]))
            got_title = _normalize_bib_text(fields.get("title", ""))
            if got_title != exp_title:
                errors.append(f"BIBTEX_TITLE_MISMATCH:{key}: expected '{exp_title}', got '{got_title}'")
        if "authors" in expected and expected["authors"]:
            exp_authors = [_normalize_bib_text(str(a)) for a in expected["authors"]]
            raw_author = fields.get("author", "")
            got_authors = [
                _normalize_bib_text(a) for a in split_bibtex_authors(raw_author) if a.strip()
            ]
            if got_authors != exp_authors:
                errors.append(
                    f"BIBTEX_AUTHOR_MISMATCH:{key}: expected {exp_authors}, got {got_authors}"
                )

    return errors


_CORE_ONCOLOGY_LAB_KEYS: frozenset[str] = frozenset(
    {
        "potassium",
        "sodium",
        "calcium",
        "ionized_calcium",
        "corrected_calcium",
        "magnesium",
        "phosphate",
        "phosphorus",
        "glucose",
        "creatinine",
        "bun",
        "egfr",
        "alt",
        "ast",
        "alp",
        "alkaline_phosphatase",
        "ggt",
        "total_bilirubin",
        "direct_bilirubin",
        "albumin",
        "total_protein",
        "ag_ratio",
        "inr",
        "ldh",
        "uric_acid",
        "lipase",
        "amylase",
        "tsh",
        "free_t4",
        "cortisol",
        "troponin",
        "bnp",
        "nt_probnp",
        "qtc",
        "wbc",
        "white_blood_cells",
        "anc",
        "neutrophils_abs",
        "alc",
        "lymphocytes_abs",
        "hemoglobin",
        "platelets",
        "rbc",
        "red_blood_cells",
        "cea",
        "ca19_9",
        "ca_19_9",
        "ca125",
        "ca_125",
        "psa",
        "afp",
        "hbsag",
        "hbcab",
        "hcv_ab",
        "hemolysis_index",
    }
)

_CHANNEL_C_DIRECTIVE_GUARD_RE = re.compile(
    r"\b(?:you\s+(?:must|should)\s+(?:stop|discontinue|hold|skip|change)|"
    r"(?:stop|discontinue|quit)\s+(?:taking|using|your)|"
    r"change\s+your\s+dose|do\s+not\s+take\s+your)\b",
    re.IGNORECASE,
)


def _partition_channel_a_lab_audits(
    lab_audits: Sequence[Any],
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition lab_audits into primary clinical/abnormal labs, qualitative rows, and supplementary normal rows."""
    primary: list[Any] = []
    qualitative_rows: list[dict[str, Any]] = []
    supplementary_rows: list[dict[str, Any]] = []
    compact_mode = len(lab_audits) > 15

    for lab in lab_audits:
        has_quant_windows = bool(lab.by_year or lab.sub_windows)
        if not has_quant_windows:
            draws_sorted = sorted(lab.all_draws, key=lambda d: d.draw_date)
            if draws_sorted:
                latest_val = (draws_sorted[-1].value_raw or "").strip() or "Recorded"
                uniq_dates = list(dict.fromkeys(d.draw_date.isoformat() for d in draws_sorted))
                date_str = ", ".join(uniq_dates[-3:])
                qualitative_rows.append(
                    {
                        "name": _pretty_display_label(lab.canonical_name),
                        "latest_value": _clean_clinician_text(latest_val),
                        "dates": date_str,
                        "count": len(draws_sorted),
                    }
                )
            continue

        any_abnormal = any(not st.all_normal for st in lab.by_year.values()) or any(
            not st.all_normal for st in lab.sub_windows.values()
        )
        norm_key = re.sub(r"[^a-z0-9]+", "_", lab.canonical_name.lower()).strip("_")
        is_core = norm_key in _CORE_ONCOLOGY_LAB_KEYS
        if not compact_mode or any_abnormal or lab.suspected_analytical_lab_offset or is_core:
            primary.append(lab)
        else:
            all_mins = [st.min_val for st in lab.by_year.values()]
            all_maxs = [st.max_val for st in lab.by_year.values()]
            tot_n = sum(st.count for st in lab.by_year.values())
            yrs = sorted(lab.by_year.keys())
            yr_str = f"{yrs[0]}–{yrs[-1]}" if len(yrs) > 1 else (yrs[0] if yrs else "N/A")
            unit_sfx = f" {lab.unit_canonical}" if lab.unit_canonical else ""
            range_str = (
                f"{_clean_num(min(all_mins))}–{_clean_num(max(all_maxs))}{unit_sfx}"
                if all_mins and all_maxs
                else "Within normal limits"
            )
            supplementary_rows.append(
                {
                    "name": _pretty_display_label(lab.canonical_name),
                    "range_str": range_str,
                    "years": yr_str,
                    "count": tot_n,
                }
            )
    return primary, qualitative_rows, supplementary_rows


def _build_stage2a_pharmacy_and_med_peak_rows(
    ledger: CaseLedger,
    *,
    allow_oncokb: bool,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Format `CaseLedger.stage2a_pharmacy_alerts` and `medication_peak_audits` for Channel A."""
    pharm_rows: list[dict[str, str]] = []
    raw_pharm = getattr(ledger, "stage2a_pharmacy_alerts", None) or {}
    if isinstance(raw_pharm, Mapping):
        for cat_key, val in sorted(raw_pharm.items(), key=lambda kv: str(kv[0])):
            if not val:
                continue
            cat_lbl = _pretty_display_label(str(cat_key))
            items = val if isinstance(val, (list, tuple)) else [val]
            for it in items[:8]:
                if isinstance(it, Mapping):
                    alert_txt = str(
                        it.get("alert")
                        or it.get("summary")
                        or it.get("finding")
                        or it.get("drug")
                        or it.get("message")
                        or ""
                    ).strip()
                    ctx_txt = str(
                        it.get("rationale")
                        or it.get("context")
                        or it.get("recommendation")
                        or it.get("detail")
                        or ""
                    ).strip()
                    if not alert_txt and ctx_txt:
                        alert_txt, ctx_txt = ctx_txt, ""
                else:
                    alert_txt = str(it).strip()
                    ctx_txt = "Stage 2A deterministic oncology-pharmacy check"
                if alert_txt:
                    pharm_rows.append(
                        {
                            "category": cat_lbl,
                            "alert": _sanitize_non_directive(alert_txt, allow_oncokb=allow_oncokb),
                            "context": _sanitize_non_directive(
                                ctx_txt or "Review with oncology clinical pharmacist.",
                                allow_oncokb=allow_oncokb,
                            ),
                        }
                    )

    peak_rows: list[dict[str, str]] = []
    raw_peaks = getattr(ledger, "medication_peak_audits", None) or []
    if isinstance(raw_peaks, Sequence):
        for item in list(raw_peaks)[:12]:
            if not isinstance(item, Mapping):
                continue
            med_name = str(item.get("medication") or item.get("canonical_name") or item.get("regimen") or "").strip()
            analyte = str(item.get("analyte") or item.get("canonical_lab") or "").strip()
            peak_val = item.get("peak_value") if item.get("peak_value") is not None else item.get("max_val")
            unit = str(item.get("unit") or "").strip()
            peak_dt = str(item.get("peak_date") or item.get("date") or "").strip()
            win_txt = str(item.get("window") or item.get("status") or "On-therapy window").strip()
            summary = str(item.get("summary") or "").strip()
            if not summary and analyte and peak_val is not None:
                dt_part = f" on {peak_dt}" if peak_dt else ""
                summary = f"{analyte}: {_clean_num(peak_val)} {unit}{dt_part}".strip()
            if med_name and summary:
                peak_rows.append(
                    {
                        "medication": _sanitize_non_directive(med_name, allow_oncokb=allow_oncokb),
                        "peak_summary": _sanitize_non_directive(summary, allow_oncokb=allow_oncokb),
                        "window": _sanitize_non_directive(win_txt, allow_oncokb=allow_oncokb),
                    }
                )
    return pharm_rows, peak_rows


def _build_germline_support_callout(ledger: CaseLedger) -> Optional[str]:
    """Return a compassionate, certified-genetic-counselor support callout when pathogenic germline findings exist."""
    germline_labels: list[str] = []
    for h in ledger.patient_safety_profile.germline_predisposition_hazards:
        cleaned = re.sub(r"\s*\((?:pathogenic|likely\s+pathogenic)\)\s*", "", h, flags=re.IGNORECASE).strip()
        if cleaned:
            germline_labels.append(cleaned)
    for v in ledger.verified_variants:
        if v.origin == "germline" and v.verdict == "VERIFIED_GERMLINE_HAZARD":
            lbl = f"{v.gene} {v.hgvs_p or v.hgvs_c}".strip()
            if not any(v.gene.lower() in g.lower() for g in germline_labels):
                germline_labels.append(lbl)
    if not germline_labels:
        return None
    joined = "; ".join(germline_labels[:2])
    return (
        f"Your records note an inherited genetic finding ({joined}). Inherited findings can feel overwhelming, "
        "and you do not need to navigate them alone—meeting with a certified genetic counselor alongside your "
        "oncology team can help explain personalized screening, treatment safety, and supportive options for "
        "close family members at a pace that feels comfortable."
    )


def build_channel_c_safe_input_struct(
    ledger: CaseLedger,
    *,
    imaging_comparability_hints: Optional[Sequence[Any]] = None,
    primary_condition: Optional[str] = None,
) -> dict[str, Any]:
    """Build a deterministically pre-filtered, quarantine-safe input struct for Channel C rendering/translation.

    Guarantees ZERO `ruled_out` candidates, ZERO ineligible/inactive trials, ZERO `TIER_3`/`TIER_4`
    research items, histology-gated records/tests checklist items, calm urgent-vs-routine framing,
    and compassionate genetic-counseling support when pathogenic germline variants exist.
    """
    allow_oncokb = bool(ledger.oncokb_enabled)
    channel_a_hyps = [
        h
        for h in ledger.actionable_hypotheses
        if h.target_channel == "CHANNEL_A_CLINICAL"
        and h.epistemic_tier in {EpistemicTier.TIER_1_CLINICAL_RECORD, EpistemicTier.TIER_2_RAW_SEQUENCING}
    ]
    active_meds = _prioritize_active_meds_for_display(
        [m for m in ledger.medications if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}]
    )
    prompt_alerts = [
        _plain_language_patient_gloss(_clean_patient_flag(flag))
        for flag in ledger.patient_safety_profile.acute_red_flags
        if _clean_patient_flag(flag)
    ]
    takeaways = [_format_patient_takeaway(h.title, h.caveat_number_one) for h in channel_a_hyps]
    default_questions = _build_default_channel_c_questions(ledger)
    checklist = _build_patient_records_checklist(
        ledger,
        imaging_comparability_hints=imaging_comparability_hints,
        allow_oncokb=allow_oncokb,
        primary_condition=primary_condition,
    )
    germline_callout = _build_germline_support_callout(ledger)

    ruled_out_ncts = {
        m.group(1).upper()
        for row in ledger.ruled_out
        if isinstance(row, Mapping)
        for m in _NCT_ID_RE.finditer(" ".join(str(v) for v in row.values() if v is not None))
    }
    is_cns_glioma = _is_primary_cns_glioma_case(ledger, primary_condition=primary_condition)
    eligible_ncts = [
        tc.nct_id
        for tc in ledger.trial_cards
        if tc.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"}
        and tc.overall_status.upper() == "RECRUITING"
        and tc.nct_id.upper() not in ruled_out_ncts
        and not tc.exclusion_conflicts_with_patient
        and not _trial_is_excluded_by_ledger(
            tc,
            ledger,
            ruled_out_ncts,
            is_cns_glioma=is_cns_glioma,
        )[0]
    ]

    return {
        "case_id": ledger.case_id,
        "patient_question": ledger.patient_question,
        "prompt_contact_alerts": prompt_alerts,
        "active_therapies": [
            {
                "name": m.canonical_name,
                "dose_and_schedule": m.dose_and_schedule,
            }
            for m in active_meds
        ],
        "germline_support_callout": germline_callout,
        "approved_discussion_takeaways": takeaways,
        "default_care_team_questions": default_questions,
        "eligible_contingency_nct_ids": eligible_ncts,
        "records_and_tests_checklist": checklist,
    }


def translate_channel_c_patient_guide(
    ledger: CaseLedger,
    *,
    router: Optional[Any] = None,
    role_name: str = "stage4_gemini",
    prompt_template_path: Optional[Path | str] = None,
    imaging_comparability_hints: Optional[Sequence[Any]] = None,
    primary_condition: Optional[str] = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Translate pre-filtered Channel C clinical points into Grade 6-8 patient prose via hybrid policy.

    Uses `templates/prompts/channel_c_translator_prompt.txt` over `build_channel_c_safe_input_struct`
    when `router` is provided and `NO_NETWORK != 1`, enforcing deterministic post-checks for
    non-directiveness, number/NCT provenance, and `ruled_out` exclusion, with a deterministic
    Grade 6-8 plain-language fallback whenever offline or if any post-check fails.
    """
    safe_struct = build_channel_c_safe_input_struct(
        ledger,
        imaging_comparability_hints=imaging_comparability_hints,
        primary_condition=primary_condition,
    )
    fallback_result = {
        "prompt_contact_alerts": safe_struct["prompt_contact_alerts"],
        "germline_support_callout": safe_struct["germline_support_callout"],
        "discussion_takeaways": list(safe_struct["approved_discussion_takeaways"]),
        "care_team_questions": list(safe_struct["default_care_team_questions"]),
        "records_and_tests_checklist": list(safe_struct["records_and_tests_checklist"]),
        "used_llm_translator": False,
    }
    if router is None or os.environ.get("NO_NETWORK") == "1":
        return fallback_result

    tpl_path = (
        Path(prompt_template_path)
        if prompt_template_path is not None
        else DEFAULT_TEMPLATES_DIR / "prompts" / "channel_c_translator_prompt.txt"
    )
    sys_prompt = (
        tpl_path.read_text(encoding="utf-8").strip()
        if tpl_path.is_file()
        else "Translate the approved JSON into plain-language patient care-team questions and discussion takeaways."
    )
    import json as _json

    safe_json = _json.dumps(safe_struct, ensure_ascii=False, sort_keys=True)
    allowed_ncts = {n.upper() for n in safe_struct["eligible_contingency_nct_ids"]}
    allowed_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", safe_json))

    def _line_passes_post_guard(line: str) -> bool:
        s = line.strip()
        if not s or _CHANNEL_C_DIRECTIVE_GUARD_RE.search(s) or _CHANNEL_A_TIER_LEAK_RE.search(s):
            return False
        for m in _NCT_ID_RE.finditer(s):
            if m.group(1).upper() not in allowed_ncts:
                return False
        for num in re.findall(r"\b\d+(?:\.\d+)?\b", s):
            if num not in allowed_nums:
                return False
        return True

    try:
        user_prompt = f"APPROVED_CLINICAL_SUMMARY_JSON:\n{safe_json}"
        if hasattr(router, "invoke_role"):
            resp = router.invoke_role(role_name, f"{sys_prompt}\n\n{user_prompt}", timeout_s=timeout_s)
        elif hasattr(router, "resolve_single_model_binding") and hasattr(router, "invoke_binding"):
            binding = router.resolve_single_model_binding()
            resp = router.invoke_binding(binding, user_prompt, system_prompt=sys_prompt, timeout_s=timeout_s)
        else:
            return fallback_result
        parsed = getattr(resp, "structured_output", None) or extract_json_from_text(getattr(resp, "text", ""))
        if not isinstance(parsed, Mapping):
            return fallback_result
        raw_qs = parsed.get("care_team_questions")
        raw_ts = parsed.get("discussion_takeaways")
        clean_qs = (
            [str(q).strip() for q in raw_qs if str(q).strip() and _line_passes_post_guard(str(q))]
            if isinstance(raw_qs, list)
            else []
        )
        clean_ts = (
            [str(t).strip() for t in raw_ts if str(t).strip() and _line_passes_post_guard(str(t))]
            if isinstance(raw_ts, list)
            else []
        )
        if not clean_qs:
            return fallback_result
        return {
            "prompt_contact_alerts": safe_struct["prompt_contact_alerts"],
            "germline_support_callout": safe_struct["germline_support_callout"],
            "discussion_takeaways": clean_ts if clean_ts else fallback_result["discussion_takeaways"],
            "care_team_questions": clean_qs,
            "records_and_tests_checklist": fallback_result["records_and_tests_checklist"],
            "used_llm_translator": True,
        }
    except Exception:
        return fallback_result


def _trial_is_excluded_by_ledger(
    tc: Any,
    ledger: CaseLedger,
    ruled_out_ncts: set[str],
    *,
    is_cns_glioma: bool,
) -> tuple[bool, Optional[str]]:
    """Return `(is_excluded, reason)` if a TrialEligibilityCard is ruled out or clinically mismatched."""
    nct_up = tc.nct_id.upper()
    if tc.verdict in {"INACTIVE_TRIAL", "LIKELY_INELIGIBLE"} or tc.overall_status.upper() != "RECRUITING":
        return True, None
    if tc.exclusion_conflicts_with_patient:
        return True, "; ".join(str(x) for x in tc.exclusion_conflicts_with_patient)
    if nct_up in ruled_out_ncts:
        for row in ledger.ruled_out:
            if isinstance(row, Mapping):
                blob = " ".join(str(v) for v in row.values() if v is not None)
                if nct_up in blob.upper():
                    return True, _clean_ruled_out_reason(row.get("reason") or "Ruled out on eligibility audit.")
        return True, "Ruled out on clinical eligibility audit."
    # Check histology/germline safety contradictions (e.g., NEC-only trial in primary CNS glioma, or pediatric alkylator/etoposide in germline TP53 LFS)
    title_low = (tc.title or "").lower()
    interv_low = " ".join(tc.interventions or ()).lower()
    if is_cns_glioma and "neuroendocrine carcinoma" in title_low and not any(
        k in title_low for k in ("glioma", "astrocytoma", "brain", "cns", "solid tumor")
    ):
        return True, "Histology mismatch: trial restricted to neuroendocrine carcinoma (primary CNS glioma excluded)."
    has_tp53_lfs = any(
        "tp53" in h.lower() for h in ledger.patient_safety_profile.germline_predisposition_hazards
    ) or any(
        v.gene.upper() == "TP53" and v.origin == "germline" and v.verdict == "VERIFIED_GERMLINE_HAZARD"
        for v in ledger.verified_variants
    )
    if has_tp53_lfs and "pediatric" in title_low and any(
        alk in interv_low for alk in ("cyclophosphamide", "etoposide", "ifosfamide", "busulfan")
    ):
        return True, "Excluded on age/germline safety: pediatric genotoxic alkylator/topoisomerase regimen contraindicated in germline TP53 Li-Fraumeni syndrome."
    return False, None


def _prepare_template_context(
    ledger: CaseLedger,
    *,
    channel_c_questions: Optional[Sequence[str]] = None,
    swimmer_timeline_rel_path: Optional[str] = None,
    imaging_comparability_hints: Optional[Sequence[Any]] = None,
    draw_ref_bounds: Optional[Mapping[Any, Any]] = None,
    primary_condition: Optional[str] = None,
    translator_router: Optional[Any] = None,
) -> dict[str, Any]:
    """Assemble strictly quarantined Jinja2 template context directly from CaseLedger."""
    channel_a_hypotheses: list[FrontierHypothesis] = [
        h
        for h in ledger.actionable_hypotheses
        if h.target_channel == "CHANNEL_A_CLINICAL"
        and h.epistemic_tier
        in {EpistemicTier.TIER_1_CLINICAL_RECORD, EpistemicTier.TIER_2_RAW_SEQUENCING}
    ]
    channel_b_hypotheses: list[FrontierHypothesis] = [
        h
        for h in ledger.actionable_hypotheses
        if h.target_channel == "CHANNEL_B_FRONTIER_QUARANTINE"
        or h.epistemic_tier
        in {EpistemicTier.TIER_3_RESEARCH_PIPELINE, EpistemicTier.TIER_4_IN_SILICO}
    ]

    # Never fall back to Channel B / Tier 3-4 hypotheses for Channel A's Lead Clinical Caveat
    # Prioritize an active safety/DDI/MTB/imaging caveat for Page 1 Lead Clinical Caveat over archival biomarker screening
    def _lead_priority(h: FrontierHypothesis) -> tuple[int, int]:
        blob = f"{h.title} {h.summary}".lower()
        is_safety_or_imaging = bool(
            re.search(r"\b(?:ddi|pharmac|tumor\s+board|benefit[- ]?risk|liver\s+mri|mrcp|irae|pneumonitis|safety|toxicity)\b", blob)
        )
        is_lane1 = h.lane == "LANE1_SOC_AUDIT"
        return (0 if is_safety_or_imaging else 1, 0 if is_lane1 else 1)

    lead_caveat = (
        sorted(channel_a_hypotheses, key=_lead_priority)[0].caveat_number_one.split("|", 1)[0].strip()
        if channel_a_hypotheses
        else "Review complete longitudinal records with your oncology care team."
    )

    clinical_variants: list[VerifiedVariant] = [
        v
        for v in ledger.verified_variants
        if v.verdict in {"VERIFIED_ACTIONABLE", "VERIFIED_GERMLINE_HAZARD"}
        and v.evidence_tier
        in {EpistemicTier.TIER_1_CLINICAL_RECORD, EpistemicTier.TIER_2_RAW_SEQUENCING}
    ]
    cleared_variants: list[VerifiedVariant] = [
        v
        for v in ledger.verified_variants
        if v.verdict in {"FALSE_POSITIVE_ARTIFACT", "FALSE_ALARM_CLEARANCE", "BENIGN_OR_PARALOG_FILTERED"}
    ]

    all_trial_cards = [
        *ledger.trial_cards,
        *(tc for hyp in ledger.actionable_hypotheses for tc in hyp.trial_cards),
    ]
    inactive_nct_ids = {
        tc.nct_id.upper()
        for tc in all_trial_cards
        if tc.verdict == "INACTIVE_TRIAL" or tc.overall_status.upper() != "RECRUITING"
    }
    deduped_ruled_out = deduplicate_and_reconcile_ruled_out(ledger.ruled_out, all_trial_cards)

    rejected_drug_names: set[str] = set()
    for hyp in ledger.actionable_hypotheses:
        gate = hyp.pharmacology_gate
        if gate is not None:
            if gate.verdict.startswith("REJECT_") and len(gate.candidate_name.strip()) >= 4:
                rejected_drug_names.add(gate.candidate_name.strip().lower())
            for comp in gate.component_gates:
                if comp.verdict.startswith("REJECT_") and len(comp.candidate_name.strip()) >= 4:
                    rejected_drug_names.add(comp.candidate_name.strip().lower())
    for row in deduped_ruled_out:
        joined_row = " ".join(str(v) for v in row.values())
        if _REJECT_REASON_RE.search(joined_row):
            for key_name in ("candidate", "entity_name", "target_entity", "entity", "drug", "item", "finding"):
                cname = str(row.get(key_name) or "").strip().lower()
                if len(cname) >= 4:
                    rejected_drug_names.add(cname)

    # Channel A Ruled-Out ledger holds ONLY clinical/forensic clearances (zero REJECT_* drugs, zero inactive NCTs!)
    channel_a_ruled_out: list[dict[str, str]] = []
    for row in deduped_ruled_out:
        joined = " ".join(str(v) for v in row.values())
        if _REJECT_REASON_RE.search(joined):
            continue
        if any(nct in joined.upper() for nct in inactive_nct_ids):
            continue
        if _CHANNEL_A_TIER_LEAK_RE.search(joined):
            continue
        if any(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(drug)}(?![A-Za-z0-9_])", joined, re.IGNORECASE)
            for drug in rejected_drug_names
        ):
            continue
        channel_a_ruled_out.append(row)

    ag2_variants = [v for v in ledger.verified_variants if v.ag2_tissue_scores or v.ag2_lcl_scores]
    has_ag2_scores = bool(ag2_variants)

    is_cns_glioma = _is_primary_cns_glioma_case(ledger, primary_condition=primary_condition)
    ruled_out_ncts = {
        m.group(1).upper()
        for row in deduped_ruled_out
        for m in _NCT_ID_RE.finditer(" ".join(str(v) for v in row.values() if v is not None))
    }
    for hyp in ledger.actionable_hypotheses:
        if re.search(r"\b(?:ineligible|excluded|ruled\s+out|does\s+not\s+qualify)\b", f"{hyp.title} {hyp.summary}", re.IGNORECASE):
            for m in _NCT_ID_RE.finditer(f"{hyp.title} {hyp.summary}"):
                ruled_out_ncts.add(m.group(1).upper())

    active_trials = []
    inactive_or_ineligible_trials = []
    seen_excluded_ncts: set[str] = set()
    for tc in ledger.trial_cards:
        is_excl, extra_reason = _trial_is_excluded_by_ledger(
            tc,
            ledger,
            ruled_out_ncts,
            is_cns_glioma=is_cns_glioma,
        )
        if not is_excl:
            active_trials.append(tc)
        else:
            nct_up = tc.nct_id.upper()
            if nct_up not in seen_excluded_ncts:
                seen_excluded_ncts.add(nct_up)
                if extra_reason and not tc.exclusion_conflicts_with_patient:
                    tc_disp = tc.model_copy(
                        update={
                            "verdict": "LIKELY_INELIGIBLE" if tc.overall_status.upper() == "RECRUITING" else tc.verdict,
                            "exclusion_conflicts_with_patient": [extra_reason],
                        }
                    )
                    inactive_or_ineligible_trials.append(tc_disp)
                else:
                    inactive_or_ineligible_trials.append(tc)

    # Non-trial / expanded access pathways from CaseLedger + eligible trial cards
    non_trial_access_rows: list[dict[str, Any]] = []
    ledger_nt_cues = getattr(ledger, "non_trial_access_cues", None) or {}
    if isinstance(ledger_nt_cues, Mapping):
        for scope_key, cues in sorted(ledger_nt_cues.items(), key=lambda kv: str(kv[0])):
            clean_cues = [_clean_clinician_text(c) for c in (cues or ()) if str(c).strip()]
            if clean_cues:
                non_trial_access_rows.append(
                    {"scope": _pretty_display_label(scope_key), "cues": clean_cues}
                )
    for tc in active_trials:
        if tc.non_trial_access_cues:
            clean_cues = [_clean_clinician_text(c) for c in tc.non_trial_access_cues if str(c).strip()]
            if clean_cues:
                non_trial_access_rows.append({"scope": tc.nct_id, "cues": clean_cues})

    # Consensus / Disagreement map rows (dynamically resolving target_channel from live actionable_hypotheses)
    live_channel_by_hyp_id: dict[str, str] = {
        h.hypothesis_id: h.target_channel for h in ledger.actionable_hypotheses
    }
    disagreement_rows: list[dict[str, str]] = []
    if ledger.disagreement_map:
        for item in ledger.disagreement_map:
            fams = (
                item.get("proposing_model_families")
                or item.get("proposing_families")
                or item.get("families")
                or []
            )
            if isinstance(fams, (list, tuple, set)):
                fam_str = ", ".join(
                    str(f.value if hasattr(f, "value") else f) for f in fams
                )
            else:
                fam_str = str(fams)

            note_val = str(item.get("note") or item.get("summary") or "").strip()
            if not note_val:
                note_parts: list[str] = []
                entity = str(item.get("canonical_entity") or "").strip()
                if entity:
                    note_parts.append(f"Entity: {entity}")
                stances = item.get("stances_by_family")
                if isinstance(stances, Mapping) and stances:
                    stance_str = ", ".join(
                        f"{k}={v}" for k, v in sorted(stances.items(), key=lambda kv: str(kv[0]))
                    )
                    note_parts.append(f"Stances: {stance_str}")
                tests = item.get("distinguishing_diagnostic_tests")
                if isinstance(tests, (list, tuple)) and tests:
                    clean_tests = [str(t).strip() for t in tests if str(t).strip()]
                    if clean_tests:
                        note_parts.append(f"Distinguishing tests: {', '.join(clean_tests)}")
                note_val = "; ".join(note_parts) if note_parts else "Reconciled hypothesis entry"

            hyp_id_str = str(item.get("hypothesis_id") or item.get("id") or "N/A")
            resolved_tchan = live_channel_by_hyp_id.get(
                hyp_id_str,
                str(item.get("target_channel") or "CHANNEL_B_FRONTIER_QUARANTINE"),
            )
            disagreement_rows.append(
                {
                    "hypothesis_id": hyp_id_str,
                    "target_channel": resolved_tchan,
                    "proposing_families": fam_str or "N/A",
                    "consensus_status": str(item.get("consensus_status") or "SINGLE_FAMILY_DIVERGENT"),
                    "note": note_val,
                }
            )
    else:
        for hyp in ledger.actionable_hypotheses:
            disagreement_rows.append(
                {
                    "hypothesis_id": hyp.hypothesis_id,
                    "target_channel": hyp.target_channel,
                    "proposing_families": ", ".join(f.value for f in hyp.proposing_model_families),
                    "consensus_status": hyp.consensus_status,
                    "note": hyp.title,
                }
            )

    active_medications = _prioritize_active_meds_for_display(
        [m for m in ledger.medications if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}]
    )
    translated_c = translate_channel_c_patient_guide(
        ledger,
        router=translator_router,
        imaging_comparability_hints=imaging_comparability_hints,
        primary_condition=primary_condition,
    )
    channel_a_takeaways = list(translated_c["discussion_takeaways"])
    questions = (
        list(channel_c_questions)
        if channel_c_questions is not None and len(channel_c_questions) > 0
        else list(translated_c["care_team_questions"])
    )

    allow_oncokb = bool(ledger.oncokb_enabled)
    organ_function_rows, organ_snapshot_parts, ctcae_details = _build_ctcae_and_organ_function_summary(
        ledger,
        draw_ref_bounds=draw_ref_bounds,
    )
    lines_of_therapy_rows = _build_lines_of_therapy_rows(
        ledger,
        ctcae_details,
        rejected_drug_names=rejected_drug_names,
        inactive_nct_ids=inactive_nct_ids,
        allow_oncokb=allow_oncokb,
    )
    channel_a_biomarker_audit, channel_a_workup_gaps = _build_channel_a_biomarker_and_gap_scorecards(
        ledger,
        rejected_drug_names=rejected_drug_names,
        inactive_nct_ids=inactive_nct_ids,
        allow_oncokb=allow_oncokb,
        primary_condition=primary_condition,
    )
    tumor_board_one_liner = _build_tumor_board_one_liner(
        ledger,
        clinical_variants=clinical_variants,
        active_medications=active_medications,
        channel_a_biomarker_audit=channel_a_biomarker_audit,
        organ_snapshot_parts=organ_snapshot_parts,
        rejected_drug_names=rejected_drug_names,
        inactive_nct_ids=inactive_nct_ids,
        allow_oncokb=allow_oncokb,
        primary_condition=primary_condition,
    )
    patient_records_checklist = list(translated_c["records_and_tests_checklist"])
    primary_clinical_labs, qualitative_lab_rows, supplementary_normal_lab_rows = _partition_channel_a_lab_audits(
        ledger.lab_audits
    )
    stage2a_pharmacy_alert_rows, medication_peak_audit_rows = _build_stage2a_pharmacy_and_med_peak_rows(
        ledger,
        allow_oncokb=allow_oncokb,
    )

    return {
        "ledger": ledger,
        "lead_caveat": lead_caveat,
        "channel_a_hypotheses": channel_a_hypotheses,
        "channel_b_hypotheses": channel_b_hypotheses,
        "clinical_variants": clinical_variants,
        "cleared_variants": cleared_variants,
        "channel_a_ruled_out": channel_a_ruled_out,
        "channel_b_ruled_out": deduped_ruled_out,
        "ag2_variants": ag2_variants,
        "has_ag2_scores": has_ag2_scores,
        "active_trials": active_trials,
        "inactive_or_ineligible_trials": inactive_or_ineligible_trials,
        "non_trial_access_rows": non_trial_access_rows,
        "disagreement_rows": disagreement_rows,
        "active_medications": active_medications,
        "channel_a_takeaways": channel_a_takeaways,
        "care_team_questions": questions,
        "prompt_contact_alerts": translated_c["prompt_contact_alerts"],
        "germline_support_callout": translated_c["germline_support_callout"],
        "tumor_board_one_liner": tumor_board_one_liner,
        "lines_of_therapy_rows": lines_of_therapy_rows,
        "channel_a_biomarker_audit": channel_a_biomarker_audit,
        "channel_a_workup_gaps": channel_a_workup_gaps,
        "organ_function_rows": organ_function_rows,
        "stage2a_pharmacy_alert_rows": stage2a_pharmacy_alert_rows,
        "medication_peak_audit_rows": medication_peak_audit_rows,
        "primary_clinical_labs": primary_clinical_labs,
        "qualitative_lab_rows": qualitative_lab_rows,
        "supplementary_normal_lab_rows": supplementary_normal_lab_rows,
        "swimmer_timeline_rel_path": swimmer_timeline_rel_path,
        "patient_records_checklist": patient_records_checklist,
    }


def render_draft_deliverables(
    ledger: CaseLedger,
    run_dir: Path | str,
    *,
    templates_dir: Optional[Path | str] = None,
    channel_c_questions: Optional[Sequence[str]] = None,
    bibtex_text: Optional[str] = None,
    verified_bib_entries: Optional[Sequence[BibEntry]] = None,
    faers_rows: Optional[Sequence[Any]] = None,
    faers_drug_name: Optional[str] = None,
    figure_dpi: int = 300,
    imaging_comparability_hints: Optional[Sequence[Any]] = None,
    draw_ref_bounds: Optional[Mapping[Any, Any]] = None,
    primary_condition: Optional[str] = None,
    translator_router: Optional[Any] = None,
) -> DraftBundle:
    """Stage 5B Pre-Verification Draft Build: renders Channels A/B/C MD + PDFs + 300-DPI PNGs into drafts/."""
    run_root = Path(run_dir)
    draft_dir = run_root / "drafts"
    figures_dir = draft_dir / "figures"
    draft_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate 300-DPI headless matplotlib PNG figures FIRST so templates know when swimmer_timeline.png exists
    figure_paths = build_all_figures(
        ledger,
        figures_dir,
        dpi=figure_dpi,
        faers_rows=faers_rows,
        faers_drug_name=faers_drug_name,
    )
    swimmer_path = figure_paths.get("swimmer_timeline")
    swimmer_rel_path = (
        f"figures/{swimmer_path.name}"
        if swimmer_path is not None and swimmer_path.is_file()
        else None
    )

    tpl_dir = Path(templates_dir) if templates_dir is not None else DEFAULT_TEMPLATES_DIR
    env = _build_jinja_env(tpl_dir)
    ctx = _prepare_template_context(
        ledger,
        channel_c_questions=channel_c_questions,
        swimmer_timeline_rel_path=swimmer_rel_path,
        imaging_comparability_hints=imaging_comparability_hints,
        draw_ref_bounds=draw_ref_bounds,
        primary_condition=primary_condition,
        translator_router=translator_router,
    )

    # 2. Deterministically render Markdown Channels A, B, and C directly from CaseLedger
    channel_a_md = env.get_template("channel_a_clinical_brief.md.j2").render(**ctx).strip() + "\n"
    channel_b_md = env.get_template("channel_b_frontier_dossier.md.j2").render(**ctx).strip() + "\n"
    channel_c_md = env.get_template("channel_c_patient_guide.md.j2").render(**ctx).strip() + "\n"

    md_a_path = atomic_write_text(draft_dir / "channel_a_clinical_brief.md", channel_a_md)
    md_b_path = atomic_write_text(draft_dir / "channel_b_frontier_dossier.md", channel_b_md)
    md_c_path = atomic_write_text(draft_dir / "channel_c_patient_guide.md", channel_c_md)

    # 3. Compile deterministic ReportLab PDFs:
    # Channel A embeds Master Swimmer Plot + lab trajectory + active-therapy FAERS audit;
    # Channel B embeds candidate-drug FAERS audit when auditing a frontier/repurposing candidate.
    a_figs: list[Path] = []
    b_figs: list[Path] = []
    if "swimmer_timeline" in figure_paths:
        a_figs.append(figure_paths["swimmer_timeline"])
    if "lab_trajectory" in figure_paths:
        a_figs.append(figure_paths["lab_trajectory"])
    if "faers_audit" in figure_paths:
        active_med_names = {
            m.canonical_name.strip().lower()
            for m in ledger.medications
            if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}
        }
        faers_label = _resolve_faers_drug_label(
            ledger,
            faers_rows=faers_rows,
            faers_drug_name=faers_drug_name,
        )
        faers_low = (faers_label or "").strip().lower()
        is_active_med_faers = bool(
            faers_low and any(am in faers_low or faers_low in am for am in active_med_names)
        )
        if is_active_med_faers:
            a_figs.append(figure_paths["faers_audit"])
        else:
            b_figs.append(figure_paths["faers_audit"])

    pdf_a_path = render_markdown_to_pdf(
        channel_a_md,
        draft_dir / "channel_a_clinical_brief.pdf",
        title=f"Care-Team Clinical Action Brief - {ledger.case_id}",
        figure_paths=a_figs,
        base_dir=draft_dir,
    )
    pdf_b_path = render_markdown_to_pdf(
        channel_b_md,
        draft_dir / "channel_b_frontier_dossier.pdf",
        title=f"Frontier Research & Tumor Board Dossier - {ledger.case_id}",
        figure_paths=b_figs,
        base_dir=draft_dir,
    )
    pdf_c_path = render_markdown_to_pdf(
        channel_c_md,
        draft_dir / "channel_c_patient_guide.pdf",
        title=f"Patient & Caregiver Discussion Guide - {ledger.case_id}",
        figure_paths=[],
        base_dir=draft_dir,
    )

    # 4. Persist canonical CaseLedger JSON & refs.bib inside drafts/
    ledger_json_path = atomic_write_json(draft_dir / "case_ledger.json", ledger)
    resolved_bib = (
        bibtex_text
        if bibtex_text is not None
        else build_default_bibtex(ledger, verified_bib_entries=verified_bib_entries)
    )
    bibtex_path = atomic_write_text(draft_dir / "refs.bib", resolved_bib)

    return DraftBundle(
        case_id=ledger.case_id,
        draft_dir=draft_dir,
        channel_texts={"A": channel_a_md, "B": channel_b_md, "C": channel_c_md},
        markdown_paths={"A": md_a_path, "B": md_b_path, "C": md_c_path},
        pdf_paths={"A": pdf_a_path, "B": pdf_b_path, "C": pdf_c_path},
        figure_paths=figure_paths,
        ledger_json_path=ledger_json_path,
        bibtex_path=bibtex_path,
    )


def seal_verified_deliverables(
    ledger: CaseLedger,
    draft_source: DraftBundle | Path | str,
    run_dir: Path | str,
    *,
    bibtex_path: Optional[Path | str] = None,
) -> SealedDelivery:
    """Stage 7 Verified Delivery & Seal: hard-refuses unless ledger.preflight_report.passed is True."""
    if ledger.preflight_report is None or ledger.preflight_report.passed is not True:
        raise PermissionError(
            "Stage 7 Seal Refused: ledger.preflight_report.passed must be True prior to sealing final deliverables."
        )

    # Re-validate full Pydantic v2 invariants (disjoint critic, AG2 terms, OPEN_BOARD_CASE dry-run)
    validated_ledger = CaseLedger.model_validate(ledger.model_dump())

    draft_dir = draft_source.draft_dir if isinstance(draft_source, DraftBundle) else Path(draft_source)
    if not draft_dir.is_dir():
        raise FileNotFoundError(f"Draft directory not found: {draft_dir}")

    required_deliverables = (
        "channel_a_clinical_brief.md",
        "channel_a_clinical_brief.pdf",
        "channel_b_frontier_dossier.md",
        "channel_b_frontier_dossier.pdf",
        "channel_c_patient_guide.md",
        "channel_c_patient_guide.pdf",
    )
    # Pre-validate all required draft files BEFORE staging or touching any existing final_dir
    for fname in required_deliverables:
        src = draft_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required verified deliverable in drafts/: {src}")

    run_root = Path(run_dir)
    run_root.mkdir(parents=True, exist_ok=True)
    final_dir = run_root / "final"
    staging_dir = run_root / f".final.staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    backup_dir = run_root / f".final.backup.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    file_hashes: dict[str, str] = {}
    rel_paths: list[str] = []
    try:
        staged_files: list[Path] = []
        for fname in required_deliverables:
            src = draft_dir / fname
            dst = staging_dir / fname
            shutil.copy2(src, dst)
            staged_files.append(dst)

        # Copy all 300-DPI PNG figures
        draft_figs_dir = draft_dir / "figures"
        if draft_figs_dir.is_dir():
            staged_figs_dir = staging_dir / "figures"
            staged_figs_dir.mkdir(parents=True, exist_ok=True)
            for png_file in sorted(draft_figs_dir.glob("*.png")):
                dst = staged_figs_dir / png_file.name
                shutil.copy2(png_file, dst)
                staged_files.append(dst)

        # Write verified CaseLedger JSON (including passed PreflightReport)
        staged_ledger_path = atomic_write_json(staging_dir / "case_ledger.json", validated_ledger)
        staged_files.append(staged_ledger_path)

        # Copy or write refs.bib
        bib_src = Path(bibtex_path) if bibtex_path is not None else (draft_dir / "refs.bib")
        staged_bib_path = staging_dir / "refs.bib"
        if bib_src.is_file():
            shutil.copy2(bib_src, staged_bib_path)
        else:
            atomic_write_text(staged_bib_path, build_default_bibtex(validated_ledger))
        staged_files.append(staged_bib_path)

        # Compute deterministic SHA256SUMS.txt sorted by relative POSIX path inside staging_dir
        lines: list[str] = []
        for fpath in sorted(staged_files, key=lambda p: p.relative_to(staging_dir).as_posix()):
            rel = fpath.relative_to(staging_dir).as_posix()
            digest = compute_sha256(fpath)
            file_hashes[rel] = digest
            rel_paths.append(rel)
            lines.append(f"{digest}  {rel}")

        atomic_write_text(staging_dir / "SHA256SUMS.txt", "\n".join(lines) + "\n")

        # Transactional directory swap: preserve any prior sealed final_dir on error
        had_existing = final_dir.exists()
        if had_existing:
            os.replace(final_dir, backup_dir)
        try:
            os.replace(staging_dir, final_dir)
        except BaseException:
            if had_existing and backup_dir.exists() and not final_dir.exists():
                os.replace(backup_dir, final_dir)
            raise
        if had_existing and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    final_verified_files = [final_dir / rel for rel in rel_paths]
    return SealedDelivery(
        case_id=validated_ledger.case_id,
        final_dir=final_dir,
        sha256sums_path=final_dir / "SHA256SUMS.txt",
        file_hashes=file_hashes,
        verified_files=final_verified_files,
    )


def verify_sha256sums(final_dir: Path | str) -> tuple[bool, list[str]]:
    """Verify every file recorded in final_dir/SHA256SUMS.txt against actual bytes on disk."""
    root = Path(final_dir)
    root_resolved = root.resolve()
    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        return False, [f"Missing SHA256SUMS.txt at {sums_path}"]

    errors: list[str] = []
    entries = 0
    seen_paths: set[str] = set()
    for lineno, raw_line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2:
            errors.append(f"Line {lineno}: malformed SHA256SUMS entry")
            continue
        expected_hash, rel_path = parts
        entries += 1
        rel_obj = Path(rel_path)
        if not rel_path or "\\" in rel_path or rel_obj.is_absolute() or ".." in rel_obj.parts:
            errors.append(f"Line {lineno}: path traversal / unsafe path rejected: {rel_path!r}")
            continue
        rel_norm = rel_obj.as_posix()
        if rel_norm in seen_paths:
            errors.append(f"Line {lineno}: duplicate SHA256SUMS entry: {rel_path!r}")
            continue
        seen_paths.add(rel_norm)
        target = root / rel_obj
        try:
            target_resolved = target.resolve()
            if not target_resolved.is_relative_to(root_resolved):
                errors.append(f"Line {lineno}: path escapes final_dir: {rel_path!r}")
                continue
        except OSError:
            errors.append(f"Line {lineno}: unresolvable path: {rel_path!r}")
            continue
        if not target_resolved.is_file():
            errors.append(f"Missing sealed file: {rel_path}")
            continue
        actual_hash = compute_sha256(target_resolved)
        if actual_hash != expected_hash.lower():
            errors.append(f"Checksum mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}")

    if entries == 0:
        errors.append("SHA256SUMS.txt contains zero entries")
    else:
        allowed_post_seal_files = frozenset({"stage7d_dry_run.json", "stage7d_live_submission.json"})
        for disk_file in sorted(root_resolved.rglob("*")):
            if not disk_file.is_file():
                continue
            rel_disk = disk_file.relative_to(root_resolved).as_posix()
            if rel_disk == "SHA256SUMS.txt" or rel_disk in allowed_post_seal_files:
                continue
            if rel_disk not in seen_paths:
                errors.append(f"Unlisted extra file in sealed directory: {rel_disk}")

    return (len(errors) == 0), errors
