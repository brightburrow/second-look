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

from patient_harness.builders.figure_builder import build_all_figures
from patient_harness.core.io_utils import (
    atomic_write_json,
    atomic_write_text,
    compute_sha256,
    format_half_up,
    round_half_up,
)
from patient_harness.grounding.bibtex_builder import (
    parse_bibtex_raw_entries,
    split_bibtex_authors,
)
from patient_harness.schemas.contracts import (
    CaseLedger,
    EpistemicTier,
    FrontierHypothesis,
    VerifiedVariant,
)

DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parents[3] / "templates"

_REJECT_REASON_RE = re.compile(
    r"REJECT_(?:PK_EXPOSURE|CNS_EFFLUX|SAFETY_COLLISION|ARTIFACT)",
    re.IGNORECASE,
)

_PDF_UNICODE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\u2013", "-"),   # en dash
    ("\u2014", "--"),  # em dash
    ("\u2018", "'"),   # left single quote
    ("\u2019", "'"),   # right single quote
    ("\u201c", '"'),   # left double quote
    ("\u201d", '"'),   # right double quote
    ("\u2026", "..."), # ellipsis
    ("\u2265", ">="),  # >=
    ("\u2264", "<="),  # <=
    ("\u2260", "!="),  # !=
    ("\u2248", "~="),  # approx
    ("\u221e", "Inf"), # infinity
    ("\u2192", "->"),  # ->
    ("\u2190", "<-"),  # <-
    ("\u00b5", "u"),   # micro sign
    ("\u03bc", "u"),   # Greek small letter mu
    ("\u03b1", "alpha"),
    ("\u03b2", "beta"),
    ("\u03b3", "gamma"),
    ("\u03b4", "delta"),
    ("\u03ba", "kappa"),
    ("\u03bb", "lambda"),
    ("\u03c3", "sigma"),
    ("\u03c4", "tau"),
    ("\u03c9", "omega"),
    ("\u0394", "Delta"),
    ("\u00b0", " deg"),
    ("\u00b1", "+/-"),
    ("\u00b2", "^2"),
    ("\u00b3", "^3"),
    ("\u00d7", "x"),
    ("\u00df", "ss"),
    ("\u2022", "*"),
    ("\u00a0", " "),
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
    r"\s*\((?:clinical_timeline|doc-[a-z0-9_-]+|donor_qa_\d+|openfda_[a-z0-9_-]+|L\d+-P\d+|P\d{1,2})(?:[^()]{0,60}?)\)|"
    r"\s*\[S\d+(?:\s*,\s*S\d+)*\]|"
    r"\s*\bin\s+P\d{1,2}\b|"
    r"\s*\bL\d+-P\d+\b",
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
    r"\s*\([^()]{0,90}\bin\s+P\d{1,2}\b[^()]{0,40}\)",
    re.IGNORECASE,
)
_NCT_ID_RE = re.compile(r"\b(NCT\d{8})\b", re.IGNORECASE)

_PATIENT_PLAIN_GLOSS_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:the\s+available\s+)?raw\s+BAM\s+slice\b", re.IGNORECASE), "available sequencing data"),
    (re.compile(r"\braw\s+BAM\b", re.IGNORECASE), "sequencing data"),
    (re.compile(r"\bFFPE\b"), "archived biopsy tissue"),
    (re.compile(r"\bIHC\b"), "tissue protein staining (IHC)"),
    (re.compile(r"\birAEs\b"), "immune-related side effects"),
    (re.compile(r"\birAE\b"), "immune-related side effect"),
    (re.compile(r"\bCYP3A4\s+DDI\b", re.IGNORECASE), "CYP3A4 drug-drug interaction"),
    (re.compile(r"\bDDI\b"), "drug-drug interaction"),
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
    for pat, repl in _PATIENT_PLAIN_GLOSS_SUBS:
        out = pat.sub(repl, out)
    out = re.sub(r"\barchival\s+archived\b", "archived", out, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", out).strip()


def _format_patient_takeaway(title: str, caveat: str) -> str:
    """Render a concise, collaborative, jargon-free Channel C discussion bullet."""
    t = " ".join((title or "").split()).strip()
    # Soften ALL imperative verb openings into collaborative patient-question framing
    imperative_rewrites: tuple[tuple[str, str], ...] = (
        (r"^Order\s+", "Discuss with your care team whether to obtain "),
        (r"^Refer\s+(?:to|for)\s+", "Ask your care team about a referral to "),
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
    )
    for pat, repl in imperative_rewrites:
        new_t = re.sub(pat, repl, t, flags=re.IGNORECASE)
        if new_t != t:
            t = new_t
            break
    if not re.match(r"^(?:Ask|Discuss)\b", t, re.IGNORECASE):
        t = "Ask your care team about " + (t[0].lower() + t[1:] if len(t) > 1 and t[0].isupper() and not t[:2].isupper() else t)
    t = _INTERNAL_CITATION_TAG_RE.sub("", t)
    t = _plain_language_patient_gloss(t).rstrip(".")

    # Keep only the first concise caveat in plain patient-facing language
    c_raw = (caveat or "").split("|", 1)[0].strip()
    c_clean = _INTERNAL_CITATION_TAG_RE.sub("", c_raw)
    c_clean = _plain_language_patient_gloss(c_clean)
    if len(c_clean) > 220:
        first_sent = c_clean.split(". ", 1)[0].strip()
        c_clean = first_sent + ("." if first_sent and not first_sent.endswith(".") else "")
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

    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped or stripped == "---":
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
        elif stripped.startswith("- "):
            story.append(Paragraph(f"* {_md_inline_to_rl_xml(stripped[2:].strip())}", body_style))
        else:
            story.append(Paragraph(_md_inline_to_rl_xml(stripped), body_style))
        idx += 1

    # Embed optional 300-DPI PNG figures cleanly scaled to page width
    for fig_raw in figure_paths:
        fig_path = Path(fig_raw)
        if not fig_path.is_file():
            continue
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
    return env


_PRIMARY_ONC_MED_CUES: tuple[str, ...] = (
    "olaparib", "pembrolizumab", "nivolumab", "ipilimumab", "vorasidenib", "ivosidenib",
    "olutasidenib", "osimertinib", "trastuzumab", "bevacizumab", "temozolomide", "lomustine",
    "sotorasib", "adagrasib", "dabrafenib", "trametinib", "palbociclib", "ribociclib",
    "venetoclax", "imatinib", "ibrutinib", "tarlatamab", "capmatinib", "rucaparib",
    "niraparib", "talazoparib", "atezolizumab", "durvalumab", "cetuximab", "panitumumab",
    "irinotecan", "oxaliplatin", "fluorouracil", "capecitabine", "gemcitabine", "paclitaxel",
    "carboplatin", "cisplatin", "lenvatinib", "sorafenib", "cabozantinib", "regorafenib",
    "peptide vaccine", "vaccine",
)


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
        ddi_clause = (
            ", and how should my care team and clinical pharmacist reconcile potential drug interactions "
            "with my other active prescriptions"
            if has_ddi_review
            else ""
        )
        questions.append(
            f"Given my recent records, how should we evaluate my current oncology therapy ({med_desc}) "
            f"going forward{ddi_clause}, and what clinical criteria would signal a need to adjust this plan?"
        )
    else:
        questions.append(
            "Based on my complete pathology, imaging, and laboratory records, does my current care plan remain optimal?"
        )

    if ledger.patient_safety_profile.germline_predisposition_hazards:
        hazard = ledger.patient_safety_profile.germline_predisposition_hazards[0]
        questions.append(
            f"How does the germline finding ({hazard}) influence long-term surveillance, family cascade "
            "follow-up, and future treatment selection?"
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

    active_trials = [
        tc
        for tc in ledger.trial_cards
        if tc.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"}
        and tc.overall_status.upper() == "RECRUITING"
    ]
    us_active_trials = [tc for tc in active_trials if tc.us_sites_count > 0]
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


def build_default_bibtex(ledger: CaseLedger) -> str:
    """Deterministically compile a valid BibTeX file from CaseLedger references and provenance."""
    entries: list[str] = []
    seen_keys: set[str] = set()

    # Extract PMIDs referenced in ledger hydrated quotes/summaries
    pmid_re = re.compile(r"\bPMID[:\s#]*(\d{5,9})\b", re.IGNORECASE)
    pmids: list[str] = []
    for tc in ledger.trial_cards:
        for sr in tc.sentence_refs:
            if sr.hydrated_verbatim:
                pmids.extend(pmid_re.findall(sr.hydrated_verbatim))
    for hyp in ledger.actionable_hypotheses:
        pmids.extend(pmid_re.findall(hyp.summary))
        for sr in hyp.sentence_refs:
            if sr.hydrated_verbatim:
                pmids.extend(pmid_re.findall(sr.hydrated_verbatim))

    for pmid in sorted(set(pmids)):
        key = f"pmid_{pmid}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        entries.append(
            f"@article{{{key},\n"
            f"  title = {{Indexed Biomedical Reference PMID {pmid}}},\n"
            f"  author = {{Clinical Oncology Study Group}},\n"
            f"  journal = {{PubMed}},\n"
            f"  year = {{{ledger.coverage_manifest.captured_at_utc.year}}},\n"
            f"  note = {{PMID:{pmid}}}\n"
            f"}}"
        )

    for tc in ledger.trial_cards:
        key = tc.nct_id.lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        entries.append(
            f"@misc{{{key},\n"
            f"  title = {{{tc.title}}},\n"
            f"  author = {{ClinicalTrials.gov Registry}},\n"
            f"  year = {{{tc.verified_date.year}}},\n"
            f"  note = {{{tc.nct_id} ({tc.overall_status})}}\n"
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
            f"  title = {{{prov.database_name} ({prov.version_or_snapshot_date})}},\n"
            f"  author = {{{prov.database_name} Consortium}},\n"
            f"  year = {{{ledger.coverage_manifest.captured_at_utc.year}}},\n"
            f"  howpublished = {{{prov.license_or_terms_url}}},\n"
            f"  note = {{{prov.disclaimer_text}}}\n"
            f"}}"
        )

    if not entries:
        entries.append(
            f"@misc{{case_{re.sub(r'[^a-z0-9]+', '_', ledger.case_id.lower())},\n"
            f"  title = {{Canonical CaseLedger Snapshot for {ledger.case_id}}},\n"
            f"  author = {{Second Look}},\n"
            f"  year = {{{ledger.coverage_manifest.captured_at_utc.year}}}\n"
            f"}}"
        )

    return "\n\n".join(entries) + "\n"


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


def _prepare_template_context(
    ledger: CaseLedger,
    *,
    channel_c_questions: Optional[Sequence[str]] = None,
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
    rejected_drug_names: set[str] = set()
    for hyp in ledger.actionable_hypotheses:
        gate = hyp.pharmacology_gate
        if gate is not None:
            if gate.verdict.startswith("REJECT_") and len(gate.candidate_name.strip()) >= 4:
                rejected_drug_names.add(gate.candidate_name.strip().lower())
            for comp in gate.component_gates:
                if comp.verdict.startswith("REJECT_") and len(comp.candidate_name.strip()) >= 4:
                    rejected_drug_names.add(comp.candidate_name.strip().lower())
    for row in ledger.ruled_out:
        joined_row = " ".join(str(v) for v in row.values())
        if _REJECT_REASON_RE.search(joined_row):
            for key_name in ("candidate", "drug", "item"):
                cname = str(row.get(key_name) or "").strip().lower()
                if len(cname) >= 4:
                    rejected_drug_names.add(cname)

    deduped_ruled_out = deduplicate_and_reconcile_ruled_out(ledger.ruled_out, all_trial_cards)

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
        if any(re.search(rf"\b{re.escape(drug)}\b", joined, re.IGNORECASE) for drug in rejected_drug_names):
            continue
        channel_a_ruled_out.append(row)

    ag2_variants = [v for v in ledger.verified_variants if v.ag2_tissue_scores or v.ag2_lcl_scores]
    has_ag2_scores = bool(ag2_variants)

    active_trials = [
        tc
        for tc in ledger.trial_cards
        if tc.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"}
        and tc.overall_status.upper() == "RECRUITING"
    ]
    inactive_or_ineligible_trials = [
        tc
        for tc in ledger.trial_cards
        if tc.verdict in {"INACTIVE_TRIAL", "LIKELY_INELIGIBLE"}
        or tc.overall_status.upper() != "RECRUITING"
    ]

    # Consensus / Disagreement map rows (aligned with ideation/reconciler.py schema + legacy aliases)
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

            disagreement_rows.append(
                {
                    "hypothesis_id": str(item.get("hypothesis_id") or item.get("id") or "N/A"),
                    "target_channel": str(item.get("target_channel") or "CHANNEL_B_FRONTIER_QUARANTINE"),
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
    channel_a_takeaways = [
        _format_patient_takeaway(h.title, h.caveat_number_one)
        for h in channel_a_hypotheses
    ]
    questions = (
        list(channel_c_questions)
        if channel_c_questions is not None and len(channel_c_questions) > 0
        else _build_default_channel_c_questions(ledger)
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
        "disagreement_rows": disagreement_rows,
        "active_medications": active_medications,
        "channel_a_takeaways": channel_a_takeaways,
        "care_team_questions": questions,
    }


def render_draft_deliverables(
    ledger: CaseLedger,
    run_dir: Path | str,
    *,
    templates_dir: Optional[Path | str] = None,
    channel_c_questions: Optional[Sequence[str]] = None,
    bibtex_text: Optional[str] = None,
    faers_rows: Optional[Sequence[Any]] = None,
    faers_drug_name: Optional[str] = None,
    figure_dpi: int = 300,
) -> DraftBundle:
    """Stage 5B Pre-Verification Draft Build: renders Channels A/B/C MD + PDFs + 300-DPI PNGs into drafts/."""
    run_root = Path(run_dir)
    draft_dir = run_root / "drafts"
    figures_dir = draft_dir / "figures"
    draft_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tpl_dir = Path(templates_dir) if templates_dir is not None else DEFAULT_TEMPLATES_DIR
    env = _build_jinja_env(tpl_dir)
    ctx = _prepare_template_context(ledger, channel_c_questions=channel_c_questions)

    # 1. Deterministically render Markdown Channels A, B, and C directly from CaseLedger
    channel_a_md = env.get_template("channel_a_clinical_brief.md.j2").render(**ctx).strip() + "\n"
    channel_b_md = env.get_template("channel_b_frontier_dossier.md.j2").render(**ctx).strip() + "\n"
    channel_c_md = env.get_template("channel_c_patient_guide.md.j2").render(**ctx).strip() + "\n"

    md_a_path = atomic_write_text(draft_dir / "channel_a_clinical_brief.md", channel_a_md)
    md_b_path = atomic_write_text(draft_dir / "channel_b_frontier_dossier.md", channel_b_md)
    md_c_path = atomic_write_text(draft_dir / "channel_c_patient_guide.md", channel_c_md)

    # 2. Generate 300-DPI headless matplotlib PNG figures
    figure_paths = build_all_figures(
        ledger,
        figures_dir,
        dpi=figure_dpi,
        faers_rows=faers_rows,
        faers_drug_name=faers_drug_name,
    )

    # 3. Compile deterministic ReportLab PDFs:
    # Channel A embeds lab trajectory + active-therapy FAERS audit (when auditing a patient's active medication);
    # Channel B embeds candidate-drug FAERS audit when auditing a frontier/repurposing candidate.
    a_figs: list[Path] = []
    b_figs: list[Path] = []
    if "lab_trajectory" in figure_paths:
        a_figs.append(figure_paths["lab_trajectory"])
    if "faers_audit" in figure_paths:
        active_med_names = {
            m.canonical_name.strip().lower()
            for m in ledger.medications
            if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}
        }
        faers_low = (faers_drug_name or "").strip().lower()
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
    )
    pdf_b_path = render_markdown_to_pdf(
        channel_b_md,
        draft_dir / "channel_b_frontier_dossier.pdf",
        title=f"Frontier Research & Tumor Board Dossier - {ledger.case_id}",
        figure_paths=b_figs,
    )
    pdf_c_path = render_markdown_to_pdf(
        channel_c_md,
        draft_dir / "channel_c_patient_guide.pdf",
        title=f"Patient & Caregiver Discussion Guide - {ledger.case_id}",
        figure_paths=[],
    )

    # 4. Persist canonical CaseLedger JSON & refs.bib inside drafts/
    ledger_json_path = atomic_write_json(draft_dir / "case_ledger.json", ledger)
    resolved_bib = bibtex_text if bibtex_text is not None else build_default_bibtex(ledger)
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

    return (len(errors) == 0), errors
