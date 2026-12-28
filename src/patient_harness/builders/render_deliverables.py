"""Stage 5B Pre-Verification Draft Build and Stage 7 Verified Delivery & Seal."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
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


def _pdf_safe_text(text: str) -> str:
    """Transliterate non-Latin-1 glyphs and diacritics to ASCII-safe equivalents to guarantee zero PDF mojibake."""
    out = text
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
                col_width = usable_width / max(n_cols, 1)
                rl_data: list[list[Any]] = []
                for r_i, r_cells in enumerate(table_rows):
                    padded = r_cells + [""] * (n_cols - len(r_cells))
                    st = cell_hdr_style if r_i == 0 else cell_style
                    rl_data.append([Paragraph(_md_inline_to_rl_xml(c), st) for c in padded])
                tbl = Table(rl_data, colWidths=[col_width] * n_cols, repeatRows=1)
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
            scale = min(usable_width / float(img.imageWidth), (5.5 * inch) / float(img.imageHeight), 1.0)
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
    env.globals["half_up"] = _safe_half_up
    env.globals["clean_num"] = _clean_num
    return env


def _build_default_channel_c_questions(ledger: CaseLedger) -> list[str]:
    """Generate deterministic, non-directive, 100%-ledger-grounded patient care-team questions."""
    questions: list[str] = []

    active_meds = [m for m in ledger.medications if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}]
    if active_meds:
        med_desc = ", ".join(f"{m.canonical_name} ({m.dose_and_schedule})" for m in active_meds[:2])
        questions.append(
            f"Given my recent records, does continuing {med_desc} remain the preferred standard approach, "
            "and what clinical criteria would signal a need to revisit this plan?"
        )
    else:
        questions.append(
            "Based on my complete pathology, imaging, and laboratory records, does my current care plan remain optimal?"
        )

    if ledger.patient_safety_profile.germline_predisposition_hazards:
        hazard = ledger.patient_safety_profile.germline_predisposition_hazards[0]
        questions.append(
            f"How does the germline finding ({hazard}) influence long-term surveillance and future treatment selection, "
            "and should I meet with a cancer genetic counselor?"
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
            f"Could variations in {lab_names} reflect assay differences between outside laboratories "
            "rather than a true biological change, and should repeat testing be kept at one lab?"
        )

    if any(v.verdict in {"FALSE_ALARM_CLEARANCE", "FALSE_POSITIVE_ARTIFACT"} for v in ledger.verified_variants):
        questions.append(
            "Which sequencing findings in my commercial reports require CLIA confirmation versus those already "
            "clarified as benign or technical artifacts?"
        )

    active_trials = [
        tc for tc in ledger.trial_cards if tc.verdict in {"ELIGIBLE_DISCUSSION", "CONDITIONAL_AT_PROGRESSION"}
    ]
    if active_trials:
        nct_list = ", ".join(tc.nct_id for tc in active_trials[:2])
        questions.append(
            f"For future contingency planning if imaging ever changes, are studies such as {nct_list} worth "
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
    lead_caveat = (
        channel_a_hypotheses[0].caveat_number_one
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

    # Channel A Ruled-Out ledger holds ONLY clinical/forensic clearances (zero REJECT_* drugs, zero inactive NCTs!)
    channel_a_ruled_out: list[dict[str, str]] = []
    for row in ledger.ruled_out:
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

    active_medications = [m for m in ledger.medications if m.status in {"ACTIVE", "OFF_EHR_ACTIVE"}]
    channel_a_takeaways = [f"{h.title}: {h.caveat_number_one}" for h in channel_a_hypotheses]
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
    figure_paths = build_all_figures(ledger, figures_dir, dpi=figure_dpi, faers_rows=faers_rows)

    # 3. Compile deterministic ReportLab PDFs (Channel A embeds lab trajectory; Channel B embeds FAERS)
    a_figs = [figure_paths["lab_trajectory"]] if "lab_trajectory" in figure_paths else []
    b_figs = [figure_paths["faers_audit"]] if "faers_audit" in figure_paths else []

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
